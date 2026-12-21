"""Steering the complete replacement model: which positions are touched, and by how much.

Runs on a randomly initialized two-layer Qwen3 and hand-built replacement modules, so there is no
download, no GPU and no llamascopium, which CI does not install for this app. What the fakes stand in
for -- the hooks `InterpEngineLanguageModel` supplies on a real checkpoint -- is a thin layer; the
arithmetic and the position bookkeeping under test are the real ones.

The test that matters most is the cached-against-uncached one. A generation feeds the model one
token at a time, while a Lorsa's activation depends on every earlier position, so getting the
history or the position count wrong produces a plausible generation that is steered wrongly.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from interp_engine import SamplingSettings
from pydantic import ValidationError
from transformers import Qwen3Config, Qwen3ForCausalLM

from neuronpedia_graph.crm_steering import _ModuleSteer, _replay_once, generate_steered_crm, index_modules
from neuronpedia_graph.schemas import SteerFeature
from neuronpedia_graph.steer_generation import generate_default

D_MODEL, D_SAE = 32, 12
PROMPT_IDS = [3, 7, 11, 19, 23]
PROMPT_LEN = len(PROMPT_IDS)
NEW_TOKENS = 6
GREEDY = SamplingSettings(temperature=0.0, top_k=None, top_p=None, presence_penalty=0.0)


class FakeModule:
    """A transcoder: a feature's activation depends on its own position only."""

    def __init__(self, layer: int, sae_type: str, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.W_E = torch.randn(D_MODEL, D_SAE, generator=generator)
        self.W_D = torch.randn(D_SAE, D_MODEL, generator=generator)
        norm, out = ("ln1", "attn") if sae_type == "lorsa" else ("ln2", "mlp")
        self.cfg = SimpleNamespace(
            sae_type=sae_type,
            hook_point_in=f"blocks.{layer}.{norm}.hook_normalized",
            hook_point_out=f"blocks.{layer}.hook_{out}_out",
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ self.W_E)


class FakeLorsa(FakeModule):
    """A Lorsa: a feature's activation is a causal mix over every position so far."""

    def __init__(self, layer: int, seed: int) -> None:
        super().__init__(layer, "lorsa", seed)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(torch.cumsum(x @ self.W_E, dim=1))


class FakeCRM:
    """The surface `crm_steering` uses from `InterpEngineLanguageModel`."""

    backend = "interp_engine"

    def __init__(self, hf_model: Qwen3ForCausalLM) -> None:
        self.hf_model = hf_model
        self.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=None)
        self.cfg = SimpleNamespace(n_layers=2)
        self.taps: dict[int, Any] = {}
        self.tapped: list[int] = []

    def ensure_tokenized(self, _prompt: str) -> torch.Tensor:
        return torch.tensor(PROMPT_IDS)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        for tap in self.taps.values():
            tap(torch.zeros(1))
        logits = self.hf_model(tokens, use_cache=False).logits
        assert logits is not None
        return logits

    def _layer(self, hook_point: str) -> Any:
        return self.hf_model.model.layers[int(hook_point.split(".")[1])]

    def listen_normalized(self, hook_point_in: str, fn: Any) -> Any:
        layer = self._layer(hook_point_in)
        norm = layer.input_layernorm if ".ln1." in hook_point_in else layer.post_attention_layernorm
        # The random model's norm weight is all ones, so its output is the pre-gain value.
        return norm.register_forward_hook(lambda _m, _a, output: fn(output))

    def transform_output(self, hook_point_out: str, fn: Any) -> Any:
        layer = self._layer(hook_point_out)
        if hook_point_out.endswith("attn_out"):
            return layer.self_attn.register_forward_hook(lambda _m, _a, output: (fn(output[0]), *output[1:]))
        return layer.mlp.register_forward_hook(lambda _m, _a, output: fn(output))

    def tap_attention(self, layer: int, fn: Any) -> Any:
        self.taps[layer] = fn
        self.tapped.append(layer)
        return SimpleNamespace(remove=lambda: self.taps.pop(layer))


@pytest.fixture(scope="module")
def crm() -> FakeCRM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=D_MODEL,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        eos_token_id=None,
        bos_token_id=None,
    )
    return FakeCRM(Qwen3ForCausalLM(config).eval())


@pytest.fixture(scope="module")
def modules() -> list[Any]:
    return [
        module
        for layer in range(2)
        for module in (FakeModule(layer, "sae", seed=layer), FakeLorsa(layer, seed=10 + layer))
    ]


def _feature(**overrides: Any) -> SteerFeature:
    fields: dict[str, Any] = {"layer": 1, "index": 2, "token_active_position": 3, "steer_position": 3, "delta": 5.0}
    return SteerFeature(**(fields | overrides))


def _generate(
    crm: FakeCRM, modules: list[Any], features: list[SteerFeature], freeze_attention: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    return generate_steered_crm(
        cast(Any, crm),
        modules,
        "a prompt",
        features,
        max_new_tokens=NEW_TOKENS,
        sampling=GREEDY,
        freeze_attention=freeze_attention,
    )


def _hook_count(crm: FakeCRM) -> int:
    return sum(len(module._forward_hooks) for module in crm.hf_model.modules())


def test_modules_are_found_by_layer_and_kind(modules: list[Any]):
    indexed = index_modules(modules)
    assert set(indexed) == {(0, "transcoder"), (0, "lorsa"), (1, "transcoder"), (1, "lorsa")}
    assert cast(Any, indexed[(1, "lorsa")]).cfg.hook_point_out == "blocks.1.hook_attn_out"


def test_feature_type_defaults_to_transcoder_and_rejects_anything_else():
    """Callers that predate the field mean a transcoder, which is all there was."""
    assert _feature().feature_type == "transcoder"
    with pytest.raises(ValidationError):
        _feature(feature_type="cross layer transcoder")


def test_steering_nothing_is_the_default_generation(crm: FakeCRM, modules: list[Any]):
    default = generate_default(crm, "a prompt", max_new_tokens=NEW_TOKENS, sampling=GREEDY)
    steered, logits = _generate(crm, modules, [])
    assert steered.tolist() == default.tolist()
    assert logits.shape == (NEW_TOKENS, 64)


@pytest.mark.parametrize("feature_type", ["transcoder", "lorsa"])
def test_the_addition_is_the_missing_activation_times_the_decoder(feature_type: str):
    module = FakeLorsa(0, seed=1) if feature_type == "lorsa" else FakeModule(0, "sae", seed=1)
    x = torch.randn(1, 4, D_MODEL)
    current = module.encode(x)[0]
    # A feature that is on, so that ablating it has something to remove.
    position, index = (int(i) for i in (current > 0).nonzero()[-1])
    other = (index + 1) % D_SAE

    steer = _ModuleSteer(cast(Any, module), feature_type == "lorsa", prompt_len=4)
    steer.targets = {(index, position): 0.0, (other, position): 7.0}
    steer.read(x)
    added = steer.write(torch.zeros(1, 4, D_MODEL))[0]

    expected = -current[position, index] * module.W_D[index] + (7.0 - current[position, other]) * module.W_D[other]
    torch.testing.assert_close(added[position], expected)
    untouched = [i for i in range(4) if i != position]
    assert not added[untouched].any()


def test_positions_are_absolute_across_passes():
    """The prompt in one pass, then one token per pass: each target lands once, where it was asked."""
    steer = _ModuleSteer(cast(Any, FakeModule(0, "sae", seed=1)), False, prompt_len=3)
    steer.targets = {(4, 1): 100.0, (5, None): 100.0}
    touched: list[int] = []
    position = 0
    for length in (3, 1, 1):
        steer.read(torch.zeros(1, length, D_MODEL))
        added = steer.write(torch.zeros(1, length, D_MODEL))[0]
        touched += [position + i for i in range(length) if added[i].any()]
        position += length
    # Position 1 by number, then 3 and 4 as generated tokens. Never position 0 of a later pass.
    assert touched == [1, 3, 4]


def test_a_cached_generation_matches_one_uncached_pass(crm: FakeCRM, modules: list[Any]):
    """Both kinds of module, both kinds of position, stacked so that later ones see earlier ones."""
    features = [
        _feature(layer=0, feature_type="lorsa", steer_position=1),
        _feature(layer=0, feature_type="lorsa", index=4, steer_position=None, steer_generated_tokens=True),
        _feature(layer=0, index=5, steer_position=None, steer_generated_tokens=True, delta=-6.0),
        _feature(layer=1, feature_type="lorsa", index=6, steer_position=None, steer_generated_tokens=True),
        _feature(layer=1, index=7, steer_position=4, delta=None, ablate=True),
    ]
    tokens, logits = _generate(crm, modules, features)
    assert _hook_count(crm) == 0

    indexed = index_modules(modules)
    handles, steers = [], {}
    clean: dict[Any, torch.Tensor] = {}
    for key, module in indexed.items():
        cfg = cast(Any, module.cfg)
        handles.append(
            crm.listen_normalized(cfg.hook_point_in, lambda x, k=key, m=module: clean.update({k: m.encode(x)}))
        )
    with torch.no_grad():
        crm(torch.tensor([PROMPT_IDS]))
    for handle in handles:
        handle.remove()

    for f in features:
        key = (f.layer, f.feature_type)
        steer = steers.setdefault(key, _ModuleSteer(indexed[key], f.feature_type == "lorsa", PROMPT_LEN))
        target = 0.0 if f.delta is None else float(clean[key][0, f.token_active_position, f.index]) + f.delta
        steer.targets[(f.index, f.steer_position)] = target
    handles = []
    for steer in steers.values():
        cfg = cast(Any, steer.module.cfg)
        handles += [
            crm.listen_normalized(cfg.hook_point_in, steer.read),
            crm.transform_output(cfg.hook_point_out, steer.write),
        ]
    with torch.no_grad():
        reference = crm(tokens.unsqueeze(0))[0, PROMPT_LEN - 1 : -1]
    for handle in handles:
        handle.remove()

    torch.testing.assert_close(logits, reference, atol=1e-4, rtol=1e-4)
    with torch.no_grad():
        unsteered = crm(tokens.unsqueeze(0))[0, PROMPT_LEN - 1 : -1]
    assert (unsteered - reference).abs().max() > 0.01, "the features under test do nothing"


def test_the_two_kinds_are_steered_separately(crm: FakeCRM, modules: list[Any]):
    """Same layer and index, different feature: the reason the request has to say which."""
    _, transcoder = _generate(crm, modules, [_feature(layer=0)])
    _, lorsa = _generate(crm, modules, [_feature(layer=0, feature_type="lorsa")])
    assert not torch.allclose(transcoder[0], lorsa[0])


def test_steering_only_generated_tokens_leaves_the_first_one_alone(crm: FakeCRM, modules: list[Any]):
    """The first new token is chosen by the prompt, which this never touches."""
    _, plain = _generate(crm, modules, [])
    _, steered = _generate(
        crm, modules, [_feature(feature_type="lorsa", steer_position=None, steer_generated_tokens=True)]
    )
    torch.testing.assert_close(steered[0], plain[0])
    assert not torch.allclose(steered[1], plain[1])


def test_attention_is_tapped_only_when_frozen(crm: FakeCRM, modules: list[Any]):
    crm.tapped.clear()
    _generate(crm, modules, [_feature()], freeze_attention=False)
    assert crm.tapped == []
    _generate(crm, modules, [_feature()], freeze_attention=True)
    # Once per layer to record the clean run, once per layer to replay it.
    assert crm.tapped == [0, 1, 0, 1]
    assert crm.taps == {}


def test_frozen_attention_is_replayed_for_the_prompt_only():
    tap = _replay_once(torch.ones(1, 2, 3, 3))
    assert tap(torch.zeros(1, 2, 3, 3)).all()
    assert not tap(torch.zeros(1, 2, 1, 4)).any()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"layer": 9}, "No transcoder is loaded for layer 9"),
        ({"index": D_SAE}, "out of range"),
        ({"index": -1}, "out of range"),
        ({"token_active_position": -1}, "outside the prompt"),
    ],
)
def test_a_feature_that_does_not_exist_is_refused(
    crm: FakeCRM, modules: list[Any], overrides: dict[str, int], message: str
):
    """Negative numbers index from the end in torch, so these would otherwise steer something else."""
    with pytest.raises(ValueError, match=message):
        _generate(crm, modules, [_feature(**overrides)])
