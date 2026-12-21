"""Feature steering for `/steer` on the lm-saes-crm engine.

`steer_generation` steers by calling circuit-tracer's `feature_intervention_generate`, which
`crm_interp_engine.InterpEngineLanguageModel` does not have. This is the same operation for the
complete replacement model, whose features live in two kinds of module per layer: a transcoder,
which writes at the MLP output, and a Lorsa, which writes at the attention output.

The meaning of a request is circuit-tracer's, so one steer modal can drive both engines:

- The target value is what the feature did at `token_active_position` in an unsteered run, plus
  `delta`; ablating is a target of zero.
- What is added is `(target - current) * decoder vector`, where `current` is the feature's
  activation in the *steered* run. So when an earlier intervention already moved a feature, this
  one still lands on its target instead of overshooting it.
- Only that difference is added. The module's reconstruction is never spliced in, so a run with
  nothing to steer is the plain model, bit for bit, and matches the default generation.
- `steer_generated_tokens` acts on every position after the prompt, and never on the prompt.

Positions are absolute. With a KV cache the prompt arrives in one pass and each later pass holds a
single token, so every steered module counts the positions it has seen. A Lorsa needs more than the
count: its activation at a position attends over all the earlier ones, so it is encoded from the
whole history of its input. Encoding only the newest token would give it a sequence of length one.

`freeze_attention` holds the model's own attention patterns at the unsteered run's values, for the
prompt only, as circuit-tracer does. A Lorsa's *own* attention pattern is not frozen: it only decides
what `current` is, and that is read from the steered run.

This module imports nothing from llamascopium at runtime, which is what lets its tests run in CI,
where only the circuit-tracer extra is installed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from interp_engine import SamplingSettings
from transformers.generation.utils import GenerateDecoderOnlyOutput, GenerationMixin

from .schemas import SteerFeature, SteerFeatureType
from .steer_generation import _generation_kwargs, _require_interp_engine

if TYPE_CHECKING:
    from llamascopium.models.sparse_dictionary import SparseDictionary

    from .crm_interp_engine import InterpEngineLanguageModel

# Which replacement module: its layer, and whether it is the transcoder or the Lorsa there.
type ModuleKey = tuple[int, SteerFeatureType]


def index_modules(replacement_modules: Sequence[SparseDictionary]) -> dict[ModuleKey, SparseDictionary]:
    """The loaded replacement modules by layer and kind, read off their own configs."""
    indexed: dict[ModuleKey, SparseDictionary] = {}
    for module in replacement_modules:
        cfg: Any = module.cfg
        layer = int(cfg.hook_point_out.split(".")[1])
        indexed[(layer, "lorsa" if cfg.sae_type == "lorsa" else "transcoder")] = module
    return indexed


@dataclass
class _ModuleSteer:
    """One replacement module's interventions, carried through the passes of a generation.

    `read` runs at the module's input and works out what to add; `write` runs at its output, later
    in the same pass, and adds it.
    """

    module: SparseDictionary
    is_lorsa: bool
    prompt_len: int
    # (feature index, position) -> target. The position is None for "every generated token". A
    # later entry for the same pair replaces the earlier one, as in circuit-tracer.
    targets: dict[tuple[int, int | None], float] = field(default_factory=dict)
    _seen: int = 0
    _history: list[torch.Tensor] = field(default_factory=list)
    _pending: torch.Tensor | None = None

    def _due(self, start: int, length: int) -> list[tuple[int, int, float]]:
        """The interventions that fall in this pass, as (offset in the pass, feature index, target)."""
        due: dict[tuple[int, int], float] = {}
        for (index, position), target in self.targets.items():
            positions = range(max(start, self.prompt_len), start + length) if position is None else (position,)
            for at in positions:
                if start <= at < start + length:
                    due[(at - start, index)] = target
        return [(offset, index, target) for (offset, index), target in due.items()]

    def read(self, normalized: torch.Tensor) -> None:
        start, length = self._seen, normalized.shape[1]
        self._seen += length
        self._pending = None
        if self.is_lorsa:
            self._history.append(normalized)
        due = self._due(start, length)
        if not due:
            return

        # Encoding is causal, so the tail of the full-sequence encoding is this pass's activations.
        inputs = torch.cat(self._history, dim=1) if self.is_lorsa else normalized
        activations = self.module.encode(inputs)[0, -length:]
        offsets = torch.tensor([offset for offset, _, _ in due], device=activations.device)
        indices = torch.tensor([index for _, index, _ in due], device=activations.device)
        targets = torch.tensor([target for _, _, target in due], device=activations.device)

        changes = targets - activations[offsets, indices].float()
        vectors = cast(torch.Tensor, self.module.W_D)[indices].float()
        pending = torch.zeros(length, vectors.shape[-1], device=vectors.device)
        self._pending = pending.index_add_(0, offsets, changes.unsqueeze(-1) * vectors)

    def write(self, output: torch.Tensor) -> torch.Tensor:
        if self._pending is None:
            return output
        pending, self._pending = self._pending, None
        return output + pending.to(output.dtype)


def _check(feature: SteerFeature, modules: dict[ModuleKey, SparseDictionary], prompt_len: int) -> None:
    """Refuse a feature that does not exist. Unchecked, a negative number would silently wrap."""
    module = modules.get((feature.layer, feature.feature_type))
    if module is None:
        raise ValueError(f"No {feature.feature_type} is loaded for layer {feature.layer}.")
    d_sae = cast(torch.Tensor, module.W_D).shape[0]
    if not 0 <= feature.index < d_sae:
        raise ValueError(f"Feature index {feature.index} is out of range: this source has {d_sae} features.")
    if not 0 <= feature.token_active_position < prompt_len:
        raise ValueError(f"token_active_position {feature.token_active_position} is outside the prompt.")


def _clean_run(
    model: InterpEngineLanguageModel,
    modules: dict[ModuleKey, SparseDictionary],
    tokens: torch.Tensor,
    features: Sequence[SteerFeature],
    record_attention: bool,
) -> tuple[list[float], dict[int, torch.Tensor]]:
    """One unsteered pass over the prompt: each feature's activation, and the attention patterns."""
    keys: set[ModuleKey] = {(feature.layer, feature.feature_type) for feature in features}
    encoded: dict[ModuleKey, torch.Tensor] = {}
    patterns: dict[int, torch.Tensor] = {}

    def encode(key: ModuleKey) -> Callable[[torch.Tensor], None]:
        # Only the requested columns are kept: a full layer of activations is d_sae wide.
        wanted = [feature.index for feature in features if (feature.layer, feature.feature_type) == key]

        def listen(normalized: torch.Tensor) -> None:
            encoded[key] = modules[key].encode(normalized)[0][:, wanted].float()

        return listen

    def record(layer: int) -> Callable[[torch.Tensor], torch.Tensor]:
        def tap(pattern: torch.Tensor) -> torch.Tensor:
            patterns[layer] = pattern
            return pattern

        return tap

    handles: list[Any] = []
    try:
        for key in keys:
            handles.append(model.listen_normalized(cast(Any, modules[key].cfg).hook_point_in, encode(key)))
        if record_attention:
            handles.extend(model.tap_attention(layer, record(layer)) for layer in range(model.cfg.n_layers))
        model(tokens.unsqueeze(0))
    finally:
        for handle in handles:
            handle.remove()

    # Columns come back in the order `wanted` listed them, i.e. the order of `features`.
    columns = dict.fromkeys(keys, 0)
    activations: list[float] = []
    for feature in features:
        key: ModuleKey = (feature.layer, feature.feature_type)
        activations.append(float(encoded[key][feature.token_active_position, columns[key]]))
        columns[key] += 1
    return activations, patterns


@torch.no_grad()
def generate_steered_crm(
    model: InterpEngineLanguageModel,
    replacement_modules: Sequence[SparseDictionary],
    prompt: str,
    features: Sequence[SteerFeature],
    max_new_tokens: int,
    sampling: SamplingSettings,
    freeze_attention: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The steered continuation, and the logits that chose each generated token.

    The counterpart of `steer_generation.generate_steered`, returning the same pair. It takes the
    request's features rather than intervention tuples, because a tuple has no room for which of a
    layer's two modules is meant.
    """
    _require_interp_engine(model)
    tokens = model.ensure_tokenized(prompt)
    prompt_len = int(tokens.shape[-1])
    modules = index_modules(replacement_modules)
    for feature in features:
        _check(feature, modules, prompt_len)

    handles: list[Any] = []
    try:
        if features:
            activations, patterns = _clean_run(model, modules, tokens, features, record_attention=freeze_attention)

            steers: dict[ModuleKey, _ModuleSteer] = {}
            for feature, activation in zip(features, activations):
                key: ModuleKey = (feature.layer, feature.feature_type)
                if key not in steers:
                    steers[key] = _ModuleSteer(modules[key], feature.feature_type == "lorsa", prompt_len)
                position = None if feature.steer_generated_tokens else feature.steer_position
                steers[key].targets[(feature.index, position)] = (
                    0.0 if feature.ablate else activation + (feature.delta or 0.0)
                )

            for steer in steers.values():
                cfg: Any = steer.module.cfg
                handles.append(model.listen_normalized(cfg.hook_point_in, steer.read))
                handles.append(model.transform_output(cfg.hook_point_out, steer.write))
            for layer, pattern in patterns.items():
                handles.append(model.tap_attention(layer, _replay_once(pattern)))

        input_ids = tokens.unsqueeze(0)
        output = cast(GenerationMixin, model.hf_model).generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            pad_token_id=model.tokenizer.pad_token_id or model.tokenizer.eos_token_id,
            use_cache=True,
            return_dict_in_generate=True,
            output_logits=True,
            **_generation_kwargs(max_new_tokens, sampling, prompt_len=prompt_len),
        )
    finally:
        for handle in handles:
            handle.remove()

    assert isinstance(output, GenerateDecoderOnlyOutput) and output.logits is not None, (
        f"asked generate() for per-step logits and it returned {type(output).__name__}"
    )
    return cast(torch.Tensor, output.sequences)[0], torch.cat(output.logits, dim=0)


def _replay_once(recorded: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Substitute `recorded` on the pass that consumes the prompt, and step aside after it."""
    remaining = [recorded]

    def tap(pattern: torch.Tensor) -> torch.Tensor:
        if not remaining:
            return pattern
        clean = remaining.pop()
        assert clean.shape == pattern.shape, f"recorded attention {clean.shape} does not fit {pattern.shape}"
        return clean

    return tap
