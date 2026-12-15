"""LoRA adapters of the source model: config checks, the low-rank update, thread isolation, eviction."""

import json
import threading
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import source_adapters
from source_adapters import AdapterSpec, LoraLinear, SourceAdapters, parse_adapter_specs

D, HIDDEN, RANK, ALPHA = 8, 12, 2, 4.0


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = torch.nn.Linear(D, HIDDEN, bias=False)
        self.down = torch.nn.Linear(HIDDEN, D, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(torch.relu(self.up(x)))


class _Inner(torch.nn.Module):
    def __init__(self, n_layers: int) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_Block() for _ in range(n_layers)])


class _Model(torch.nn.Module):
    """Two blocks, named the way a causal LM names its layers: model.layers.<i>.<module>."""

    def __init__(self, n_layers: int = 2) -> None:
        super().__init__()
        self.model = _Inner(n_layers)

    def block(self, i: int) -> _Block:
        block = self.model.layers[i]
        assert isinstance(block, _Block)
        return block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            x = layer(x)
        return x


def _write_adapter(root: Path, name: str, n_layers: int = 2, seed: int = 0, **config: object) -> Path:
    gen = torch.Generator().manual_seed(seed)
    weights = {}
    for i in range(n_layers):
        for module, (fan_in, fan_out) in {"up": (D, HIDDEN), "down": (HIDDEN, D)}.items():
            prefix = f"base_model.model.model.layers.{i}.{module}"
            weights[f"{prefix}.lora_A.weight"] = torch.randn(RANK, fan_in, generator=gen)
            weights[f"{prefix}.lora_B.weight"] = torch.randn(fan_out, RANK, generator=gen)
    path = root / name
    path.mkdir()
    save_file(weights, str(path / "adapter_model.safetensors"))
    base = {"peft_type": "LORA", "r": RANK, "lora_alpha": ALPHA, "bias": "none", "use_dora": False}
    (path / "adapter_config.json").write_text(json.dumps({**base, **config}))
    return path


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`snapshot_download(repo)` returns tmp_path/<repo name>, so a test writes the repo there."""
    monkeypatch.setattr(source_adapters, "snapshot_download", lambda repo, **_kw: str(tmp_path / repo.split("/")[1]))
    return tmp_path


def _adapters(model: torch.nn.Module, names: list[str], gpu_slots: int = 4) -> SourceAdapters:
    specs = [AdapterSpec(n, f"org/{n}") for n in names]
    return SourceAdapters(model, specs, device="cpu", dtype=torch.float32, gpu_slots=gpu_slots)


def _expected(base: _Model, adapter_dir: Path, x: torch.Tensor) -> torch.Tensor:
    """The tuned model's output, computed from the base weights and the factors by hand."""
    from safetensors.torch import load_file

    w = load_file(str(adapter_dir / "adapter_model.safetensors"))
    scale = ALPHA / RANK
    for i in range(len(base.model.layers)):
        layer = base.block(i)
        h = {}
        for module in ("up", "down"):
            prefix = f"base_model.model.model.layers.{i}.{module}"
            h[module] = w[f"{prefix}.lora_B.weight"] @ w[f"{prefix}.lora_A.weight"] * scale
        up = layer.up.weight + h["up"]
        down = layer.down.weight + h["down"]
        x = x + torch.relu(x @ up.T) @ down.T
    return x


def test_parses_names_repos_and_revisions() -> None:
    specs = parse_adapter_specs(" taboo-moon=adamkarvonen/Qwen3-8B-taboo-moon_50_mix@abc123, base.x=a/b ,")
    assert specs == [
        AdapterSpec("taboo-moon", "adamkarvonen/Qwen3-8B-taboo-moon_50_mix", "abc123"),
        AdapterSpec("base.x", "a/b", None),
    ]
    assert parse_adapter_specs("") == []


@pytest.mark.parametrize(
    "raw",
    ["moon", "moon=", "Moon=a/b", "moon=a", "moon=a/b/c", "moon=a/b,moon=c/d", "../x=a/b"],
)
def test_refuses_a_malformed_list(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_adapter_specs(raw)


def test_applies_the_update_only_inside_the_scope(hub: Path) -> None:
    torch.manual_seed(0)
    model = _Model()
    base = _Model()
    base.load_state_dict(model.state_dict())
    adapter_dir = _write_adapter(hub, "moon")
    adapters = _adapters(model, ["moon"])
    x = torch.randn(3, D)

    assert isinstance(model.block(0).up, LoraLinear)
    torch.testing.assert_close(model(x), base(x))
    with adapters.use("moon"):
        # The update is summed in another order than the merged weight here, so allow rounding.
        torch.testing.assert_close(model(x), _expected(base, adapter_dir, x), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(model(x), base(x))


def test_rslora_scales_by_the_square_root_of_the_rank(hub: Path) -> None:
    _write_adapter(hub, "moon", use_rslora=True)
    adapters = _adapters(_Model(), ["moon"])
    assert adapters._cpu["moon"].scale == pytest.approx(ALPHA / RANK**0.5)


def test_skips_layers_the_truncated_model_does_not_have(hub: Path) -> None:
    _write_adapter(hub, "moon", n_layers=3)
    adapters = _adapters(_Model(n_layers=2), ["moon"])
    assert adapters._cpu["moon"].skipped == 2  # layer 2's up and down


@pytest.mark.parametrize(
    "config",
    [{"use_dora": True}, {"peft_type": "IA3"}, {"modules_to_save": ["lm_head"]}, {"rank_pattern": {"up": 4}}],
)
def test_refuses_what_is_not_a_plain_lora(hub: Path, config: dict) -> None:
    _write_adapter(hub, "moon", **config)
    with pytest.raises(ValueError, match="not a plain LoRA"):
        _adapters(_Model(), ["moon"])


def test_refuses_factors_that_do_not_fit(hub: Path) -> None:
    _write_adapter(hub, "moon")
    model = _Model()
    model.block(0).up = torch.nn.Linear(D, HIDDEN + 1, bias=False)
    with pytest.raises(ValueError, match="do not fit"):
        _adapters(model, ["moon"])


def test_threads_do_not_see_each_others_adapter(hub: Path) -> None:
    torch.manual_seed(0)
    model = _Model()
    _write_adapter(hub, "moon", seed=1)
    _write_adapter(hub, "ship", seed=2)
    adapters = _adapters(model, ["moon", "ship"])
    x = torch.randn(3, D)
    with torch.no_grad():
        want: dict[str | None, torch.Tensor] = {None: model(x)}
        for name in ("moon", "ship"):
            with adapters.use(name):
                want[name] = model(x)

    inside = threading.Barrier(3)
    got: dict[str | None, torch.Tensor] = {}

    def run(name: str | None) -> None:
        with torch.no_grad():
            if name is None:
                inside.wait()
                got[name] = model(x)
                return
            with adapters.use(name):
                inside.wait()  # all three threads are inside their scope before any forward pass
                got[name] = model(x)

    threads = [threading.Thread(target=run, args=(n,)) for n in (None, "moon", "ship")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for name, out in want.items():
        torch.testing.assert_close(got[name], out)


def test_evicts_the_least_recently_used_idle_adapter(hub: Path) -> None:
    for i, name in enumerate(("moon", "ship", "salt")):
        _write_adapter(hub, name, seed=i)
    adapters = _adapters(_Model(), ["moon", "ship", "salt"], gpu_slots=2)
    for name in ("moon", "ship", "moon", "salt"):
        with adapters.use(name):
            pass
    assert list(adapters._gpu) == ["moon", "salt"]
    assert (adapters.stats.loads, adapters.stats.evictions) == (3, 1)


def test_waits_for_a_slot_while_every_resident_adapter_is_in_use(hub: Path) -> None:
    for i, name in enumerate(("moon", "ship")):
        _write_adapter(hub, name, seed=i)
    adapters = _adapters(_Model(), ["moon", "ship"], gpu_slots=1)
    order: list[str] = []
    with adapters.use("moon"):

        def take_ship() -> None:
            with adapters.use("ship"):
                order.append("ship")

        waiter = threading.Thread(target=take_ship)
        waiter.start()
        waiter.join(timeout=0.2)
        assert waiter.is_alive()  # blocked: the only slot holds moon, which is in use
        order.append("moon done")
    waiter.join(timeout=5)
    assert order == ["moon done", "ship"]


def test_refuses_an_unknown_name(hub: Path) -> None:
    _write_adapter(hub, "moon")
    adapters = _adapters(_Model(), ["moon"])
    with pytest.raises(KeyError), adapters.use("ship"):
        pass
