"""LoRA adapters on the source model, chosen per request from a fixed list.

An adapter changes the model whose activations the NLA reads, not the NLA itself: the verbalizer and
reconstructor stay the ones the process started with. The Taboo LoRAs of Qwen3-8B are the case this
was built for. Each one is Qwen3-8B fine-tuned to hide a secret word, and the NLA reads the tuned
model's activations.

The list is fixed at startup by ``NLA_SOURCE_ADAPTERS``, as ``name=repo[@revision]`` entries separated
by commas. A request names an adapter by ``name`` and cannot name a repository, so nobody can make the
server download or run anything else. Every adapter is downloaded and read into CPU memory before the
server reports ready, so a request never waits for the network.

At most ``NLA_SOURCE_ADAPTER_GPU_SLOTS`` adapters sit on the GPU at once. A request for one that is not
there copies it from CPU memory, evicting the least recently used adapter that no forward pass is
using. The weights are only the low-rank factors, so they are small next to the model.

Why not peft: peft selects adapters with module state (``set_adapter``) or per-call forward hooks
that it registers on shared modules. Both leak between the concurrent forward passes this server
runs on worker threads. Here each wrapped linear layer reads the adapter from a thread-local, the
same way ``SourceModel`` keeps its capture buffer, so concurrent requests with different adapters
(or none) do not see each other's.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_KEY = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_(?P<part>[AB])\.weight$")
_FILES = ["adapter_config.json", "adapter_model.safetensors"]
_DOWNLOAD_WORKERS = 4

# Which adapter this thread's forward pass runs with, as a resident `_GpuAdapter`, or None.
_active = threading.local()


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    repo: str
    revision: str | None = None


def parse_adapter_specs(raw: str) -> list[AdapterSpec]:
    """``name=repo[@revision],...`` -> specs. Raises ValueError on a malformed or repeated entry."""
    specs: list[AdapterSpec] = []
    for entry in (e.strip() for e in raw.split(",")):
        if not entry:
            continue
        name, sep, target = entry.partition("=")
        name, target = name.strip(), target.strip()
        if not sep or not target:
            raise ValueError(f"adapter entry {entry!r} is not name=repo[@revision]")
        if not _NAME.match(name):
            raise ValueError(f"adapter name {name!r} must be lowercase letters, digits, '.', '_' or '-'")
        repo, _, revision = target.partition("@")
        if repo.count("/") != 1:
            raise ValueError(f"adapter {name!r}: {repo!r} is not a Hugging Face repo id (owner/name)")
        specs.append(AdapterSpec(name, repo, revision or None))
    names = [s.name for s in specs]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"adapter names repeat: {repeated}")
    return specs


@dataclass
class _CpuAdapter:
    """One adapter's factors in CPU memory, keyed by module name: (A [r, in], B [out, r])."""

    spec: AdapterSpec
    scale: float
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]
    skipped: int  # modules the adapter has that the model does not (layers past a truncation)


@dataclass
class _GpuAdapter:
    name: str
    scale: float
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]
    users: int = 0


class LoraLinear(torch.nn.Module):
    """A linear layer plus the low-rank update of whichever adapter this thread is using.

    The base layer runs unchanged, so it can be quantized (fp8, int4) while the update stays in the
    activation dtype.
    """

    def __init__(self, base: torch.nn.Module, key: str):
        super().__init__()
        self.base = base
        self.key = key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        adapter: _GpuAdapter | None = getattr(_active, "adapter", None)
        if adapter is None:
            return y
        pair = adapter.factors.get(self.key)
        if pair is None:
            return y
        a, b = pair
        update = torch.nn.functional.linear(torch.nn.functional.linear(x.to(a.dtype), a), b)
        return y + (update * adapter.scale).to(y.dtype)


def _read_adapter(
    spec: AdapterSpec, local_dir: str, modules: Mapping[str, torch.nn.Linear], dtype: torch.dtype
) -> _CpuAdapter:
    config = json.loads((Path(local_dir) / "adapter_config.json").read_text())
    problems = []
    if config.get("peft_type") != "LORA":
        problems.append(f"peft_type={config.get('peft_type')!r}")
    for flag in ("use_dora", "use_qalora"):
        if config.get(flag):
            problems.append(f"{flag}=true")
    for key in ("rank_pattern", "alpha_pattern"):
        if config.get(key):
            problems.append(f"{key} is set")
    if config.get("modules_to_save"):
        problems.append("modules_to_save is set")
    if config.get("bias", "none") != "none":
        problems.append(f"bias={config.get('bias')!r}")
    if problems:
        raise ValueError(f"adapter {spec.name!r} ({spec.repo}) is not a plain LoRA: {', '.join(problems)}")
    rank, alpha = int(config["r"]), float(config["lora_alpha"])
    scale = alpha / rank**0.5 if config.get("use_rslora") else alpha / rank

    raw = load_file(str(Path(local_dir) / "adapter_model.safetensors"))
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in raw.items():
        m = _KEY.match(key)
        if m is None:
            raise ValueError(f"adapter {spec.name!r} has a weight this server does not apply: {key}")
        parts.setdefault(m["module"], {})[m["part"]] = tensor
    factors, skipped = {}, 0
    for module_name, pair in parts.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(f"adapter {spec.name!r}: {module_name} lacks lora_A or lora_B")
        target = modules.get(module_name)
        if target is None:
            skipped += 1
            continue
        a, b = pair["A"], pair["B"]
        weight = target.weight
        if a.shape != (rank, weight.shape[1]) or b.shape != (weight.shape[0], rank):
            raise ValueError(
                f"adapter {spec.name!r}: {module_name} factors {tuple(a.shape)} x {tuple(b.shape)} "
                f"do not fit a {tuple(weight.shape)} layer at rank {rank}"
            )
        a, b = a.to(dtype).contiguous(), b.to(dtype).contiguous()
        if torch.cuda.is_available():
            a, b = a.pin_memory(), b.pin_memory()
        factors[module_name] = (a, b)
    if not factors:
        raise ValueError(f"adapter {spec.name!r} changes no layer that this model has")
    return _CpuAdapter(spec, scale, factors, skipped)


@dataclass
class AdapterStats:
    loads: int = 0
    load_ms_total: float = 0.0
    last_load_ms: float | None = None
    evictions: int = 0
    resident: list[str] = field(default_factory=list)


class SourceAdapters:
    """The allowed adapters of one source model, and which of them are on the GPU."""

    def __init__(
        self,
        model: torch.nn.Module,
        specs: list[AdapterSpec],
        *,
        device: str,
        dtype: torch.dtype,
        gpu_slots: int,
    ):
        if not specs:
            raise ValueError("no adapters given")
        if gpu_slots < 1:
            raise ValueError(f"gpu_slots must be at least 1, got {gpu_slots}")
        self.device = device
        self.gpu_slots = gpu_slots
        self.stats = AdapterStats()

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=_DOWNLOAD_WORKERS) as pool:
            dirs = list(pool.map(download_adapter, specs))
        print(f"[SourceAdapters] downloaded {len(specs)} adapters in {time.perf_counter() - t0:.1f}s")

        linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
        t0 = time.perf_counter()
        self._cpu: dict[str, _CpuAdapter] = {}
        for spec, local_dir in zip(specs, dirs):
            self._cpu[spec.name] = _read_adapter(spec, local_dir, linears, dtype)
        cpu_gb = (
            sum(
                a.numel() * a.element_size() + b.numel() * b.element_size()
                for ad in self._cpu.values()
                for a, b in ad.factors.values()
            )
            / 2**30
        )
        print(
            f"[SourceAdapters] read {len(specs)} adapters in {time.perf_counter() - t0:.1f}s: "
            f"{cpu_gb:.2f} GiB in CPU memory, {self.gpu_slots} GPU slot(s)"
        )
        for ad in self._cpu.values():
            if ad.skipped:
                print(f"[SourceAdapters] {ad.spec.name}: skipped {ad.skipped} modules this model does not have")

        # Wrap every linear layer that any adapter changes. Done once: a request picks an adapter,
        # never the set of wrapped layers.
        targets = sorted({k for ad in self._cpu.values() for k in ad.factors})
        for key in targets:
            parent_name, _, child = key.rpartition(".")
            parent = model.get_submodule(parent_name)
            setattr(parent, child, LoraLinear(getattr(parent, child), key))
        print(f"[SourceAdapters] wrapped {len(targets)} linear layers")

        self._gpu: OrderedDict[str, _GpuAdapter] = OrderedDict()
        self._cond = threading.Condition()
        self._copy_stream: torch.cuda.Stream | None = None

    @property
    def names(self) -> list[str]:
        return sorted(self._cpu)

    def describe(self) -> list[tuple[str, str, str | None]]:
        return [(n, self._cpu[n].spec.repo, self._cpu[n].spec.revision) for n in self.names]

    @contextmanager
    def use(self, name: str) -> Iterator[None]:
        """Run this thread's forward passes with adapter `name` until the block ends."""
        if name not in self._cpu:
            raise KeyError(name)
        adapter = self._acquire(name)
        _active.adapter = adapter
        try:
            yield
        finally:
            _active.adapter = None
            with self._cond:
                adapter.users -= 1
                self._cond.notify_all()

    def _acquire(self, name: str) -> _GpuAdapter:
        with self._cond:
            while True:
                resident = self._gpu.get(name)
                if resident is not None:
                    self._gpu.move_to_end(name)
                    resident.users += 1
                    return resident
                if len(self._gpu) < self.gpu_slots:
                    break
                idle = next((n for n, a in self._gpu.items() if a.users == 0), None)
                if idle is not None:
                    del self._gpu[idle]
                    self.stats.evictions += 1
                    break
                self._cond.wait()
            # The copy runs under the lock: it takes milliseconds, and a second request for this
            # adapter has to wait for it rather than start its own.
            cpu = self._cpu[name]
            t0 = time.perf_counter()
            factors = self._copy_to_device(cpu.factors)
            ms = (time.perf_counter() - t0) * 1000
            adapter = _GpuAdapter(name, cpu.scale, factors, users=1)
            self._gpu[name] = adapter
            self.stats.loads += 1
            self.stats.load_ms_total += ms
            self.stats.last_load_ms = ms
            self.stats.resident = list(self._gpu)
            print(f"[SourceAdapters] loaded {name} onto {self.device} in {ms:.0f} ms")
            return adapter

    def _copy_to_device(
        self, factors: dict[str, tuple[torch.Tensor, torch.Tensor]]
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        if not self.device.startswith("cuda"):
            return {k: (a.to(self.device), b.to(self.device)) for k, (a, b) in factors.items()}
        # A stream of its own, so the copy does not queue behind forward passes that other threads
        # are running on the default stream.
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(self.device)
        compute = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._copy_stream):
            out = {
                k: (a.to(self.device, non_blocking=True), b.to(self.device, non_blocking=True))
                for k, (a, b) in factors.items()
            }
        self._copy_stream.synchronize()
        # The forward passes read these on the default stream. Recording that keeps the allocator
        # from reusing their memory, once evicted, before those kernels finish.
        for a, b in out.values():
            a.record_stream(compute)
            b.record_stream(compute)
        return out


def download_adapter(spec: AdapterSpec) -> str:
    """The local directory holding the adapter files of ``spec``, downloaded on first use."""
    return snapshot_download(spec.repo, revision=spec.revision, allow_patterns=_FILES)
