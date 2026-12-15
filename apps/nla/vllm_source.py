"""The source model on vLLM: completions and residual-stream reads, with a LoRA adapter per request.

``SourceModel`` in nla_inference.py runs both on ``transformers``. This one hands them to
interp-engine's vLLM backend instead, which batches concurrent requests, runs fp8 weights on vLLM's
own kernels, and serves each request through the adapter it names (vLLM's multi-LoRA). Residual
reads are taps on the CUDA-graph path, one per layer the server reads, so a read is one prefill.

Adapters come from the same ``NLA_SOURCE_ADAPTERS`` list the HF path takes, downloaded before the
server reports ready. vLLM batches up to ``gpu_slots`` different adapters at once (its
``max_loras``) and keeps every adapter in CPU memory (``max_cpu_loras``), so no request waits for
the network.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from interp_engine import SamplingSettings, read_recommended_sampling
from transformers import GenerationConfig

from chat_template_spans import encode_with_special
from nla_inference import _load_tokenizer, resolve_checkpoint_path
from source_adapters import AdapterSpec, download_adapter

# The ranks vLLM accepts for ``max_lora_rank``; an engine is built for the smallest that covers
# every adapter.
_VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
_DOWNLOAD_WORKERS = 4


def lora_rank_bound(ranks: Sequence[int]) -> int:
    """The smallest rank vLLM accepts that is at least every one of ``ranks``."""
    top = max(ranks)
    for r in _VLLM_LORA_RANKS:
        if r >= top:
            return r
    raise ValueError(f"adapter rank {top} is above the largest vLLM supports ({_VLLM_LORA_RANKS[-1]})")


def parse_layer_list(raw: str) -> list[int]:
    """``"8-35"``, ``"8,12,16"`` or a mix of the two -> the layers, ascending, each once; ``""`` -> []."""
    layers: set[int] = set()
    for part in (p.strip() for p in raw.split(",")):
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        try:
            first, last = (int(lo), int(hi)) if sep else (int(part), int(part))
        except ValueError:
            raise ValueError(f"layer list entry {part!r} is not a number or a range like 8-35") from None
        if first < 0 or last < first:
            raise ValueError(f"layer list entry {part!r} is not a range of layers")
        layers.update(range(first, last + 1))
    return sorted(layers)


class VLLMSourceAdapters:
    """The allowed adapters of the vLLM source model: a name for each local adapter directory."""

    def __init__(self, specs: list[AdapterSpec], *, gpu_slots: int):
        if not specs:
            raise ValueError("no adapters given")
        if gpu_slots < 1:
            raise ValueError(f"gpu_slots must be at least 1, got {gpu_slots}")
        self.gpu_slots = gpu_slots
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=_DOWNLOAD_WORKERS) as pool:
            dirs = list(pool.map(download_adapter, specs))
        print(f"[VLLMSourceAdapters] downloaded {len(specs)} adapters in {time.perf_counter() - t0:.1f}s")
        self._specs = {s.name: s for s in specs}
        self._dirs = {s.name: d for s, d in zip(specs, dirs, strict=True)}
        self.ranks = {
            s.name: int(json.loads((Path(d) / "adapter_config.json").read_text())["r"])
            for s, d in zip(specs, dirs, strict=True)
        }

    @property
    def names(self) -> list[str]:
        return sorted(self._specs)

    def describe(self) -> list[tuple[str, str, str | None]]:
        return [(n, self._specs[n].repo, self._specs[n].revision) for n in self.names]

    def path(self, name: str | None) -> str | None:
        """The local directory of adapter ``name``; None for the base model."""
        if name is None:
            return None
        if name not in self._dirs:
            raise KeyError(name)
        return self._dirs[name]


class VLLMSourceModel:
    """The model whose activations the NLA reads, on vLLM. See the module docstring.

    Shares ``SourceModel``'s attributes (``tokenizer``, ``layer_index``, ``adapters`` ...) so the
    server reads both the same way; its methods are async because the engine is.
    ``read_layers`` is every layer a request may read: ``layer_index`` plus the multilayer NLA's,
    when there is one.
    """

    truncated = False

    def __init__(
        self,
        model_path: str,
        *,
        layer_index: int,
        read_layers: Sequence[int] = (),
        fp8: bool = False,
        mem_fraction: float = 0.25,
        max_model_len: int | None = None,
        adapters: list[AdapterSpec] | None = None,
        gpu_slots: int = 4,
        static: bool = True,
    ):
        from interp_engine.vllm_backend import VLLMModel

        local_path = resolve_checkpoint_path(model_path)
        self.layer_index = layer_index
        self.read_layers = sorted({layer_index, *read_layers})
        self.fp8 = fp8
        self.device = "cuda"
        self.backend = "vllm-static" if static else "vllm"
        self.tokenizer = _load_tokenizer(local_path)
        self.recommended_sampling = read_recommended_sampling(local_path)
        try:
            # terminal_token_ids reads the turn-end ids from here, as it does from an HF model.
            self.generation_config: GenerationConfig | None = GenerationConfig.from_pretrained(local_path)
        except OSError:
            self.generation_config = None
        self.adapters = VLLMSourceAdapters(adapters, gpu_slots=gpu_slots) if adapters else None

        extra: dict[str, Any] = {}
        if fp8:
            extra["quantization"] = "fp8"
        lora: dict[str, Any] = {}
        if self.adapters is not None:
            lora = {"max_lora_rank": lora_rank_bound(list(self.adapters.ranks.values())), "max_loras": gpu_slots}
            # Every allowed adapter stays in CPU memory once loaded, so a request never rereads one.
            extra["max_cpu_loras"] = max(gpu_slots, len(self.adapters.names))
        print(
            f"[VLLMSourceModel] Loading {model_path} on {self.backend} (fp8={fp8}, mem_fraction={mem_fraction}, "
            f"read_layers={self.read_layers}, adapters={len(self.adapters.names) if self.adapters else 0}, "
            f"max_model_len={max_model_len or 'model default'})..."
        )
        self.model = VLLMModel(
            local_path,
            dtype="bfloat16",
            gpu_memory_utilization=mem_fraction,
            max_model_len=max_model_len,
            # CUDA graphs carry the static taps; the hooked engine needs eager mode.
            enforce_eager=not static,
            extra_vllm_kwargs=extra or None,
            static_points=[("resid_post", layer) for layer in self.read_layers] if static else None,
            **lora,
        )

    async def aload(self) -> None:
        """Start the engine now rather than on the first request."""
        await self.model.warmup()

    def shutdown(self) -> None:
        from interp_engine import sync_model

        sync_model(self.model).shutdown()

    def _check_layers(self, layers: Sequence[int]) -> None:
        missing = sorted(set(layers) - set(self.read_layers))
        if missing:
            raise ValueError(f"layers {missing} are not read by this source model (it reads {self.read_layers})")

    async def read(
        self, text: str, adapter: str | None = None, layers: Sequence[int] | None = None
    ) -> tuple[list[int], torch.Tensor]:
        """Token ids of ``text`` and its residual stream after each of ``layers``: [T, len(layers), d].

        Tokenized through ``encode_with_special``, as ``SourceModel.extract`` is, so positions match
        the spans ``/explain`` computes for the same text.
        """
        layers = list(layers) if layers is not None else [self.layer_index]
        self._check_layers(layers)
        ids = encode_with_special(self.tokenizer, text)
        lora_path = self.adapters.path(adapter) if self.adapters is not None else None
        if adapter is not None and lora_path is None:
            raise KeyError(adapter)
        out = await self.model.capture(ids, [("resid_post", layer) for layer in layers], lora_path=lora_path)
        by_layer = {addr.layer: t for addr, t in out.items()}
        hidden = torch.stack([by_layer[layer].float().cpu() for layer in layers], dim=1)
        return ids, hidden

    def _token_rows(self, ids: list[int], vectors: torch.Tensor, as_list: bool) -> list[dict]:
        rows = []
        for pos, tid in enumerate(ids):
            vec = vectors[pos]
            rows.append(
                {
                    "token": self.tokenizer.decode([tid]),
                    "token_id": tid,
                    "position": pos,
                    "activation": vec.tolist() if as_list else vec.numpy().astype(np.float32),
                    "l2_norm": float(vec.norm()),
                }
            )
        return rows

    async def extract(self, text: str, adapter: str | None = None) -> list[dict]:
        """Per-token activations at ``layer_index``, shaped as ``SourceModel.extract`` returns them."""
        ids, hidden = await self.read(text, adapter)
        return self._token_rows(ids, hidden[:, 0], as_list=True)

    async def extract_layers(self, text: str, adapter: str | None, layers: Sequence[int]) -> list[dict]:
        """Per-token activations at every one of ``layers``, end to end in that order.

        Each row's ``activation`` is one float32 array of ``len(layers) * d``: what a multi-slot
        verbalizer takes, one slot per layer. ``l2_norm`` is that whole vector's.
        """
        ids, hidden = await self.read(text, adapter, layers)
        return self._token_rows(ids, hidden.reshape(hidden.shape[0], -1), as_list=False)

    async def generate_ids(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        sampling: SamplingSettings,
        adapter: str | None = None,
    ) -> AsyncIterator[int]:
        """The generated token ids, one at a time, the turn-end token included."""
        lora_path = self.adapters.path(adapter) if self.adapters is not None else None
        if adapter is not None and lora_path is None:
            raise KeyError(adapter)
        async for step in self.model.generate_steps(
            prompt_ids,
            max_tokens=max_new_tokens,
            temperature=sampling.temperature,
            # Settled settings say "no filtering" with None; the engine reads None as "use the
            # checkpoint's", so it gets transformers' spelling of no filtering instead.
            top_k=0 if sampling.top_k is None else sampling.top_k,
            top_p=1.0 if sampling.top_p is None else sampling.top_p,
            presence_penalty=sampling.presence_penalty,
            lora_path=lora_path,
        ):
            yield step.token_id
