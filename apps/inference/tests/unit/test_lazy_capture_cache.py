"""LazyCaptureCache lays out an expert-neuron hook only when it is read, and the neuron search
estimate charges one laid-out visit, not every visit at the SAE fallback width."""

from __future__ import annotations

import torch
from interp_engine import Address

from neuronpedia_inference import engine_adapter
from neuronpedia_inference.engine_adapter import (
    LazyCaptureCache,
    _CapturePoint,
    expert_capture_width,
    set_moe_expert_shape,
)


def _expert_point(layer: int) -> _CapturePoint:
    return _CapturePoint(
        hook=f"blocks.{layer}.mlp.hook_expert_act",
        address=Address("expert_act", layer),
        normalize=False,
        routing=Address("expert_indices", layer),
    )


def test_expert_hooks_are_laid_out_on_read_and_only_then(monkeypatch):
    set_moe_expert_shape((4, 3), top_k=2)
    calls: list[int] = []
    real = engine_adapter._dense_experts

    def counting(acts, indices):
        calls.append(1)
        return real(acts, indices)

    monkeypatch.setattr(engine_adapter, "_dense_experts", counting)
    points = [_expert_point(0), _expert_point(1)]
    raw = {}
    for p in points:
        raw[p.address] = torch.arange(5 * 2 * 3, dtype=torch.float32).reshape(5, 2, 3)
        raw[p.routing] = torch.tensor([[0, 3]] * 5)
    cache = LazyCaptureCache(points, raw, object(), batched=True)

    assert calls == []
    assert list(cache) == [p.hook for p in points] and len(cache) == 2
    dense = cache[points[1].hook]
    assert calls == [1]
    assert dense.shape == (1, 5, 12)
    # Token 0 went to experts 0 and 3: units 0..2 and 9..11, the rest zero.
    assert dense[0, 0].tolist() == [0, 1, 2, 0, 0, 0, 0, 0, 0, 3, 4, 5]
    set_moe_expert_shape(None)


def test_an_expert_hook_is_captured_at_top_k_of_its_flat_width():
    set_moe_expert_shape((128, 1152), top_k=8)
    assert expert_capture_width("blocks.36.mlp.hook_expert_act", 128 * 1152) == 8 * 1152
    assert expert_capture_width("blocks.36.hook_resid_post", 2304) == 2304
    set_moe_expert_shape((128, 1152))
    assert expert_capture_width("blocks.36.mlp.hook_expert_act", 128 * 1152) == 128 * 1152
    set_moe_expert_shape(None)
