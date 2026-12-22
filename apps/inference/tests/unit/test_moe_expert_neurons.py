"""A `neurons` source on a mixture-of-experts model is its routed experts' neurons.

Neuron `expert * d_expert + unit` of layer `L` is the engine's `expert_act.L` slot for that expert,
laid out flat with zeros where the token was not routed to it -- the numbering the MoE neuron
dashboards use (Inkling 2 Mini: 128 experts x 1152 units, 147,456 per layer). What is pinned here
is the routing of the hook name, the flat layout and the steer target; the capture and the write
are the engine's.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from interp_engine import Address

from neuronpedia_inference import engine_adapter
from neuronpedia_inference.endpoints.lens.model_specific import resolve_moe_expert_shape
from neuronpedia_inference.endpoints.steer.completion import steer_target
from neuronpedia_inference.engine_adapter import (
    EXPERT_NEURON_HOOK,
    _capture_points,
    _dense_experts,
    _finish,
    expert_neuron_layer,
    set_moe_expert_shape,
)


class _TextConfig(SimpleNamespace):
    def get_text_config(self) -> _TextConfig:
        return self


@pytest.fixture(autouse=True)
def _four_experts():
    set_moe_expert_shape((4, 3))
    yield
    set_moe_expert_shape(None)


def test_the_hook_resolves_to_the_experts_activation_and_its_routing():
    hook = EXPERT_NEURON_HOOK.format(layer=24)
    assert expert_neuron_layer(hook) == 24
    assert expert_neuron_layer("blocks.24.mlp.hook_post") is None
    (point,) = _capture_points([hook])
    assert point.address == Address("expert_act", 24)
    assert point.routing == Address("expert_indices", 24)
    assert engine_adapter._addresses([point]) == [Address("expert_act", 24), Address("expert_indices", 24)]


def test_each_slot_lands_at_its_experts_columns_and_the_rest_are_zero():
    acts = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [0.5, 0.5, 0.5]]])  # [T=2, k=2, d=3]
    ids = torch.tensor([[2, 0], [3, 2]])
    dense = _dense_experts(acts, ids)
    assert dense.shape == (2, 12)
    assert dense[0].tolist() == [4.0, 5.0, 6.0, 0, 0, 0, 1.0, 2.0, 3.0, 0, 0, 0]
    assert dense[1].tolist() == [0, 0, 0, 0, 0, 0, 0.5, 0.5, 0.5, 7.0, 8.0, 9.0]


def test_a_capture_is_finished_batched_as_the_endpoints_read_it():
    (point,) = _capture_points([EXPERT_NEURON_HOOK.format(layer=1)])
    assert point.routing is not None
    raw = {point.address: torch.ones(5, 2, 3), point.routing: torch.tensor([[0, 1]] * 5)}
    out = _finish(point, raw, SimpleNamespace(), batched=True)
    assert out.shape == (1, 5, 12)
    assert out[0, :, :6].eq(1).all() and out[0, :, 6:].eq(0).all()


def test_the_steer_target_is_expert_act_at_the_layer():
    assert steer_target(EXPERT_NEURON_HOOK.format(layer=36)) == Address("expert_act", 36)


def test_the_expert_shape_comes_from_the_config():
    inkling = _TextConfig(n_routed_experts=128, intermediate_size=1152)
    assert resolve_moe_expert_shape(SimpleNamespace(config=inkling), None) == (128, 1152)
    qwen = _TextConfig(num_experts=128, moe_intermediate_size=768, intermediate_size=6144)
    assert resolve_moe_expert_shape(SimpleNamespace(config=qwen), None) == (128, 768)
    dense = _TextConfig(intermediate_size=9216)
    assert resolve_moe_expert_shape(SimpleNamespace(config=dense), None) is None
