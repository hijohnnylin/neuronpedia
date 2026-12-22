"""The engine point a steer at a TransformerLens hook name writes.

The hook vocabulary is this server's; ``SteeringSpec.at`` takes the points this returns.
"""

from __future__ import annotations

import pytest
from interp_engine import Address
from interp_engine.loop import LoopPlan

from neuronpedia_inference.endpoints.steer.completion import steer_target
from neuronpedia_inference.engine_adapter import _resid_aliases, resid_pre_restarts


@pytest.mark.parametrize(
    ("hook", "want"),
    [
        ("blocks.0.hook_resid_pre", Address("embeddings")),
        ("blocks.4.hook_resid_pre", Address("resid_post", 3)),
        ("blocks.4.hook_resid_post", Address("resid_post", 4)),
        ("blocks.4.attn.hook_z", Address("z", 4)),
        ("blocks.4.mlp.hook_post", Address("mlp_act", 4)),
        ("blocks.24.mlp.hook_in", Address("mlp_in", 24)),
    ],
)
def test_a_hook_maps_to_the_point_its_steer_writes(hook: str, want: Address) -> None:
    assert steer_target(hook) == want


@pytest.mark.parametrize("hook", ["blocks.4.hook_mlp_out", "ln_final.hook_normalized"])
def test_a_hook_with_no_write_target_is_refused(hook: str) -> None:
    with pytest.raises(ValueError):
        steer_target(hook)


#: Inkling 2 Mini: 24 decoder layers, layers 6-17 run three times, so 48 visits.
INKLING_LOOP = LoopPlan(n_blocks=24, core_start=6, core_end=18, passes=3)


@pytest.mark.parametrize(
    ("layer", "want"),
    [
        (6, Address("resid_post", 5)),  # first pass: the prelude's output
        (7, Address("resid_post", 6)),
        (18, Address("resid_pre", 18)),  # pass 2 restarts from the prelude, not from visit 17
        (19, Address("resid_post", 18)),
        (30, Address("resid_pre", 30)),  # pass 3 likewise
        (42, Address("resid_post", 41)),  # the coda reads the last pass's output
    ],
)
def test_a_loop_restart_steers_its_own_resid_pre(layer: int, want: Address) -> None:
    assert steer_target(f"blocks.{layer}.hook_resid_pre", INKLING_LOOP) == want


def test_resid_pre_restarts_only_at_layer_zero_without_a_loop() -> None:
    assert resid_pre_restarts(None, 0)
    assert not resid_pre_restarts(None, 18)
    assert [v for v in range(48) if resid_pre_restarts(INKLING_LOOP, v)] == [0, 18, 30]


def test_a_restart_resid_pre_is_not_declared_by_the_previous_visits_resid_post() -> None:
    # A static pod that declared resid_post.17 has not declared a write at resid_pre.18.
    assert Address("resid_post", 17) not in _resid_aliases(Address("resid_pre", 18), INKLING_LOOP)
    assert Address("resid_pre", 18) not in _resid_aliases(Address("resid_post", 17), INKLING_LOOP)
    assert Address("resid_post", 18) in _resid_aliases(Address("resid_pre", 19), INKLING_LOOP)
