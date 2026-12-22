"""Whole-set search over expert neurons ranks from the routed capture, with the same rows as the flat layout.

CPU-only. Each case builds a routed capture, lays it out flat as a capture read does, and checks the
routed path returns the flat path's rows exactly: values, argmax positions, ties and sort order,
with and without percentile ranking, sort tokens and a dropped BOS.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from neuronpedia_inference.endpoints.activation import all as all_module
from neuronpedia_inference.endpoints.activation.all import ActivationProcessor
from neuronpedia_inference.engine_adapter import dense_expert_rows, set_moe_expert_shape
from tests.unit.test_neuron_act_range import _random_table, _write_table

N_EXPERTS, D_EXPERT, TOP_K = 6, 5, 2
N_NEURONS = N_EXPERTS * D_EXPERT
LAYER = 1


@pytest.fixture(autouse=True)
def _expert_shape():
    set_moe_expert_shape((N_EXPERTS, D_EXPERT), top_k=TOP_K)
    yield
    set_moe_expert_shape(None)


def _routed(n_tokens: int, seed: int, all_negative: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Coarse values (so ties are common), signs mixed, distinct experts per token."""
    generator = torch.Generator().manual_seed(seed)
    acts = (torch.randint(-3, 4, (n_tokens, TOP_K, D_EXPERT), generator=generator).to(torch.bfloat16)) / 2
    if all_negative:
        acts = -acts.abs() - 0.5
    ids = torch.stack([torch.randperm(N_EXPERTS, generator=generator)[:TOP_K] for _ in range(n_tokens)])
    return acts, ids


def _request(sort: list[int] | None, percentile: bool, num_results: int) -> MagicMock:
    request = MagicMock()
    request.sort_by_token_indexes = sort or []
    request.rank_by_percentile = percentile
    request.num_results = num_results
    return request


def _both(acts, ids, request, drop_bos, act_range_path=None):
    config = MagicMock()
    config.device = "cpu"
    config.neuron_act_range_path = act_range_path
    with patch.object(all_module.Config, "get_instance", return_value=config):
        processor = ActivationProcessor()
        routed = processor._expert_source_top_rows((acts, ids), LAYER, request, request.num_results, drop_bos=drop_bos)
        flat = dense_expert_rows(acts, ids).T.clone()
        if drop_bos:
            flat[:, 0] = 0
        reference = processor._source_top_rows(flat, LAYER, request, request.num_results)
    return routed, reference


@pytest.mark.parametrize("n_tokens", [1, 7, 600])  # 600 spans several token chunks
@pytest.mark.parametrize("sort", [None, [0, 3], [-1]])
@pytest.mark.parametrize("drop_bos", [False, True])
@pytest.mark.parametrize("percentile", [False, True])
def test_routed_rows_match_the_flat_layout(tmp_path, n_tokens, sort, drop_bos, percentile):
    sort = [i % n_tokens for i in sort] if sort else None
    acts, ids = _routed(n_tokens, seed=n_tokens)
    path = None
    if percentile:
        quantiles, table_max, table_min = _random_table(LAYER + 1, N_NEURONS, seed=3)
        path = _write_table(tmp_path, quantiles, table_max, table_min)
    routed, reference = _both(acts, ids, _request(sort, percentile, 12), drop_bos, path)
    assert torch.equal(routed, reference)


def test_all_negative_neurons_rank_and_place_their_zero_like_the_flat_layout():
    """A neuron that is negative wherever it is routed peaks at 0, at its first unrouted token."""
    acts, ids = _routed(40, seed=5, all_negative=True)
    routed, reference = _both(acts, ids, _request(None, False, N_NEURONS), drop_bos=False)
    assert torch.equal(routed, reference)


def test_a_routed_visit_is_never_laid_out_at_full_width(monkeypatch):
    seen: list[int] = []
    real = all_module.dense_expert_rows

    def counting(acts, ids):
        seen.append(int(acts.shape[0]))
        return real(acts, ids)

    monkeypatch.setattr(all_module, "_EXPERT_TOKEN_CHUNK", 16)
    monkeypatch.setattr(all_module, "dense_expert_rows", counting)
    acts, ids = _routed(100, seed=1)
    _both(acts, ids, _request(None, False, 4), drop_bos=True)
    # The routed path's reads (the reference's one flat layout is the last call).
    assert max(seen[:-1]) <= 16
