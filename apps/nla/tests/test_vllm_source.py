"""The vLLM source model's own logic, on a stand-in engine: layer lists, ranks, reads, sampling."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from interp_engine import SamplingSettings

import nla_inference
from nla_inference import inject_at_marked_positions
from vllm_source import VLLMSourceModel, lora_rank_bound, parse_layer_list

D = 4


def test_parse_layer_list_reads_ranges_and_single_layers() -> None:
    assert parse_layer_list("8-11") == [8, 9, 10, 11]
    assert parse_layer_list("3, 1,2-3") == [1, 2, 3]
    assert parse_layer_list("") == []


@pytest.mark.parametrize("raw", ["8-", "a", "5-3", "-2"])
def test_parse_layer_list_refuses_what_is_not_a_layer(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_layer_list(raw)


def test_lora_rank_bound_rounds_up_to_a_rank_vllm_takes() -> None:
    assert lora_rank_bound([32]) == 32
    assert lora_rank_bound([4, 20]) == 32
    with pytest.raises(ValueError):
        lora_rank_bound([1024])


def test_injection_fills_a_run_of_slots_in_order() -> None:
    inj, left, right = 7, 1, 2
    ids = torch.tensor([[0, left, inj, inj, inj, right, 0]])
    embeds = torch.zeros(1, 7, D)
    vectors = torch.arange(3 * D, dtype=torch.float32).view(3, D)
    out = inject_at_marked_positions(ids, embeds, vectors, inj, left, right)
    assert torch.equal(out[0, 2:5], vectors)
    assert torch.equal(out[0, :2], embeds[0, :2])


def test_a_pinned_revision_downloads_that_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake(repo: str, **kwargs: Any) -> str:
        calls.append((repo, kwargs))
        return str(tmp_path)

    monkeypatch.setattr(nla_inference, "snapshot_download", fake)
    assert nla_inference.resolve_checkpoint_path("owner/model@abc123") == str(tmp_path)
    assert calls[0][0] == "owner/model"
    assert calls[0][1]["revision"] == "abc123"


@dataclass(frozen=True)
class _Addr:
    point: str
    layer: int


class _Tokenizer:
    bos_token = None

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


class _Engine:
    """Answers a capture with each layer's number in every cell, and generates fixed ids."""

    def __init__(self) -> None:
        self.captures: list[tuple[list[int], list[tuple[str, int]], str | None]] = []
        self.generations: list[dict[str, Any]] = []

    async def capture(self, ids, points, *, lora_path=None):
        self.captures.append((list(ids), list(points), lora_path))
        return {_Addr(p, layer): torch.full((len(ids), D), float(layer)) for p, layer in points}

    async def generate_steps(self, prompt_ids, **kwargs) -> AsyncIterator[SimpleNamespace]:
        self.generations.append(kwargs)
        for tid in (5, 6, 7):
            yield SimpleNamespace(token_id=tid)


class _Adapters:
    names = ["gold"]

    def path(self, name: str | None) -> str | None:
        return None if name is None else {"gold": "/adapters/gold"}[name]


def _model(read_layers: list[int]) -> tuple[VLLMSourceModel, _Engine]:
    model = object.__new__(VLLMSourceModel)
    engine = _Engine()
    model.model = engine  # type: ignore[assignment]
    model.tokenizer = _Tokenizer()
    model.layer_index = read_layers[-1]
    model.read_layers = read_layers
    model.adapters = _Adapters()  # type: ignore[assignment]
    return model, engine


def test_extract_reads_the_extraction_layer_through_the_adapter() -> None:
    model, engine = _model([3, 5])
    rows = asyncio.run(model.extract("ab", "gold"))
    assert engine.captures == [([97, 98], [("resid_post", 5)], "/adapters/gold")]
    assert [r["token"] for r in rows] == ["a", "b"]
    assert rows[0]["activation"] == [5.0] * D
    assert rows[0]["l2_norm"] == pytest.approx(10.0)


def test_extract_layers_lays_the_layers_end_to_end_in_order() -> None:
    model, engine = _model([3, 4, 5])
    rows = asyncio.run(model.extract_layers("a", None, [3, 4, 5]))
    assert engine.captures[0][2] is None
    vec = rows[0]["activation"]
    assert isinstance(vec, np.ndarray) and vec.dtype == np.float32
    assert vec.tolist() == [3.0] * D + [4.0] * D + [5.0] * D


def test_a_layer_the_engine_does_not_tap_is_refused() -> None:
    model, _ = _model([5])
    with pytest.raises(ValueError, match=r"\[3\]"):
        asyncio.run(model.extract_layers("a", None, [3, 5]))


def test_generation_says_no_filtering_in_the_engine_terms() -> None:
    model, engine = _model([5])
    settings = SamplingSettings(temperature=0.7, top_k=None, top_p=None, presence_penalty=0.0)

    async def collect() -> list[int]:
        return [t async for t in model.generate_ids([1, 2], max_new_tokens=3, sampling=settings, adapter="gold")]

    ids = asyncio.run(collect())
    assert ids == [5, 6, 7]
    sent = engine.generations[0]
    assert (sent["top_k"], sent["top_p"], sent["temperature"]) == (0, 1.0, 0.7)
    assert sent["lora_path"] == "/adapters/gold"
