"""Bad activation and steer input is a 400, not a 500.

CPU only, with the model, SAE manager and config replaced by stand-ins.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from interp_engine import VLLMModel

from neuronpedia_inference.endpoints.activation import single as single_module
from neuronpedia_inference.endpoints.activation import source as source_module
from neuronpedia_inference.endpoints.activation import topk_by_token_batch as topk_batch_module
from neuronpedia_inference.endpoints.activation.all import resolve_sort_indexes
from neuronpedia_inference.endpoints.steer.completion import reject_unsteerable_targets
from neuronpedia_inference.endpoints.util import request_checks
from neuronpedia_inference.endpoints.util.request_checks import (
    reject_if_no_content_tokens,
    reject_if_unknown_source,
)
from neuronpedia_inference.schemas import (
    ActivationSingleRequest,
    ActivationSourceRequest,
    ActivationTopkByTokenBatchRequest,
    NPSteerVector,
)
from neuronpedia_inference.shared import UserInputError

BOS_ID = 2


def _body(response) -> dict:
    return json.loads(response.body)


def _sae_manager(*, known: bool) -> MagicMock:
    manager = MagicMock()
    if not known:
        manager.ensure_source.side_effect = AssertionError("Found 0 entries when searching for m/9-nope")
    return manager


def test_bos_only_prompt_has_no_content() -> None:
    response = reject_if_no_content_tokens(torch.tensor([BOS_ID]), BOS_ID)
    assert response is not None and response.status_code == 400


def test_prompt_with_a_token_after_the_bos_has_content() -> None:
    assert reject_if_no_content_tokens(torch.tensor([BOS_ID, 7]), BOS_ID) is None


def test_without_a_bos_id_only_zero_tokens_is_empty() -> None:
    assert reject_if_no_content_tokens(torch.tensor([BOS_ID])) is None
    response = reject_if_no_content_tokens(torch.tensor([], dtype=torch.long))
    assert response is not None and response.status_code == 400


def test_unknown_source_is_a_400() -> None:
    with patch.object(request_checks.SAEManager, "get_instance", return_value=_sae_manager(known=False)):
        response = reject_if_unknown_source("9-nope")
    assert response is not None and response.status_code == 400
    assert "9-nope" in _body(response)["error"]


def test_known_source_passes() -> None:
    with patch.object(request_checks.SAEManager, "get_instance", return_value=_sae_manager(known=True)):
        assert reject_if_unknown_source("0-res-jb", "1-res-jb") is None


def test_negative_sort_index_counts_from_the_last_token() -> None:
    assert resolve_sort_indexes([-1, 0, -33], 33) == [32, 0, 0]


@pytest.mark.parametrize("index", [33, -34])
def test_sort_index_outside_the_prompt_is_a_user_error(index: int) -> None:
    with pytest.raises(UserInputError, match="out of range"):
        resolve_sort_indexes([index], 33)


def _model(tokens: list[int]) -> MagicMock:
    model = MagicMock()
    model.tokenizer.bos_token = "<bos>"
    model.tokenizer.bos_token_id = BOS_ID
    model.to_tokens.return_value = torch.tensor([tokens])
    return model


def test_empty_prompt_on_single_is_a_400_not_an_empty_max() -> None:
    request = ActivationSingleRequest(prompt="", model="gemma-2-2b", source="14-res", index="5")
    with (
        patch.object(single_module.Model, "get_instance", return_value=_model([BOS_ID])),
        patch.object(single_module.Config, "get_instance", return_value=SimpleNamespace(activation_token_limit=100)),
        patch.object(single_module.SAEManager, "get_instance", return_value=_sae_manager(known=True)),
        patch.object(request_checks.SAEManager, "get_instance", return_value=_sae_manager(known=True)),
    ):
        response = asyncio.run(inspect.unwrap(single_module.activation_single)(request))
    assert response.status_code == 400
    assert "empty" in _body(response)["error"]


def test_unknown_source_on_source_endpoint_is_a_400() -> None:
    request = ActivationSourceRequest(prompts=["hello"], model="gemma-2-2b", source="9-nope")
    with (
        patch.object(source_module.Config, "get_instance", return_value=MagicMock()),
        patch.object(request_checks.SAEManager, "get_instance", return_value=_sae_manager(known=False)),
    ):
        response = asyncio.run(inspect.unwrap(source_module.activation_source)(request))
    assert response.status_code == 400
    assert "9-nope" in _body(response)["error"]


def test_unknown_source_on_topk_batch_is_a_400() -> None:
    request = ActivationTopkByTokenBatchRequest(prompts=["hello"], model="gemma-2-2b", source="9-nope", ignore_bos=True)
    with (
        patch.object(topk_batch_module.Model, "get_instance", return_value=_model([BOS_ID, 7])),
        patch.object(
            topk_batch_module.Config, "get_instance", return_value=SimpleNamespace(activation_token_limit=100)
        ),
        patch.object(request_checks.SAEManager, "get_instance", return_value=_sae_manager(known=False)),
    ):
        response = asyncio.run(inspect.unwrap(topk_batch_module.activation_topk_by_token_batch)(request))
    assert response.status_code == 400


def _vector(hook: str) -> NPSteerVector:
    return NPSteerVector(steering_vector=[1.0, 0.0], strength=1.0, hook=hook)


def test_a_hook_the_engine_cannot_map_is_a_400() -> None:
    response = reject_unsteerable_targets(MagicMock(), [_vector("blocks.0.ln2.hook_normalized")])
    assert response is not None and response.status_code == 400
    assert "hook_normalized" in _body(response)["error"]


def test_a_hook_that_is_not_a_steer_site_is_a_400() -> None:
    response = reject_unsteerable_targets(MagicMock(), [_vector("blocks.2.hook_attn_out")])
    assert response is not None and response.status_code == 400


def test_embeddings_cannot_be_steered_on_vllm() -> None:
    response = reject_unsteerable_targets(MagicMock(spec=VLLMModel), [_vector("blocks.0.hook_resid_pre")])
    assert response is not None and response.status_code == 400
    assert "embeddings" in _body(response)["error"]


def _sized_model() -> MagicMock:
    """A vLLM model whose residual and per-head attention output are both 2 wide, like `_vector`."""
    return MagicMock(spec=VLLMModel, d_model=2, n_heads=1, head_dim=2)


def test_steerable_points_pass_on_vllm() -> None:
    model = _sized_model()
    assert (
        reject_unsteerable_targets(model, [_vector("blocks.4.hook_resid_post"), _vector("blocks.9.attn.hook_z")])
        is None
    )


def test_a_vector_of_the_wrong_length_is_a_400() -> None:
    """The engine finds this only inside the generator, as a 500."""
    model = MagicMock(spec=VLLMModel, d_model=768, n_heads=12, head_dim=64)
    response = reject_unsteerable_targets(model, [_vector("blocks.4.hook_resid_post")])
    assert response is not None and response.status_code == 400
    assert "has 2 values" in _body(response)["error"] and "takes 768" in _body(response)["error"]


def test_a_z_vector_is_sized_by_heads_times_head_dim() -> None:
    model = MagicMock(spec=VLLMModel, d_model=2, n_heads=2, head_dim=2)
    response = reject_unsteerable_targets(model, [_vector("blocks.9.attn.hook_z")])
    assert response is not None and "takes 4" in _body(response)["error"]


def test_steering_with_no_features_is_a_400() -> None:
    response = reject_unsteerable_targets(MagicMock(), [])
    assert response is not None and response.status_code == 400
