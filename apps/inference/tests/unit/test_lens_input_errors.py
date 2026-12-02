"""Input the lens route cannot serve is a 400, and is not logged as an error event.

Sentry turns every ERROR log into an event, so a chat the template refuses (tags in `content`, a
prefill it cannot continue) must be logged below that level. Model-free: the tokenizer is a stub
whose template raises, and the model is a stub with the one attribute the route reads first.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator

import pytest
from fastapi import Request
from interp_engine import Tokenize, eager_residual_basis
from jinja2.exceptions import TemplateError

from neuronpedia_inference.config import Config
from neuronpedia_inference.endpoints.lens.prompt import _build_steer_deltas, lens_prompt
from neuronpedia_inference.schemas import LensChatMessage, LensPromptRequest, LensSteerToken, LensType
from neuronpedia_inference.shared import Model

TEMPLATE_ERROR = "You have passed a message containing <|channel|> tags in the content field."


class RefusingTokenizer:
    """A tokenizer with a chat template whose render always refuses the conversation."""

    chat_template = "{# present; contents never evaluated here #}"
    vocab_size = 2

    def apply_chat_template(self, *_args, **_kwargs):
        raise TemplateError(TEMPLATE_ERROR)

    def decode(self, token_ids, **_kwargs) -> str:
        return "ab"[token_ids[0]]


class StubModel:
    def __init__(self, **attributes):
        self.tokenizer = RefusingTokenizer()
        self.tok = Tokenize(self.tokenizer, device="cpu")
        self.residual_basis = eager_residual_basis(architecture="GPT2LMHeadModel")
        for name, value in attributes.items():
            setattr(self, name, value)


@pytest.fixture
def use_model() -> Iterator:
    had_instance = hasattr(Model, "_instance")
    previous = getattr(Model, "_instance", None)

    def _set(model):
        Model.set_instance(model)  # type: ignore[arg-type]
        return model

    try:
        yield _set
    finally:
        if had_instance:
            Model.set_instance(previous)  # type: ignore[arg-type]
        else:
            del Model._instance


def _request(**overrides) -> LensPromptRequest:
    fields = {
        "model": "gpt2-small",
        "type": [LensType.LOGIT_LENS],
        "chat": [LensChatMessage(role="user", content="Hi")],
        "num_completion_tokens": 0,
        "temperature": 0.0,
        "stream": False,
    }
    fields.update(overrides)
    return LensPromptRequest(**fields)


def _http_request() -> Request:
    return Request({"type": "http", "method": "POST", "path": "/lens/prompt", "headers": []})


def test_a_chat_the_template_refuses_is_a_400_without_an_error_event(use_model, caplog):
    use_model(StubModel())

    with caplog.at_level(logging.WARNING):
        response = asyncio.run(lens_prompt(_request(), _http_request()))

    assert response.status_code == 400
    assert json.loads(bytes(response.body))["error"] == TEMPLATE_ERROR
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


def test_a_static_pod_refuses_layers_it_did_not_declare(use_model):
    """The engine's own refusal comes from inside the stream; this one is a 400 before it opens."""
    config = Config.get_instance()
    previous_layers = config.num_layers
    config.set_num_layers(12)
    try:
        # `resid_post.3` is declared, so layer 3 is served and every other layer is not.
        use_model(StubModel(hooks_available=False, static_points=["resid_post.3"]))
        response = asyncio.run(lens_prompt(_request(chat=None, input_token_ids=[0, 1]), _http_request()))
    finally:
        config.num_layers = previous_layers

    assert response.status_code == 400
    assert "did not declare" in json.loads(bytes(response.body))["error"]


def test_a_steer_layer_out_of_range_is_a_400_before_the_stream(use_model, caplog):
    """The engine would refuse layer 99 only inside the stream, as an error frame and an error log."""
    config = Config.get_instance()
    previous_layers = config.num_layers
    config.set_num_layers(12)
    try:
        use_model(StubModel())
        request = _request(
            chat=None,
            input_token_ids=[0, 1],
            steer_tokens=[LensSteerToken(token="a", type=LensType.LOGIT_LENS)],
            steer_layers=[3, 99],
            steer_strength=2.0,
        )
        with caplog.at_level(logging.WARNING):
            response = asyncio.run(lens_prompt(request, _http_request()))
    finally:
        config.num_layers = previous_layers

    assert response.status_code == 400
    assert "[99]" in json.loads(bytes(response.body))["error"]
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


def test_no_steer_layers_means_no_steering_vectors():
    """An empty layer list is a request to steer nowhere, which the engine would refuse to transport."""
    model = StubModel()

    deltas = asyncio.run(_build_steer_deltas(model, {}, [LensSteerToken(token="a", type=LensType.LOGIT_LENS)], []))

    assert deltas == {}
