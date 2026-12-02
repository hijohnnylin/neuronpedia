"""Client errors and capacity refusals are 4xx/503 warnings, not Sentry errors."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

import pytest

from neuronpedia_inference import server, shared
from neuronpedia_inference.inference_utils.token_limit import (
    raise_if_over_token_limit,
    reject_if_over_token_limit,
)
from neuronpedia_inference.shared import RequestTooLarge, SlotTimeout, UserInputError


class _Records(logging.Handler):
    """Collects what the package logger emits; caplog cannot, since that logger does not propagate."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def caplog():
    handler = _Records()
    package_logger = logging.getLogger("neuronpedia_inference")
    package_logger.addHandler(handler)
    yield handler
    package_logger.removeHandler(handler)


# The handlers ignore the request.
NO_REQUEST: Any = None


def _body(response) -> dict:
    return json.loads(response.body)


def test_over_limit_text_is_a_400_warning(caplog: _Records):
    response = reject_if_over_token_limit(284, 256)
    assert response is not None
    assert response.status_code == 400
    assert _body(response) == {"error": "Text too long: 284 tokens, max is 256"}
    assert [r.levelno for r in caplog.records if "Text too long" in r.getMessage()] == [logging.WARNING]


def test_within_limit_is_accepted():
    assert reject_if_over_token_limit(256, 256) is None
    raise_if_over_token_limit(256, 256)


def test_raise_if_over_limit_uses_the_same_message():
    with pytest.raises(UserInputError, match=r"Text too long: 300 tokens, max is 256 for batch"):
        raise_if_over_token_limit(300, 256, suffix=" for batch")


def test_handlers_answer_client_errors_without_error_logs(caplog: _Records):
    invalid = asyncio.run(server.user_input_error_handler(NO_REQUEST, UserInputError("bad")))
    too_large = asyncio.run(server.request_too_large_handler(NO_REQUEST, RequestTooLarge(2 * 1024**3, 1024**3)))
    busy = asyncio.run(server.slot_timeout_handler(NO_REQUEST, SlotTimeout("Request timed out waiting for a slot")))
    assert (invalid.status_code, too_large.status_code, busy.status_code) == (400, 400, 503)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_handler_timeout_is_still_reported(caplog: _Records):
    response = asyncio.run(server.timeout_handler(NO_REQUEST, TimeoutError("engine stalled")))
    assert response.status_code == 503
    assert [r for r in caplog.records if r.levelno >= logging.ERROR]


@asynccontextmanager
async def _no_slot(**_kwargs):
    raise TimeoutError("no slot")
    yield  # pragma: no cover


def test_waiting_for_a_slot_raises_slot_timeout(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(shared.limiter, "slot", _no_slot)

    @shared.with_request_lock()
    async def handler(request):
        return "ran"

    with pytest.raises(SlotTimeout):
        asyncio.run(handler(object()))


def test_timeout_inside_the_handler_is_not_relabelled():
    @shared.with_request_lock(exclusive=False)
    async def handler(request):
        raise TimeoutError("engine stalled")

    with pytest.raises(TimeoutError, match="engine stalled") as info:
        asyncio.run(handler(object()))
    assert not isinstance(info.value, SlotTimeout)
