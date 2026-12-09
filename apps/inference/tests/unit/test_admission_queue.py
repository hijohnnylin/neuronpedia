"""How long, and behind how many others, ``with_request_lock`` lets a request wait.

A non-streaming caller (the webapp, at 60s) buffers the whole response under one deadline. A
request still queued when that fires has nobody left to answer, so these pin the three things
that stop the server working for callers that have already gone:

- a non-streaming request waits at most ``QUEUE_WAIT_TIMEOUT`` across all three gates together,
  then gets a ``SlotTimeout`` (a 503 with ``Retry-After``); a streaming one keeps the long wait;
- past a queue depth, a new non-streaming request is refused at once with ``QueueFull``;
- a request whose client hung up while it was queued is dropped once admitted, not run.

No GPU and no model: this is the admission plumbing.
"""

import asyncio
import time
from functools import wraps
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from neuronpedia_inference import shared
from neuronpedia_inference.shared import (
    AdmissionQueue,
    ConcurrencyLimiter,
    QueueFull,
    RequestBusy,
    SlotTimeout,
    VramBudget,
    with_request_lock,
)

GIB = 1024**3


def async_test(func):  # type: ignore[no-untyped-def]
    """Run an async test body. pytest-asyncio is not a dependency of this project."""

    @wraps(func)
    def wrapper(*args, **kwargs):  # type: ignore[no-untyped-def]
        return asyncio.run(func(*args, **kwargs))

    return wrapper


class PlainRequest(BaseModel):
    """A non-streaming endpoint's request."""

    prompt: str = "hi"


class SteerLikeRequest(BaseModel):
    """A steer request: it may stream, and may ask to fail fast."""

    stream: bool = False
    fail_if_busy: bool = False


class DisconnectedClient(Request):
    """A ``Request`` whose client has (or has not) hung up, without a real connection."""

    def __init__(self, gone: bool) -> None:
        super().__init__({"type": "http", "headers": []})
        self.gone = gone

    async def is_disconnected(self) -> bool:
        return self.gone


def client(gone: bool) -> dict[str, Request]:
    """The keyword FastAPI fills for a handler that does not take the request itself."""
    return {"_admission_http_request": DisconnectedClient(gone=gone)}


@pytest.fixture
def limits(monkeypatch: pytest.MonkeyPatch):
    """A one-slot limiter, a 1 GiB budget and an empty queue, with short timeouts."""
    fresh_limiter = ConcurrencyLimiter()
    fresh_limiter.configure(concurrent=True, max_concurrent=1)
    fresh_budget = VramBudget()
    fresh_budget.configure(GIB)
    monkeypatch.setattr(shared, "limiter", fresh_limiter)
    monkeypatch.setattr(shared, "budget", fresh_budget)
    monkeypatch.setattr(shared, "admission_queue", AdmissionQueue())
    monkeypatch.setattr(shared, "QUEUE_WAIT_TIMEOUT", 0.05)
    monkeypatch.setattr(shared, "REQUEST_LOCK_TIMEOUT", 5.0)
    monkeypatch.setattr(shared, "QUEUE_MAX_DEPTH", None)
    return fresh_limiter, fresh_budget


# -- the wait --------------------------------------------------------------------------------


@async_test
async def test_a_non_streaming_request_gives_up_at_the_queue_wait_timeout(limits):
    fresh_limiter, _ = limits

    @with_request_lock(exclusive=False)
    async def handler(request: PlainRequest) -> str:  # noqa: ARG001
        return "served"

    held = await fresh_limiter.acquire(exclusive=False)
    started = time.monotonic()
    with pytest.raises(SlotTimeout):
        await handler(PlainRequest())
    assert time.monotonic() - started < 1.0
    held.release()

    # Nothing leaked: the slot is free again, and the queue is empty.
    assert not fresh_limiter.is_busy(exclusive=False)
    assert shared.admission_queue.waiting == 0
    assert await handler(PlainRequest()) == "served"


@async_test
async def test_a_streaming_request_keeps_the_long_wait(limits):
    """Its caller has no whole-call deadline, so it should still queue past QUEUE_WAIT_TIMEOUT."""
    fresh_limiter, _ = limits

    @with_request_lock(exclusive=False)
    async def handler(request: SteerLikeRequest) -> str:  # noqa: ARG001
        return "served"

    held = await fresh_limiter.acquire(exclusive=False)
    queued = asyncio.create_task(handler(SteerLikeRequest(stream=True)))
    await asyncio.sleep(0.2)  # four times QUEUE_WAIT_TIMEOUT
    assert not queued.done()

    held.release()
    assert await queued == "served"


@async_test
async def test_the_three_gates_share_one_deadline(limits):
    """A free slot followed by a full budget must time out once, not once per gate."""
    _, fresh_budget = limits

    @with_request_lock(exclusive=False, cost=lambda _request: GIB // 2)
    async def handler(request: PlainRequest) -> str:  # noqa: ARG001
        return "served"

    async with fresh_budget.reserve(GIB):
        started = time.monotonic()
        with pytest.raises(SlotTimeout):
            await handler(PlainRequest())
        assert time.monotonic() - started < 1.0

    assert fresh_budget.available_bytes == GIB
    assert not shared.limiter.is_busy(exclusive=False)


@async_test
async def test_a_zero_queue_wait_timeout_falls_back_to_the_lock_timeout(limits, monkeypatch):
    fresh_limiter, _ = limits
    monkeypatch.setattr(shared, "QUEUE_WAIT_TIMEOUT", 0.0)
    monkeypatch.setattr(shared, "REQUEST_LOCK_TIMEOUT", 0.05)

    @with_request_lock(exclusive=False)
    async def handler(request: PlainRequest) -> str:  # noqa: ARG001
        return "served"

    held = await fresh_limiter.acquire(exclusive=False)
    with pytest.raises(SlotTimeout):
        await handler(PlainRequest())
    held.release()


# -- the depth cap ---------------------------------------------------------------------------


@async_test
async def test_a_full_queue_refuses_a_new_request_at_once(limits, monkeypatch):
    fresh_limiter, _ = limits
    monkeypatch.setattr(shared, "QUEUE_WAIT_TIMEOUT", 5.0)

    @with_request_lock(exclusive=False)
    async def handler(request: PlainRequest) -> str:  # noqa: ARG001
        return "served"

    held = await fresh_limiter.acquire(exclusive=False)
    # The default cap is twice the concurrency: two waiters for one slot.
    waiters = [asyncio.create_task(handler(PlainRequest())) for _ in range(2)]
    await asyncio.sleep(0.01)
    assert shared.admission_queue.waiting == 2

    started = time.monotonic()
    with pytest.raises(QueueFull):
        await handler(PlainRequest())
    assert time.monotonic() - started < 0.05

    held.release()
    assert await asyncio.gather(*waiters) == ["served", "served"]
    assert shared.admission_queue.waiting == 0


@async_test
async def test_the_cap_spares_streaming_and_fail_fast_requests(limits, monkeypatch):
    """Streams keep queueing; a fail-fast request keeps its own 429 rather than this 503."""
    fresh_limiter, _ = limits
    monkeypatch.setattr(shared, "QUEUE_MAX_DEPTH", 0)

    @with_request_lock(exclusive=False)
    async def handler(request: SteerLikeRequest) -> str:  # noqa: ARG001
        return "served"

    held = await fresh_limiter.acquire(exclusive=False)
    with pytest.raises(QueueFull):
        await handler(SteerLikeRequest())
    with pytest.raises(RequestBusy):
        await handler(SteerLikeRequest(fail_if_busy=True))
    stream = asyncio.create_task(handler(SteerLikeRequest(stream=True)))
    await asyncio.sleep(0.01)
    assert not stream.done()

    held.release()
    assert await stream == "served"


def test_the_depth_cap_is_configurable(monkeypatch, limits):  # noqa: ARG001
    queue = AdmissionQueue()
    monkeypatch.setattr(shared, "QUEUE_MAX_DEPTH", None)
    assert queue.max_depth() == 2
    monkeypatch.setattr(shared, "QUEUE_MAX_DEPTH", 7)
    assert queue.max_depth() == 7
    monkeypatch.setattr(shared, "QUEUE_MAX_DEPTH", -1)
    assert queue.max_depth() is None
    queue.refuse_if_full()  # no cap, never refuses


# -- the client that left --------------------------------------------------------------------


@async_test
async def test_a_request_whose_client_left_is_not_run(limits):  # noqa: ARG001
    ran: list[str] = []

    @with_request_lock(exclusive=False)
    async def handler(request: PlainRequest) -> str:
        ran.append(request.prompt)
        return "served"

    response: Any = await handler(PlainRequest(), **client(gone=True))
    assert response.status_code == 499
    assert ran == []
    assert not shared.limiter.is_busy(exclusive=False)

    assert await handler(PlainRequest(), **client(gone=False)) == "served"
    assert ran == ["hi"]


@async_test
async def test_a_handler_that_takes_the_request_itself_is_probed_through_it(limits):  # noqa: ARG001
    @with_request_lock(exclusive=False)
    async def handler(request: PlainRequest, http_request: Request) -> str:  # noqa: ARG001
        return "served"

    response: Any = await handler(PlainRequest(), http_request=DisconnectedClient(gone=True))
    assert response.status_code == 499


def test_fastapi_injects_the_request_without_documenting_it(limits):  # noqa: ARG001
    """The added parameter must be filled by FastAPI and must not reach the spec."""
    app = FastAPI()

    @app.post("/plain")
    @with_request_lock(exclusive=False)
    async def plain(request: PlainRequest) -> dict[str, str]:
        return {"prompt": request.prompt}

    @app.post("/own")
    @with_request_lock(exclusive=False)
    async def own(request: PlainRequest, http_request: Request) -> dict[str, str]:
        return {"prompt": request.prompt, "path": http_request.url.path}

    client = TestClient(app)
    assert client.post("/plain", json={"prompt": "a"}).json() == {"prompt": "a"}
    assert client.post("/own", json={"prompt": "b"}).json() == {"prompt": "b", "path": "/own"}

    spec = client.get("/openapi.json").json()
    for path in ("/plain", "/own"):
        operation = spec["paths"][path]["post"]
        assert "parameters" not in operation
        assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("PlainRequest")


# -- the response ----------------------------------------------------------------------------


@async_test
async def test_capacity_refusals_are_503s_with_retry_after():
    from neuronpedia_inference.server import queue_full_handler, slot_timeout_handler

    probe = Request({"type": "http", "headers": []})
    for response in (
        await queue_full_handler(probe, QueueFull("full")),
        await slot_timeout_handler(probe, SlotTimeout("slow")),
    ):
        assert response.status_code == 503
        assert response.headers["retry-after"] == str(shared.RETRY_AFTER_SECONDS)
