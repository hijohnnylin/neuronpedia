"""A ``/describe`` stream whose generation fails ends with an error frame, not a hang.

Each vector streams from its own task into one queue, and the loop counts final frames. A task
that raised used to put nothing, so the loop waited on the queue until the client timed out.
``/explain`` uses the same loop; it needs a source model, so the check runs on ``/describe``.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.responses import StreamingResponse

import server
from server import DescribeRequest


class _StubClient:
    """A verbalizer whose vector ``[1, 0]`` fails, ``[0, 1]`` never finishes, and others describe."""

    recommended_sampling = None
    cfg = SimpleNamespace(d_model=2)

    def __init__(self) -> None:
        self.cancelled = asyncio.Event()

    async def async_generate_stream(self, v, *, sampling, max_new_tokens):
        """Yield one partial text per vector, or fail, or wait until cancelled."""
        if v[0] == 1.0:
            raise AttributeError("'VLLMModel' object has no attribute 'generate_steps_from_embeds'")
        yield {"text": "<explanation>ok"}
        if v[1] == 1.0:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise

    def _extract_text(self, out: dict, extract_explanation: bool, *, context: str | None = None) -> str:
        """Return the generated text as the description."""
        return out["text"]


@pytest.fixture
def stub_client(monkeypatch):
    """Serve ``/describe`` from the stub, with no reconstructor."""
    client = _StubClient()
    monkeypatch.setattr(server, "nla_client", client)
    monkeypatch.setattr(server, "nla_reconstructor", None)
    return client


async def _frames(activations: list[list[float]]) -> list:
    """Run a streamed ``/describe`` and return its frames, parsed, with ``[DONE]`` as a string."""
    response = await server.describe(DescribeRequest(activations=activations, stream=True))
    assert isinstance(response, StreamingResponse)
    frames = []
    async for chunk in response.body_iterator:
        text = chunk if isinstance(chunk, str) else bytes(chunk).decode()
        payload = text.removeprefix("data: ").strip()
        frames.append(payload if payload == "[DONE]" else json.loads(payload))
    return frames


def test_a_failed_generation_ends_the_stream_with_an_error_frame(stub_client):
    frames = asyncio.run(asyncio.wait_for(_frames([[1.0, 0.0]]), timeout=5))

    assert frames[-1] == {"error": "NLA generation failed for vector 0."}
    assert "[DONE]" not in frames
    # The traceback stays in the server log; the client sees no exception text.
    assert "generate_steps_from_embeds" not in json.dumps(frames)


def test_a_failure_cancels_the_other_vectors(stub_client):
    async def run() -> list:
        frames = await _frames([[0.0, 1.0], [1.0, 0.0]])
        assert stub_client.cancelled.is_set()
        return frames

    frames = asyncio.run(asyncio.wait_for(run(), timeout=5))

    assert frames[-1] == {"error": "NLA generation failed for vector 1."}


def test_the_request_slot_is_released_after_a_failure(stub_client):
    async def run() -> None:
        for _ in range(server.MAX_DESCRIBE_REQUESTS + 1):
            await _frames([[1.0, 0.0]])

    asyncio.run(asyncio.wait_for(run(), timeout=5))

    assert not server._describe_semaphore.locked()


def test_a_successful_stream_still_ends_with_done(stub_client):
    frames = asyncio.run(asyncio.wait_for(_frames([[0.0, 0.0]]), timeout=5))

    assert frames[-1] == "[DONE]"
    assert frames[-2]["description"] == "<explanation>ok"
