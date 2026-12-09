"""Timeouts, retries and error messages in ``NPRequest.send_request``. No network: ``requests`` is faked."""

import json
from typing import Any, Dict, List, Optional

import pytest
import requests

from neuronpedia.requests import base_request
from neuronpedia.requests.base_request import (
    DEFAULT_TIMEOUT,
    NPRateLimitError,
    NPRequest,
    NPUnauthorizedError,
)


class FakeResponse(requests.Response):
    def __init__(self, status: int, body: Any = None, headers: Optional[Dict[str, str]] = None, text: str = ""):
        super().__init__()
        self.status_code = status
        self._content = (text if body is None else json.dumps(body)).encode()
        self.headers.update(headers or {})
        self.url = "https://www.neuronpedia.org/api/test"


class Recorder:
    """Stands in for ``requests.request``: answers each call in turn and records what was sent."""

    def __init__(self, responses: List[FakeResponse]):
        self.responses = responses
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    waited: List[float] = []
    monkeypatch.setattr(base_request.time, "sleep", waited.append)
    return waited


def fake(monkeypatch: pytest.MonkeyPatch, *responses: FakeResponse) -> Recorder:
    recorder = Recorder(list(responses))
    monkeypatch.setattr(base_request.requests, "request", recorder)
    return recorder


def make(**kwargs: Any) -> NPRequest:
    return NPRequest("test", api_key="key", **kwargs)


def test_base_url_is_the_www_host():
    assert NPRequest.BASE_URL in ("https://www.neuronpedia.org/api", "http://localhost:3000/api")


def test_an_empty_uri_adds_no_trailing_slash():
    request = make()
    assert request.get_url() == f"{NPRequest.BASE_URL}/test"
    assert request.get_url("new") == f"{NPRequest.BASE_URL}/test/new"


def test_every_request_has_a_timeout(monkeypatch, sleeps):  # noqa: ARG001
    recorder = fake(monkeypatch, FakeResponse(200, {"ok": True}))
    assert make().send_request(json={}) == {"ok": True}
    assert recorder.calls[0]["timeout"] == DEFAULT_TIMEOUT
    assert recorder.calls[0]["headers"]["X-Api-Key"] == "key"


def test_the_timeout_can_be_overridden(monkeypatch, sleeps):  # noqa: ARG001
    recorder = fake(monkeypatch, FakeResponse(200, {}))
    make(timeout=5).send_request()
    make().send_request(timeout=7)
    monkeypatch.setenv("NEURONPEDIA_TIMEOUT", "9")
    make().send_request()
    assert [call["timeout"] for call in recorder.calls] == [5, 7, 9.0]


def test_caller_headers_are_kept_not_duplicated(monkeypatch, sleeps):  # noqa: ARG001
    recorder = fake(monkeypatch, FakeResponse(200, {}))
    make().send_request(headers={"X-Extra": "1"})
    assert recorder.calls[0]["headers"]["X-Extra"] == "1"
    assert recorder.calls[0]["headers"]["X-Api-Key"] == "key"


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_a_get_is_retried_on_every_retryable_status(monkeypatch, sleeps, status):
    recorder = fake(monkeypatch, FakeResponse(status, {"error": "busy"}), FakeResponse(200, {"ok": True}))
    assert make().send_request(method="GET") == {"ok": True}
    assert len(recorder.calls) == 2
    assert len(sleeps) == 1


def test_retry_after_is_honored(monkeypatch, sleeps):
    fake(monkeypatch, FakeResponse(503, {"error": "busy"}, {"Retry-After": "10"}), FakeResponse(200, {}))
    make().send_request()
    assert 10 <= sleeps[0] <= 11  # plus up to a second of jitter


def test_retry_after_is_capped(monkeypatch, sleeps):
    fake(monkeypatch, FakeResponse(503, {}, {"Retry-After": "100000"}), FakeResponse(200, {}))
    make().send_request()
    assert sleeps[0] <= NPRequest.MAX_RETRY_AFTER_SECONDS + 1


def test_backoff_is_exponential_with_jitter_and_bounded(monkeypatch, sleeps):
    recorder = fake(monkeypatch, FakeResponse(502, {"error": "bad gateway"}))
    with pytest.raises(requests.exceptions.HTTPError, match="bad gateway"):
        make(max_retries=3).send_request(method="GET")
    assert len(recorder.calls) == 4  # the first try plus three retries
    for attempt, waited in enumerate(sleeps):
        assert 0 <= waited <= min(NPRequest.BACKOFF_MAX_SECONDS, NPRequest.BACKOFF_BASE_SECONDS * 2**attempt)


def test_retries_can_be_turned_off(monkeypatch, sleeps):
    recorder = fake(monkeypatch, FakeResponse(503, {"error": "busy"}))
    monkeypatch.setenv("NEURONPEDIA_MAX_RETRIES", "0")
    with pytest.raises(requests.exceptions.HTTPError):
        make().send_request()
    assert len(recorder.calls) == 1
    assert sleeps == []


def test_a_persistent_429_ends_as_a_rate_limit_error(monkeypatch, sleeps):  # noqa: ARG001
    fake(monkeypatch, FakeResponse(429, {"message": "Slow down"}))
    with pytest.raises(NPRateLimitError, match="Slow down"):
        make(max_retries=1).send_request()


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 500])
def test_other_failures_are_not_retried(monkeypatch, sleeps, status):
    recorder = fake(monkeypatch, FakeResponse(status, {"error": "nope"}))
    with pytest.raises((requests.exceptions.HTTPError, NPUnauthorizedError)):
        make().send_request()
    assert len(recorder.calls) == 1
    assert sleeps == []


def test_error_messages_include_what_the_server_said(monkeypatch, sleeps):  # noqa: ARG001
    fake(monkeypatch, FakeResponse(404, {"message": "Model not found: gpt9"}))
    with pytest.raises(requests.exceptions.HTTPError, match="Model not found: gpt9") as info:
        make().send_request()
    assert info.value.response is not None and info.value.response.status_code == 404

    fake(monkeypatch, FakeResponse(500, None, text="<html>Internal error</html>"))
    with pytest.raises(requests.exceptions.HTTPError, match="Internal error"):
        make().send_request()


def test_requests_are_logged_not_printed(monkeypatch, sleeps, capsys, caplog):  # noqa: ARG001
    fake(monkeypatch, FakeResponse(200, {}))
    with caplog.at_level("DEBUG", logger="neuronpedia"):
        make().send_request()
    assert capsys.readouterr().out == ""
    assert any("Sending POST request" in record.message for record in caplog.records)


# -- which failures are retried, by method -------------------------------------------------------

NON_IDEMPOTENT = ["POST", "PUT", "PATCH", "DELETE"]


@pytest.mark.parametrize("method", NON_IDEMPOTENT)
@pytest.mark.parametrize("status", [429, 503])
def test_a_write_is_retried_when_the_server_refused(monkeypatch, sleeps, method, status):
    """A 429 or 503 means the work was not done, so sending it again is safe."""
    recorder = fake(monkeypatch, FakeResponse(status, {"error": "busy"}), FakeResponse(200, {"ok": True}))
    assert make().send_request(method=method) == {"ok": True}
    assert len(recorder.calls) == 2
    assert len(sleeps) == 1


@pytest.mark.parametrize("method", NON_IDEMPOTENT)
@pytest.mark.parametrize("status", [502, 504])
def test_a_write_is_not_retried_on_a_gateway_failure(monkeypatch, sleeps, method, status):
    """The gateway may have given up after the API acted, so a retry could do it twice."""
    recorder = fake(monkeypatch, FakeResponse(status, {"error": "gateway"}), FakeResponse(200, {"ok": True}))
    with pytest.raises(requests.exceptions.HTTPError, match="gateway"):
        make().send_request(method=method)
    assert len(recorder.calls) == 1
    assert sleeps == []


def raising(monkeypatch: pytest.MonkeyPatch, error: Exception, then: FakeResponse) -> List[str]:
    """Fail the first call with ``error``, then answer ``then``; returns the methods sent."""
    sent: List[str] = []

    def request(method: str, url: str, **kwargs: Any) -> FakeResponse:  # noqa: ARG001
        sent.append(method)
        if len(sent) == 1:
            raise error
        return then

    monkeypatch.setattr(base_request.requests, "request", request)
    return sent


def connect_refused() -> requests.exceptions.ConnectionError:
    """What requests raises when nothing is listening: urllib3's NewConnectionError, wrapped."""
    from urllib3.exceptions import MaxRetryError, NewConnectionError

    reason = NewConnectionError(None, "Failed to establish a new connection: [Errno 111] Connection refused")
    return requests.exceptions.ConnectionError(MaxRetryError(None, "/api/test", reason))


@pytest.mark.parametrize("method", ["GET", *NON_IDEMPOTENT])
@pytest.mark.parametrize(
    "error", [requests.exceptions.ConnectTimeout("connect timed out"), connect_refused()], ids=["timeout", "refused"]
)
def test_a_failure_to_connect_is_retried_for_every_method(monkeypatch, sleeps, method, error):
    """The request never reached the server, so nothing can have happened twice."""
    sent = raising(monkeypatch, error, FakeResponse(200, {"ok": True}))
    assert make().send_request(method=method) == {"ok": True}
    assert sent == [method, method]
    assert len(sleeps) == 1


@pytest.mark.parametrize(
    "error",
    [requests.exceptions.ReadTimeout("read timed out"), requests.exceptions.ConnectionError("Connection reset")],
    ids=["read-timeout", "dropped"],
)
def test_a_get_is_retried_after_a_read_timeout_or_dropped_connection(monkeypatch, sleeps, error):
    sent = raising(monkeypatch, error, FakeResponse(200, {"ok": True}))
    assert make().send_request(method="GET") == {"ok": True}
    assert len(sent) == 2


@pytest.mark.parametrize("method", NON_IDEMPOTENT)
@pytest.mark.parametrize(
    "error",
    [requests.exceptions.ReadTimeout("read timed out"), requests.exceptions.ConnectionError("Connection reset")],
    ids=["read-timeout", "dropped"],
)
def test_a_write_is_not_retried_after_a_read_timeout_or_dropped_connection(monkeypatch, sleeps, method, error):
    """The server may have received the request and acted on it."""
    sent = raising(monkeypatch, error, FakeResponse(200, {"ok": True}))
    with pytest.raises(type(error)):
        make().send_request(method=method)
    assert sent == [method]
    assert sleeps == []


def test_connection_retries_stop_at_the_limit(monkeypatch, sleeps):
    calls: List[str] = []

    def request(method: str, url: str, **kwargs: Any) -> FakeResponse:  # noqa: ARG001
        calls.append(method)
        raise requests.exceptions.ConnectTimeout("connect timed out")

    monkeypatch.setattr(base_request.requests, "request", request)
    with pytest.raises(requests.exceptions.ConnectTimeout):
        make(max_retries=2).send_request(method="POST")
    assert len(calls) == 3
    assert len(sleeps) == 2
