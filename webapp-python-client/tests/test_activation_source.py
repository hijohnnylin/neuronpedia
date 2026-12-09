"""``ActivationRequest`` against POST /api/activation/source. No network: ``requests`` is faked."""

import json
from typing import Any, Dict, List

import pytest
import requests

from neuronpedia import ActivationRequest, SourceActivations
from neuronpedia.requests import base_request

RESULTS = [
    {"tokens": ["<bos>", "Hello", " world"], "activeFeatures": {"3": [[1, 0.5], [2, 1.25]], "17": [[2, 3.0]]}},
    {"tokens": ["<bos>", "Hi"], "activeFeatures": {}},
]


class Recorder:
    def __init__(self, status: int, body: Any):
        self.status = status
        self.body = body
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        self.calls.append({"method": method, "url": url, **kwargs})
        response = requests.Response()
        response.status_code = self.status
        response._content = json.dumps(self.body).encode()
        return response


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch):
    def install(status: int = 200, body: Any = None) -> Recorder:
        recorder = Recorder(status, {"data": {"results": RESULTS}, "response": {}} if body is None else body)
        monkeypatch.setattr(base_request.requests, "request", recorder)
        monkeypatch.setattr(base_request.time, "sleep", lambda _seconds: None)
        return recorder

    return install


def test_parses_the_wrapped_results(api):
    recorder = api()
    results = ActivationRequest(api_key="key").compute_source_activations(
        "gpt2-small", "6-res-jb", ["Hello world", "Hi"], top_k=16
    )

    assert results == [
        SourceActivations(
            tokens=["<bos>", "Hello", " world"], active_features={"3": [(1, 0.5), (2, 1.25)], "17": [(2, 3.0)]}
        ),
        SourceActivations(tokens=["<bos>", "Hi"], active_features={}),
    ]
    call = recorder.calls[0]
    assert call["method"] == "POST"
    assert call["url"].endswith("/api/activation/source")
    assert call["json"] == {
        "customText": ["Hello world", "Hi"],
        "modelId": "gpt2-small",
        "source": "6-res-jb",
        "topK": 16,
    }


def test_a_single_text_and_no_top_k(api):
    recorder = api()
    ActivationRequest(api_key="key").compute_source_activations("gpt2-small", "6-res-jb", "Hello world")
    assert recorder.calls[0]["json"] == {"customText": "Hello world", "modelId": "gpt2-small", "source": "6-res-jb"}


def test_the_raw_method_no_longer_misses_the_data_envelope(api):
    """It used to read ``body["results"]`` and raise KeyError on every successful call."""
    api()
    assert ActivationRequest(api_key="key").compute_all_source_activations_for_text("m", "s", "t") == RESULTS


def test_an_unwrapped_body_still_parses(api):
    api(body={"results": RESULTS})
    assert len(ActivationRequest(api_key="key").compute_source_activations("m", "s", "t")) == 2


@pytest.mark.parametrize("texts", [[], ["a", "b", "c", "d", "e"]])
def test_rejects_a_text_count_the_api_would(api, texts):
    recorder = api()
    with pytest.raises(ValueError, match="between 1 and 4"):
        ActivationRequest(api_key="key").compute_source_activations("m", "s", texts)
    assert recorder.calls == []


@pytest.mark.parametrize("top_k", [0, 129])
def test_rejects_an_out_of_range_top_k(api, top_k):
    with pytest.raises(ValueError, match="top_k"):
        ActivationRequest(api_key="key").compute_source_activations("m", "s", "t", top_k=top_k)


def test_a_busy_server_is_retried_then_reported_with_its_message(api):
    recorder = api(503, {"error": "The inference server is busy. Please retry shortly."})
    request = ActivationRequest(api_key="key")
    request.max_retries = 2
    with pytest.raises(requests.exceptions.HTTPError, match="inference server is busy"):
        request.compute_source_activations("m", "s", "t")
    assert len(recorder.calls) == 3
