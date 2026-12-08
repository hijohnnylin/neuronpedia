from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from neuronpedia.np_activation import Activation
from neuronpedia.requests.base_request import NPRequest
from requests import Response

# The most texts /api/activation/source accepts in one call.
MAX_SOURCE_ACTIVATION_TEXTS = 4


@dataclass
class SourceActivations:
    """Every active feature (or, for an MLP neuron layer, the top neurons) for one text.

    ``active_features`` maps a feature index to its ``(token_index, activation)`` pairs; only
    non-zero activations are included.
    """

    tokens: List[str]
    active_features: Dict[str, List[Tuple[int, float]]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, json_data: Dict[str, Any]) -> "SourceActivations":
        return cls(
            tokens=json_data["tokens"],
            active_features={
                index: [(int(position), float(value)) for position, value in pairs]
                for index, pairs in (json_data.get("activeFeatures") or {}).items()
            },
        )


class ActivationRequest(NPRequest):
    def __init__(
        self,
        api_key: Optional[str] = None,
    ):
        super().__init__("activation", api_key=api_key)

    def _post_source(
        self, model_id: str, source: str, text: str | List[str], top_k: Optional[int]
    ) -> List[Dict[str, Any]]:
        if isinstance(text, list):
            if not 1 <= len(text) <= MAX_SOURCE_ACTIVATION_TEXTS:
                raise ValueError(f"Pass between 1 and {MAX_SOURCE_ACTIVATION_TEXTS} texts per call, got {len(text)}")
        if top_k is not None and not 1 <= top_k <= 128:
            raise ValueError(f"top_k must be between 1 and 128, got {top_k}")
        payload: Dict[str, Any] = {
            "customText": text,
            "modelId": model_id,
            "source": source,
        }
        if top_k is not None:
            payload["topK"] = top_k
        body = self.send_request(method="POST", json=payload, uri="source")
        # The route wraps the payload as {"data": {...}, "response": {}}.
        data = body["data"] if isinstance(body, dict) and "data" in body else body
        return data["results"]

    def compute_source_activations(
        self,
        model_id: str,
        source: str,
        text: str | List[str],
        top_k: Optional[int] = None,
    ) -> List[SourceActivations]:
        """Activations of every feature in one source/SAE for up to four texts.

        Args:
            model_id: The model, eg "gpt2-small".
            source: The source/SAE, eg "6-res-jb".
            text: One text, or a list of at most four.
            top_k: For an MLP neuron layer only, how many top neurons to return per token (1-128).

        Returns:
            One :class:`SourceActivations` per text, in the order given.
        """
        return [SourceActivations.from_json(result) for result in self._post_source(model_id, source, text, top_k)]

    def compute_all_source_activations_for_text(
        self, model_id: str, source: str, text: str | list[str], top_k: Optional[int] = None
    ):
        """Like :meth:`compute_source_activations`, but returns the raw JSON results."""
        # allow the consumer to parse the results as they see fit
        return self._post_source(model_id, source, text, top_k)

    def compute_activation_for_text(self, model_id: str, source: str, index: str, text: str) -> Activation:
        if isinstance(index, int):
            index = str(index)
        payload = {
            "feature": {
                "modelId": model_id,
                "layer": source,
                "index": index,
            },
            "customText": text,
        }

        result = self.send_request(method="POST", json=payload, uri="new")

        return Activation(
            modelId=model_id,
            source=source,
            index=index,
            tokens=result["tokens"],
            values=result["values"],
        )

    def compute_activation_for_texts(
        self, model_id: str, source: str, index: str, texts: List[str]
    ) -> List[Activation]:
        if isinstance(index, int):
            index = str(index)
        payload = {
            "feature": {
                "modelId": model_id,
                "layer": source,
                "index": index,
            },
            "customText": texts,
        }

        results = self.send_request(method="POST", json=payload, uri="new")
        return [
            Activation(
                modelId=model_id,
                source=source,
                index=index,
                tokens=result["tokens"],
                values=result["values"],
            )
            for result in results
        ]

    def upload_batch(
        self,
        model_id: str,
        source: str,
        index: str,
        activations: List[Activation],
    ) -> Response:

        # Format activations payload
        activations_payload = [{"tokens": a.tokens, "values": a.values} for a in activations]

        payload = {
            "modelId": model_id,
            "source": source,
            "index": index,
            "activations": activations_payload,
        }
        return self.send_request(method="POST", json=payload, uri="upload-batch")
