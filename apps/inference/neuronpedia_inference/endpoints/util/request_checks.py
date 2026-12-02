"""Input checks shared by the activation and steer endpoints.

Each check returns a 400 response, or ``None`` when the input is fine. They log at warning
level: a bad request is the caller's mistake, so it must not reach Sentry as an error.
"""

import logging

import torch
from fastapi.responses import JSONResponse

from neuronpedia_inference.sae_manager import SAEManager

logger = logging.getLogger(__name__)


def reject_if_unknown_source(*sources: str) -> JSONResponse | None:
    """Return a 400 when this server cannot resolve one of ``sources``, otherwise ``None``.

    Also loads each source's metadata (hook name, type), which the endpoints read right after.
    Without it an unknown source gives a ``None`` hook name that fails deep inside capture.
    """
    sae_manager = SAEManager.get_instance()
    for source in dict.fromkeys(sources):
        try:
            sae_manager.ensure_source(source)
        except AssertionError:
            logger.warning("Unknown source: %s", source)
            return JSONResponse(content={"error": f"Unknown source: {source}"}, status_code=400)
    return None


def reject_if_no_content_tokens(tokens: torch.Tensor, bos_token_id: int | None = None) -> JSONResponse | None:
    """Return a 400 when the prompt has no token to read, otherwise ``None``.

    With ``bos_token_id``, BOS tokens do not count: an empty prompt is only a BOS once the
    endpoint has prepended one, and the activations of a BOS are dropped from the result.
    """
    n_content = len(tokens) if bos_token_id is None else int((tokens != bos_token_id).sum())
    if n_content > 0:
        return None
    logger.warning("Prompt has no tokens to read")
    return JSONResponse(content={"error": "The prompt is empty: it has no tokens to read."}, status_code=400)
