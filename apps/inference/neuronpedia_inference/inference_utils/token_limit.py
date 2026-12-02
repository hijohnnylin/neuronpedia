"""Shared guard for the per-request token budget.

Every endpoint that tokenizes caller-supplied text has to reject inputs that exceed
its budget, and each one has to phrase that rejection identically -- clients match on
the message. Keeping the check in one place is what stops the wording, the log line,
and the status code from drifting apart across a dozen endpoints.

Which budget applies is the caller's business: activation endpoints bound against
``activation_token_limit``, steering endpoints against ``token_limit``, and the batch
variants against a per-request share of the former.

Going over the budget is a client error: it is logged as a warning, never as an error,
so it does not reach Sentry.
"""

import logging

from fastapi.responses import JSONResponse

from neuronpedia_inference.shared import UserInputError

logger = logging.getLogger(__name__)


def _too_long_message(n_tokens: int, limit: float, suffix: str) -> str:
    return f"Text too long: {n_tokens} tokens, max is {limit}{suffix}"


def reject_if_over_token_limit(n_tokens: int, limit: float, *, suffix: str = "") -> JSONResponse | None:
    """Return a 400 response when ``n_tokens`` exceeds ``limit``, otherwise ``None``.

    ``suffix`` is appended to the error message so batch endpoints can spell out that
    the limit they enforce is per-request rather than the documented total.

    ``limit`` is a float because the batch endpoints divide the configured budget by
    the batch size; the message reports whatever was passed, fraction and all.
    """
    if n_tokens <= limit:
        return None
    message = _too_long_message(n_tokens, limit, suffix)
    logger.warning(message)
    return JSONResponse(content={"error": message}, status_code=400)


def raise_if_over_token_limit(n_tokens: int, limit: float, *, suffix: str = "") -> None:
    """Raise :class:`UserInputError` when ``n_tokens`` exceeds ``limit``.

    For code that runs below the handler, where returning a response is not possible.
    The handler turns the error into the same 400 as :func:`reject_if_over_token_limit`.
    """
    if n_tokens > limit:
        raise UserInputError(_too_long_message(n_tokens, limit, suffix))
