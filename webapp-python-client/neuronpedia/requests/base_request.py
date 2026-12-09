import email.utils
import logging
import os
import random
import time
from typing import Any, Optional, Tuple, Union

import requests
from dotenv import load_dotenv
from urllib3.exceptions import NewConnectionError

load_dotenv()

logger = logging.getLogger("neuronpedia")

# Statuses that mean "not now" rather than "never": the server is rate limiting, busy, or a
# gateway in front of it hiccuped. Anything else fails the same way on a retry.
RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})

# Methods that are safe to send twice: repeating one cannot change anything on the server.
IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# The statuses a non-idempotent request (POST, PUT, PATCH, DELETE) is retried on: refusals, where
# the server did not do the work. A 502 or 504 comes from a gateway that may have given up after
# the API had already created, uploaded or deleted something, so repeating it could do that twice.
RETRYABLE_STATUSES_NON_IDEMPOTENT = frozenset({429, 503})

# (connect, read) seconds. The read timeout is the longest the API keeps a request open (300s),
# so it only fires on a connection that has genuinely stalled.
DEFAULT_TIMEOUT: Tuple[float, float] = (10.0, 300.0)

Timeout = Union[float, Tuple[float, float], None]


def _env_float(name: str) -> Optional[float]:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return float(value)


def _env_int(name: str) -> Optional[int]:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return int(value)


class NPKeyMissingError(Exception):
    """No API key provided. Use context manager, global setting, parameter, or environment variable."""

    pass


class NPUnauthorizedError(Exception):
    """Unauthorized. Check your API key configuration."""

    pass


class NPRateLimitError(Exception):
    """Rate limit exceeded. Please try again later or email support@neuronpedia.org to raise your limit."""

    pass


class NPInvalidResponseError(Exception):
    """The API returned an invalid JSON response. Please contact support@neuronpedia.org."""

    pass


def _server_message(response: requests.Response) -> str:
    """The error message the API wrote for the caller, or the start of the body if it wrote none."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:500].strip()
    if isinstance(body, dict):
        for key in ("message", "error"):
            value = body.get(key)
            if isinstance(value, str) and value:
                return value
    return str(body)[:500]


def _retry_after_seconds(response: requests.Response) -> Optional[float]:
    """Seconds from a ``Retry-After`` header (delta-seconds or an HTTP date), if it has one."""
    value = response.headers.get("Retry-After")
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - time.time())


def _failed_before_sending(error: requests.exceptions.RequestException) -> bool:
    """True when the request never reached the server: it could not connect at all.

    A connect timeout, a refused connection or a failed DNS lookup qualify. A read timeout or a
    connection dropped mid-request do not: the server may have received the request and acted.
    """
    if isinstance(error, requests.exceptions.ConnectTimeout):
        return True
    if not isinstance(error, requests.exceptions.ConnectionError):
        return False
    cause = error.args[0] if error.args else None
    reason = getattr(cause, "reason", cause)  # requests wraps urllib3's MaxRetryError
    return isinstance(reason, NewConnectionError)


class NPRequest:
    """Base class for every API call: auth, timeouts, retries and error handling.

    Defaults can be changed for every request (``NPRequest.MAX_RETRIES = 0``), per instance
    (``request.timeout = 30``), or with the ``NEURONPEDIA_TIMEOUT`` / ``NEURONPEDIA_MAX_RETRIES``
    environment variables. A ``timeout=`` passed to :meth:`send_request` wins over all of them.

    Retries go up to ``MAX_RETRIES`` times, waiting as long as the server's ``Retry-After`` asks
    (capped at ``MAX_RETRY_AFTER_SECONDS``), or else with exponential backoff and full jitter
    starting at ``BACKOFF_BASE_SECONDS``. What is retried depends on whether repeating the request
    is safe:

    - GET, HEAD and OPTIONS: a 429, 502, 503 or 504, a failure to connect, and a read timeout or
      dropped connection.
    - POST, PUT, PATCH and DELETE: only a 429 or 503, where the server refused without doing the
      work, and a failure to connect. Never a 502, 504 or read timeout, since the server may
      already have acted.
    """

    USE_LOCALHOST = os.getenv("USE_LOCALHOST", "false").lower() == "true"
    # The www host directly: the bare domain redirects there, and a redirected POST can be
    # replayed as a GET without its body.
    BASE_URL = "https://www.neuronpedia.org/api" if not USE_LOCALHOST else "http://localhost:3000/api"

    TIMEOUT: Timeout = DEFAULT_TIMEOUT
    MAX_RETRIES: int = 4
    BACKOFF_BASE_SECONDS: float = 1.0
    BACKOFF_MAX_SECONDS: float = 30.0
    MAX_RETRY_AFTER_SECONDS: float = 120.0

    def __init__(
        self,
        endpoint: str,
        api_key: Optional[str] = None,
        timeout: Timeout = None,
        max_retries: Optional[int] = None,
    ):
        if not self.BASE_URL:
            raise ValueError("BASE_URL must be set in a subclass or globally.")
        self.endpoint = endpoint
        self.api_key = self._get_api_key(api_key)
        env_timeout = _env_float("NEURONPEDIA_TIMEOUT")
        self.timeout: Timeout = (
            timeout if timeout is not None else (env_timeout if env_timeout is not None else self.TIMEOUT)
        )
        env_retries = _env_int("NEURONPEDIA_MAX_RETRIES")
        self.max_retries: int = (
            max_retries if max_retries is not None else (env_retries if env_retries is not None else self.MAX_RETRIES)
        )

    @staticmethod
    def _get_api_key(api_key: Optional[str] = None):
        """Retrieve and validate the NEURONPEDIA_API_KEY from parameter, context, or environment variable."""
        # 1. Use explicitly passed parameter if provided
        if api_key:
            return api_key

        # 2. Check context variable
        try:
            from neuronpedia import get_api_key

            context_api_key = get_api_key()
            if context_api_key:
                return context_api_key
        except ImportError:
            # Handle case where neuronpedia module isn't fully loaded yet
            pass

        # 3. Fall back to environment variable
        env_api_key = os.getenv("NEURONPEDIA_API_KEY")
        if not env_api_key:
            raise NPKeyMissingError(
                "No API key provided. Use one of these methods:\n"
                "1. Context manager: with neuronpedia.api_key('key'): ...\n"
                "2. Global setting: neuronpedia.set_api_key('key')\n"
                "3. Parameter: FeatureRequest(api_key='key')\n"
                "4. Environment: set NEURONPEDIA_API_KEY variable"
            )
        return env_api_key

    def get_url(self, uri: str = "") -> str:
        """Construct the full URL for the request, without a trailing slash when ``uri`` is empty."""
        url = f"{self.BASE_URL}/{self.endpoint}"
        return f"{url}/{uri}" if uri else url

    def _backoff_seconds(self, attempt: int, response: Optional[requests.Response]) -> float:
        """How long to wait before retry number ``attempt + 1``."""
        retry_after = _retry_after_seconds(response) if response is not None else None
        if retry_after is not None:
            # A little jitter so a fleet of clients told the same number does not return in step.
            return min(retry_after, self.MAX_RETRY_AFTER_SECONDS) + random.uniform(0, 1)
        ceiling = min(self.BACKOFF_MAX_SECONDS, self.BACKOFF_BASE_SECONDS * (2**attempt))
        return random.uniform(0, ceiling)

    def send_request(
        self,
        uri: str = "",
        method: str = "POST",
        **kwargs: Any,
    ):
        """Send an HTTP request and return the parsed JSON body.

        Retries a 429/502/503/504 (see the class docstring); every other failure raises at once.
        """
        headers = dict(kwargs.pop("headers", None) or {})
        headers["X-Api-Key"] = self.api_key
        headers["Accept-Encoding"] = "gzip"
        timeout = kwargs.pop("timeout", self.timeout)
        url = self.get_url(uri)

        idempotent = method.upper() in IDEMPOTENT_METHODS
        retryable_statuses = RETRYABLE_STATUSES if idempotent else RETRYABLE_STATUSES_NON_IDEMPOTENT

        attempt = 0
        while True:
            logger.debug("Sending %s request to %s", method, url)
            try:
                response = requests.request(method, url, headers=headers, timeout=timeout, **kwargs)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as error:
                if attempt >= self.max_retries or not (idempotent or _failed_before_sending(error)):
                    raise
                wait = self._backoff_seconds(attempt, None)
                attempt += 1
                logger.warning(
                    "%s %s failed (%s); retrying in %.1fs (attempt %d of %d)",
                    method,
                    url,
                    type(error).__name__,
                    wait,
                    attempt,
                    self.max_retries,
                )
                time.sleep(wait)
                continue
            if response.status_code not in retryable_statuses or attempt >= self.max_retries:
                break
            wait = self._backoff_seconds(attempt, response)
            attempt += 1
            logger.warning(
                "%s %s returned %d; retrying in %.1fs (attempt %d of %d)",
                method,
                url,
                response.status_code,
                wait,
                attempt,
                self.max_retries,
            )
            time.sleep(wait)

        return self._handle_response(response)

    def _handle_response(self, response: requests.Response):
        status = response.status_code
        if status == 401:
            raise NPUnauthorizedError(
                "Unauthorized. Check your API key using one of these methods:\n"
                "1. Context: with neuronpedia.api_key('key'): ...\n"
                "2. Global: neuronpedia.set_api_key('key')\n"
                "3. Parameter: Request(api_key='key')\n"
                "4. Environment: NEURONPEDIA_API_KEY variable"
            )
        if status == 404:
            raise requests.exceptions.HTTPError(
                f"Resource not found (404): {_server_message(response)}", response=response
            )
        if status == 429:
            raise NPRateLimitError(
                f"You've exceeded the API rate limit ({_server_message(response)}). "
                "Try later or email support@neuronpedia.org to raise your limit."
            )
        if 400 <= status < 500:
            raise requests.exceptions.HTTPError(
                f"Request failed with status {status}: {_server_message(response)}", response=response
            )
        if 500 <= status < 600:
            raise requests.exceptions.HTTPError(
                f"Server error {status}: {_server_message(response)}. "
                "Try again later or contact support@neuronpedia.org.",
                response=response,
            )
        response.raise_for_status()
        try:
            return response.json()
        except requests.exceptions.JSONDecodeError as error:
            logger.error("Invalid JSON from the API (status %d): %s", status, response.text[:1024])
            raise NPInvalidResponseError(
                "The API returned an invalid JSON response. Please contact support@neuronpedia.org."
            ) from error
