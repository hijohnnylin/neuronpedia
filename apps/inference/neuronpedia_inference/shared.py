import asyncio
import inspect
import logging
import os
from collections.abc import Iterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from functools import wraps

import torch
from fastapi import Request
from fastapi.responses import JSONResponse
from interp_engine.protocol import InterpModel

from neuronpedia_inference.resilience import is_allocator_oom, reclaim_after_oom
from neuronpedia_inference.sae_cache import sae_cache

logger = logging.getLogger(__name__)

# Whatever backend was loaded at startup, named by the engine's contract rather than by a list of
# the ones that exist today: a backend the engine grows is served by every helper typed this way,
# and the ones that genuinely cannot serve it fail to typecheck instead of failing at runtime.
# A helper that narrows to a concrete backend does so for a stated reason, never by default.
LoadedModel = InterpModel

# Timeout for acquiring a request slot (seconds). 0 = no timeout
REQUEST_LOCK_TIMEOUT = float(os.environ.get("REQUEST_LOCK_TIMEOUT", "300"))  # 5 min default

# How long a NON-streaming request decorated with ``with_request_lock`` may wait to be admitted
# (slot, SAE residency and VRAM budget together), in seconds. 0 falls back to
# REQUEST_LOCK_TIMEOUT.
#
# Kept below the webapp's 60s INFERENCE_REQUEST_TIMEOUT_MS on purpose. A non-streaming caller
# buffers the whole response under that one deadline, so a request still queued when it fires
# has nobody left to answer: before this, requests waited up to REQUEST_LOCK_TIMEOUT, ran anyway,
# and held a slot for minutes on behalf of a client that had given up. Refusing at 45s leaves the
# caller time to read a 503 it can act on. Streaming requests keep REQUEST_LOCK_TIMEOUT: their
# callers wait with no whole-call deadline, and a user watching a stream would rather queue.
QUEUE_WAIT_TIMEOUT = float(os.environ.get("QUEUE_WAIT_TIMEOUT", "45"))

# How many requests may be waiting for admission before a new non-streaming one is refused
# outright. Unset means twice the limiter's concurrency (resolved at request time, since the
# limiter is configured after import); a negative value disables the cap. Past this depth the
# wait is longer than QUEUE_WAIT_TIMEOUT anyway, so queueing would only delay the same 503.
_QUEUE_MAX_DEPTH_ENV = os.environ.get("QUEUE_MAX_DEPTH", "").strip()
QUEUE_MAX_DEPTH: int | None = int(_QUEUE_MAX_DEPTH_ENV) if _QUEUE_MAX_DEPTH_ENV else None

# The Retry-After, in seconds, sent with a capacity 503 (queue full, or admission timed out).
RETRY_AFTER_SECONDS = int(os.environ.get("RETRY_AFTER_SECONDS", "10"))


class RequestBusy(Exception):
    """Raised when ``fail_if_busy`` is set and no slot, or no memory, is free right now."""


class UserInputError(Exception):
    """The caller's request is invalid, and the message says how to fix it.

    Answered as a 400 with the message as the error. It is a client mistake, not a server fault,
    so it is logged as a warning and never reported to Sentry. Raise it instead of ``ValueError``
    for bad input: a handler's catch-all ``except Exception`` turns a ``ValueError`` into a 500.
    """


class SlotTimeout(TimeoutError):
    """No request slot or memory came free in time: the server is at capacity.

    Answered as a retryable 503 with a ``Retry-After`` header. It is a capacity signal, so it is
    logged as a warning and not reported to Sentry. A ``TimeoutError`` from inside a handler is a
    different thing and stays one.
    """


class QueueFull(Exception):
    """Too many requests are already waiting for admission: refused without joining the queue.

    Answered as a 503 with a ``Retry-After`` header, like :class:`SlotTimeout`, and for the same
    reason: the server is at capacity, so the caller should back off and retry. Deliberately not
    the 429 ``{"busy": true}`` of :class:`RequestBusy`, which the webapp reads as "try another pod
    now" for a request that asked to fail fast; this one did not ask, and every pod may be as full.
    """


class RequestTooLarge(Exception):
    """Raised when one request's estimated working set exceeds the ENTIRE budget.

    Waiting would not help -- no amount of other requests finishing makes room -- so the
    endpoint returns this to the caller as a 4xx naming both numbers.
    """

    def __init__(self, needed_bytes: int, budget_bytes: int) -> None:
        self.needed_bytes = needed_bytes
        self.budget_bytes = budget_bytes
        super().__init__(
            f"This request needs an estimated {needed_bytes / 1024**3:.2f} GiB of "
            f"working memory, but only {budget_bytes / 1024**3:.2f} GiB is available for "
            f"all requests combined. Reduce the number of selected sources, the prompt "
            f"length, or the number of results."
        )


class VramBudget:
    """Admit requests against measured free VRAM, not just a flat request count.

    The concurrency limiter alone cannot prevent OOM, because requests are not
    interchangeable: a lens or steer call costs a few hundred MB while an all-layers
    activation search over wide SAEs costs orders of magnitude more. Four of the former fit
    comfortably in the headroom outside the vLLM pool; four of the latter do not.

    So each endpoint declares an estimated byte cost for the request it is about to serve
    (see :mod:`neuronpedia_inference.memory_cost`) and reserves that much here. Requests wait
    for room rather than racing each other into the allocator, which is what lets
    ``max_concurrent`` be raised for the cheap endpoints without gambling on the expensive
    ones.

    A total of 0 disables rationing entirely (non-CUDA device, or too little free memory to
    be worth dividing up), in which case ``reserve`` is a no-op.
    """

    def __init__(self) -> None:
        self._total = 0
        self._available = 0
        self._condition = asyncio.Condition()

    def configure(self, total_bytes: int) -> None:
        self._total = max(0, int(total_bytes))
        self._available = self._total
        if self._total:
            logger.info(
                "[BUDGET] configured with %.2f GiB for concurrent request working sets",
                self._total / 1024**3,
            )
        else:
            logger.info("[BUDGET] disabled (no measured budget to ration)")

    @property
    def total_bytes(self) -> int:
        return self._total

    @property
    def available_bytes(self) -> int:
        return self._available

    @property
    def enabled(self) -> bool:
        return self._total > 0

    async def acquire(
        self,
        nbytes: int,
        *,
        timeout: float = REQUEST_LOCK_TIMEOUT,
        fail_if_busy: bool = False,
    ) -> int:
        """Claim ``nbytes``, waiting for room. Returns the amount actually claimed.

        Callers MUST pass the return value to :meth:`release` when done -- it is 0 when the
        budget is disabled, so releasing it is harmless either way. Prefer :meth:`reserve`
        unless the reservation has to outlive the calling frame (the streaming lens response
        holds one for the lifetime of its generator).

        ``fail_if_busy`` raises :class:`RequestBusy` instead of waiting when there is no room
        right now. A caller that can try another pod wants this: a free slot on a pod with no
        memory to go with it still means "come back later", and the wait for room is the one
        remaining place a fail-fast request can block for minutes.

        Raises :class:`RequestTooLarge` if it can never fit, or ``TimeoutError`` if it did
        not fit in time.
        """
        nbytes = max(0, int(nbytes))
        if not self.enabled or nbytes == 0:
            return 0
        if nbytes > self._total:
            raise RequestTooLarge(nbytes, self._total)

        async with self._condition:
            if fail_if_busy and self._available < nbytes:
                raise RequestBusy()
            has_room = self._condition.wait_for(lambda: self._available >= nbytes)
            if timeout and timeout > 0:
                await asyncio.wait_for(has_room, timeout=timeout)
            else:
                await has_room
            self._available -= nbytes
        logger.debug(
            "[BUDGET] reserved %.3f GiB, %.3f GiB of %.2f GiB left",
            nbytes / 1024**3,
            self._available / 1024**3,
            self._total / 1024**3,
        )
        return nbytes

    async def release(self, nbytes: int) -> None:
        """Return a claim from :meth:`acquire` and wake anything waiting on room."""
        if nbytes <= 0:
            return
        async with self._condition:
            self._available = min(self._total, self._available + nbytes)
            self._condition.notify_all()

    @asynccontextmanager
    async def reserve(self, nbytes: int, *, timeout: float = REQUEST_LOCK_TIMEOUT, fail_if_busy: bool = False):
        """Hold ``nbytes`` of the budget for the duration of the block."""
        claimed = await self.acquire(nbytes, timeout=timeout, fail_if_busy=fail_if_busy)
        try:
            yield
        finally:
            await self.release(claimed)


class ConcurrencyLimiter:
    """Admit requests based on backend concurrency-safety.

    - **vLLM** (``concurrent=True``): up to ``max_concurrent`` requests run in flight
      (a semaphore; vLLM batches them). The per-request demux (``vllm_capture/requests.py``)
      makes the worker hooks per-request-safe, so the capture/steer/lens/persona
      endpoints now also pass ``exclusive=False`` and run N-way concurrent. The
      EXCLUSIVE lock remains available for any future op that must serialize globally.
    - **non-vLLM** (EagerModel on CUDA/MPS/CPU): a single mutex -> strictly one
      request at a time (eager forward + global hooks are not concurrency-safe),
      regardless of ``exclusive``.

    Configured once at startup from :mod:`startup_memory` limits.
    """

    def __init__(self) -> None:
        self._concurrent = False
        self._max = 1
        self._sem = asyncio.Semaphore(1)
        self._exclusive = asyncio.Lock()
        self._single = asyncio.Lock()

    def configure(self, *, concurrent: bool, max_concurrent: int) -> None:
        self._concurrent = bool(concurrent)
        self._max = max(1, int(max_concurrent))
        self._sem = asyncio.Semaphore(self._max)
        logger.info(
            "[LIMITER] configured concurrent=%s max_concurrent=%d",
            self._concurrent,
            self.max_concurrent,
        )

    @property
    def max_concurrent(self) -> int:
        return self._max if self._concurrent else 1

    def _primitive(self, exclusive: bool):
        if not self._concurrent:
            return self._single  # one-at-a-time for every request
        return self._exclusive if exclusive else self._sem

    def is_busy(self, exclusive: bool = True) -> bool:
        return self._primitive(exclusive).locked()

    async def acquire(self, *, exclusive: bool = True, timeout: float = REQUEST_LOCK_TIMEOUT):
        """Acquire and RETURN the underlying primitive (caller must ``release`` it)."""
        primitive = self._primitive(exclusive)
        if timeout and timeout > 0:
            await asyncio.wait_for(primitive.acquire(), timeout=timeout)
        else:
            await primitive.acquire()
        return primitive

    @asynccontextmanager
    async def slot(
        self,
        *,
        exclusive: bool = True,
        fail_if_busy: bool = False,
        timeout: float = REQUEST_LOCK_TIMEOUT,
    ):
        primitive = self._primitive(exclusive)
        if fail_if_busy and primitive.locked():
            raise RequestBusy()
        acquired = await self.acquire(exclusive=exclusive, timeout=timeout)
        try:
            yield
        finally:
            acquired.release()


# Global limiter (configured at startup via configure_limiter()).
limiter = ConcurrencyLimiter()

# Global VRAM budget (configured at startup via configure_budget()).
budget = VramBudget()


class AdmissionQueue:
    """Counts the requests currently waiting in ``with_request_lock`` to be admitted.

    The limiter's primitives say whether a slot is free, not how many callers are lined up for
    one, and that number is what decides whether joining the line is worth it. A request admitted
    straight away passes through without suspending, so it never shows up as waiting.
    """

    def __init__(self) -> None:
        self._waiting = 0

    @property
    def waiting(self) -> int:
        return self._waiting

    def max_depth(self) -> int | None:
        """The configured cap, or twice the limiter's concurrency; ``None`` means no cap."""
        if QUEUE_MAX_DEPTH is None:
            return 2 * limiter.max_concurrent
        return QUEUE_MAX_DEPTH if QUEUE_MAX_DEPTH >= 0 else None

    def refuse_if_full(self) -> None:
        """Raise :class:`QueueFull` if the line is already at its cap."""
        cap = self.max_depth()
        if cap is not None and self._waiting >= cap:
            logger.warning("[LIMITER] refusing a request: %d already waiting (cap %d)", self._waiting, cap)
            raise QueueFull(f"The server is at capacity ({self._waiting} requests already queued). Retry shortly.")

    @contextmanager
    def joined(self) -> Iterator[None]:
        """Count the caller as waiting for the duration of the block."""
        self._waiting += 1
        try:
            yield
        finally:
            self._waiting -= 1


# Global admission queue counter.
admission_queue = AdmissionQueue()


def configure_limiter(*, concurrent: bool, max_concurrent: int) -> None:
    limiter.configure(concurrent=concurrent, max_concurrent=max_concurrent)


def configure_budget(total_bytes: int) -> None:
    budget.configure(total_bytes)


class RecoverableOutOfMemory(Exception):
    """A torch allocator OOM that left the CUDA context intact -- retry, don't restart."""

    def __init__(self) -> None:
        super().__init__(
            "The server ran out of GPU memory serving this request. The CUDA context is "
            "intact, so this is retryable: try again, or reduce the prompt length, the "
            "number of selected sources, or the number of results."
        )


def recover_from_oom(exc: BaseException) -> bool:
    """True if ``exc`` was an allocator OOM, having first reclaimed cached blocks.

    Endpoints that funnel every failure into a 500 call this from their ``except`` block so an
    OOM comes back as a retryable 503 with a clean allocator behind it, instead of a 500 that
    leaves the next request to inherit the fragmentation.
    """
    if not is_allocator_oom(exc):
        return False
    logger.error("[BUDGET] allocation OOM; reclaiming and failing this request only")
    reclaim_after_oom()
    return True


def _handler_request(args, kwargs):  # type: ignore[no-untyped-def]
    return kwargs.get("request", args[0] if args else None)


def _estimate_cost(cost, args, kwargs) -> int:  # type: ignore[no-untyped-def]
    """Run an endpoint's cost estimator over the handler's own arguments.

    Never allowed to fail a request: a broken estimator degrades to "free" (and so to the
    old count-only behaviour) rather than 500-ing a request that would have worked.
    """
    if cost is None:
        return 0
    request = _handler_request(args, kwargs)
    if request is None:
        return 0
    try:
        return int(cost(request))
    except Exception:  # noqa: BLE001 - advisory only, must not break the request
        logger.exception("[BUDGET] cost estimator failed; admitting without a reservation")
        return 0


def _wants_fail_fast(args, kwargs) -> bool:  # type: ignore[no-untyped-def]
    """Whether the handler's own request asked to be refused rather than queued.

    Read off the request model like ``cost`` is, so an endpoint opts in by declaring the field
    and nothing has to be passed at the decorator.
    """
    request = _handler_request(args, kwargs)
    return bool(getattr(request, "fail_if_busy", False))


def _wants_stream(args, kwargs) -> bool:  # type: ignore[no-untyped-def]
    """Whether the handler's request asked for a streamed response (the steer endpoints)."""
    request = _handler_request(args, kwargs)
    return bool(getattr(request, "stream", False))


def _admission_timeout(streaming: bool) -> float:
    """Seconds a request may wait to be admitted; 0 means no limit. See ``QUEUE_WAIT_TIMEOUT``."""
    if streaming or QUEUE_WAIT_TIMEOUT <= 0:
        return REQUEST_LOCK_TIMEOUT
    if REQUEST_LOCK_TIMEOUT > 0:
        return min(QUEUE_WAIT_TIMEOUT, REQUEST_LOCK_TIMEOUT)
    return QUEUE_WAIT_TIMEOUT


# The parameter ``with_request_lock`` adds to a handler that does not take the HTTP request
# itself, so FastAPI hands it over for the disconnect check. Removed before the handler runs.
_INJECTED_HTTP_REQUEST = "_admission_http_request"


def _http_request_param(func) -> str | None:  # type: ignore[no-untyped-def]
    """The name of ``func``'s own ``Request`` parameter, if it declares one."""
    for name, param in inspect.signature(func).parameters.items():
        if param.annotation is Request or param.annotation in ("Request", "fastapi.Request"):
            return name
    return None


def _signature_with_http_request(func) -> inspect.Signature:  # type: ignore[no-untyped-def]
    """``func``'s signature plus a keyword-only ``Request``, which FastAPI injects and never
    documents: request parameters do not appear in the OpenAPI spec."""
    signature = inspect.signature(func)
    params = list(signature.parameters.values())
    injected = inspect.Parameter(_INJECTED_HTTP_REQUEST, inspect.Parameter.KEYWORD_ONLY, annotation=Request)
    # A keyword-only parameter has to come before any **kwargs.
    at = next((i for i, p in enumerate(params) if p.kind is inspect.Parameter.VAR_KEYWORD), len(params))
    params.insert(at, injected)
    return signature.replace(parameters=params)


async def _client_gone(http_request: Request | None) -> bool:
    """True when the HTTP client hung up. Never fails a request over the probe itself."""
    if http_request is None:
        return False
    try:
        return await http_request.is_disconnected()
    except Exception:  # noqa: BLE001 - advisory only
        logger.exception("[LIMITER] disconnect probe failed; serving the request")
        return False


def _estimate_sae_residency(args, kwargs) -> int:  # type: ignore[no-untyped-def]
    """Bytes of SAE weights the handler will need GPU-resident, when paging is on.

    Applied to every decorated endpoint rather than declared per endpoint: the size comes
    from the sources named in the request and is measured at load time, so there is nothing
    for an endpoint (or a new SAE set) to configure.
    """
    if not sae_cache.enabled:
        return 0
    request = _handler_request(args, kwargs)
    if request is None:
        return 0
    try:
        from neuronpedia_inference.memory_cost import sae_residency_bytes

        return int(sae_residency_bytes(request))
    except Exception:  # noqa: BLE001 - advisory only, must not break the request
        logger.exception("[SAE-CACHE] residency estimate failed; admitting without a reservation")
        return 0


def with_request_lock(exclusive: bool = True, cost=None):  # type: ignore[no-untyped-def]
    """Decorator: admit the handler through the limiter, and optionally the VRAM budget.

    ``exclusive=True`` (default) is the safe choice -- serialized on non-vLLM and
    among hook-based endpoints on vLLM. Concurrency-safe endpoints (tokenize, util)
    pass ``exclusive=False`` to run concurrently on vLLM.

    ``cost`` is a callable taking the handler's request model and returning the estimated
    peak working-set bytes. Endpoints that pass one are additionally admitted against the
    measured budget (:class:`VramBudget`), so N concurrent requests can only be in flight
    when N of them actually fit. Omitting it keeps the old count-only admission.

    A request carrying ``fail_if_busy`` is refused with :class:`RequestBusy` rather than
    queued, at each of the three gates below. All three, because a client that fails over on
    a refusal needs the refusal to be immediate: one gate left blocking is enough to hold the
    connection for the full timeout and hide the other two.

    When SAE paging is on, every endpoint additionally reserves room for the SAE weights it
    will page in (:mod:`neuronpedia_inference.sae_cache`). That reservation is what makes
    eviction safe: it bounds the weights in use at any moment to the residency budget, so
    the cache always has something evictable that nobody is reading.

    The three gates share ONE deadline, :func:`_admission_timeout`: ``QUEUE_WAIT_TIMEOUT`` for a
    non-streaming request, ``REQUEST_LOCK_TIMEOUT`` for a streaming one. (Each gate used to get the
    full timeout of its own, so the worst case was three times what any one of them said.) A
    non-streaming request also meets a queue-depth cap before it joins the line
    (:class:`AdmissionQueue`), and is refused with :class:`QueueFull` when the line is already full.

    Once admitted, the request is dropped without running if its client has already hung up: the
    caller's own deadline can fire while it is queued, and running it then holds a slot for nobody.
    That needs the HTTP request, so a handler that does not take one gets a keyword-only
    ``Request`` parameter added to its signature, which FastAPI fills and the spec never shows.
    The probe only answers truthfully while every middleware is pure ASGI; see ``server.py``.
    """

    def decorator(func):  # type: ignore
        own_request_param = _http_request_param(func)

        @wraps(func)
        async def wrapper(*args, **kwargs):  # type: ignore
            if own_request_param is None:
                http_request = kwargs.pop(_INJECTED_HTTP_REQUEST, None)
            else:
                http_request = kwargs.get(own_request_param)
            fail_if_busy = _wants_fail_fast(args, kwargs)
            streaming = _wants_stream(args, kwargs)
            timeout = _admission_timeout(streaming)
            if not fail_if_busy and not streaming:
                admission_queue.refuse_if_full()
            admitted = False
            try:
                async with AsyncExitStack() as held:
                    with admission_queue.joined():
                        async with asyncio.timeout(timeout if timeout > 0 else None):
                            # timeout=0: the shared deadline above bounds all three gates.
                            await held.enter_async_context(
                                limiter.slot(exclusive=exclusive, fail_if_busy=fail_if_busy, timeout=0)
                            )
                            await held.enter_async_context(
                                sae_cache.reserve(
                                    _estimate_sae_residency(args, kwargs),
                                    timeout=0,
                                    fail_if_busy=fail_if_busy,
                                )
                            )
                            await held.enter_async_context(
                                budget.reserve(
                                    _estimate_cost(cost, args, kwargs),
                                    timeout=0,
                                    fail_if_busy=fail_if_busy,
                                )
                            )
                    admitted = True
                    if await _client_gone(http_request):
                        logger.info("[LIMITER] client disconnected while queued; skipping the request")
                        # Nobody reads this; 499 is the conventional "client closed request".
                        return JSONResponse(status_code=499, content={"error": "Client closed the request"})
                    return await func(*args, **kwargs)
            except TimeoutError as exc:
                if admitted:
                    raise
                logger.warning("[LIMITER] Timeout waiting %.0fs for a request slot", timeout)
                raise SlotTimeout("Request timed out waiting for a slot: the server is at capacity") from exc
            except Exception as exc:
                # Only for an OOM that escaped the handler; everything else propagates
                # untouched, including the fatal CUDA states resilience.py restarts on.
                if recover_from_oom(exc):
                    raise RecoverableOutOfMemory() from exc
                raise

        if own_request_param is None:
            # Through ``__dict__`` because ``wraps`` types the wrapper without the attribute;
            # ``inspect.signature`` (and so FastAPI) reads it from there all the same.
            wrapper.__dict__["__signature__"] = _signature_with_http_request(func)
        return wrapper

    return decorator


class Model:
    _instance: LoadedModel

    @classmethod
    def get_instance(cls) -> LoadedModel:
        if cls._instance is None:
            raise ValueError("Model not initialized")
        return cls._instance

    @classmethod
    def set_instance(cls, model: LoadedModel) -> None:
        cls._instance = model


STR_TO_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
