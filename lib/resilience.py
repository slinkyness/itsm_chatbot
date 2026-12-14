"""
lib/resilience.py
────────────────────
Retry + circuit-breaker primitives shared by lib/llm_client.py,
lib/knowledge_client.py, lib/external_rag_client.py: the three clients
whose failures agent/nodes.py already catches and falls back from, but which
previously had no bound on repeatedly re-attempting a backend that's already
down (every failed turn paid the full httpx timeout again, on every turn,
forever) and no retry for a single transient blip.

lib/tickets_client.py (dispatch) is deliberately NOT wrapped here: retrying
create_incident risks creating a duplicate ticket, which is exactly the bug
class agent/ticket_nodes.py::dispatch_node's _worknote_failed handling exists to
avoid (see that node's own docstring: "create_incident failing still raises
- no ticket exists, nothing to lose").
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Awaitable, Callable, TypeVar

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

_T = TypeVar("_T")

_RETRYABLE_TRANSPORT_EXCEPTIONS = (httpx.ConnectError, httpx.TimeoutException)


def _is_retryable(exc: BaseException) -> bool:
    """Retry on connection/timeout failures, and on a 5xx HTTPStatusError
    (the backend was reachable but errored), never on a 4xx, which a retry
    cannot fix, and never on anything else (e.g. a validation error)."""
    if isinstance(exc, _RETRYABLE_TRANSPORT_EXCEPTIONS):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return False


def with_retry(fn: Callable[..., Awaitable[_T]]) -> Callable[..., Awaitable[_T]]:
    """One retry (two attempts total), short exponential backoff, reraising
    the original exception type, so callers' existing
    `except (httpx.HTTPStatusError, httpx.ConnectError, httpx.TimeoutException)`
    blocks (agent/nodes.py) need no change. tenacity's retry() natively
    supports async callables."""
    return retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=0.25, max=2),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )(fn)


class _State(Enum):
    """The circuit breaker's three states (see CircuitBreaker)."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpen(Exception):
    """Raised instead of attempting a call while the breaker is open: the
    caller's existing except (httpx.HTTPStatusError, httpx.ConnectError,
    httpx.TimeoutException) blocks do NOT catch this by default; callers
    that want open-breaker to degrade the same way a timeout does should
    add it to their except tuple."""


class CircuitBreaker:
    """closed -> open after `max_failures` consecutive failures -> (once
    `cooldown_seconds` has elapsed) half_open -> one trial call: success
    closes and resets the failure count, failure reopens and restarts the
    cooldown clock.

    Plain (non-locked) state: each wrapped client is a process-lifetime
    singleton (agent/tools.py, agent/settings.py), called
    from one graph invocation's I/O at a time: no concurrent callers to
    race against, matching the existing singleton-client pattern.
    """

    def __init__(self, max_failures: int = 5, cooldown_seconds: float = 30.0) -> None:
        self._max_failures = max_failures
        self._cooldown_seconds = cooldown_seconds
        self._state = _State.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        """The current state: "closed", "open" or "half_open"."""
        return self._state.value

    def _cooldown_elapsed(self) -> bool:
        return self._opened_at is not None and (
            time.monotonic() - self._opened_at
        ) >= self._cooldown_seconds

    async def call(self, fn: Callable[[], Awaitable[_T]]) -> _T:
        """Run `fn` (a zero-argument coroutine function) through the breaker and return its result.
        While the circuit is open and the cooldown has not elapsed, raises CircuitBreakerOpen
        without
        calling `fn`; after the cooldown, calls go through again as trials (half-open). A success
        closes the circuit and resets the failure count; an exception is counted and re-raised, and
        it
        opens the circuit when it was a trial call or the count reaches the failure threshold."""
        if self._state == _State.OPEN:
            if not self._cooldown_elapsed():
                raise CircuitBreakerOpen(
                    f"circuit open after {self._failure_count} consecutive failures "
                    f"— cooling down for {self._cooldown_seconds}s"
                )
            self._state = _State.HALF_OPEN

        try:
            result = await fn()
        except Exception:
            self._failure_count += 1
            if self._state == _State.HALF_OPEN or self._failure_count >= self._max_failures:
                self._state = _State.OPEN
                self._opened_at = time.monotonic()
            raise
        else:
            self._state = _State.CLOSED
            self._failure_count = 0
            self._opened_at = None
            return result
