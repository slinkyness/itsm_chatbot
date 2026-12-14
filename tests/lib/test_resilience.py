"""
tests/lib/test_resilience.py
────────────────────────────────
Unit tests for lib/resilience.py::CircuitBreaker and with_retry -- the
retry/circuit-breaker primitives applied to LLMClient/KnowledgeClient/
ExternalRagClient (never TicketsClient/dispatch, see that module's own
docstring). Fail-complete style (tests/conftest.py::checked) throughout.
"""

import httpx
import pytest

import lib.resilience as resilience
from lib.resilience import CircuitBreaker, CircuitBreakerOpen, with_retry
from tests.conftest import checked


class _FakeClock:
    """Deterministic stand-in for time.monotonic() -- CircuitBreaker's
    cooldown logic is entirely a function of elapsed monotonic time, so
    tests advance this by hand rather than sleeping for real."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def fake_clock(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(resilience.time, "monotonic", clock)
    return clock


async def test_circuit_breaker_opens_after_max_failures(fake_clock):
    breaker = CircuitBreaker(max_failures=3, cooldown_seconds=10.0)
    violations: list[str] = []

    async def _fail():
        raise RuntimeError("boom")

    with checked(violations, "stays_closed_below_threshold"):
        for _ in range(2):
            try:
                await breaker.call(_fail)
            except RuntimeError:
                pass
        if breaker.state != "closed":
            violations.append(f"stays_closed_below_threshold: expected 'closed' after 2 failures, got {breaker.state!r}")

    with checked(violations, "opens_at_exactly_max_failures"):
        try:
            await breaker.call(_fail)
        except RuntimeError:
            pass
        if breaker.state != "open":
            violations.append(f"opens_at_exactly_max_failures: expected 'open' after 3rd failure, got {breaker.state!r}")

    with checked(violations, "open_state_short_circuits_without_calling_fn"):
        calls = {"count": 0}

        async def _counted():
            calls["count"] += 1
            raise RuntimeError("should never run")

        try:
            await breaker.call(_counted)
            violations.append("open_state_short_circuits_without_calling_fn: expected CircuitBreakerOpen to be raised")
        except CircuitBreakerOpen:
            pass
        if calls["count"] != 0:
            violations.append(f"open_state_short_circuits_without_calling_fn: wrapped fn must not be called while open, called {calls['count']} time(s)")

    if violations:
        raise AssertionError(
            f"Validation def CircuitBreaker (open transition) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_circuit_breaker_half_open_transitions(fake_clock):
    breaker = CircuitBreaker(max_failures=1, cooldown_seconds=10.0)
    violations: list[str] = []

    async def _fail():
        raise RuntimeError("boom")

    async def _succeed():
        return "ok"

    # Force open.
    try:
        await breaker.call(_fail)
    except RuntimeError:
        pass

    with checked(violations, "still_open_before_cooldown_elapses"):
        fake_clock.now += 5.0  # < cooldown_seconds
        try:
            await breaker.call(_succeed)
            violations.append("still_open_before_cooldown_elapses: expected CircuitBreakerOpen before cooldown elapses")
        except CircuitBreakerOpen:
            pass

    with checked(violations, "half_open_success_closes_and_resets"):
        fake_clock.now += 10.0  # now past cooldown_seconds total
        result = await breaker.call(_succeed)
        if result != "ok":
            violations.append(f"half_open_success_closes_and_resets: expected 'ok', got {result!r}")
        if breaker.state != "closed":
            violations.append(f"half_open_success_closes_and_resets: expected 'closed' after a successful probe, got {breaker.state!r}")

    with checked(violations, "half_open_failure_reopens_and_restarts_cooldown"):
        # Drive back to open, then let cooldown elapse for a half-open probe
        # that fails -- must reopen (not stay half-open, not close).
        breaker2 = CircuitBreaker(max_failures=1, cooldown_seconds=10.0)
        try:
            await breaker2.call(_fail)
        except RuntimeError:
            pass
        fake_clock.now += 10.0
        try:
            await breaker2.call(_fail)
        except RuntimeError:
            pass
        if breaker2.state != "open":
            violations.append(f"half_open_failure_reopens_and_restarts_cooldown: expected 'open', got {breaker2.state!r}")
        # cooldown must have restarted from THIS failure, not the original one
        try:
            await breaker2.call(_succeed)
            violations.append("half_open_failure_reopens_and_restarts_cooldown: cooldown must have restarted, expected still-open immediately after reopening")
        except CircuitBreakerOpen:
            pass

    if violations:
        raise AssertionError(
            f"Validation def CircuitBreaker (half-open transitions) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_with_retry_retries_transient_failures_but_not_client_errors():
    violations: list[str] = []

    with checked(violations, "retries_connect_error_and_succeeds_on_second_attempt"):
        attempts = {"count": 0}

        @with_retry
        async def _flaky():
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise httpx.ConnectError("connection refused (test)")
            return "ok"

        result = await _flaky()
        if result != "ok":
            violations.append(f"retries_connect_error_and_succeeds_on_second_attempt: expected 'ok', got {result!r}")
        if attempts["count"] != 2:
            violations.append(f"retries_connect_error_and_succeeds_on_second_attempt: expected 2 attempts, got {attempts['count']}")

    with checked(violations, "does_not_retry_4xx_http_status_error"):
        attempts = {"count": 0}

        @with_retry
        async def _client_error():
            attempts["count"] += 1
            response = httpx.Response(404, request=httpx.Request("GET", "http://test"))
            raise httpx.HTTPStatusError("not found", request=response.request, response=response)

        try:
            await _client_error()
            violations.append("does_not_retry_4xx_http_status_error: expected HTTPStatusError to propagate")
        except httpx.HTTPStatusError:
            pass
        if attempts["count"] != 1:
            violations.append(f"does_not_retry_4xx_http_status_error: a 4xx must not be retried, got {attempts['count']} attempt(s)")

    with checked(violations, "retries_5xx_http_status_error"):
        attempts = {"count": 0}

        @with_retry
        async def _server_error_then_ok():
            attempts["count"] += 1
            if attempts["count"] == 1:
                response = httpx.Response(500, request=httpx.Request("GET", "http://test"))
                raise httpx.HTTPStatusError("server error", request=response.request, response=response)
            return "ok"

        result = await _server_error_then_ok()
        if result != "ok" or attempts["count"] != 2:
            violations.append(f"retries_5xx_http_status_error: expected retry-then-succeed, got result={result!r} attempts={attempts['count']}")

    if violations:
        raise AssertionError(
            f"Validation def with_retry failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
