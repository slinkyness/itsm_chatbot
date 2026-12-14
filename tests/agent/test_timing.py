"""
tests/agent/test_timing.py
─────────────────────────────
Unit tests for agent/timing.py's time_node wrapper and agent/timing_log.py's
JSONL round-trip, used by the latency benchmarks.

append_timing_event/read_timing_events are async (agent-graph audit finding:
previously synchronous, blocking every node's caller event loop on every
call): pyproject.toml's asyncio_mode="auto" runs async test functions
without per-test decorators. time_node's sync-node path cannot await
anything, so it logs via agent/timing_log.py's private _append_sync helper
directly instead of the async public function, see agent/timing.py's own
module docstring. Tests below monkeypatch whichever of the two the node's
own sync/async-ness actually goes through.
"""

import asyncio
from datetime import datetime, timezone

import agent.timing as timing
from agent.timing import time_node
from agent.timing_log import append_timing_event, read_timing_events
from src.schema.timing import TimingEvent
from tests.conftest import checked


def test_time_node_wraps_sync_node_and_logs_duration(monkeypatch):
    violations: list[str] = []
    logged = []
    monkeypatch.setattr(timing, "_append_sync", lambda event: logged.append(event))

    def _sync_node(state):
        return {"ok": True}

    wrapped = time_node("clarification", _sync_node)
    result = wrapped({"session_id": "sess-1"})

    with checked(violations, "wrapper_return_wrapped_node_result"):
        if not (result == {"ok": True}):
            violations.append("wrapper_return_wrapped_node_result: the wrapper must return the wrapped node's result unchanged")
    with checked(violations, "time_node_log_exactly_one_timingevent"):
        if not (len(logged) == 1):
            violations.append(f"time_node_log_exactly_one_timingevent: time_node must log exactly one TimingEvent per call, got {len(logged)}")
    with checked(violations, "logged_event_node_name_match_wrapped"):
        if not (logged[0].node == "clarification"):
            violations.append("logged_event_node_name_match_wrapped: the logged event's node name must match the wrapped node's label")
    with checked(violations, "logged_event_carry_session_id_from_state"):
        if not (logged[0].session_id == "sess-1"):
            violations.append("logged_event_carry_session_id_from_state: the logged event must carry the session_id from state")
    with checked(violations, "duration_ms_non_negative_measured"):
        if not (logged[0].duration_ms >= 0):
            violations.append("duration_ms_non_negative_measured: duration_ms must be a non-negative measured duration")

    if violations:
        raise AssertionError(
            f"Validation def time_node_wraps_sync_node_and_logs_duration failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_time_node_wraps_async_node_and_logs_duration(monkeypatch):
    violations: list[str] = []
    logged = []

    async def _spy(event):
        logged.append(event)

    monkeypatch.setattr(timing, "append_timing_event", _spy)

    async def _async_node(state):
        return {"ok": True}

    wrapped = time_node("enrichment", _async_node)
    result = await wrapped({"session_id": "sess-2"})

    with checked(violations, "wrapper_return_wrapped_node_result"):
        if not (result == {"ok": True}):
            violations.append("wrapper_return_wrapped_node_result: the wrapper must return the wrapped node's result unchanged")
    with checked(violations, "time_node_log_exactly_one_timingevent"):
        if not (len(logged) == 1):
            violations.append(f"time_node_log_exactly_one_timingevent: time_node must log exactly one TimingEvent per call, got {len(logged)}")
    with checked(violations, "logged_event_node_name_match_wrapped"):
        if not (logged[0].node == "enrichment"):
            violations.append("logged_event_node_name_match_wrapped: the logged event's node name must match the wrapped node's label")
    with checked(violations, "logged_event_carry_session_id_from_state"):
        if not (logged[0].session_id == "sess-2"):
            violations.append("logged_event_carry_session_id_from_state: the logged event must carry the session_id from state")

    if violations:
        raise AssertionError(
            f"Validation def time_node_wraps_async_node_and_logs_duration failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_time_node_logs_even_when_node_raises(monkeypatch):
    logged = []
    monkeypatch.setattr(timing, "_append_sync", lambda event: logged.append(event))

    def _raising_node(state):
        raise ValueError("boom")

    wrapped = time_node("dispatch", _raising_node)
    try:
        wrapped({})
    except ValueError:
        pass

    assert len(logged) == 1, "a node that raises must still be timed (finally block)"


def test_time_node_preserves_sync_and_async_calling_convention():
    violations: list[str] = []

    def _sync_node(state):
        return {}

    async def _async_node(state):
        return {}

    with checked(violations, "sync_node_stays_sync"):
        wrapped_sync = time_node("a", _sync_node)
        if asyncio.iscoroutinefunction(wrapped_sync):
            violations.append(
                "sync_node_stays_sync: a sync node wrapped must stay callable synchronously — "
                "LangGraph mixes sync/async nodes and must not see a sync node silently "
                f"become async, got a coroutine function for wrapped_sync"
            )

    with checked(violations, "async_node_stays_async"):
        wrapped_async = time_node("b", _async_node)
        if not asyncio.iscoroutinefunction(wrapped_async):
            violations.append(
                "async_node_stays_async: an async node wrapped must stay awaitable, got a "
                "plain (non-coroutine) function for wrapped_async"
            )

    if violations:
        raise AssertionError(
            f"Validation def time_node failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


async def test_append_and_read_round_trip(tmp_path):
    violations: list[str] = []
    path = tmp_path / "timing.jsonl"
    event = TimingEvent(
        node="draft", duration_ms=12.3, timestamp=datetime.now(timezone.utc), session_id="s1"
    )
    await append_timing_event(event, path=path)

    read_back = await read_timing_events(path=path)
    with checked(violations, "expected_exactly_one_round_tripped_event"):
        if not (len(read_back) == 1):
            violations.append(f"expected_exactly_one_round_tripped_event: expected exactly one round-tripped event, got {len(read_back)}")
    with checked(violations, "round_tripped_event_node_survive_jsonl"):
        if not (read_back[0].node == "draft"):
            violations.append("round_tripped_event_node_survive_jsonl: the round-tripped event's node must survive the JSONL write/read")
    with checked(violations, "round_tripped_event_duration_ms_survive"):
        if not (read_back[0].duration_ms == 12.3):
            violations.append("round_tripped_event_duration_ms_survive: the round-tripped event's duration_ms must survive the JSONL write/read")
    with checked(violations, "round_tripped_event_session_id_survive"):
        if not (read_back[0].session_id == "s1"):
            violations.append("round_tripped_event_session_id_survive: the round-tripped event's session_id must survive the JSONL write/read")

    if violations:
        raise AssertionError(
            f"Validation def append_and_read_round_trip failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_read_missing_file_returns_empty_list(tmp_path):
    result = await read_timing_events(path=tmp_path / "nonexistent.jsonl")
    assert result == [], "a missing log file must read back as an empty list, not raise"
