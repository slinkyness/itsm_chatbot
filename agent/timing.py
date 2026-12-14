"""
agent/timing.py
──────────────────
Per-node latency instrumentation for the compiled graph. time_node wraps a node
callable (sync or async) so agent/graph.py::build_graph() can apply it
uniformly to all nine nodes without agent/nodes.py needing to know
instrumentation exists at all.

Sync/async logging split (agent-graph audit finding): agent/timing_log.py's
append_timing_event is async (off-loads its blocking file write via
asyncio.to_thread rather than blocking the caller's event loop on every node
call). The async wrapper below awaits it directly. The sync wrapper cannot
await anything, so it calls agent/timing_log.py's private _append_sync
helper directly instead -- the same file-backend write, just invoked
synchronously, preserving time_node's existing guarantee (see
test_time_node_preserves_sync_and_async_calling_convention in
tests/agent/test_timing.py) that wrapping a sync node never turns it async.
"""

from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Callable, Optional

from agent.state import AgentState
from agent.timing_log import _append_sync, append_timing_event
from src.schema.timing import TimingEvent

# Per-request node path, for agent/chat.py's turn-level TimingEvent (the KPI
# harness's end-to-end HTTP latency). A ContextVar, not a
# module global list: FastAPI/uvicorn runs each request in its own asyncio
# task, and a ContextVar's value is task-local (copied at task creation, not
# shared) - this is what keeps concurrent requests' node paths from
# interleaving into one shared list. None (the default, outside any
# agent/chat.py request) means "don't bother recording" - time_node's
# wrappers skip the append entirely in that case, so nothing here changes
# behavior for scripts/chat_repl.py or the KPI harness, neither of which
# sets this.
current_node_path: ContextVar[Optional[list[str]]] = ContextVar("current_node_path", default=None)


def time_node(name: str, fn: Callable) -> Callable:
    """Wraps a node callable, logging one TimingEvent per call. Preserves
    the wrapped callable's sync/async-ness: agent/graph.py mixes sync and
    async nodes today (LangGraph runs both fine via ainvoke()), so the
    wrapper must not silently turn a sync node into an async one or vice
    versa."""
    if asyncio.iscoroutinefunction(fn):

        async def _async_wrapper(state: AgentState) -> dict:
            start = time.perf_counter()
            try:
                return await fn(state)
            finally:
                _record_node_path(name)
                await append_timing_event(_event(name, state, start))

        return _async_wrapper

    def _sync_wrapper(state: AgentState) -> dict:
        start = time.perf_counter()
        try:
            return fn(state)
        finally:
            _record_node_path(name)
            _append_sync(_event(name, state, start))

    return _sync_wrapper


def _record_node_path(name: str) -> None:
    path = current_node_path.get()
    if path is not None:
        path.append(name)


def _event(name: str, state: AgentState, start: float) -> TimingEvent:
    duration_ms = (time.perf_counter() - start) * 1000
    return TimingEvent(
        node=name,
        session_id=state.get("session_id"),
        duration_ms=duration_ms,
        timestamp=datetime.now(timezone.utc),
    )
