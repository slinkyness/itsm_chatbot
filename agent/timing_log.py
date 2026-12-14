"""
agent/timing_log.py
─────────────────────
Append-only JSONL latency log: same plain-file pattern as
agent/feedback_log.py (see that module's docstring for the fuller
rationale), applied to per-node timing instead of prediction-outcome
feedback. Populated by agent/timing.py's time_node wrapper, applied to every
node in agent/graph.py::build_graph().

One JSON object per line, newline-terminated, never rewritten or rotated,
a fresh file per deployment / log rotation is an ops-level decision, not
something this module manages.

append_timing_event/read_timing_events are async, off-loading the blocking
file I/O via asyncio.to_thread: this was a plain synchronous function
before, called on EVERY node execution (all nodes in agent/graph.py, every
turn) via time_node's async wrapper without being awaited, blocking that
wrapper's caller event loop for the duration of each write (agent-graph
audit finding, same bug class agent/feedback_log.py had). The private sync
helpers below (_append_sync/_read_sync) stay available for agent/timing.py's
sync-node wrapper path, which cannot await anything -- see that module for
why the sync/async split still needs two call paths.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agent import settings
from src.config.app import cfg
from src.schema.timing import TimingEvent

_LOG_PATH = Path(cfg.timing.log_path) if cfg.timing.log_path else settings.TIMING_LOG_DEFAULT


def _append_sync(event: TimingEvent, path: Path | None = None) -> None:
    path = path if path is not None else _LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(event.model_dump_json() + "\n")


def _read_sync(path: Path | None = None) -> list[TimingEvent]:
    path = path if path is not None else _LOG_PATH
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [TimingEvent.model_validate_json(line) for line in f if line.strip()]


async def append_timing_event(event: TimingEvent, path: Path | None = None) -> None:
    """Append one event as a JSON line to `path` (default: the configured timing log), in a
    worker thread so the event loop is not blocked."""
    await asyncio.to_thread(_append_sync, event, path)


async def read_timing_events(path: Path | None = None) -> list[TimingEvent]:
    """Every event in the log, in file order ([] when the file does not exist)."""
    return await asyncio.to_thread(_read_sync, path)
