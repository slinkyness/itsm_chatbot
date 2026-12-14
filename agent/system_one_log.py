"""
agent/system_one_log.py
─────────────────────────
Append-only JSONL log of SystemOneEvents: same plain-file pattern as
agent/timing_log.py (see agent/feedback_log.py's docstring for the fuller
rationale), applied to the answers agent/system_one.py::system_one_evaluate
records in observation mode.

One JSON object per line, newline-terminated, never rewritten or rotated.
append_system_one_event/read_system_one_events are async and off-load the
blocking file I/O via asyncio.to_thread, since every caller is an async
graph node.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from agent import settings
from src.config.app import cfg
from src.schema.system_one import SystemOneEvent

_LOG_PATH = Path(cfg.system_one.log_path) if cfg.system_one.log_path else settings.SYSTEM_ONE_LOG_DEFAULT
# enrichment_node records one event per article concurrently, each from its own
# worker thread: the lock keeps every line whole.
_WRITE_LOCK = threading.Lock()


def _append_sync(event: SystemOneEvent, path: Path | None = None) -> None:
    path = path if path is not None else _LOG_PATH
    line = event.model_dump_json() + "\n"
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def _read_sync(path: Path | None = None) -> list[SystemOneEvent]:
    path = path if path is not None else _LOG_PATH
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [SystemOneEvent.model_validate_json(line) for line in f if line.strip()]


async def append_system_one_event(event: SystemOneEvent, path: Path | None = None) -> None:
    """Append one event as a JSON line to `path` (default: the configured System One log), in
    a worker thread so the event loop is not blocked."""
    await asyncio.to_thread(_append_sync, event, path)


async def read_system_one_events(path: Path | None = None) -> list[SystemOneEvent]:
    """Every event in the log, in file order ([] when the file does not exist)."""
    return await asyncio.to_thread(_read_sync, path)
