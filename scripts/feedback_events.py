"""
scripts/feedback_events.py
──────────────────────────
Offline jobs that write FeedbackEvents (agent/feedback_log.py) outside any live conversation, part of
the agent's feedback loop. Run periodically (e.g. a daily cron):

  reconcile   diffs dispatch_succeeded snapshots against the ITSM system's current ticket state and
              logs routing_corrected events where they diverge. Routing correctness ("was the
              predicted category / assignment_group right") is usually only knowable after a human
              has looked at the ticket in the ITSM system, which this codebase has no hook for
              observing synchronously.
  sweep       scans checkpointed sessions where self-help was offered
              (agent/nodes.py::self_help_present_node) but never resolved, and no further activity
              arrived within an inactivity window, and logs session_abandoned events for each. The
              graph only runs when invoked, so it cannot notice a session has gone quiet itself.

Run:
    python -m scripts.feedback_events reconcile
    python -m scripts.feedback_events sweep

Deployment note for `sweep`: it reads whatever checkpointer src/config/app.py's
cfg.checkpointer.kind resolves to. A fresh MemorySaver (the "memory" default) starts empty and
disconnected from a running server's own in-process singleton, so the sweep only finds anything real
once checkpointer.kind is "sqlite" or "postgres", see agent/checkpointer.py.
"""

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from langgraph.checkpoint.base import CheckpointTuple

from agent.checkpointer import build_checkpointer
from agent.feedback_log import append_feedback_event, read_feedback_events
from lib.tickets_client import TicketsClient
from src.config.app import cfg
from src.schema.feedback import FeedbackEvent

# How long to wait with no self-help resolution before considering a session
# abandoned - a placeholder value, not tuned against real usage data yet
# (the feedback-loop spec explicitly leaves this open).
_INACTIVITY_WINDOW = timedelta(minutes=30)

_RESOLVED_KEYWORDS = ("thanks", "thank you", "solved", "fixed", "resolved", "worked")
_UNRESOLVED_KEYWORDS = ("still", "not working", "doesn't help", "didn't work", "not resolved")


# ── reconcile ────────────────────────────────────────────────────────────────


async def reconcile(
    client: TicketsClient | None = None, feedback_log_path: Path | None = None
) -> list[FeedbackEvent]:
    """Returns the list of newly-detected routing_corrected events (also
    appended to the log as a side effect).

    Accepts an optional pre-built TicketsClient so tests can inject one wired
    to a fixture ITSM backend (see tests/agent/conftest.py::tickets_client_asgi)
    without this function needing to know anything about ASGI transports
    itself. feedback_log_path similarly lets tests point at a tmp_path file,
    agent/feedback_log.py's functions default to a module-level path resolved
    once at import time (an early-bound default), so monkeypatching it after
    the fact wouldn't affect calls that don't pass path= explicitly."""
    log_kwargs = {"path": feedback_log_path} if feedback_log_path else {}
    events = await read_feedback_events(**log_kwargs)
    baselines = [e for e in events if e.event_type == "dispatch_succeeded"]
    already_corrected_tickets = {
        e.itsm_ticket_id for e in events if e.event_type == "routing_corrected"
    }

    owns_client = client is None
    client = client or TicketsClient(cfg.tickets)
    corrections: list[FeedbackEvent] = []
    try:
        for baseline in baselines:
            if not baseline.itsm_ticket_id or baseline.itsm_ticket_id in already_corrected_tickets:
                continue

            try:
                record = (
                    await client.get_incident(
                        partner_id=cfg.tickets.partner_id, incident_id=baseline.itsm_ticket_id
                    )
                )["data"]
            except httpx.HTTPStatusError:
                continue  # ticket unreachable/deleted - skip, don't crash the whole batch

            original_type = next(
                (p.label for h, p in baseline.original_predictions.items() if h == "type"), None
            )
            original_queue = next(
                (p.label for h, p in baseline.original_predictions.items() if h == "queue"), None
            )
            current_category = record.get("category")
            current_group = record.get("assignment_group")

            corrected: dict[str, str] = {}
            if original_type and current_category and original_type != current_category:
                corrected["type"] = current_category
            if original_queue and current_group and original_queue != current_group:
                corrected["queue"] = current_group

            if corrected:
                event = FeedbackEvent(
                    session_id=baseline.session_id,
                    timestamp=datetime.now(timezone.utc),
                    event_type="routing_corrected",
                    original_predictions=baseline.original_predictions,
                    corrected_labels=corrected,
                    itsm_ticket_id=baseline.itsm_ticket_id,
                    correlation_id=baseline.correlation_id,
                )
                await append_feedback_event(event, **log_kwargs)
                corrections.append(event)
    finally:
        if owns_client:
            await client.aclose()
    return corrections


# ── sweep ────────────────────────────────────────────────────────────────────


def _heuristic_signal(text: str) -> str | None:
    """A small fixed keyword check, never a real sentiment model, by the
    feedback-loop spec's explicit scope boundary: running a real sentiment classifier reliably enough to trust
    is a separate, larger piece of work. Stored as its own field
    (src/schema/feedback.py::FeedbackEvent.heuristic_signal), never merged into
    event_type, so a reader can always tell a keyword guess apart from an
    actual user confirmation (self_help_resolved/self_help_declined)."""
    if not text:
        return None
    lowered = text.lower()
    if any(kw in lowered for kw in _UNRESOLVED_KEYWORDS):
        return "likely_unresolved"
    if any(kw in lowered for kw in _RESOLVED_KEYWORDS):
        return "likely_resolved"
    return None


def _last_user_message(chat_log: list | None) -> str | None:
    """Best-effort: chat_log only grows via clarification_node, which isn't
    reached again while a session is parked at self_help_review, so in
    practice this is usually the same message that triggered the self-help
    offer: still useful (shows what the user said right before going
    quiet), even though it isn't necessarily a message sent strictly after
    the offer."""
    for turn in reversed(chat_log or []):
        speaker = turn.speaker if hasattr(turn, "speaker") else turn.get("speaker")
        if speaker == "user":
            return turn.message if hasattr(turn, "message") else turn.get("message")
    return None


async def sweep(
    checkpointer=None,
    feedback_log_path: Path | None = None,
    *,
    inactivity_window: timedelta = _INACTIVITY_WINDOW,
    now: datetime | None = None,
) -> list[FeedbackEvent]:
    """Returns the list of newly-detected session_abandoned events (also
    appended to the log as a side effect).

    Accepts an optional pre-built checkpointer so tests can inject one that
    shares state with a compiled test graph (see
    tests/scripts/test_feedback_events.py) without this function needing to
    know anything about backend selection itself. feedback_log_path
    similarly lets tests point at a tmp_path file (see reconcile). `now` lets
    tests control the inactivity-window comparison deterministically."""
    log_kwargs = {"path": feedback_log_path} if feedback_log_path else {}
    now = now or datetime.now(timezone.utc)

    events = await read_feedback_events(**log_kwargs)
    already_swept = {e.session_id for e in events if e.event_type == "session_abandoned"}

    checkpointer = checkpointer or build_checkpointer()

    # Group checkpoints by thread_id, keeping only the latest per thread,
    # alist(None) yields every thread's checkpoints newest-first, one
    # thread's checkpoints fully before the next thread's.
    latest_by_thread: dict[str, CheckpointTuple] = {}
    async for item in checkpointer.alist(None):
        thread_id = item.config["configurable"]["thread_id"]
        if thread_id not in latest_by_thread:
            latest_by_thread[thread_id] = item

    abandoned: list[FeedbackEvent] = []
    for thread_id, item in latest_by_thread.items():
        if thread_id in already_swept:
            continue

        values = item.checkpoint.get("channel_values", {})
        if not values.get("self_help_offered") or values.get("self_help_resolved") is not None:
            continue  # never offered, or already resolved/declined by the user

        last_ts_str = item.checkpoint.get("ts")
        if not last_ts_str:
            continue
        last_ts = datetime.fromisoformat(last_ts_str)
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)
        if now - last_ts < inactivity_window:
            continue  # still within the grace period - may yet respond

        last_message = _last_user_message(values.get("chat_log"))
        event = FeedbackEvent(
            session_id=thread_id,
            timestamp=now,
            event_type="session_abandoned",
            original_predictions=values.get("predictions") or {},
            turn_count_at_offer=values.get("self_help_offered_at_turn"),
            last_message_text=last_message,
            heuristic_signal=_heuristic_signal(last_message or ""),
        )
        await append_feedback_event(event, **log_kwargs)
        abandoned.append(event)

    return abandoned


def main(argv: list[str] | None = None) -> None:
    """Runs one job and prints how many events it logged."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=("reconcile", "sweep"))
    args = parser.parse_args(argv)
    if args.job == "reconcile":
        found = asyncio.run(reconcile())
        print(f"Found {len(found)} routing correction(s).")
    else:
        found = asyncio.run(sweep())
        print(f"Found {len(found)} abandoned session(s).")


if __name__ == "__main__":
    main()
