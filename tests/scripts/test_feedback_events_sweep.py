"""tests/scripts/test_feedback_events_sweep.py
──────────────────────────────────────────
Tests for scripts/feedback_events.py `sweep`: the offline self-help
abandonment sweep (the agent MVP roadmap's feedback-loop item).
Drives a real compiled graph to the "self-help offered, never resolved"
state via a shared in-memory checkpointer (works for testability even
though real deployments would use sqlite/postgres, see
scripts/feedback_events.py's own module docstring).
"""

from datetime import datetime, timedelta, timezone

from langgraph.checkpoint.memory import MemorySaver

from agent.checkpointer import state_serde
from agent.feedback_log import read_feedback_events
from agent.graph import INTERRUPT_BEFORE, build_graph
from scripts.feedback_events import sweep
from src.schema.app import ConversationTurn
from tests.agent._shared import HIGH_CONFIDENCE, LONG_MESSAGE
from tests.conftest import checked


# ── abandonment sweep ─────────────────────────────────────────────────────────────────────────


def _turn(message: str) -> ConversationTurn:
    return ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message
    )


async def _offer_self_help(checkpointer, thread_id, patched_predict_ticket_fixed, patched_knowledge_and_tickets):
    graph = build_graph().compile(
        checkpointer=checkpointer, interrupt_before=INTERRUPT_BEFORE
    )
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    config = {"configurable": {"thread_id": thread_id}}
    await graph.ainvoke({"chat_log": [_turn(LONG_MESSAGE)], "session_id": thread_id}, config)
    state = await graph.aget_state(config)
    assert state.next == ("self_help_review",), "expected the conversation to reach a pending self-help offer"
    return graph


async def test_sweep_detects_abandoned_session(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets, tmp_path
):
    violations: list[str] = []
    checkpointer = MemorySaver(serde=state_serde())
    await _offer_self_help(checkpointer, "abandon-1", patched_predict_ticket_fixed, patched_knowledge_and_tickets)

    log_path = tmp_path / "events.jsonl"
    future = datetime.now(timezone.utc) + timedelta(hours=1)

    found = await sweep(checkpointer=checkpointer, feedback_log_path=log_path, now=future)

    with checked(violations, "one_session_paused_at_self_help_offer"):
        if not (len(found) == 1):
            violations.append(f"one_session_paused_at_self_help_offer: one session paused at a self-help offer past the timeout must be found, got {found!r}")
    with checked(violations, "abandoned_session_reported"):
        if not (found[0].session_id == "abandon-1"):
            violations.append(f"abandoned_session_reported: the abandoned session must be reported, got {found[0].session_id!r}")
    with checked(violations, "sweep_report_session_abandoned_event"):
        if not (found[0].event_type == "session_abandoned"):
            violations.append(f"sweep_report_session_abandoned_event: the sweep must report a session_abandoned event, got {found[0].event_type!r}")
    with checked(violations, "turn_at_which_self_help_was_offered"):
        if not (found[0].turn_count_at_offer == 1):
            violations.append(f"turn_at_which_self_help_was_offered: the turn at which self-help was offered must be recorded, got {found[0].turn_count_at_offer!r}")
    logged = await read_feedback_events(path=log_path)
    with checked(violations, "abandonment_written_feedback_log"):
        if not (any(e.event_type == "session_abandoned" for e in logged)):
            violations.append(f"abandonment_written_feedback_log: the abandonment must be written to the feedback log, got {[e.event_type for e in logged]!r}")

    if violations:
        raise AssertionError(
            f"Validation def sweep_detects_abandoned_session failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_sweep_skips_sessions_within_inactivity_window(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets, tmp_path
):
    checkpointer = MemorySaver(serde=state_serde())
    await _offer_self_help(checkpointer, "abandon-2", patched_predict_ticket_fixed, patched_knowledge_and_tickets)

    log_path = tmp_path / "events.jsonl"
    soon = datetime.now(timezone.utc) + timedelta(minutes=1)

    found = await sweep(checkpointer=checkpointer, feedback_log_path=log_path, now=soon)

    assert found == [], "a session still within the inactivity window must not be flagged yet"


async def test_sweep_skips_resolved_sessions(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets, tmp_path
):
    checkpointer = MemorySaver(serde=state_serde())
    graph = await _offer_self_help(
        checkpointer, "abandon-3", patched_predict_ticket_fixed, patched_knowledge_and_tickets
    )
    config = {"configurable": {"thread_id": "abandon-3"}}
    await graph.aupdate_state(config, {"self_help_resolved": True})
    await graph.ainvoke(None, config)

    log_path = tmp_path / "events.jsonl"
    future = datetime.now(timezone.utc) + timedelta(hours=1)

    found = await sweep(checkpointer=checkpointer, feedback_log_path=log_path, now=future)

    assert found == [], "a session the user actually resolved must never be flagged as abandoned"


async def test_sweep_is_idempotent(patched_predict_ticket_fixed, patched_knowledge_and_tickets, tmp_path):
    checkpointer = MemorySaver(serde=state_serde())
    await _offer_self_help(checkpointer, "abandon-4", patched_predict_ticket_fixed, patched_knowledge_and_tickets)

    log_path = tmp_path / "events.jsonl"
    future = datetime.now(timezone.utc) + timedelta(hours=1)
    violations: list[str] = []

    with checked(violations, "first_pass_detects_the_session"):
        first_pass = await sweep(checkpointer=checkpointer, feedback_log_path=log_path, now=future)
        if len(first_pass) != 1:
            violations.append(f"first_pass_detects_the_session: expected 1 finding, got {len(first_pass)}")

    with checked(violations, "second_pass_does_not_reflag"):
        second_pass = await sweep(checkpointer=checkpointer, feedback_log_path=log_path, now=future)
        if second_pass != []:
            violations.append(
                f"second_pass_does_not_reflag: a session already logged as session_abandoned must not "
                f"be re-flagged on a later run, got {second_pass!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def sweep failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


async def test_sweep_computes_heuristic_signal_from_last_message(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets, tmp_path
):
    violations: list[str] = []
    checkpointer = MemorySaver(serde=state_serde())
    await _offer_self_help(checkpointer, "abandon-5", patched_predict_ticket_fixed, patched_knowledge_and_tickets)

    log_path = tmp_path / "events.jsonl"
    future = datetime.now(timezone.utc) + timedelta(hours=1)

    found = await sweep(checkpointer=checkpointer, feedback_log_path=log_path, now=future)

    with checked(violations, "customer_last_message_recorded_for"):
        if not (found[0].last_message_text == LONG_MESSAGE):
            violations.append(f"customer_last_message_recorded_for: the customer's last message must be recorded for the heuristic, got {found[0].last_message_text!r}")
    with checked(violations, "triggering_message_has_no_resolved"):
        if not (found[0].heuristic_signal is None):
            violations.append("triggering_message_has_no_resolved: the triggering message has no resolved/unresolved keywords")

    if violations:
        raise AssertionError(
            f"Validation def sweep_computes_heuristic_signal_from_last_message failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
