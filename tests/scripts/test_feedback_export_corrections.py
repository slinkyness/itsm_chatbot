"""tests/scripts/test_feedback_export_corrections.py
────────────────────────────────────────────────
Tests for scripts/feedback_export.py `corrections`: the labelled-correction
dataset export for the feedback-loop retraining path.
"""

import json
from datetime import datetime, timezone

from langgraph.checkpoint.memory import MemorySaver

from agent.checkpointer import state_serde
from agent.feedback_log import append_feedback_event
from agent.graph import INTERRUPT_BEFORE, build_graph
from scripts.feedback_export import export_label_corrections
from src.schema.app import ConversationTurn, HeadPrediction
from src.schema.feedback import FeedbackEvent
from tests.agent._shared import CONFIDENT_SCORE, HIGH_CONFIDENCE, LONG_MESSAGE
from tests.conftest import checked


# ── label-correction export ───────────────────────────────────────────────────────────────────


def _turn(message: str) -> ConversationTurn:
    return ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message
    )


async def _seed_checkpoint(
    checkpointer, thread_id, patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    """Drives a real conversation far enough to have problem_description/
    corpus checkpointed under thread_id, standing in for a real dispatched
    session's stored state."""
    graph = build_graph().compile(
        checkpointer=checkpointer, interrupt_before=INTERRUPT_BEFORE
    )
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    config = {"configurable": {"thread_id": thread_id}}
    await graph.ainvoke({"chat_log": [_turn(LONG_MESSAGE)], "session_id": thread_id}, config)


async def test_export_routing_corrected_produces_one_row_per_head(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets, tmp_path
):
    checkpointer = MemorySaver(serde=state_serde())
    await _seed_checkpoint(
        checkpointer, "export-1", patched_predict_ticket_fixed, patched_knowledge_and_tickets
    )

    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(
        FeedbackEvent(
            session_id="export-1",
            timestamp=datetime.now(timezone.utc),
            event_type="routing_corrected",
            original_predictions={
                "type": HeadPrediction(label="software", class_id=0, confidence=CONFIDENT_SCORE),
                "queue": HeadPrediction(label="Application Support", class_id=1, confidence=CONFIDENT_SCORE),
            },
            corrected_labels={"type": "hardware", "queue": "Hardware Support"},
            itsm_ticket_id="inc-1",
        ),
        path=log_path,
    )

    out_path = tmp_path / "export.jsonl"
    rows = await export_label_corrections(
        checkpointer=checkpointer, feedback_log_path=log_path, out_path=out_path
    )

    violations: list[str] = []

    with checked(violations, "one_row_per_head"):
        if len(rows) != 2:
            violations.append(f"one_row_per_head: expected 2 rows (one per corrected head), got {len(rows)}")

    with checked(violations, "type_head_fields"):
        by_head = {r["head"]: r for r in rows}
        if by_head["type"]["original_label"] != "software":
            violations.append(
                f"type_head_fields: expected original_label 'software', got "
                f"{by_head['type']['original_label']!r}"
            )
        if by_head["type"]["corrected_label"] != "hardware":
            violations.append(
                f"type_head_fields: expected corrected_label 'hardware', got "
                f"{by_head['type']['corrected_label']!r}"
            )
        if by_head["type"]["text"] != LONG_MESSAGE:
            violations.append(
                f"type_head_fields: expected text {LONG_MESSAGE!r}, got {by_head['type']['text']!r}"
            )

    with checked(violations, "queue_head_corrected_label"):
        by_head = {r["head"]: r for r in rows}
        if by_head["queue"]["corrected_label"] != "Hardware Support":
            violations.append(
                f"queue_head_corrected_label: expected 'Hardware Support', got "
                f"{by_head['queue']['corrected_label']!r}"
            )

    with checked(violations, "export_file_written"):
        written = [json.loads(line) for line in out_path.read_text().splitlines()]
        if len(written) != 2:
            violations.append(f"export_file_written: expected 2 written rows, got {len(written)}")

    if violations:
        raise AssertionError(
            f"Validation def export_label_corrections failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_export_draft_rejected_carries_reason_with_no_corrected_label(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets, tmp_path
):
    violations: list[str] = []
    checkpointer = MemorySaver(serde=state_serde())
    await _seed_checkpoint(
        checkpointer, "export-2", patched_predict_ticket_fixed, patched_knowledge_and_tickets
    )

    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(
        FeedbackEvent(
            session_id="export-2",
            timestamp=datetime.now(timezone.utc),
            event_type="draft_rejected",
            original_predictions={"type": HeadPrediction(label="software", class_id=0, confidence=CONFIDENT_SCORE)},
            reason="wrong category, this is hardware",
        ),
        path=log_path,
    )

    out_path = tmp_path / "export.jsonl"
    rows = await export_label_corrections(
        checkpointer=checkpointer, feedback_log_path=log_path, out_path=out_path
    )

    with checked(violations, "single_head_draft_rejected_event_produce"):
        if not (len(rows) == 1):
            violations.append(f"single_head_draft_rejected_event_produce: a single-head draft_rejected event must produce exactly one row, got {len(rows)}")
    with checked(violations, "row_tag_source_event_type"):
        if not (rows[0]["source_event"] == "draft_rejected"):
            violations.append("row_tag_source_event_type: the row must tag its source event type")
    with checked(violations, "draft_rejected_carries_no_corrected"):
        if not (rows[0]["corrected_label"] is None):
            violations.append("draft_rejected_carries_no_corrected: draft_rejected carries no corrected label, so the row's corrected_label must be null")
    with checked(violations, "feedback_event_reason_text_carried"):
        if not (rows[0]["reason"] == "wrong category, this is hardware"):
            violations.append("feedback_event_reason_text_carried: the feedback event's reason text must be carried through to the exported row")

    if violations:
        raise AssertionError(
            f"Validation def export_draft_rejected_carries_reason_with_no_corrected_label failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_export_skips_events_with_no_matching_checkpoint(tmp_path, capsys):
    violations: list[str] = []
    checkpointer = MemorySaver(serde=state_serde())  # empty -- no session was ever driven through it
    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(
        FeedbackEvent(
            session_id="never-existed",
            timestamp=datetime.now(timezone.utc),
            event_type="routing_corrected",
            original_predictions={"type": HeadPrediction(label="software", class_id=0, confidence=CONFIDENT_SCORE)},
            corrected_labels={"type": "hardware"},
        ),
        path=log_path,
    )

    out_path = tmp_path / "export.jsonl"
    rows = await export_label_corrections(
        checkpointer=checkpointer, feedback_log_path=log_path, out_path=out_path
    )

    with checked(violations, "event_with_no_recoverable_checkpoint"):
        if not (rows == []):
            violations.append("event_with_no_recoverable_checkpoint: an event with no recoverable checkpoint must be skipped, not crash")
    with checked(violations, "skipped_event_reported_stderr_operator"):
        if not ("no checkpoint found" in capsys.readouterr().err.lower()):
            violations.append("skipped_event_reported_stderr_operator: a skipped event must be reported to stderr so the operator knows why it was skipped")

    if violations:
        raise AssertionError(
            f"Validation def export_skips_events_with_no_matching_checkpoint failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_export_ignores_unrelated_event_types(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets, tmp_path
):
    checkpointer = MemorySaver(serde=state_serde())
    await _seed_checkpoint(
        checkpointer, "export-3", patched_predict_ticket_fixed, patched_knowledge_and_tickets
    )

    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(
        FeedbackEvent(
            session_id="export-3",
            timestamp=datetime.now(timezone.utc),
            event_type="dispatch_succeeded",
            original_predictions={"type": HeadPrediction(label="software", class_id=0, confidence=CONFIDENT_SCORE)},
        ),
        path=log_path,
    )

    out_path = tmp_path / "export.jsonl"
    rows = await export_label_corrections(
        checkpointer=checkpointer, feedback_log_path=log_path, out_path=out_path
    )

    assert rows == [], "dispatch_succeeded is not a correction event and must be ignored"
