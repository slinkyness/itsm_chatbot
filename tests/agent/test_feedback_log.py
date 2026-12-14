"""tests/agent/test_feedback_log.py
──────────────────────────────────
Unit tests for agent/feedback_log.py's (file-backend) append-only JSONL log
-- the sole I/O boundary here is the filesystem, exercised directly against
tmp_path (no faking of Path/open needed, per "mock only the true I/O
boundary"). cfg.checkpointer.kind defaults to "memory" for every test in
this suite (see tests/agent/conftest.py), so these always exercise the file
backend, never the postgres one (see agent/feedback_log.py's module
docstring for why that path could not be verified in this dev environment).

append_feedback_event/read_feedback_events are async (agent-graph audit
finding: previously synchronous, blocking the caller's event loop) --
pyproject.toml's asyncio_mode="auto" runs these without per-test decorators.

Also covers: retraining fields on FeedbackEvent.
"""

import json
from datetime import datetime, timezone


import agent.feedback_log as feedback_log
import agent.ticket_nodes as ticket_nodes
from agent.feedback_log import append_feedback_event, read_feedback_events, retraining_fields
from src.schema.app import CreateIncidentRequest, HeadPrediction
from src.schema.feedback import (
    FEEDBACK_SCHEMA_VERSION,
    FeedbackEvent,
    LabelProvenance,
    ModelIdentity,
)
from tests.agent._shared import CONFIDENT_SCORE, _TEXT, _FakeTool, _dispatch, _fields, _preds
from tests.conftest import checked


# ── JSONL append/read ─────────────────────────────────────────────────────────────────────────


def _event(event_type="draft_rejected", reason="wrong category") -> FeedbackEvent:
    return FeedbackEvent(
        session_id="session-1",
        timestamp=datetime.now(timezone.utc),
        event_type=event_type,
        original_predictions={"type": HeadPrediction(label="network", class_id=1, confidence=CONFIDENT_SCORE)},
        reason=reason,
    )


async def test_append_and_read_round_trip(tmp_path):
    violations: list[str] = []
    path = tmp_path / "events.jsonl"
    events = [
        _event("draft_rejected", "wrong category"),
        _event("dispatch_failed", "connection refused"),
        _event("dispatch_succeeded", None),
    ]
    for event in events:
        await append_feedback_event(event, path=path)

    read_back = await read_feedback_events(path=path)
    with checked(violations, "all_three_appended_events_present_order"):
        if not (len(read_back) == 3):
            violations.append("all_three_appended_events_present_order: all three appended events must be present, in order")
    with checked(violations, "event_order_preserved_append_only_never"):
        if not ([e.event_type for e in read_back] == [e.event_type for e in events]):
            violations.append("event_order_preserved_append_only_never: event order must be preserved (append-only, never reordered)")
    with checked(violations, "field_values_round_trip_exactly"):
        if not (read_back[0].reason == "wrong category"):
            violations.append("field_values_round_trip_exactly: field values must round-trip exactly")

    if violations:
        raise AssertionError(
            f"Validation def append_and_read_round_trip failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_append_is_additive_not_overwriting(tmp_path):
    path = tmp_path / "events.jsonl"
    await append_feedback_event(_event("draft_rejected"), path=path)
    await append_feedback_event(_event("dispatch_failed"), path=path)

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2, "a second append must add a line, never truncate the file"


async def test_read_missing_file_returns_empty_list(tmp_path):
    result = await read_feedback_events(path=tmp_path / "nonexistent.jsonl")
    assert result == [], "a missing log file must read back as an empty list, not raise"


async def test_read_skips_blank_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    await append_feedback_event(_event("draft_rejected"), path=path)
    with path.open("a", encoding="utf-8") as f:
        f.write("\n\n")  # trailing blank lines, as a real log file might accumulate

    result = await read_feedback_events(path=path)
    assert len(result) == 1, "blank lines must be skipped, not raise a JSON decode error"


async def test_append_event_with_unicode_and_control_chars_in_reason(tmp_path):
    path = tmp_path / "events.jsonl"
    reason = "user said: \x00\x01 café 中文 broken \x07 bell"
    await append_feedback_event(_event("draft_rejected", reason=reason), path=path)

    result = await read_feedback_events(path=path)
    assert result[0].reason == reason, (
        "unicode and control characters in free-text reason must survive a "
        "JSONL round trip unmodified, since 'reason' comes directly from "
        "free-text user_feedback"
    )


# ── retraining fields on FeedbackEvent ────────────────────────────────────────────────────────


# ── schema ──────────────────────────────────────────────────────────────────


async def test_round_trip_keeps_retraining_fields(tmp_path):
    violations: list[str] = []
    path = tmp_path / "e.jsonl"
    await append_feedback_event(_dispatch(confirmed={"type": "network"}), path=path)
    (back,) = await read_feedback_events(path=path)
    with checked(violations, "event_with_retraining_fields_round_trip"):
        if not (back.schema_version == FEEDBACK_SCHEMA_VERSION):
            violations.append(f"event_with_retraining_fields_round_trip: an event with retraining fields must round-trip at the current schema version, got {back.schema_version}")
    with checked(violations, "confirmed_label_round_trip_with_customer"):
        if not (back.labels["type"] == LabelProvenance(label="network", source="customer_confirmed")):
            violations.append(f"confirmed_label_round_trip_with_customer: a confirmed label must round-trip with its customer_confirmed source, got {back.labels['type']!r}")
    with checked(violations, "unconfirmed_label_round_trip_as_model"):
        if not (back.labels["queue"].source == "model"):
            violations.append(f"unconfirmed_label_round_trip_as_model: an unconfirmed label must round-trip as model-sourced, got {back.labels['queue']!r}")
    with checked(violations, "model_identity_round_trip"):
        if not (back.model == ModelIdentity(corpus="multi_lang", arch="shared", family="xlmr")):
            violations.append(f"model_identity_round_trip: the model identity must round-trip, got {back.model!r}")
    with checked(violations, "both_language_fields_round_trip"):
        if not (back.language_label == "de" and back.detected_language == "de"):
            violations.append(f"both_language_fields_round_trip: both language fields must round-trip, got {back.language_label!r}/{back.detected_language!r}")
    with checked(violations, "submission_mode_round_trip"):
        if not (back.submission_mode == "agent"):
            violations.append(f"submission_mode_round_trip: the submission mode must round-trip, got {back.submission_mode!r}")

    if violations:
        raise AssertionError(
            f"Validation def round_trip_keeps_retraining_fields failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_legacy_event_without_new_fields_still_reads(tmp_path):
    legacy = {
        "session_id": "old",
        "timestamp": "2026-09-01T10:00:00Z",
        "event_type": "dispatch_succeeded",
        "original_predictions": {"type": {"label": "network", "class_id": 1}},
        "itsm_ticket_id": "T0",
    }
    path = tmp_path / "e.jsonl"
    path.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
    (back,) = await read_feedback_events(path=path)
    assert back.schema_version == 1 and back.labels is None and back.classified_text is None, (
        f"a pre-retraining event must read back as schema 1 with no retraining fields, got {back!r}"
    )


def test_event_stores_redacted_text_only():
    violations: list[str] = []
    fields = _fields()
    with checked(violations, "stored_text_have_name_email_redacted"):
        if not ("Muster" not in fields["classified_text"] and "hans@" not in fields["classified_text"]):
            violations.append(f"stored_text_have_name_email_redacted: the stored text must have the name and email redacted, got {fields['classified_text']!r}")
    with checked(violations, "redaction_counts_recorded"):
        if not (fields["pii"]["counts"] == {"email": 1, "person": 1}):
            violations.append(f"redaction_counts_recorded: the redaction counts must be recorded, got {fields['pii']['counts']!r}")

    if violations:
        raise AssertionError(
            f"Validation def event_stores_redacted_text_only failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_description_parts_carry_source_and_redacted_text():
    violations: list[str] = []

    def _parts(summaries, sources):
        return retraining_fields(
            text=". ".join(s for s in summaries if s),
            final_labels={"type": "network"},
            confirmed={},
            detected_language="de",
            corpus="multi_lang",
            arch="shared",
            family="xlmr",
            submission_mode="agent",
            turn_summaries=summaries,
            turn_sources=sources,
        )["description_parts"]

    with checked(violations, "sources_matched_by_position_and_empty_turns_skipped"):
        parts = _parts(["Hallo Hans Muster, VPN fails", "", "priority: medium"], ["message", "reply", "reply"])
        got = [(p.source, p.text) for p in parts]
        if [s for s, _ in got] != ["message", "reply"] or "Muster" in got[0][1]:
            violations.append(f"sources_matched_by_position_and_empty_turns_skipped: got {got}")

    with checked(violations, "no_recorded_sources_reads_as_unknown"):
        parts = _parts(["VPN fails", "it is urgent"], None)
        if [p.source for p in parts] != [None, None]:
            violations.append(f"no_recorded_sources_reads_as_unknown: got {[p.source for p in parts]}")

    with checked(violations, "no_turns_no_parts"):
        if _parts([], None) is not None:
            violations.append("no_turns_no_parts: an event without turns must carry no parts")

    if violations:
        raise AssertionError(
            f"Validation def retraining_fields failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_unknown_language_has_no_corpus_label():
    assert _fields(lang="it")["language_label"] is None, (
        "a language outside the corpus must get no corpus language label"
    )


async def test_dispatch_node_emits_retraining_fields(monkeypatch):
    violations: list[str] = []
    calls = []

    async def _spy(event):
        calls.append(event)

    monkeypatch.setattr(feedback_log, "append_feedback_event", _spy)
    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(lambda p: {"incidentId": "INC-1"}))
    state = {
        "problem_description": _TEXT,
        "predictions": _preds(),
        "confirmed_labels": {"type": "hardware"},
        "detected_language": "de",
        "corpus": "multi_lang",
        "model_arch": "shared",
        "model_family": "xlmr",
        "incident_request": CreateIncidentRequest(
            partner_id="X", channel="vendor", description="VPN broken", short_description="VPN broken"
        ),
        "session_id": "s1",
    }
    await ticket_nodes.dispatch_node(state)
    (event,) = calls
    with checked(violations, "dispatch_emit_dispatch_succeeded_event"):
        if not (event.event_type == "dispatch_succeeded" and event.schema_version == FEEDBACK_SCHEMA_VERSION):
            violations.append(f"dispatch_emit_dispatch_succeeded_event: dispatch must emit a dispatch_succeeded event at the current schema version, got {event.event_type!r} v{event.schema_version}")
    with checked(violations, "customer_confirmed_label_emitted_as_such"):
        if not (event.labels["type"].source == "customer_confirmed"):
            violations.append(f"customer_confirmed_label_emitted_as_such: a customer-confirmed label must be emitted as such, got {event.labels['type']!r}")
    with checked(violations, "confirmed_label_emitted"):
        if not (event.labels["type"].label == "hardware"):
            violations.append(f"confirmed_label_emitted: the confirmed label must be emitted, got {event.labels['type']!r}")
    with checked(violations, "model_family_emitted"):
        if not (event.model.family == "xlmr"):
            violations.append(f"model_family_emitted: the model family must be emitted, got {event.model!r}")
    with checked(violations, "emitted_text_redacted"):
        if not ("Muster" not in event.classified_text):
            violations.append(f"emitted_text_redacted: the emitted text must be redacted, got {event.classified_text!r}")

    if violations:
        raise AssertionError(
            f"Validation def dispatch_node_emits_retraining_fields failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
