"""Tests for scripts/feedback_export.py `candidates`: the label policy (reconciled beats model,
customer beats model-only, disagreements dropped and counted), redaction of the exported
text, and the export run itself (file and report, model-scrubbed text, the guard, failures).
The retraining fields on FeedbackEvent itself are tested in tests/agent/test_feedback_log.py.
"""

import json
import re
from datetime import datetime, timezone

import httpx

from agent.feedback_log import append_feedback_event
from scripts.feedback_export import (
    build_training_candidates,
    export_training_candidates,
    resolve_event_files,
)
from src.config.app import cfg
from src.config.etl import GLOBAL_LANG_TO_ID
from src.schema.feedback import DescriptionPart, FeedbackEvent
from tests.agent._shared import _TEXT, _dispatch, _preds
from tests.conftest import checked


# ── export policy and run ─────────────────────────────────────────────────────────────────────


def _correction(labels: dict, ticket="T1") -> FeedbackEvent:
    return FeedbackEvent(
        session_id="s1",
        timestamp=datetime.now(timezone.utc),
        event_type="routing_corrected",
        original_predictions=_preds(),
        corrected_labels=labels,
        itsm_ticket_id=ticket,
    )


# ── export policy ───────────────────────────────────────────────────────────


def test_reconciled_beats_model_and_customer_beats_model_only():
    violations: list[str] = []
    rows, report = build_training_candidates(
        [_dispatch(confirmed={"type": "network"}), _correction({"queue": "Hardware"})]
    )
    (row,) = rows
    with checked(violations, "reconciled_customer_label_both_exported"):
        if not (row["labels"] == {"type": "network", "queue": "Hardware"}):
            violations.append(f"reconciled_customer_label_both_exported: a reconciled and a customer label must both be exported, got {row['labels']!r}")
    with checked(violations, "each_exported_label_keep_source"):
        if not (row["label_source"] == {"type": "customer_confirmed", "queue": "reconciled"}):
            violations.append(f"each_exported_label_keep_source: each exported label must keep its source, got {row['label_source']!r}")
    with checked(violations, "exactly_one_ticket_exported"):
        if not (report["exported"] == 1):
            violations.append(f"exactly_one_ticket_exported: exactly one ticket must be exported, got {report['exported']}")

    if violations:
        raise AssertionError(
            f"Validation def reconciled_beats_model_and_customer_beats_model_only failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_model_only_labels_are_dropped():
    violations: list[str] = []
    rows, report = build_training_candidates([_dispatch(confirmed={"type": "network"})])
    (row,) = rows
    with checked(violations, "queue_was_model_only_not_exported"):
        if not (row["labels"] == {"type": "network"}):
            violations.append("queue_was_model_only_not_exported: queue was model-only and must not be exported")
    with checked(violations, "dropped_model_only_head_counted"):
        if not (report["dropped_heads"]["model_only"] == 1):
            violations.append(f"dropped_model_only_head_counted: the dropped model-only head must be counted, got {report['dropped_heads']!r}")

    if violations:
        raise AssertionError(
            f"Validation def model_only_labels_are_dropped failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ticket_with_only_model_labels_is_dropped():
    rows, report = build_training_candidates([_dispatch()])
    assert rows == [] and report["dropped_no_trusted_label"] == 1, (
        f"a ticket with only model labels must be dropped and counted, got {len(rows)} rows, {report!r}"
    )


def test_customer_reconciled_disagreement_drops_ticket_and_is_counted():
    violations: list[str] = []
    rows, report = build_training_candidates(
        [_dispatch(confirmed={"type": "network"}), _correction({"type": "hardware"})]
    )
    with checked(violations, "ticket_whose_customer_reconciled_labels"):
        if not (rows == []):
            violations.append(f"ticket_whose_customer_reconciled_labels: a ticket whose customer and reconciled labels disagree must not be exported, got {rows!r}")
    with checked(violations, "disagreement_counted"):
        if not (report["dropped_disagreement"] == 1):
            violations.append(f"disagreement_counted: the disagreement must be counted, got {report['dropped_disagreement']}")

    if violations:
        raise AssertionError(
            f"Validation def customer_reconciled_disagreement_drops_ticket_and_is_counted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_agreement_is_exported_as_reconciled():
    rows, _ = build_training_candidates(
        [_dispatch(confirmed={"type": "network"}), _correction({"type": "network"})]
    )
    assert rows[0]["label_source"]["type"] == "reconciled", (
        f"a customer label the reconciliation agrees with must be exported as reconciled, got {rows[0]['label_source']!r}"
    )


def test_legacy_events_are_counted_not_exported():
    legacy = FeedbackEvent(
        session_id="o",
        timestamp=datetime.now(timezone.utc),
        event_type="dispatch_succeeded",
        original_predictions=_preds(),
        itsm_ticket_id="T9",
    )
    rows, report = build_training_candidates([legacy, _correction({"type": "x"}, ticket="T9")])
    assert rows == [] and report["dropped_legacy_or_no_text"] == 1, (
        f"a legacy event without text must be counted, not exported, got {len(rows)} rows, {report!r}"
    )


def test_export_text_is_redacted_even_if_log_text_is_raw():
    violations: list[str] = []
    event = _dispatch(confirmed={"type": "network"})
    event.classified_text = _TEXT  # a log written with redaction off
    event.pii = {"version": "off"}
    rows, report = build_training_candidates([event])
    with checked(violations, "export_redact_even_text_logged_raw"):
        if not ("Muster" not in rows[0]["full"] and "hans@" not in rows[0]["full"]):
            violations.append(f"export_redact_even_text_logged_raw: the export must redact even text logged raw, got {rows[0]['full']!r}")
    with checked(violations, "raw_logged_event_counted"):
        if not (report["stored_unredacted"] == 1):
            violations.append(f"raw_logged_event_counted: a raw-logged event must be counted, got {report['stored_unredacted']}")

    if violations:
        raise AssertionError(
            f"Validation def export_text_is_redacted_even_if_log_text_is_raw failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_export_writes_file_and_report(tmp_path):
    violations: list[str] = []
    log = tmp_path / "e.jsonl"
    await append_feedback_event(_dispatch(confirmed={"type": "network"}), path=log)
    out, rep = tmp_path / "out.jsonl", tmp_path / "rep.json"
    rows, _ = await export_training_candidates(log, out, rep, pattern_only=True)
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    with checked(violations, "file_hold_exactly_exported_rows"):
        if not (len(written) == len(rows) == 1):
            violations.append(f"file_hold_exactly_exported_rows: the file must hold exactly the exported rows, got {len(written)} vs {len(rows)}")
    with checked(violations, "language_encoded_with_corpus_language"):
        if not (written[0]["language_encoded"] == GLOBAL_LANG_TO_ID["de"]):
            violations.append(f"language_encoded_with_corpus_language: the language must be encoded with the corpus language ids, got {written[0]['language_encoded']!r}")
    with checked(violations, "report_file_record_export_count"):
        if not (json.loads(rep.read_text(encoding="utf-8"))["exported"] == 1):
            violations.append("report_file_record_export_count: the report file must record the export count")
    with checked(violations, "written_file_contain_no_raw_name"):
        if not ("Muster" not in out.read_text(encoding="utf-8")):
            violations.append("written_file_contain_no_raw_name: the written file must contain no raw name")

    if violations:
        raise AssertionError(
            f"Validation def export_writes_file_and_report failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── local-model variant, side by side ───────────────────────────────────────


def _llm_client(spans):
    def _handler(request):
        body = json.dumps({"spans": spans})
        return httpx.Response(200, json={"choices": [{"message": {"content": body}}]})

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


async def test_export_refuses_without_model_unless_pattern_only(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(cfg.feedback, "pii_llm_model", "")
    log = tmp_path / "e.jsonl"
    await append_feedback_event(_dispatch(confirmed={"type": "network"}), path=log)
    with checked(violations, "raises_runtimeerror"):
        try:
            await export_training_candidates(log, tmp_path / "o.jsonl", tmp_path / "r.json")
        except RuntimeError as raised:
            if not re.search('pattern-only', str(raised)):
                violations.append(f"raises_runtimeerror: raised RuntimeError, but the message must match {'pattern-only'!r}, got {raised!r}")
        else:
            violations.append("raises_runtimeerror: must raise RuntimeError, returned normally")
    with checked(violations, "pattern_only_is_labelled"):
        rows, report = await export_training_candidates(
            log, tmp_path / "o.jsonl", tmp_path / "r.json", pattern_only=True
        )
        if rows[0]["pii"]["mode"] != "pattern" or report["pii_mode"] != "pattern":
            violations.append(
                "pattern_only_is_labelled: pattern-only export must say so per row and in the "
                f"report, got {rows[0]['pii']!r}, {report['pii_mode']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def export_refuses_without_model_unless_pattern_only failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_export_writes_only_the_model_scrubbed_text(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(cfg.feedback, "pii_llm_model", "local-test")
    log = tmp_path / "e.jsonl"
    await append_feedback_event(
        _dispatch(confirmed={"type": "network"}, text="Reto Zgraggen called, VPN fails"), path=log
    )
    out = tmp_path / "o.jsonl"
    rows, report = await export_training_candidates(
        log, out, tmp_path / "r.json",
        llm_client=_llm_client([{"text": "Reto Zgraggen", "type": "person"}]),
    )
    (row,) = rows
    with checked(violations, "only_model_scrubbed_text_may_exported"):
        if not (row["full"] == "[PERSON] called, VPN fails"):
            violations.append(f"only_model_scrubbed_text_may_exported: only the model-scrubbed text may be exported, got {row['full']!r}")
    with checked(violations, "neither_side_by_side_copy_nor_raw_name"):
        if not ("full_llm" not in row and "Zgraggen" not in out.read_text(encoding="utf-8")):
            violations.append("neither_side_by_side_copy_nor_raw_name: neither a side-by-side copy nor the raw name may be written")
    with checked(violations, "row_record_model_assisted_mode_model"):
        if not (row["pii"]["mode"] == "pattern+llm" and row["pii"]["llm_model"] == "local-test"):
            violations.append(f"row_record_model_assisted_mode_model: the row must record the model-assisted mode and model, got {row['pii']!r}")
    with checked(violations, "row_record_guard_model_person_count"):
        if not (row["pii"]["llm_guard"] is True and row["pii"]["counts"]["llm_person"] == 1):
            violations.append(f"row_record_guard_model_person_count: the row must record the guard and the model's person count, got {row['pii']!r}")
    with checked(violations, "report_count_export_model_change"):
        if not (report["exported"] == 1 and report["llm_changed"] == 1):
            violations.append(f"report_count_export_model_change: the report must count the export and the model change, got {report!r}")
    with checked(violations, "report_record_model_assisted_mode"):
        if not (report["pii_mode"] == "pattern+llm"):
            violations.append(f"report_record_model_assisted_mode: the report must record the model-assisted mode, got {report['pii_mode']!r}")

    if violations:
        raise AssertionError(
            f"Validation def export_writes_only_the_model_scrubbed_text failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_export_applies_the_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg.feedback, "pii_llm_model", "local-test")
    log = tmp_path / "e.jsonl"
    await append_feedback_event(
        _dispatch(confirmed={"type": "network"}, text="Excel macros fail"), path=log
    )
    rows, _ = await export_training_candidates(
        log, tmp_path / "o.jsonl", tmp_path / "r.json",
        llm_client=_llm_client([{"text": "Excel", "type": "other"}, {"text": "macros", "type": "person"}]),
    )
    assert rows[0]["full"] == "Excel macros fail", (
        f"the guard must reject spans that are not real PII, got {rows[0]['full']!r}"
    )


async def test_export_drops_row_when_model_call_fails(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(cfg.feedback, "pii_llm_model", "local-test")
    log = tmp_path / "e.jsonl"
    await append_feedback_event(_dispatch(confirmed={"type": "network"}), path=log)
    out = tmp_path / "o.jsonl"
    broken = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    rows, report = await export_training_candidates(log, out, tmp_path / "r.json", llm_client=broken)
    with checked(violations, "row_whose_model_call_failed_not_written"):
        if not (rows == [] and out.read_text(encoding="utf-8") == ""):
            violations.append(f"row_whose_model_call_failed_not_written: a row whose model call failed must not be written, got {len(rows)} rows")
    with checked(violations, "failed_model_call_counted_as_drop"):
        if not (report["dropped_llm_error"] == 1 and report["exported"] == 0):
            violations.append(f"failed_model_call_counted_as_drop: the failed model call must be counted as a drop, got {report!r}")
    with checked(violations, "dropped_row_labels_not_counted"):
        if not (report["label_customer_confirmed"] == 0):
            violations.append(f"dropped_row_labels_not_counted: a dropped row's labels must not be counted, got {report['label_customer_confirmed']}")

    if violations:
        raise AssertionError(
            f"Validation def export_drops_row_when_model_call_fails failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── --events input ────────────────────────────────────────────────────────────


async def _write_run_logs(root):
    """Two agent_kpi-shaped runs, each with a logs/feedback_events_*.jsonl, plus
    a JSONL file of another name that --events must not pick up."""
    a = root / "run_a" / "logs" / "feedback_events_raw_append.jsonl"
    b = root / "run_b" / "logs" / "feedback_events_raw_append.jsonl"
    other = root / "run_b" / "logs" / "timing_events_raw_append.jsonl"
    await append_feedback_event(_dispatch(ticket="TA", session="sa", confirmed={"type": "network"}), path=a)
    await append_feedback_event(_dispatch(ticket="TB", session="sb", confirmed={"type": "network"}), path=b)
    other.write_text("not a feedback event\n", encoding="utf-8")
    return a, b


async def test_export_reads_events_from_files_and_directories(tmp_path):
    violations: list[str] = []
    a, b = await _write_run_logs(tmp_path / "evaluation")
    out, rep = tmp_path / "o.jsonl", tmp_path / "r.json"

    with checked(violations, "directory_reads_every_feedback_events_file"):
        rows, report = await export_training_candidates(
            out_path=out, report_path=rep, pattern_only=True, event_paths=[tmp_path / "evaluation"]
        )
        sources = sorted(r["events_file"] for r in rows)
        if sources != sorted([str(a), str(b)]):
            violations.append(f"directory_reads_every_feedback_events_file: got sources {sources}")
        if report.get("events_files") != sorted([str(a), str(b)]):
            violations.append(f"directory_reads_every_feedback_events_file: report {report.get('events_files')}")

    with checked(violations, "single_file_reads_only_that_file"):
        rows, _ = await export_training_candidates(
            out_path=out, report_path=rep, pattern_only=True, event_paths=[a]
        )
        if [r["itsm_ticket_id"] for r in rows] != ["TA"]:
            violations.append(f"single_file_reads_only_that_file: got {[r['itsm_ticket_id'] for r in rows]}")

    with checked(violations, "default_input_has_no_source_column"):
        log = tmp_path / "configured.jsonl"
        await append_feedback_event(_dispatch(confirmed={"type": "network"}), path=log)
        rows, report = await export_training_candidates(log, out, rep, pattern_only=True)
        if "events_file" in rows[0] or "events_files" in report:
            violations.append("default_input_has_no_source_column: the configured-log path must stay as before")

    if violations:
        raise AssertionError(
            f"Validation def export_training_candidates failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_resolve_event_files_rejects_empty_or_missing_input(tmp_path):
    violations: list[str] = []
    a, _ = await _write_run_logs(tmp_path / "evaluation")
    (tmp_path / "empty").mkdir()

    for label, paths in (("missing_path", [tmp_path / "nope"]), ("dir_without_logs", [tmp_path / "empty"])):
        with checked(violations, label):
            try:
                resolve_event_files(paths)
            except FileNotFoundError:
                pass
            else:
                violations.append(f"{label}: expected FileNotFoundError, not an empty export")

    with checked(violations, "file_named_twice_read_once"):
        got = resolve_event_files([a, tmp_path / "evaluation"])
        if got.count(a) != 1:
            violations.append(f"file_named_twice_read_once: got {got}")

    if violations:
        raise AssertionError(
            f"Validation def resolve_event_files failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── reply text in the description ─────────────────────────────────────────────


def test_reply_parts_are_left_out_of_the_training_text_by_default():
    violations: list[str] = []
    message = DescriptionPart(text="VPN client fails after the update", source="message")
    reply = DescriptionPart(text="priority: medium. queue: none of these", source="reply")
    fact = DescriptionPart(text="it also happens on the guest network", source="message")

    def _event(parts, text):
        return _dispatch(confirmed={"type": "network"}).model_copy(
            update={"description_parts": parts, "classified_text": text}
        )

    full = f"{message.text}. {reply.text}. {fact.text}"
    cases = {
        # label: (event, reply_text policy, expected handling, expected text or None for dropped)
        "strip_default": (_event([message, reply, fact], full), "strip", "stripped", f"{message.text}. {fact.text}"),
        "keep_on_request": (_event([message, reply, fact], full), "keep", "kept", full),
        "no_reply_part": (_event([message, fact], f"{message.text}. {fact.text}"), "strip", "none", f"{message.text}. {fact.text}"),
        "unknown_source_uses_classified_text": (
            _event([DescriptionPart(text=message.text), reply], full), "strip", "unknown", full
        ),
        "legacy_event_without_parts": (_event(None, full), "strip", "unknown", full),
        "reply_only_dropped": (_event([reply], reply.text), "strip", "reply_only", None),
    }
    for label, (event, policy, handling, expected) in cases.items():
        with checked(violations, label):
            rows, report = build_training_candidates([event], reply_text=policy)
            if report.get(f"reply_text_{handling}") != 1:
                violations.append(f"{label}: expected reply_text_{handling} counted, got {dict(report)}")
            if expected is None:
                if rows or report.get("dropped_reply_only") != 1:
                    violations.append(f"{label}: a reply-only ticket must be dropped and counted, got {rows}")
            elif not rows or rows[0]["full"] != expected or rows[0]["reply_text"] != handling:
                violations.append(f"{label}: got {rows[0] if rows else None!r}, expected text {expected!r}")

    if violations:
        raise AssertionError(
            f"Validation def build_training_candidates failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
