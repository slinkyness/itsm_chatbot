"""
scripts/feedback_export.py
──────────────────────────
Offline jobs that turn accumulated FeedbackEvents (agent/feedback_log.py) into datasets: the
"collecting the needed data" step of the agent's feedback-loop retraining path. Neither feeds a
training pipeline by itself; each file is the input of a later, deliberate merge.

  corrections   routing_corrected / draft_rejected events -> a labelled-correction JSONL export.
  candidates    dispatch_succeeded events (schema_version >= 2,
                agent/feedback_log.py::retraining_fields) plus the routing_corrected events of
                `python -m scripts.feedback_events reconcile` -> a training-candidate file in the
                cleaned-corpus shape, with a JSON report.

Candidates, label policy, per ticket and target:
  reconciled (routing_corrected)  >  customer_confirmed  >  model-only (dropped)
A target whose customer-confirmed label differs from the reconciled one disagrees; the whole ticket
is dropped then (one of the two signals is wrong and nothing says which), and counted in the report.

Candidates, reply policy: the parts of the description that came from a reply to closed questions
(FeedbackEvent.description_parts, source "reply") are left out of the training text by default,
since such a reply can carry the chosen option's wording and so the label itself; --reply-text keep
keeps them. Each row says how its replies were handled (`reply_text`), the report counts it.

Candidates, text policy: only PII-redacted text is written. The event already carries redacted
text; it is redacted again here (idempotent) so that an older or differently configured log cannot
leak raw text into the export, and the run fails if the cleaned-corpus step cannot run (polars
missing). The text written is the pattern pass followed by the guarded local-model pass
(src/tracking/pii.py::PIIScrubber, chosen on the 2026-10-18 evaluation, see the design note). Only
that text is written; the pattern-only text, which still holds whatever the model found, is not. A
row whose model call fails is dropped and counted, never written with the weaker scrubbing. Without
a configured model (feedback.pii_llm_model) the run refuses, unless --pattern-only is passed; each
row records which mode produced it.

Run:
    python -m scripts.feedback_export corrections [--out path/to/export.jsonl]
    python -m scripts.feedback_export candidates [--out path] [--report path] [--pattern-only]
        [--events PATH ...] [--reply-text {strip,keep}]

--events reads other feedback logs instead of the configured one: a JSONL file, or a directory
whose feedback_events*.jsonl files (at any depth) are all read, e.g. data/agent/evaluation/2026-10-20/
for every agent_kpi run's logs/feedback_events_*.jsonl. Repeatable. Each row then names its source file.
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from agent.checkpointer import build_checkpointer
from agent.feedback_log import read_feedback_event_files, read_feedback_events
from src.config.etl import GLOBAL_LANG_TO_ID
from src.schema.feedback import FEEDBACK_SCHEMA_VERSION, FeedbackEvent
from src.tracking.pii import PII_LLM_VERSION, PII_VERSION, PIIScrubber
from utils.paths import DATA_DIR

CORRECTIONS_OUT_PATH = DATA_DIR / "label_corrections.jsonl"
# Next to the agent's own logs (config.yaml.example's data/agent/...), not in data/
# itself where the older, pre-2026-10-19 logs were written.
CANDIDATES_OUT_PATH = DATA_DIR / "agent" / "training_candidates.jsonl"
CANDIDATES_REPORT_PATH = DATA_DIR / "agent" / "training_candidates_report.json"


ReplyTextPolicy = Literal["strip", "keep"]


# ── corrections ──────────────────────────────────────────────────────────────


async def _checkpoint_context(checkpointer, session_id: str) -> tuple[str | None, str | None]:
    """Returns (problem_description, corpus) from the LATEST checkpoint for
    session_id, or (None, None) if no checkpoint exists for it: pruned,
    never existed, or checkpointer.kind == "memory" and this is a different
    process than the one that ran the conversation (an explicitly
    flagged limitation of the retraining path)."""
    config = {"configurable": {"thread_id": session_id}}
    async for item in checkpointer.alist(config, limit=1):
        values = item.checkpoint.get("channel_values", {})
        return values.get("problem_description"), values.get("corpus")
    return None, None


async def export_label_corrections(
    checkpointer=None,
    feedback_log_path: Path | None = None,
    out_path: Path | None = None,
) -> list[dict]:
    """Returns the list of exported rows (also written to out_path as JSONL,
    one row per line, as a side effect).

    Accepts an optional pre-built checkpointer/feedback_log_path for the same
    testability reasons scripts/feedback_events.py already establishes."""
    log_kwargs = {"path": feedback_log_path} if feedback_log_path else {}
    out_path = out_path or CORRECTIONS_OUT_PATH
    checkpointer = checkpointer or build_checkpointer()

    events = await read_feedback_events(**log_kwargs)
    rows: list[dict] = []

    for event in events:
        if event.event_type not in ("routing_corrected", "draft_rejected"):
            continue

        text, corpus = await _checkpoint_context(checkpointer, event.session_id)
        if text is None:
            print(
                f"WARNING: no checkpoint found for session_id={event.session_id!r} "
                f"({event.event_type} at {event.timestamp}): skipping this row, "
                "not silently dropping it from the count",
                file=sys.stderr,
            )
            continue

        if event.event_type == "routing_corrected":
            for head, corrected_label in (event.corrected_labels or {}).items():
                original = event.original_predictions.get(head)
                rows.append(
                    {
                        "text": text,
                        "corpus": corpus,
                        "head": head,
                        "original_label": original.label if original else None,
                        "corrected_label": corrected_label,
                        "source_event": "routing_corrected",
                        "session_id": event.session_id,
                        "itsm_ticket_id": event.itsm_ticket_id,
                        "logged_at": event.timestamp.isoformat(),
                    }
                )
        else:  # draft_rejected: no structured corrected label
            rows.append(
                {
                    "text": text,
                    "corpus": corpus,
                    "head": None,
                    "original_label": None,
                    "corrected_label": None,
                    "source_event": "draft_rejected",
                    "session_id": event.session_id,
                    "itsm_ticket_id": event.itsm_ticket_id,
                    "reason": event.reason,
                    "logged_at": event.timestamp.isoformat(),
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    return rows


# ── candidates ───────────────────────────────────────────────────────────────


def training_text(event: FeedbackEvent, reply_text: ReplyTextPolicy = "strip") -> tuple[str | None, str]:
    """(text to train on, how replies were handled). A reply to closed
    questions can carry the chosen option's wording ("priority: medium"), so by
    default its pieces are left out: "stripped". "kept" with --reply-text keep,
    "none" when no piece came from a reply, "unknown" when the event does not
    say where its pieces came from (classified_text is used as it is), and
    (None, "reply_only") when nothing but reply text is left."""
    parts = event.description_parts
    if not parts or any(part.source is None for part in parts):
        return event.classified_text, "unknown"
    if not any(part.source == "reply" for part in parts):
        return event.classified_text, "none"
    if reply_text == "keep":
        return event.classified_text, "kept"
    kept = [part.text for part in parts if part.source != "reply"]
    # joined the way agent/description.py::merge_description joins the pieces
    return (". ".join(kept), "stripped") if kept else (None, "reply_only")


def build_training_candidates(
    events: list[FeedbackEvent],
    *,
    scrubber: PIIScrubber | None = None,
    source_of: Callable[[FeedbackEvent], str | None] | None = None,
    reply_text: ReplyTextPolicy = "strip",
) -> tuple[list[dict], dict]:
    """(rows, report). Pure function of the event list; only the scrubber's
    pattern pass is used here (the local-model pass is apply_llm_pass)."""
    # Always scrubbing, whatever feedback.pii_redaction says: the export is
    # where raw text must not get through.
    scrubber = scrubber or PIIScrubber(enabled=True)
    reconciled: dict[str, dict[str, str]] = {}  # itsm_ticket_id -> head -> label
    for e in events:  # later events win
        if e.event_type == "routing_corrected" and e.itsm_ticket_id and e.corrected_labels:
            reconciled.setdefault(e.itsm_ticket_id, {}).update(e.corrected_labels)

    report: Counter = Counter()
    dropped_heads: Counter = Counter()
    rows: list[dict] = []

    for e in events:
        if e.event_type != "dispatch_succeeded":
            continue
        report["dispatch_succeeded"] += 1
        if e.schema_version < FEEDBACK_SCHEMA_VERSION or not e.classified_text or not e.labels:
            report["dropped_legacy_or_no_text"] += 1
            continue

        corrections = reconciled.get(e.itsm_ticket_id or "", {})
        kept: dict[str, str] = {}
        source: dict[str, str] = {}
        disagree = False
        for head, prov in e.labels.items():
            if head in corrections:
                if prov.source == "customer_confirmed" and prov.label != corrections[head]:
                    disagree = True
                    break
                kept[head], source[head] = corrections[head], "reconciled"
            elif prov.source == "customer_confirmed":
                kept[head], source[head] = prov.label, "customer_confirmed"
            else:
                dropped_heads["model_only"] += 1
        if disagree:
            report["dropped_disagreement"] += 1
            continue
        if not kept:
            report["dropped_no_trusted_label"] += 1
            continue

        text, reply_handling = training_text(e, reply_text)
        report[f"reply_text_{reply_handling}"] += 1
        if text is None:
            report["dropped_reply_only"] += 1
            continue

        stored_raw = (e.pii or {}).get("version") == "off"
        result = scrubber.scrub(text)
        if not result.cleaned:
            raise RuntimeError(
                "the cleaned-corpus step needs polars; refusing to export text that was not "
                "put into the training shape"
            )
        report["stored_unredacted"] += int(stored_raw)

        language = e.language_label
        rows.append(
            {
                "full": result.text,
                "language": language,
                "language_encoded": GLOBAL_LANG_TO_ID.get(language) if language else None,
                "labels": kept,
                "label_source": source,
                "corpus": e.model.corpus if e.model else None,
                "model": e.model.model_dump() if e.model else None,
                "submission_mode": e.submission_mode,
                "reply_text": reply_handling,
                # The customer's own correction of the drafted ticket text (direct feedback);
                # "full" stays the text the classifier read.
                "customer_edited_text": scrubber.scrub(e.customer_edited_text).text if e.customer_edited_text else None,
                "pii": {"mode": "pattern", "version": PII_VERSION, "counts": result.counts},
                "session_id": e.session_id,
                "itsm_ticket_id": e.itsm_ticket_id,
                "logged_at": e.timestamp.isoformat(),
            }
        )
        events_file = source_of(e) if source_of else None
        if events_file is not None:
            rows[-1]["events_file"] = events_file  # which log (e.g. which agent_kpi run) it came from
        report["exported"] += 1
        for s in source.values():
            report[f"label_{s}"] += 1

    return rows, {**report, "dropped_heads": dict(dropped_heads)}


async def apply_llm_pass(rows: list[dict], report: dict, scrubber: PIIScrubber) -> list[dict]:
    """Runs the guarded local-model pass over each row's pattern-scrubbed
    `full` and replaces it; returns the rows that got it. A failed call drops
    the row (counted as dropped_llm_error); its text is never written."""
    kept: list[dict] = []
    for row in rows:
        result = await scrubber.scrub_llm(row["full"])
        if result is not None and result.attempts > 1:
            report["llm_retried"] = report.get("llm_retried", 0) + 1
        if result is None or result.status != "ok" or result.text is None:
            report["dropped_llm_error"] = report.get("dropped_llm_error", 0) + 1
            report["exported"] -= 1
            for s in row["label_source"].values():
                report[f"label_{s}"] -= 1
            continue
        if result.text != row["full"]:
            report["llm_changed"] = report.get("llm_changed", 0) + 1
        counts = dict(row["pii"]["counts"])
        for k, n in result.counts.items():
            counts[f"llm_{k}"] = n
        row["full"] = result.text
        row["pii"] = {
            "mode": "pattern+llm",
            "version": PII_VERSION,
            "llm_version": PII_LLM_VERSION,
            "llm_model": result.model,
            "llm_guard": scrubber.llm_guard,
            "counts": counts,
        }
        kept.append(row)
    return kept


def resolve_event_files(paths: list[Path]) -> list[Path]:
    """The feedback-log files behind --events: a file as given, a directory as
    every feedback_events*.jsonl below it (sorted, so runs are reproducible).
    A path that does not exist, or a directory without such a file, is an
    error rather than an empty export."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(path.rglob("feedback_events*.jsonl"))
            if not found:
                raise FileNotFoundError(f"no feedback_events*.jsonl under {path}")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"--events path does not exist: {path}")
    return list(dict.fromkeys(files))  # a file named twice is read once


async def export_training_candidates(
    feedback_log_path: Path | None = None,
    out_path: Path | None = None,
    report_path: Path | None = None,
    llm_client=None,
    pattern_only: bool = False,
    event_paths: list[Path] | None = None,
    reply_text: ReplyTextPolicy = "strip",
) -> tuple[list[dict], dict]:
    """`event_paths` (files or directories, see resolve_event_files) replaces
    the configured feedback log as the input; without it, today's behaviour
    (feedback_log_path, else the configured log)."""
    out_path = out_path or CANDIDATES_OUT_PATH
    report_path = report_path or CANDIDATES_REPORT_PATH
    source_of: dict[int, str] = {}
    if event_paths:
        files = resolve_event_files(event_paths)
        pairs = await read_feedback_event_files(files)
        events = [e for _, e in pairs]
        source_of = {id(e): str(f) for f, e in pairs}
    else:
        log_kwargs = {"path": feedback_log_path} if feedback_log_path else {}
        events = await read_feedback_events(**log_kwargs)
    async with PIIScrubber.from_config(enabled=True, client=llm_client) as scrubber:
        if not pattern_only and not scrubber.llm_enabled:
            raise RuntimeError(
                "no local PII model configured (feedback.pii_llm_model); the export uses the "
                "pattern + model scrubbing. Pass --pattern-only to export with patterns alone."
            )
        rows, report = build_training_candidates(
            events, scrubber=scrubber, source_of=lambda e: source_of.get(id(e)), reply_text=reply_text
        )
        if source_of:
            report["events_files"] = sorted(set(source_of.values()))
        if not pattern_only:
            rows = await apply_llm_pass(rows, report, scrubber)
    report["pii_mode"] = "pattern" if pattern_only else "pattern+llm"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows, report


# ── CLI ──────────────────────────────────────────────────────────────────────


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    jobs = parser.add_subparsers(dest="job", required=True)
    corrections = jobs.add_parser("corrections", help="labelled-correction export")
    corrections.add_argument("--out", type=Path, default=CORRECTIONS_OUT_PATH)
    candidates = jobs.add_parser("candidates", help="training-candidate export with report")
    candidates.add_argument("--out", type=Path, default=CANDIDATES_OUT_PATH)
    candidates.add_argument("--report", type=Path, default=CANDIDATES_REPORT_PATH)
    candidates.add_argument(
        "--pattern-only", action="store_true", help="skip the local-model pass (weaker scrubbing)"
    )
    candidates.add_argument(
        "--events",
        type=Path,
        action="append",
        default=None,
        metavar="PATH",
        help="feedback log to read instead of the configured one: a JSONL file, or a directory "
        "whose feedback_events*.jsonl files are all read (repeatable)",
    )
    candidates.add_argument(
        "--reply-text",
        choices=("strip", "keep"),
        default="strip",
        help="text that came from replies to closed questions: leave it out of the training text "
        "(default; it can carry the chosen label's wording) or keep it",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Runs one export and prints where it went."""
    args = _parse_args(argv)
    if args.job == "corrections":
        found = asyncio.run(export_label_corrections(out_path=args.out))
        print(f"Exported {len(found)} labelled-correction row(s) to {args.out}")
        return
    exported, rep = asyncio.run(
        export_training_candidates(
            out_path=args.out,
            report_path=args.report,
            pattern_only=args.pattern_only,
            event_paths=args.events,
            reply_text=args.reply_text,
        )
    )
    print(f"Exported {len(exported)} training candidate(s) to {args.out}; report: {dict(rep)}")


if __name__ == "__main__":
    main()
