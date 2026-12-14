"""
agent/feedback_log.py
──────────────────────
Feedback-event sink for the agent's dispatch/enrichment/self-help/
classification failure & outcome logging. Plain-file alternative to storing feedback events in
MLflow (chosen explicitly, as the feedback-loop design's storage
alternative), but which *kind* of file/store follows cfg.checkpointer.kind (agent/
checkpointer.py), the same memory|sqlite|postgres split already solved once
for conversation state (agent-graph audit finding: this file previously
always wrote a single local JSONL file no matter the deployment shape, and
did so with a blocking synchronous write called directly from async nodes):

  memory | sqlite -> single local JSONL file (append-only, one JSON object
                     per line, never rewritten or rotated -- a fresh file per
                     deployment/log rotation is an ops-level decision, not
                     something this module manages). A single process
                     appending to its own local file has no cross-process
                     race to guard against.
  postgres        -> implies multiple uvicorn workers/processes are a real
                     possibility (see agent/checkpointer.py's own docstring
                     on why postgres is "the only correct choice" once more
                     than one conversation can be in flight) -- a shared
                     local JSONL file is the wrong sink there. Events go into
                     the SAME Postgres instance the checkpointer already
                     connects to (src/tracking/mlflow_db.py::build_pg_uri()),
                     under their OWN schema (cfg.feedback.postgres_schema),
                     not colocated with the checkpoint tables or MLflow's own
                     -- a write spike in one shouldn't affect the others,
                     same isolation reasoning agent/checkpointer.py's own
                     docstring gives for keeping its schema separate from
                     MLflow's.

NOTE ON VERIFICATION: the postgres path below was written against the same
psycopg APIs agent/checkpointer.py already uses (psycopg + a plain
AsyncConnection per call -- no pool, since feedback writes are low-frequency
compared to checkpoint reads/writes and a long-lived pool is not worth the
extra lifecycle management here). This dev environment does not have psycopg
installed (pyproject.toml's `agent` extra was not installed here), so this
path could NOT be executed against a real Postgres instance as part of this
change -- verify it against a real instance before relying on it in
production. The memory/sqlite (file) path is the default, matches every
existing local config.yaml, and is fully exercised by this file's own tests.

append_feedback_event/read_feedback_events are now async, off-loading the
file backend's blocking I/O via asyncio.to_thread -- append_feedback_event
was previously a plain synchronous function, blocking its caller's event
loop for the duration of every write (enrichment_node/dispatch_node/
self_help_review_node/classification_node in agent/nodes.py and agent/ticket_nodes.py are all async).
Every caller (agent/nodes.py, agent/ticket_nodes.py, scripts/feedback_events.py,
scripts/feedback_export.py)
now awaits both functions.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from agent import settings
from src.config.app import cfg
from src.schema.feedback import FeedbackEvent

_LOG_PATH = Path(cfg.feedback.log_path) if cfg.feedback.log_path else settings.FEEDBACK_LOG_DEFAULT

_PG_TABLE = settings.FEEDBACK_TABLE


def _append_file_sync(event: FeedbackEvent, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(event.model_dump_json() + "\n")


def _read_file_sync(path: Path) -> list[FeedbackEvent]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [FeedbackEvent.model_validate_json(line) for line in f if line.strip()]


def _postgres_conn_string() -> str:
    """Same base Postgres instance agent/checkpointer.py's own
    _postgres_conn_string() connects to, but under cfg.feedback.postgres_schema
    -- deliberately NOT cfg.checkpointer.postgres_schema. See module
    docstring for why the two must stay separate schemas."""
    from src.tracking.mlflow_db import build_pg_uri

    uri = build_pg_uri().replace("postgresql+psycopg2://", "postgresql://")
    schema = cfg.feedback.postgres_schema
    sep = "&" if "?" in uri else "?"
    return f"{uri}{sep}options=-csearch_path%3D{schema}"


async def _ensure_postgres_table() -> None:
    """Creates cfg.feedback.postgres_schema and its one table if either is
    missing. Called on every write/read rather than once at import time
    (mirroring agent/checkpointer.py's own module-level eagerness would force
    a real Postgres connection at import time even for memory/sqlite
    deployments) -- CREATE ... IF NOT EXISTS makes the repeated call cheap
    after the first one."""
    import psycopg

    schema = cfg.feedback.postgres_schema
    plain_uri = _postgres_conn_string().split("?", 1)[0]
    async with await psycopg.AsyncConnection.connect(plain_uri, autocommit=True) as conn:
        await conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        await conn.execute(
            f'CREATE TABLE IF NOT EXISTS "{schema}".{_PG_TABLE} ('
            "id BIGSERIAL PRIMARY KEY, "
            "session_id TEXT NOT NULL, "
            "event_type TEXT NOT NULL, "
            "ts TIMESTAMPTZ NOT NULL, "
            "payload JSONB NOT NULL)"
        )


async def _append_postgres(event: FeedbackEvent) -> None:
    import psycopg

    await _ensure_postgres_table()
    async with await psycopg.AsyncConnection.connect(
        _postgres_conn_string(), autocommit=True
    ) as conn:
        await conn.execute(
            f'INSERT INTO "{cfg.feedback.postgres_schema}".{_PG_TABLE} '
            "(session_id, event_type, ts, payload) VALUES (%s, %s, %s, %s)",
            (event.session_id, event.event_type, event.timestamp, event.model_dump_json()),
        )


async def _read_postgres() -> list[FeedbackEvent]:
    import psycopg

    await _ensure_postgres_table()
    async with await psycopg.AsyncConnection.connect(
        _postgres_conn_string(), autocommit=True
    ) as conn:
        cursor = await conn.execute(
            f'SELECT payload FROM "{cfg.feedback.postgres_schema}".{_PG_TABLE} ORDER BY id'
        )
        rows = await cursor.fetchall()
    return [FeedbackEvent.model_validate_json(row[0]) for row in rows]


def retraining_fields(
    *,
    text: str | None,
    final_labels: dict[str, str],
    confirmed: dict[str, str],
    detected_language: str | None,
    corpus: str | None,
    arch: str | None,
    family: str | None,
    submission_mode: str | None,
    turn_summaries: list[str] | None = None,
    turn_sources: list[str] | None = None,
    customer_edit: dict | None = None,
) -> dict:
    """FeedbackEvent keyword arguments that make a dispatched ticket a
    training candidate (src/schema/feedback.py, schema_version 2). `text` is
    redacted here (src/tracking/pii.py), so the raw description never enters
    the feedback log; `final_labels` is agent/routing.py::final_labels(state).
    `turn_summaries` (AgentState) become description_parts, each redacted the
    same way, with `turn_sources` ("message" | "reply") matched by position
    where the agent recorded them. `customer_edit` (AgentState.customer_edit) becomes
    customer_edited_text, the description the customer submitted (led by their title when it is
    not a cut of the description), redacted the same way: the customer's own correction of the
    drafted text, direct feedback for the export."""
    from src.config.etl import GLOBAL_LANG_VOCAB
    from src.schema.feedback import (
        FEEDBACK_SCHEMA_VERSION,
        DescriptionPart,
        LabelProvenance,
        ModelIdentity,
    )
    from src.tracking.pii import PIIScrubber

    # Pattern pass only: the local-model pass is offline-only (export time),
    # never in the conversation's path.
    scrubber = PIIScrubber.from_config(llm_model="")
    redacted = scrubber.scrub(text) if text else None
    sources = list(turn_sources or [])
    parts = [
        DescriptionPart(
            text=scrubber.scrub(summary).text,
            source=sources[i] if i < len(sources) and sources[i] in ("message", "reply") else None,
        )
        for i, summary in enumerate(turn_summaries or [])
        if summary
    ]
    edited = None
    if customer_edit:
        from agent.description import truncated_title

        title, description = customer_edit["title"], customer_edit["description"]
        # A title cut from the description adds nothing; one the customer wrote leads the text.
        edited = scrubber.scrub(description if title == truncated_title(description) else f"{title}\n\n{description}").text
    return {
        "customer_edited_text": edited,
        "description_parts": parts or None,
        "schema_version": FEEDBACK_SCHEMA_VERSION,
        "submission_mode": submission_mode,
        "classified_text": redacted.text if redacted else None,
        "pii": (
            {"version": redacted.version, "counts": redacted.counts, "cleaned": redacted.cleaned}
            if redacted
            else None
        ),
        "labels": {
            head: LabelProvenance(
                label=label, source="customer_confirmed" if head in confirmed else "model"
            )
            for head, label in final_labels.items()
        },
        "detected_language": detected_language,
        "language_label": detected_language if detected_language in GLOBAL_LANG_VOCAB.values() else None,
        "model": ModelIdentity(corpus=corpus, arch=arch, family=family),
    }


async def append_feedback_event(event: FeedbackEvent, path: Path | None = None) -> None:
    """Store one event: in Postgres when the checkpointer is postgres (`path` ignored), else
    as one JSON line appended to `path` (default: the configured feedback log), off the
    event loop."""
    if cfg.checkpointer.kind == "postgres":
        await _append_postgres(event)
        return
    await asyncio.to_thread(_append_file_sync, event, path if path is not None else _LOG_PATH)


async def log_event(state: Mapping[str, Any], event_type: str, **fields: Any) -> None:
    """Store one FeedbackEvent of a conversation: its session id (settings.UNKNOWN_SESSION when
    unset), the current time and, unless `fields` gives them, the state's predictions."""
    fields.setdefault("original_predictions", state.get("predictions") or {})
    await append_feedback_event(
        FeedbackEvent(
            session_id=state.get("session_id") or settings.UNKNOWN_SESSION,
            timestamp=datetime.now(timezone.utc),
            event_type=event_type,
            **fields,
        )
    )


async def read_feedback_event_files(paths: list[Path]) -> list[tuple[Path, FeedbackEvent]]:
    """(file, event) for every event in the given JSONL files, in file order,
    always the file format, whatever cfg.checkpointer.kind says, for offline
    jobs reading logs another process wrote (e.g. src/evaluation/agent_kpi.py's
    per-run logs/feedback_events_*.jsonl)."""

    def _read_all() -> list[tuple[Path, FeedbackEvent]]:
        return [(p, e) for p in paths for e in _read_file_sync(p)]

    return await asyncio.to_thread(_read_all)


async def read_feedback_events(path: Path | None = None) -> list[FeedbackEvent]:
    """Every stored event from the same backend append_feedback_event writes to."""
    if cfg.checkpointer.kind == "postgres":
        return await _read_postgres()
    return await asyncio.to_thread(_read_file_sync, path if path is not None else _LOG_PATH)
