# pylint: disable=too-many-lines
# The orchestration of one atomic migration (fetch, step order, guard, the single write);
# the transforms live in db_migrate_transforms.py and db_migrate_log_backfills.py.
"""
MLflow DB migration: keeps the HPO experiments (ticket_cls_tfidf/mbert/xlmr/byt5) on the
current logging schema. Each pass closes dead runs and retires childless parents (behind a
deletion guard), rewrites legacy stage codes and metric keys, renames child runs and params,
recovers values lost to logging gaps (provenance-tagged where guessed), rebuilds missing
latest_metrics rows and imports the evaluation side files. Steps that no longer find anything
on the production DB are retired; the design document in docs/ lists them.

Usage
-----
  python -m src.tracking.db_migrate --dry-run --verbose   # preview (no DB changes when
                                                    # MLFLOW_PG_ENV=production, the
                                                    # default, see .env.example)
  python -m src.tracking.db_migrate --verbose             # execute

Memory
------
Evaluated lazily end to end so it fits the WSL host: tags/params/metrics are
COPY-streamed to parquet in a spool dir ($DB_MIGRATE_SPOOL_DIR, default
~/.cache/db_migrate_spool, removed on exit) and only ever scanned; the metric
history is reduced to latest values in one streamed, run-bucketed pass. Needs free
disk of roughly the size of the three tables.

Every step's output is checkpointed once and read back by its count, the
required-tag/param checks and the write, so no collect evaluates many step plans
at once; plans whose joins all key on run_id (the metric-key steps, the param
renames, both required checks, the tag diffs of the write) run one run_id hash
bucket at a time (_checkpoint_by_run). A `peak RSS N MB after <step>` line marks
each 128 MB rise of the high-water mark.
"""

import argparse
import json
import os
import re
import shutil
import tempfile
import uuid
from collections import defaultdict, namedtuple
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

try:
    import resource
except ImportError:  # not on Windows; the peak-RSS trace is then off
    resource = None  # type: ignore[assignment]

import polars as pl
from psycopg2.extras import execute_batch

from src.schema.mlflow_naming import (
    AGENT_EVAL_EXPERIMENT,
    BYT5_CONTEXT_RAW_TEST_EXPERIMENT,
    COMPUTE_COST_EXPERIMENT,
    HEAD_GLOBAL,
    METRIC_PR_AUC,
    OLD_STAGES,
    PREDICTIONS_LOGGED_TAG,
    RAW_TEST_EXPERIMENT,
    REPLICATE_IDX_TAG,
    REPLICATE_OF_TAG,
    SOURCE_RUN_ID_TAG,
    STAGES as _STAGES,
    TAG_ARCH,
    TAG_LINEAGE,
    TEACHER_FORCING_EXPERIMENT,
    TFIDF_CHAR_EXPERIMENT,
    TFIDF_SHARED_EXPERIMENT,
    test_metric_key,
)
from src.tracking.db_migrate_log_backfills import (
    _backfill_pooling_input_from_logs,
    _backfill_tfidf_n_iter_from_logs,
    _backfill_tfidf_params_from_pass_spans,
    _backfill_trial_f1_from_logs,
    _scan_model_pipeline_log,
)
from src.tracking.db_migrate_transforms import (
    Frame,
    _C_PARAMS_RENAMING,
    _GIT_COMMIT_TAG,
    _KV_SCHEMA,
    _NAIVE_UTC_SHIFTED_AFTER_START,
    _PARAM_DROP,
    _PROVENANCE_SUFFIX,
    _P_PARAMS,
    _RELABELLED_FAILED_PARENTS,
    _backfill_language_tag,
    _backfill_missing_lang,
    _backfill_tfidf_n_splits,
    _backfill_tfidf_parent_seed,
    _changed_rows,
    _correct_applied_lr_peak,
    _correct_naive_utc_end_times,
    _drop_metrics,
    _drop_transformer_only_params_from_tfidf,
    _eager,
    _enforce_required_tags,
    _extend_transformer_tags,
    _find_childless_parents,
    _find_eval_parents_to_restore,
    _flag,
    _height,
    _ids,
    _killed_status_provenance,
    _lazy,
    _lazy_io,
    _mark_unrecoverable_parent_params,
    _merge_run_corrections,
    _missing_required_params,
    _pivot_tags,
    _rename_child_params,
    _rename_child_runs,
    _rename_metrics,
    _rename_parent_params,
    _restore_provenance_tags,
    _restore_relabelled_failed_status,
    _rewrite_stage_tags,
    _split_param_upserts,
    _unrecoverable_marked_keys,
    _update_ended_parents,
    _update_failed_runs,
    _update_finished_parents,
    _update_stale_children,
)
from src.tracking.mlflow_db import (
    build_pg_uri,
    describe_pg_target,
    get_pg_connection,
    get_pg_env,
    is_production_db,
)
from src.tracking.mlflow_logging import (
    EXPERIMENT_BYT5,
    EXPERIMENT_MBERT,
    EXPERIMENT_TFIDF,
    EXPERIMENT_XLMR,
)
from utils.logging_setup import model_logger as log
from utils.paths import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    DOCS_DIR,
    LOGS_DIR,
    ROOT_DIR,
)

Experiment = namedtuple(
    "Experiment",
    ["id", "name", "artifact_location", "total_active", "finished", "running", "failed", "deleted"],
)

RegularRun = namedtuple(
    "RegularRun",
    [
        "id",
        "name",
        "status",
        "lc",
        "parent_id",
        "started",
        "ended",
        "changes",
    ],
)

OrphanRun = namedtuple(
    "OrphanRun",
    [
        "id",
        "name",
        "status",
        "lc",
        "experiment",
        "parent_id",
        "started",
        "ended",
        "reason",
        "changes",
    ],
)


@dataclass
class _MetricsDelta:
    """The metrics-side outputs `apply_migrations()` computes and `_inject()` writes:
    renamed rows, the keys they supersede, and step-indexed rows to insert."""

    renamed: Frame
    to_drop: Frame
    backfill: Frame


@dataclass
class _RunLifecycleUpdates:
    """The run status/lifecycle frames `apply_migrations()` computes and
    `_inject()` writes, bundled together purely to shrink both functions'
    signatures: each field's contents are unchanged from before this bundle
    existed."""

    ended: Frame
    stale: Frame
    finished: Frame
    failed: Frame
    # runs:correct_naive_utc_end_times and runs:restore_relabelled_failed_status merged to one
    # (run_id, status, ended) row per run (_merge_run_corrections); written before the others.
    corrected: Frame | None = None


# ── Lazy evaluation plumbing ──────────────────────────────────────────────────
# Every transform below is written against LazyFrames, and the migration keeps
# its working frames lazy end to end: tags/params/metrics are scanned from
# parquet files spooled to disk (_spool_query), long chains are cut with
# _checkpoint, and data is only materialised for counting (_resolve_change_log)
# and writing (_inject, one write set at a time). The WSL host OOM-killed the
# eager version, which held the whole ~9.77M-row metric history plus several
# full-size derivatives at once.

_SPOOL_DIR: Path | None = None


def _open_spool() -> Path:
    """Create the disk-backed spool dir ($DB_MIGRATE_SPOOL_DIR, else
    ~/.cache/db_migrate_spool). Deliberately not tempfile/`/tmp`, which can be
    tmpfs (RAM, the thing the spool exists to save), and not the repo: under WSL
    the checkout lives on /mnt/c, whose 9p mount is far slower than the
    distro's own ext4 home."""
    global _SPOOL_DIR  # pylint: disable=global-statement
    root = Path(
        os.environ.get("DB_MIGRATE_SPOOL_DIR") or Path.home() / ".cache" / "db_migrate_spool"
    )
    _SPOOL_DIR = root / uuid.uuid4().hex
    _SPOOL_DIR.mkdir(parents=True)
    return _SPOOL_DIR


def _close_spool() -> None:
    global _SPOOL_DIR  # pylint: disable=global-statement
    if _SPOOL_DIR is not None:
        shutil.rmtree(_SPOOL_DIR, ignore_errors=True)
        _SPOOL_DIR = None


def _spool_path(name: str) -> Path:
    return (_SPOOL_DIR or _open_spool()) / name


def _checkpoint(lf: Frame, name: str) -> pl.LazyFrame:
    """Evaluate `lf` once with the streaming engine into a spooled parquet file
    and return a scan of it, so later consumers neither recompute a deep plan
    nor keep its result in memory. Without an open spool (unit tests) it just
    materialises in memory."""
    if _SPOOL_DIR is None:
        return lf.lazy().collect().lazy()
    path = _spool_path(f"{name}.parquet")
    lf.lazy().sink_parquet(path, engine="streaming")
    _note_peak_rss(name)
    return pl.scan_parquet(path)


# Peak-RSS trace: one log line whenever the process high-water mark has grown by
# _PEAK_RSS_STEP_MB since the last line, naming the plan that grew it, so a run
# that comes close to the host's memory shows which step to make cheaper.
_PEAK_RSS_STEP_MB = 128

_PEAK_RSS_LOGGED = {"mb": 0}


def _note_peak_rss(label: str) -> None:
    if resource is None:
        return
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    if peak_mb - _PEAK_RSS_LOGGED["mb"] >= _PEAK_RSS_STEP_MB:
        _PEAK_RSS_LOGGED["mb"] = peak_mb
        log.info("peak RSS %d MB after %s", peak_mb, label)


# Hash buckets for _checkpoint_by_run. A group_by whose groups are nearly as many as
# the metric rows (the exact-duplicate scan keys on run_id/key/value/step) cannot
# stream: its hash table holds the whole history. One bucket at a time keeps the
# peak near 1/_RUN_BUCKETS of that.
_RUN_BUCKETS = 16


def _checkpoint_by_run(fn: Any, raw: Frame | tuple[Frame, ...], name: str) -> pl.LazyFrame:
    """_checkpoint(fn(raw)), evaluated one run_id hash bucket at a time; a tuple
    `raw` is bucketed frame by frame and passed as positional arguments. Exact only
    for an `fn` whose groups and joins never span two runs (every key it groups or
    joins by includes run_id). Without an open spool (unit tests) it is plain
    _checkpoint."""
    frames = raw if isinstance(raw, tuple) else (raw,)
    if _SPOOL_DIR is None:
        return _checkpoint(fn(*frames), name)
    bucket = pl.col("run_id").hash() % _RUN_BUCKETS
    paths = []
    for i in range(_RUN_BUCKETS):
        path = _spool_path(f"{name}_{i:02d}.parquet")
        fn(*(f.lazy().filter(bucket == i) for f in frames)).lazy().sink_parquet(
            path, engine="streaming"
        )
        paths.append(path)
    _note_peak_rss(name)
    return pl.scan_parquet(paths)

_CAND_RE = re.compile(r"^candidate_(\d+)$")

_PASS_RE = re.compile(r"^pass_(\d+)$")


# Match BOTH new (STAGES) and legacy (OLD_STAGES) codes so the migration can find
# and classify historical parent runs (their names still embed old codes).
_ALL_STAGE_CODES = tuple(dict.fromkeys([*_STAGES, *OLD_STAGES]))

_PARENT_NAME = (
    r"^hpo__\w+__(?:\w+__)?(?:"
    + "|".join(_ALL_STAGE_CODES)
    + r")_\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"
)


# New-vocabulary-only variant: a name is well-formed only if it uses a current stage
# code (run_name_conforms).
_PARENT_NAME_CURRENT = (
    r"^hpo__\w+__(?:\w+__)?(?:" + "|".join(_STAGES) + r")_\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"
)

_CHANGE_LOG: list[dict] = []


# Every child-name shape a live run may carry: a transformer trial (with the
# `_FAILED` suffix mlflow_logging appends to a failed one) or one of tf-idf's
# pass-level children. Read-only conformance check (run_name_conforms), not a
# rename target like _CHILD_NAME.
_CHILD_NAME_CONFORMING = re.compile(r"^trial__(?:\d{3,4}(?:_FAILED)?|eval|pass|log_backfill)$")


def _classify_run_name(name: str) -> str:
    if re.compile(_PARENT_NAME).match(name):
        return "hpo__<corpus>__s{N}__<timestamp>"
    if _CAND_RE.match(name):
        return "candidate_<N>"
    if _PASS_RE.match(name):
        return "pass_<N>"
    return "<other>"


def run_name_conforms(name: str | None, is_child: bool) -> bool:
    """Whether a run's name follows the current naming convention: a parent
    `hpo__<corpus>__[<model>__]<stage>_<timestamp>` with a current stage code
    (_PARENT_NAME_CURRENT), a child one of _CHILD_NAME_CONFORMING's shapes."""
    name = name or ""
    if is_child:
        return _CHILD_NAME_CONFORMING.match(name) is not None
    return re.match(_PARENT_NAME_CURRENT, name) is not None


# Experiments that hold runs this migrator has no model for. agent_eval is written by the
# agent KPI harness (src/evaluation/agent_kpi.py): a stage-less parent plus per-variant
# children carrying kpi_* metrics and no `arch`/`stage`/`corpus` tags. Everything below
# assumes HPO-shaped runs, so left in scope the arch check would soft-delete all four of its
# runs and the parent/child renamers would try to rebuild a name from null tags (found
# 2026-10-09 from a schema audit: "5 active runs missing arch"). Any audit built on a
# MlflowMigrator inherits this scope.
# system_one is written by src/evaluation/agent_system_one.py (its MLFLOW_EXPERIMENT): one
# stage-less run per zero-shot benchmark run, tagged arch=system_one, which is no architecture
# of mlflow_naming.ARCHITECTURES and has no stage, with cost and calibration metrics outside
# the `{base}__{head}__{lang}__{agg}` vocabulary next to its canonical test__ scores.
# raw_test_robustness (mlflow_naming.RAW_TEST_EXPERIMENT) is written by
# src/evaluation/model_raw_test.py: one run per promoted phase-four model scored on the
# uncleaned test twin, carrying the tf4/sh4/uh4 stage as `source_stage`, not `stage`, and
# test_raw__* scores no HPO-shaped check knows. raw_test_robustness_byt5_ctx1024
# (mlflow_naming.BYT5_CONTEXT_RAW_TEST_EXPERIMENT) holds the same kind of run for the 1,024-byte
# ByT5 arm (raw_test_robustness --experiment ticket_cls_byt5_ctx1024).
# ticket_cls_tfidf_shared (mlflow_naming.TFIDF_SHARED_EXPERIMENT) holds the shared TF-IDF arm
# (src/hpo/tfidf_arms.py): tf3/tf4-staged runs whose arch (tfidf_shared) is not
# derivable from the stage, plus that arm's raw-test runs (source_stage, no stage). Written in the
# current schema from the start, so no migration has anything to do there; left in scope, the arch
# recompute would rewrite tfidf_shared to tfidf and the stage-less raw-test runs would meet the
# HPO-shaped checks.
# ticket_cls_tfidf_char (mlflow_naming.TFIDF_CHAR_EXPERIMENT) holds the character n-gram TF-IDF
# arm (src/hpo/tfidf_arms.py), out of scope for the same reasons (arch tfidf_char on
# tf3/tf4 runs, stage-less raw-test runs).
# compute_cost (mlflow_naming.COMPUTE_COST_EXPERIMENT) is written by
# src/evaluation/model_cost_bench.py: one stage-less run per measured cell, session and note.
# ticket_cls_teacher_forcing (mlflow_naming.TEACHER_FORCING_EXPERIMENT) holds the sh3
# conditioning variant (transformer_hpo --teacher-forcing): sh3 runs whose arch
# (shared_teacher_forced) is not derivable from the stage and whose oracle_parent__* scores no
# HPO-shaped check knows; left in scope, the arch recompute would rewrite it to shared.
_NON_HPO_EXPERIMENTS: frozenset[str] = frozenset(
    {
        AGENT_EVAL_EXPERIMENT,
        "system_one",
        RAW_TEST_EXPERIMENT,
        BYT5_CONTEXT_RAW_TEST_EXPERIMENT,
        TFIDF_SHARED_EXPERIMENT,
        TFIDF_CHAR_EXPERIMENT,
        COMPUTE_COST_EXPERIMENT,
        TEACHER_FORCING_EXPERIMENT,
    }
)

# Every _inject statement not keyed on fetched run ids runs on the managed runs only (_exec_managed).
# The set above guards the fetch alone; a statement that names no run reached every experiment.
_MANAGED_RUNS_SQL = (
    " AND x.run_uuid IN (SELECT r.run_uuid FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id"
    " WHERE e.lifecycle_stage = 'active' AND e.name <> ALL(%s::text[]))"
)


def _exec_managed(cur: Any, sql: str, args: tuple[Any, ...] = ()) -> int:
    """Run `sql` (a DELETE or UPDATE whose table is aliased `x`) on the managed runs; its rowcount."""
    cur.execute(sql + _MANAGED_RUNS_SQL, (*args, sorted(_NON_HPO_EXPERIMENTS)))
    return int(cur.rowcount)


def _get_experiments(cur: Any) -> list[Experiment]:
    cur.execute(
        """
        SELECT
            e.experiment_id AS id,
            e.name,
            e.artifact_location,
            COUNT(r.run_uuid) FILTER (
                WHERE r.lifecycle_stage = 'active') AS total_active,
            COUNT(r.run_uuid) FILTER (
                WHERE r.lifecycle_stage = 'active'
                    AND r.status = 'FINISHED') AS finished,
            COUNT(r.run_uuid) FILTER (
                WHERE r.lifecycle_stage = 'active'
                    AND r.status = 'RUNNING') AS running,
            COUNT(r.run_uuid) FILTER (
                WHERE r.lifecycle_stage = 'active'
                    AND r.status IN ('FAILED', 'KILLED')) AS failed,
            COUNT(r.run_uuid) FILTER (
                WHERE r.lifecycle_stage = 'deleted') AS deleted
        FROM experiments e
        LEFT JOIN runs r ON r.experiment_id = e.experiment_id
        WHERE e.lifecycle_stage = 'active'
          AND e.name <> ALL(%s::text[])
        GROUP BY e.experiment_id, e.name, e.artifact_location
        ORDER BY e.name;
        """,
        (sorted(_NON_HPO_EXPERIMENTS),),
    )
    return [Experiment(*row) for row in cur.fetchall()]


def _get_parent_runs(cur: Any, exp: list[Experiment]) -> list[RegularRun]:
    """Scaffold only (id/name/status/lifecycle/experiment/timestamps); tags and
    params come from the whole-table spools (_fetch_all), scoped lazily. Note
    `parent` here is the experiment_id."""
    cur.execute(
        """
        SELECT
            r.run_uuid AS id,
            r.name AS run_name,
            r.status,
            r.lifecycle_stage AS lc,
            e.experiment_id as parent,
            to_timestamp(r.start_time / 1000)::timestamp(0) WITH TIME ZONE AS started,
            CASE
                WHEN r.end_time IS NOT NULL
                THEN to_timestamp(r.end_time / 1000)::timestamp(0) WITH TIME ZONE
            END AS ended
        FROM runs r
        JOIN experiments e ON e.experiment_id = r.experiment_id
        WHERE r.experiment_id = ANY(%s::integer[])
          AND NOT EXISTS (
              SELECT 1 FROM tags t
              WHERE t.run_uuid = r.run_uuid AND t.key = 'mlflow.parentRunId'
          )
        ORDER BY r.name, r.start_time;
        """,
        ([e.id for e in exp],),
    )
    return [RegularRun(*(tuple(row) + ([],))) for row in cur.fetchall()]


def _get_child_runs(cur: Any, p_runs: list[RegularRun]) -> list[RegularRun]:
    """Scaffold only, see _get_parent_runs."""
    cur.execute(
        """
        SELECT
            r.run_uuid,
            r.name,
            r.status,
            r.lifecycle_stage,
            tp.value AS parent_id,
            to_timestamp(r.start_time / 1000)::timestamp(0) WITH TIME ZONE AS started,
            CASE
                WHEN r.end_time IS NOT NULL
                THEN to_timestamp(r.end_time / 1000)::timestamp(0) WITH TIME ZONE
            END AS ended
        FROM runs r
        JOIN tags tp ON tp.run_uuid = r.run_uuid AND tp.key = 'mlflow.parentRunId'
        WHERE tp.value = ANY(%s::text[])
        ORDER BY r.name;
        """,
        ([p.id for p in p_runs],),
    )
    return [RegularRun(*(tuple(row) + ([],))) for row in cur.fetchall()]


def _get_orphaned_runs(
    cur: Any, p_runs: list[RegularRun], c_runs: list[RegularRun]
) -> list[OrphanRun]:
    """Scaffold only, see _get_parent_runs. The three UNION ALL branches'
    own JOINs (matching by mlflow.parentRunId's VALUE, or checking existence)
    are ordinary indexed joins, not correlated subqueries, only the retired
    per-row tags/params/metrics aggregation was.

    Every branch skips _NON_HPO_EXPERIMENTS, the same set _get_experiments drops.
    Without that, "unexpected_parent" (any top-level run outside the scoped
    parents) pulled the agent_eval KPI parents back in, and a since-retired arch check
    soft-deleted all of them while their children, never fetched, stayed active
    (found 2026-10-17: 11 agent_eval parents and both system_one runs deleted,
    deleted_time NULL, i.e. by this module's raw UPDATE, not by MLflow)."""
    excluded = sorted(_NON_HPO_EXPERIMENTS)
    cur.execute(
        """
        WITH orphans AS (
            SELECT
                r.run_uuid,
                r.name,
                r.status,
                r.lifecycle_stage,
                e.name,
                tp.value,
                to_timestamp(r.start_time / 1000)::timestamp(0) WITH TIME ZONE AS started,
                CASE
                    WHEN r.end_time IS NOT NULL
                    THEN to_timestamp(r.end_time / 1000)::timestamp(0) WITH TIME ZONE
                END AS ended,
                'grandchild'
            FROM runs r
            JOIN experiments e ON e.experiment_id = r.experiment_id
            JOIN tags tp ON tp.run_uuid = r.run_uuid AND tp.key = 'mlflow.parentRunId'
            WHERE e.lifecycle_stage = 'active'
              AND e.name <> ALL(%s::text[])
              AND r.lifecycle_stage = 'active'
              AND tp.value = ANY(%s::text[])

            UNION ALL

            SELECT
                r.run_uuid,
                r.name,
                r.status,
                r.lifecycle_stage,
                e.name,
                NULL,
                to_timestamp(r.start_time / 1000)::timestamp(0) WITH TIME ZONE AS started,
                CASE
                    WHEN r.end_time IS NOT NULL
                    THEN to_timestamp(r.end_time / 1000)::timestamp(0) WITH TIME ZONE
                END AS ended,
                'unexpected_parent'
            FROM runs r
            JOIN experiments e ON e.experiment_id = r.experiment_id
            WHERE e.lifecycle_stage = 'active'
              AND e.name <> ALL(%s::text[])
              AND r.lifecycle_stage = 'active'
              AND r.run_uuid != ALL(%s::text[])
              AND NOT EXISTS (
                  SELECT 1 FROM tags t
                  WHERE t.run_uuid = r.run_uuid AND t.key = 'mlflow.parentRunId'
              )

            UNION ALL

            SELECT
                r.run_uuid,
                r.name,
                r.status,
                r.lifecycle_stage,
                e.name,
                tp.value,
                to_timestamp(r.start_time / 1000)::timestamp(0) WITH TIME ZONE AS started,
                CASE
                    WHEN r.end_time IS NOT NULL
                    THEN to_timestamp(r.end_time / 1000)::timestamp(0) WITH TIME ZONE
                END AS ended,
                'missing_parent'
            FROM runs r
            JOIN experiments e ON e.experiment_id = r.experiment_id
            JOIN tags tp ON tp.run_uuid = r.run_uuid AND tp.key = 'mlflow.parentRunId'
            WHERE e.lifecycle_stage = 'active'
              AND e.name <> ALL(%s::text[])
              AND r.lifecycle_stage = 'active'
              -- Parent unreachable by this migration: nonexistent, OR stranded in
              -- a deleted experiment (e.g. children moved to ticket_cls_mbert/xlmr
              -- while their parents stayed in the deleted ticket_cls_subword).
              -- Parents in active experiments are always fetched by
              -- _get_parent_runs regardless of their own lifecycle_stage, so this
              -- never overlaps with _get_child_runs' children.
              AND NOT EXISTS (
                  SELECT 1
                  FROM runs p
                  JOIN experiments pe ON pe.experiment_id = p.experiment_id
                  WHERE p.run_uuid = tp.value
                    AND pe.lifecycle_stage = 'active'
              )
        )
        SELECT * FROM orphans;
        """,
        (excluded, [c.id for c in c_runs], excluded, [p.id for p in p_runs], excluded),
    )
    return [OrphanRun(*(tuple(row) + ([],))) for row in cur.fetchall()]


@_lazy_io
def _latest_metrics(raw: pl.LazyFrame) -> pl.LazyFrame:
    """Latest value per (run_id, key): highest step, ties broken by highest
    timestamp. The same tie-break as the retired server-side `DISTINCT ON (key)
    ... ORDER BY key, step DESC, timestamp DESC`. Written as a per-group sort_by
    rather than a global sort so the streaming engine never holds the whole
    metric history in memory."""
    return raw.group_by("run_id", "key").agg(pl.col("value").sort_by("step", "timestamp").last())


def _fetch_runs(cur: Any, experiments: list[Experiment]) -> pl.DataFrame:
    """The run scaffold (~91k rows, one per run) for every run in scope: parents,
    their children, and the three orphan classes. Small enough to stay eager."""
    p_rows = _get_parent_runs(cur, experiments)
    c_rows = _get_child_runs(cur, p_rows)
    o_rows = _get_orphaned_runs(cur, p_rows, c_rows)
    all_rows: list[RegularRun | OrphanRun] = [*p_rows, *c_rows, *o_rows]
    runs = pl.DataFrame(
        {
            "run_id": [r.id for r in all_rows],
            "name": [r.name for r in all_rows],
            "status": [r.status for r in all_rows],
            "lc": [r.lc for r in all_rows],
            "parent_id": [r.parent_id for r in all_rows],
            "started": [r.started for r in all_rows],
            "ended": [r.ended for r in all_rows],
            "run_type": (
                ["parent"] * len(p_rows) + ["child"] * len(c_rows) + ["orphan"] * len(o_rows)
            ),
            "reason": ([None] * (len(p_rows) + len(c_rows)) + [r.reason for r in o_rows]),
        },
        strict=False,
        schema=_RUN_SCHEMA,
    )
    # The SQL casts to TIMESTAMP WITH TIME ZONE, so psycopg2 hands back tz-aware
    # datetimes and polars infers a UTC-aware dtype despite the schema; strip it
    # back to the module's naive-UTC convention (see _NOW_NAIVE).
    return runs.with_columns(
        pl.col("started").dt.replace_time_zone(None),
        pl.col("ended").dt.replace_time_zone(None),
    )


def _spool_query(
    cur: Any, query: str, schema: dict[str, Any], name: str, parts: int = 1
) -> pl.LazyFrame:
    """Stream `query`'s result to parquet in the spool dir and return a lazy scan
    of it. Postgres COPY (CSV) avoids per-row Python marshalling; the CSV goes to
    disk, never into Python memory, and is converted to parquet by the streaming
    engine, so the ~9.77M-row metrics table is never materialised.
    Whole-table and unconditional on purpose: inlining a ~91k-run_id literal
    array into the COPY text (copy_expert can't bind parameters) cost more than
    the read itself. Scoping happens lazily in MlflowMigrator._stage_frames.

    `parts` > 1 (a power of two) splits the result by a hash of `run_uuid`, which
    `query` must select, into that many COPYs, each converted on its own: the
    conversion's peak follows the size of one CSV (2026-11-06 production dry run:
    about 2.7 GB for the whole metrics history in one file, the COPY itself under
    0.13 GB). Every row falls in exactly one part, so the scan is the same table."""
    queries = [(query, name)]
    if parts > 1:
        bucket = f"hashtext(q.run_uuid) & {parts - 1}"
        queries = [
            (f"SELECT * FROM ({query}) q WHERE ({bucket}) = {i}", f"{name}_{i:02d}")
            for i in range(parts)
        ]
    parts_out = []
    for part_query, part_name in queries:
        csv = _spool_path(f"{part_name}.csv")
        with csv.open("wb") as fh:
            cur.copy_expert(f"COPY ({part_query}) TO STDOUT WITH (FORMAT csv)", fh)
        _note_peak_rss(f"{part_name} COPY")
        if csv.stat().st_size == 0:
            lf = pl.LazyFrame(schema=schema)
        else:
            lf = pl.scan_csv(
                csv, has_header=False, new_columns=list(schema), schema_overrides=schema
            )
        parts_out.append(_checkpoint(lf, part_name))
        csv.unlink()
    return parts_out[0] if len(parts_out) == 1 else pl.concat(parts_out)


_RUN_SCHEMA = {
    "run_id": pl.String,
    "name": pl.String,
    "status": pl.String,
    "lc": pl.String,
    "parent_id": pl.String,
    "started": pl.Datetime,
    "ended": pl.Datetime,
    "run_type": pl.String,
    "reason": pl.String,
}

_RAW_METRIC_SCHEMA = {
    "run_id": pl.String,
    "key": pl.String,
    "value": pl.Float64,
    "step": pl.Int64,
    "timestamp": pl.Int64,
}


# COPYs of the metric history (see _spool_query): about a quarter of the 9.77M rows each.
_METRIC_COPY_PARTS = 4


def _fetch_all(cur: Any) -> tuple[pl.LazyFrame, pl.LazyFrame, pl.LazyFrame]:
    """Every row of tags, params and metrics (full history, with timestamps),
    each as a lazy scan over its own spooled parquet file. The tags/params
    scans also serve the "missing_parent" orphan-ancestor lookup, a different
    subset than the main scope, so they are fetched once, unconditionally."""
    return (
        _spool_query(cur, "SELECT run_uuid, key, value FROM tags", _KV_SCHEMA, "all_tags"),
        _spool_query(cur, "SELECT run_uuid, key, value FROM params", _KV_SCHEMA, "all_params"),
        _spool_query(
            cur,
            "SELECT run_uuid, key, value, step, timestamp FROM metrics",
            _RAW_METRIC_SCHEMA,
            "all_metrics",
            parts=_METRIC_COPY_PARTS,
        ),
    )


def _epoch_ms_utc(ended: datetime) -> int:
    """MLflow's end_time (epoch milliseconds) of an `ended` value: naive UTC by the module's
    convention (_NOW_NAIVE), or UTC-aware."""
    return int(ended.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _fetch_stored_run_ends(cur: Any, run_ids: Sequence[str]) -> pl.DataFrame:
    """run_id, status, end_ms of `run_ids` as the runs table holds them, read-only (also in a
    dry run). _fetch_runs rounds end_time to whole seconds, which hides the migrator's
    fingerprint, so the gates that test it read the stored milliseconds here."""
    rows: list[tuple[str, str, int | None]] = []
    for batch in _batches(run_ids):
        cur.execute(
            "SELECT run_uuid, status, end_time FROM runs WHERE run_uuid = ANY(%s)", (batch,)
        )
        rows.extend(cur.fetchall())
    return pl.DataFrame(
        rows,
        schema={"run_id": pl.String, "status": pl.String, "end_ms": pl.Int64},
        orient="row",
    )


@_lazy_io
def _report_missing_tags(missing_tags: pl.LazyFrame, tags: pl.LazyFrame) -> None:
    context = _pivot_tags(tags, ["model_family", "corpus"])
    summary = (
        # Lists are never empty (one row per run still missing a tag); False also keeps an empty
        # one from becoming a None row that the report's format string cannot print.
        missing_tags.explode("missing_tags", empty_as_null=False)
        .rename({"missing_tags": "missing_tag"})
        .join(context, on="run_id", how="left")
        .group_by("model_family", "corpus", "missing_tag")
        .agg(pl.len().alias("n_runs"))
        .sort(["model_family", "corpus", "missing_tag"], nulls_last=True)
        .with_columns(
            pl.col("model_family").fill_null("(unknown)"),
            pl.col("corpus").fill_null("(unknown)"),
        )
        .collect()
    )
    print("\n--- Missing required tags (by model_family / corpus) ---")
    current_key = None
    for row in summary.iter_rows(named=True):
        key = (row["model_family"], row["corpus"])
        if key != current_key:
            current_key = key
            print(f"  {row['model_family']} / {row['corpus']}")
        print(f"    {row['missing_tag']:<35}  {row['n_runs']:>6} runs")

    # Diagnostic-only, not a backfill: how many of these still-missing-tag
    # runs even carry MLflow's automatic mlflow.source.git.commit tag - tells
    # us whether a commit-window inference (e.g. "predates the flattened-head
    # commit, so head can't be that value") is viable at all before any such
    # logic gets written, rather than assuming the tag is there.
    _print_commit_tag_coverage(missing_tags, tags, "still-missing-tag")


def _print_commit_tag_coverage(missing: pl.LazyFrame, tags: pl.LazyFrame, label: str) -> None:
    """How many of the `missing` report's runs carry mlflow.source.git.commit."""
    commit_tags = _ids(tags.filter(pl.col("key") == _GIT_COMMIT_TAG))
    n_with_commit = _height(missing.join(commit_tags, on="run_id", how="semi"))
    print(f"\n  {n_with_commit}/{_height(missing)} {label} runs carry {_GIT_COMMIT_TAG}")


@_lazy_io
def _report_missing_params(missing_params: pl.LazyFrame, tags: pl.LazyFrame) -> None:
    model_family = tags.filter(pl.col("key") == "model_family").select(
        "run_id", pl.col("value").alias("model_family")
    )
    summary = (
        missing_params.explode("missing_params", empty_as_null=False)  # see _report_missing_tags
        .rename({"missing_params": "missing_param"})
        .join(model_family, on="run_id", how="left")
        .group_by("model_family", "missing_param")
        .agg(pl.len().alias("n_runs"))
        .sort(["model_family", "missing_param"], nulls_last=True)
        .with_columns(pl.col("model_family").fill_null("(unknown)"))
        .collect()
    )
    print("\n--- Missing required params (by model_family) ---")
    current_family = None
    for row in summary.iter_rows(named=True):
        if row["model_family"] != current_family:
            current_family = row["model_family"]
            print(f"  {current_family}")
        print(f"    {row['missing_param']:<35}  {row['n_runs']:>6} runs")

    _print_commit_tag_coverage(missing_params, tags, "still-missing-params")


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unified MLflow DB migration, 4 experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Preview only: never writes to PostgreSQL when MLFLOW_PG_ENV is "
            "production (the default). If MLFLOW_PG_ENV=test, writes are applied "
            "so the run can be verified against a disposable database."
        ),
    )
    p.add_argument("--verbose", action="store_true", help="Extra per-run detail in log output")
    return p.parse_args()


@_lazy_io
def _apply_guessed_backfill(
    step: str, raw: pl.LazyFrame, existing: pl.LazyFrame
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Split a provenance-tagged backfill's rows into genuinely new (run_id, key)
    pairs (INSERT-safe) vs pairs whose value must be UPDATEd in place (a stronger
    guess superseding an earlier one, marker included), and log both halves.

    _changed_rows first: otherwise a byte-identical re-guess, kept a candidate by
    its own provenance marker, would be re-UPDATEd on every future run.

    Both halves are checkpointed: the count, the required-param check and the write
    then read them back instead of re-running the backfill's plan each time."""
    name = step.replace(":", "_")
    diff = _changed_rows(existing, _checkpoint(raw, f"{name}_raw"))
    new_rows, changed = _split_param_upserts(existing, diff)
    new_rows = _log(step, _checkpoint(new_rows, f"{name}_new"))
    changed = _log(f"{step}:updated", _checkpoint(changed, f"{name}_updated"))
    return new_rows, changed


# (entry, frame to count) for _CHANGE_LOG entries whose row count is still lazy.
_PENDING_COUNTS: list[tuple[dict, pl.LazyFrame]] = []


def _log_line(entry: dict) -> None:
    # Width fits the longest step name ("runs:soft_delete_linux_bugs_missing_flattened",
    # 47 chars); bump it together with _print_verbose_summary's matching width.
    hint = f"  ({entry['hint']})" if entry["hint"] else ""
    log.info("%-48s  %d rows%s", entry["step"], entry["n"], hint)


def _log(step: str, df: Any, *, hint: str = "", count: Frame | None = None) -> Any:
    """Record a pipeline step in _CHANGE_LOG with its row count (`count`'s if
    given, else `df`'s) and pass `df` through. A lazy frame's count is deferred
    to _resolve_change_log, so logging never forces an early collect."""
    target = count if count is not None else df
    entry: dict[str, Any] = {"step": step, "n": None, "hint": hint}
    _CHANGE_LOG.append(entry)
    if isinstance(target, pl.LazyFrame):
        _PENDING_COUNTS.append((entry, target))
    else:
        entry["n"] = len(target)
        _log_line(entry)
    return df


def _resolve_change_log() -> None:
    """Count every deferred _CHANGE_LOG entry, one streamed count at a time so
    only one plan is ever being evaluated, then log them in step order."""
    for entry, lf in _PENDING_COUNTS:
        entry["n"] = _height(lf)
        _note_peak_rss(f"counting {entry['step']}")
    for entry, _ in _PENDING_COUNTS:
        _log_line(entry)
    _PENDING_COUNTS.clear()


def _exec_many(cur: Any, sql: str, df: Frame, cols: list[str]) -> None:
    """execute_batch (psycopg2.extras) over `df`'s `cols` (in that order): a
    no-op when `df` is empty, matching every `_inject` write step's existing
    `if len(df): ...` guard.

    Was cur.executemany(sql, ...), which psycopg2 sends as one round trip per
    row rather than batching: execute_batch pipelines rows into
    page_size=1000 multi-statement round trips instead. Not execute_values:
    that only works for a single multi-row INSERT ... VALUES (rewriting the
    SQL template), while _exec_many's ~15 call sites are a mix of INSERT/
    UPDATE/DELETE: execute_batch pipelines whatever statement it's given,
    uniformly. A lazy `df` is collected here, right before its write, so only
    one write set is materialised at a time."""
    lf = df.lazy()
    # An empty frame is a no-op even when it lacks `cols` (e.g. a placeholder schema).
    if not set(cols) <= set(lf.collect_schema().names()) and _height(lf) == 0:
        return
    rows = lf.select(cols).collect(engine="streaming")
    if len(rows):
        execute_batch(cur, sql, rows.iter_rows(), page_size=1000)
    _note_peak_rss(f"writing {' '.join(sql.split()[:3])}")


# Each arg is a distinct migration-summary frame this one-shot script prints
# - not worth a bundle dataclass for a single call site.
def _print_key_diff(old_keys: set[str], new_keys: set[str]) -> None:
    print(f"\n--- Metric names ---  ({len(old_keys)} before  →  {len(new_keys)} after)")
    introduced = new_keys - old_keys
    retired = old_keys - new_keys
    if introduced:
        print("  Introduced:")
        for k in sorted(introduced):
            print(f"    + {k}")
    if retired:
        print("  Retired:")
        for k in sorted(retired):
            print(f"    - {k}")
    if not introduced and not retired:
        print("  (no changes)")


# pylint: disable-next=too-many-locals
@_lazy_io
def _print_verbose_summary(
    experiments: list[Experiment],
    runs: pl.LazyFrame,
    df_m: pl.LazyFrame,
    metrics_renamed: pl.LazyFrame,
    metrics_to_drop: pl.LazyFrame,
    metrics_backfill: pl.LazyFrame,
    change_log: list[dict],
) -> None:
    type_counts = dict(runs.group_by("run_type").len().collect().iter_rows())

    print("\n" + "=" * 60)
    print("MIGRATION SUMMARY")
    print("=" * 60)

    print(f"\nExperiments ({len(experiments)}):")
    for e in experiments:
        print(
            f"  {e.name:<40}"
            f"  active={e.total_active}  finished={e.finished}"
            f"  running={e.running}  failed={e.failed}"
        )
    print(
        f"\nRuns fetched:  "
        f"{type_counts.get('parent', 0)} parent  |  "
        f"{type_counts.get('child', 0)} child  |  "
        f"{type_counts.get('orphan', 0)} orphan"
    )

    # Metric key diff: original DB keys vs (df_m ∪ metrics_renamed) − metrics_to_drop (the
    # recovered trial scores are listed separately under "Metric backfill").
    def _keys(lf: pl.LazyFrame) -> set[str]:
        return set(lf.select(pl.col("key").unique()).collect(engine="streaming")["key"].to_list())

    old_keys = _keys(df_m)
    # Keys that still have at least one row after the drop. A key is retired only when EVERY row
    # of it goes: the 2026-10-18 dry run printed f1__queue__all__m as retired because 15 linux_bugs
    # rows (renamed to flattened) were dropped, while ~30k multi_lang rows keep it.
    new_keys = _keys(
        df_m.select("run_id", "key").join(
            metrics_to_drop.select("run_id", "key"), on=["run_id", "key"], how="anti"
        )
    ) | _keys(metrics_renamed)
    _print_key_diff(old_keys, new_keys)

    # Legacy parent summaries queued for deletion WITHOUT replacement
    # (candidate_f1_macro / p1_* / best_f1_mean etc. - deliberate data loss,
    # surfaced here so a dry-run makes the decision visible).
    legacy_parent_drops = (
        metrics_to_drop.join(
            runs.filter(pl.col("run_type") == "parent").select("run_id"), on="run_id", how="inner"
        )
        .group_by("key")
        .len()
        .sort("len", descending=True)
        .collect()
    )
    if len(legacy_parent_drops):
        print("\n--- Parent metrics queued for deletion (no replacement) ---")
        for key, cnt in legacy_parent_drops.iter_rows():
            print(f"    - {key:<40}  {cnt} runs")

    metrics_backfill = metrics_backfill.collect()
    if len(metrics_backfill):
        n_runs = metrics_backfill["run_id"].n_unique()
        print(f"\n--- Metric backfill ---  {len(metrics_backfill)} rows across {n_runs} runs")
        for key, cnt in metrics_backfill.group_by("key").len().sort("key").iter_rows():
            print(f"    - {key:<30}  {cnt} rows")

    # Run-name schema
    schema_counts: defaultdict[str, int] = defaultdict(int)
    for name in runs.select("name").collect()["name"].to_list():
        schema_counts[_classify_run_name(name or "")] += 1
    print("\n--- Run-name schema ---")
    for schema, cnt in sorted(schema_counts.items(), key=lambda x: -x[1]):
        print(f"  {schema:<45}  {cnt} runs")

    # Per-step change log
    print(f"\n--- Pipeline steps ({len(change_log)} total) ---")
    for entry in change_log:
        hint = f"  ({entry['hint']})" if entry["hint"] else ""
        print(f"  {entry['step']:<48}  {entry['n']:>6} rows{hint}")

    print()


# ── Deletion safety: protected runs and declared scopes ───────────────────────
# 2026-10-18: runs:retire_childless_parents soft-deleted both sh4 runs (xlmr 00b3a2a6,
# mbert 39e9837f) and with them every Chapter 7 table. The finder predates the eval
# stages: sh4/uh4 log ONE top-level run with no children, and their seed replicates
# (`replicate_of`, transformer_stage_replicates' create_corpus_run) are more top-level runs
# with no children, so each of them reads as "childless". Two guards now sit between
# every run-deleting step and _inject (MlflowMigrator._guard_deletions):
#   * a protected set no deleting step may touch (_protected_run_ids);
#   * a declared scope per step (_DELETE_SCOPES). A condemned run outside its step's
#     scope, or one whose experiment/run type cannot be resolved, is refused, never
#     deleted (fail closed). A step without a declared scope deletes nothing.
# Refusals are reported, not raised: the rest of the pass (the language-tag backfill)
# still runs. The per step x experiment x stage table (_log_deletion_report) prints in
# the dry run too, so the deletions are reviewed before the real run.
_EVAL_STAGES = frozenset({"tf4", "sh4", "uh4"})

_SOURCE_RUN_ID_TAG = SOURCE_RUN_ID_TAG


# A serving promotion's promote_<corpus>_<family> run: a childless top-level run
# in the family's experiment with no `stage` tag, so it reads as "childless" by design.
_PURPOSE_TAG, _SERVING_PROMOTION = "purpose", "serving_promotion"


# best_mean.manifest.json and its siblings (promote_checkpoint_pool's write_checkpoint_manifest).
_MANIFEST_GLOB = "**/*.manifest.json"

_TFIDF_EXPERIMENTS = frozenset({EXPERIMENT_TFIDF, "tf_idf_p1_auto"})

_TRANSFORMER_EXPERIMENTS = frozenset(
    {EXPERIMENT_MBERT, EXPERIMENT_XLMR, EXPERIMENT_BYT5, "subword_encoder_s1", "ticket_cls_subword"}
)

_HPO_EXPERIMENTS = _TFIDF_EXPERIMENTS | _TRANSFORMER_EXPERIMENTS


# Every search-phase code, canonical and legacy; the eval stages are never in scope.
_SEARCH_STAGES: frozenset[str | None] = frozenset(
    s for s in _ALL_STAGE_CODES if s not in _EVAL_STAGES
)

_ANY_RUN_TYPE = frozenset({"parent", "child", "orphan"})


@dataclass(frozen=True)
class _DeleteScope:
    """What one run-deleting step may delete. `stages` holds the final (rewritten) stage
    tag values; a None member admits a run with no stage tag at all, which only the
    legacy-cleanup steps (whose targets predate stage tagging) declare."""

    experiments: frozenset[str]
    stages: frozenset[str | None]
    run_types: frozenset[str]

_DELETE_SCOPES: dict[str, _DeleteScope] = {
    "runs:retire_childless_parents": _DeleteScope(
        _HPO_EXPERIMENTS, _SEARCH_STAGES | {None}, frozenset({"parent"})
    ),
    "runs:failed_runs": _DeleteScope(_HPO_EXPERIMENTS, _SEARCH_STAGES | {None}, _ANY_RUN_TYPE),
}

_VERDICT_DELETE, _VERDICT_PROTECTED, _VERDICT_OUT_OF_SCOPE = "delete", "protected", "out_of_scope"


def _manifest_run_ids(root: Path | None = None) -> pl.LazyFrame:
    """`run_id` of every checkpoint manifest under `root`. Read straight from the JSON
    rather than through checkpoint_layout.read_checkpoint_manifest: that one hashes
    the multi-GB .pt and returns None on a mismatch, while a stale manifest still names
    the run a later stage was built from, which is exactly what must survive."""
    root = CHECKPOINTS_DIR if root is None else root
    ids: set[str] = set()
    if not root.exists():
        log.warning(
            "deletion guard: %s does not exist, no checkpoint manifest protects a run", root
        )
    else:
        for path in sorted(root.glob(_MANIFEST_GLOB)):
            try:
                run_id = json.loads(path.read_text()).get("run_id")
            except (OSError, ValueError, AttributeError) as exc:
                log.warning("deletion guard: unreadable manifest %s (%s)", path, exc)
                continue
            if run_id:
                ids.add(str(run_id))
    return pl.LazyFrame({"run_id": sorted(ids)}, schema={"run_id": pl.String})


@_lazy_io
def _protected_run_ids(
    runs: pl.LazyFrame, tags: pl.LazyFrame, manifest_ids: pl.LazyFrame
) -> pl.LazyFrame:
    """run_ids no deleting step may touch: stage in _EVAL_STAGES, any `replicate_of`
    run, any serving-promotion run (`purpose=serving_promotion`), any run a checkpoint
    manifest or another run's `source_run_id` tag names, plus the descendants of those
    (tf4's per-head children may lack their own stage tag) and their ancestors (a parent
    must not go "childless" around a kept child). Ancestors and descendants are walked
    separately, so a protected trial does not pull in its siblings through the shared
    parent."""
    seeds = pl.concat(
        [
            _ids(
                tags.filter((pl.col("key") == "stage") & pl.col("value").is_in(list(_EVAL_STAGES)))
            ),
            _ids(tags.filter(pl.col("key") == REPLICATE_OF_TAG)),
            _ids(
                tags.filter(
                    (pl.col("key") == _PURPOSE_TAG) & (pl.col("value") == _SERVING_PROMOTION)
                )
            ),
            tags.filter(pl.col("key") == _SOURCE_RUN_ID_TAG).select(
                pl.col("value").alias("run_id")
            ),
            manifest_ids.select("run_id"),
        ]
    ).unique()
    # A parent's parent_id column holds its experiment_id, not a run: never an edge.
    edges = runs.filter(pl.col("run_type") != "parent").select("run_id", "parent_id")
    down = up = seeds
    for _ in range(2):  # grandchildren are the deepest nesting
        down = pl.concat(
            [
                down,
                edges.join(down.rename({"run_id": "parent_id"}), on="parent_id", how="semi").select(
                    "run_id"
                ),
            ]
        ).unique()
        up = (
            pl.concat(
                [
                    up,
                    edges.join(up, on="run_id", how="semi").select(
                        pl.col("parent_id").alias("run_id")
                    ),
                ]
            )
            .drop_nulls()
            .unique()
        )
    # Only runs this pass can see: a manifest may name a run in another experiment.
    return pl.concat([down, up]).unique().join(_ids(runs), on="run_id", how="semi")


@_lazy_io
def _run_scope_attrs(
    runs: pl.LazyFrame,
    tags: pl.LazyFrame,
    experiments: list[Experiment],
    run_experiments: pl.LazyFrame | None = None,
) -> pl.LazyFrame:
    """run_id, run_type, experiment (name), stage for every run in `runs`. The
    experiment comes from `run_experiments` (run_id, experiment; prepare() reads it from
    `runs.experiment_id`) where given, else through the parent chain: a parent's
    parent_id is its experiment_id, a child inherits its parent's, a grandchild its
    grandparent's. A run neither resolves (an orphan without the SQL map) stays null,
    which every scope refuses."""
    exp_names = pl.LazyFrame(
        {"_exp_id": [str(e.id) for e in experiments], "experiment": [e.name for e in experiments]},
        schema={"_exp_id": pl.String, "experiment": pl.String},
    )
    known = (
        runs.filter(pl.col("run_type") == "parent")
        .select("run_id", pl.col("parent_id").alias("_exp_id"))
        .join(exp_names, on="_exp_id", how="inner")
        .select("run_id", "experiment")
    )
    non_parents = runs.filter(pl.col("run_type") != "parent").select("run_id", "parent_id")
    for _ in range(2):
        inherited = non_parents.join(
            known.rename({"run_id": "parent_id"}), on="parent_id", how="inner"
        ).select("run_id", "experiment")
        known = pl.concat([known, inherited]).unique("run_id", keep="first")
    if run_experiments is not None:
        known = pl.concat([run_experiments.select("run_id", "experiment"), known]).unique(
            "run_id", keep="first"
        )
    return (
        runs.select("run_id", "run_type")
        .join(known, on="run_id", how="left")
        .join(_pivot_tags(tags, ["stage"]), on="run_id", how="left")
    )


@_lazy_io
def _guard_deletions(
    step: str,
    condemned: pl.LazyFrame,
    attrs: pl.LazyFrame,
    protected: pl.LazyFrame,
    scope: _DeleteScope | None,
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """(run_ids `step` may really delete, its report rows). Every condemned run gets one
    verdict: `protected` (in _protected_run_ids), `out_of_scope` (outside `scope`, an
    unresolved experiment/run type, or no scope declared at all), else `delete`."""
    if scope is None:
        in_scope = pl.lit(False)
    else:
        stage_ok = pl.col("stage").is_in([s for s in scope.stages if s is not None])
        if None in scope.stages:
            stage_ok = stage_ok | pl.col("stage").is_null()
        in_scope = (
            pl.col("experiment").is_in(list(scope.experiments))
            & pl.col("run_type").is_in(list(scope.run_types))
            & stage_ok
        ).fill_null(False)
    rows = _flag(
        condemned.select("run_id").unique().join(attrs, on="run_id", how="left"),
        protected,
        "_protected",
    ).with_columns(
        pl.when(pl.col("_protected"))
        .then(pl.lit(_VERDICT_PROTECTED))
        .when(~in_scope)
        .then(pl.lit(_VERDICT_OUT_OF_SCOPE))
        .otherwise(pl.lit(_VERDICT_DELETE))
        .alias("verdict")
    )
    report = (
        rows.group_by("experiment", "stage", "verdict")
        .agg(pl.len().cast(pl.Int64).alias("n"))
        .select(pl.lit(step).alias("step"), "experiment", "stage", "verdict", "n")
    )
    return rows.filter(pl.col("verdict") == _VERDICT_DELETE).select("run_id"), report


def _log_deletion_report(report: pl.DataFrame) -> None:
    """The per step x experiment x stage table of every run a deleting step condemned,
    with its verdict; only `delete` rows are written. Printed in dry runs too."""
    if report.is_empty():
        log.info("deletion report: no run condemned by any step")
        return
    log.info("deletion report (step x experiment x stage; only 'delete' rows are written):")
    log.info("  %-52s  %-20s  %-6s  %-12s  %7s", "step", "experiment", "stage", "verdict", "runs")
    for r in report.sort("step", "experiment", "stage", "verdict", nulls_last=True).iter_rows(
        named=True
    ):
        log.info(
            "  %-52s  %-20s  %-6s  %-12s  %7d",
            r["step"], r["experiment"] or "?", r["stage"] or "-", r["verdict"], r["n"],
        )  # fmt: skip
    totals = report.group_by("verdict").agg(pl.col("n").sum()).sort("verdict")
    log.info("deletion report totals: %s", ", ".join(f"{v}={n}" for v, n in totals.iter_rows()))


# ── metrics:backfill_pr_auc ───────────────────────────────────────────────────
# Requested by the PR-curves session: sh4/uh4 runs logged before pr_curves existed get
# their canonical test__pr_auc__{head}__{lang}__m metrics from the predictions artifact.
# Written through MlflowClient (metrics plus a figure artifact), so it runs AFTER the
# main transaction commits: a run restored by runs:restore_eval_parents (the only
# candidate today, mbert 39e9837f) must be active before MLflow accepts its metrics.
# Old tf4 `pr_auc_{lang}` metrics have no head mapping and are left as they are.
_PR_AUC_STAGES = frozenset({"sh4", "uh4"})

_PR_AUC_METRIC_PREFIX = f"test__{METRIC_PR_AUC}__"

_PR_AUC_SOURCE_KEY = f"{METRIC_PR_AUC}{_PROVENANCE_SUFFIX}"

_PR_AUC_SOURCE = "backfill:pr_curves"

_PREDICTIONS_LOGGED_TAG = PREDICTIONS_LOGGED_TAG


@_lazy_io
def _find_pr_auc_backfill_candidates(
    runs: pl.LazyFrame, tags: pl.LazyFrame, metrics: pl.LazyFrame
) -> pl.LazyFrame:
    """Active, non-replicate sh4/uh4 runs tagged predictions_logged=true without any
    test__pr_auc__* metric: run_id, stage, corpus, model_name, arch. `runs` must already
    carry this pass's restores (lc=active)."""
    keys = ["stage", "corpus", "model_name", TAG_ARCH, _PREDICTIONS_LOGGED_TAG, REPLICATE_OF_TAG]
    has_pr_auc = _ids(metrics.filter(pl.col("key").str.starts_with(_PR_AUC_METRIC_PREFIX)))
    return (
        runs.filter(pl.col("lc") != "deleted")
        .select("run_id")
        .join(_pivot_tags(tags, keys), on="run_id", how="inner")
        .filter(
            pl.col("stage").is_in(list(_PR_AUC_STAGES))
            & (pl.col(_PREDICTIONS_LOGGED_TAG).str.to_lowercase() == "true").fill_null(False)
            & pl.col(REPLICATE_OF_TAG).is_null()
        )
        .join(has_pr_auc, on="run_id", how="anti")
        .select("run_id", "stage", "corpus", "model_name", TAG_ARCH)
    )


def _backfill_pr_auc(
    candidates: pl.DataFrame,
    client: Any,
    *,
    write: bool,
    fetch: Any = None,
    log_curves: Any = None,
) -> dict[str, list[str]]:
    """Back-fill each candidate's PR-AUC from its predictions artifact. A run whose
    artifact has no `proba` is reported as "re-run the stage" and never fabricated.
    Without `write` it only reads the artifacts and reports. Returns run_ids by outcome
    (logged / would_log / no_proba / failed); one run failing never stops the others.
    `fetch`/`log_curves` default to significance._fetch_predictions and
    pr_curves.log_run_pr_curves (imported here: both pull in the evaluation stack)."""
    # pylint: disable=import-outside-toplevel
    if fetch is None:
        from src.evaluation.model_predictions import _fetch_predictions

        fetch = _fetch_predictions
    if log_curves is None:
        from src.evaluation.scoring_pr_curves import log_run_pr_curves

        log_curves = log_run_pr_curves

    out: dict[str, list[str]] = {"logged": [], "would_log": [], "no_proba": [], "failed": []}
    for row in candidates.iter_rows(named=True):
        rid = row["run_id"]
        label = f"{rid[:8]} {row['stage']} {row['corpus']}/{row['model_name']}"
        try:
            preds = fetch(client, rid)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            log.warning("metrics:backfill_pr_auc %s: predictions unreadable (%s)", label, exc)
            out["failed"].append(rid)
            continue
        if not any(p.get("proba") is not None for p in preds.values()):
            log.warning(
                "metrics:backfill_pr_auc %s: no proba in the artifact, re-run the stage", label
            )
            out["no_proba"].append(rid)
            continue
        if not write:
            log.info("metrics:backfill_pr_auc %s: would log PR-AUC (dry run)", label)
            out["would_log"].append(rid)
            continue
        try:
            logged = log_curves(
                preds, row["corpus"], row["model_name"], row[TAG_ARCH], run_id=rid, client=client
            )
            client.set_tag(rid, _PR_AUC_SOURCE_KEY, _PR_AUC_SOURCE)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            log.warning("metrics:backfill_pr_auc %s: logging failed (%s)", label, exc)
            out["failed"].append(rid)
            continue
        log.info("metrics:backfill_pr_auc %s: logged %d metrics", label, len(logged))
        out["logged"].append(rid)
    log.info("metrics:backfill_pr_auc: %s", ", ".join(f"{k}={len(v)}" for k, v in out.items()))
    return out


# ── runs:import_compute_cost_rows, runs:import_early_stopping_probs ───────────
# Measurements whose only copy is a file, logged into MLflow, which is what their readers use
# (compute_cost_bench.read_rows_mlflow, early_stopping_probs.load_dev_rows). Written through
# MlflowClient after the commit, like metrics:backfill_pr_auc; a dry run reports only. Each
# imported run carries `run__source = import:<file>`. The gate is the run's presence, not the
# marker: a cell row is matched on its BENCH_ROW_ID_TAG (a hash of the row, so a row the
# benchmark already logged at measure time is never imported twice), and the probabilities on
# any FINISHED early_stopping_probs run. A whole run has no weaker version a better source
# could supersede, the same reasoning as the ghost purge. Never deletes or overwrites a run.
_IMPORTED_RUN_SOURCE_KEY = f"run{_PROVENANCE_SUFFIX}"

_COMPUTE_COST_REPORT_DIR = DOCS_DIR / "results" / "compute_cost"

_EARLY_STOPPING_PROBS_FILE = (
    DATA_DIR / "agent" / "evaluation" / "system_one_tuning" / "es_probs.jsonl"
)


def _import_source(path: Path) -> str:
    """`import:<path relative to the repo root>`, the value of _IMPORTED_RUN_SOURCE_KEY."""
    try:
        return f"import:{path.resolve().relative_to(ROOT_DIR).as_posix()}"
    except ValueError:
        return f"import:{path.name}"


def _import_compute_cost_rows(
    client: Any,
    *,
    write: bool,
    report_dir: Path = _COMPUTE_COST_REPORT_DIR,
    experiment_id: Any = None,
) -> dict[str, int]:
    """Log every row of the benchmark's JSON-lines reports that no run of COMPUTE_COST_EXPERIMENT
    carries yet. `experiment_id` defaults to the experiment, created on the first write. Returns
    counts: rows in the reports, already logged, imported (or to import, in a dry run)."""
    # pylint: disable=import-outside-toplevel
    from src.evaluation import model_cost_bench as ccb
    from src.tracking.mlflow_db import ensure_experiment

    rows = ccb.report_rows(report_dir)
    experiment = client.get_experiment_by_name(COMPUTE_COST_EXPERIMENT)
    logged = set() if experiment is None else ccb.logged_row_ids(client, experiment.experiment_id)
    missing: dict[str, tuple[Path, dict]] = {}
    for path, row in rows:
        rid = ccb.row_id(row)
        if rid not in logged:
            missing.setdefault(rid, (path, row))
    counts = {
        "in_reports": len(rows),
        "already_logged": len(rows) - len(missing),
        "to_import": len(missing),
    }
    if write and missing:
        exp_id = experiment_id or ensure_experiment(client, COMPUTE_COST_EXPERIMENT)
        for path, row in missing.values():
            source = {_IMPORTED_RUN_SOURCE_KEY: _import_source(path)}
            ccb.log_row(client, exp_id, row, extra_tags=source)
        counts["imported"] = counts.pop("to_import")
    log.info("runs:import_compute_cost_rows%s: %s", "" if write else " (dry run)", counts)
    return counts


def _import_early_stopping_probs(
    client: Any, *, write: bool, path: Path = _EARLY_STOPPING_PROBS_FILE
) -> dict[str, int]:
    """Log the classifier probabilities file as an agent_eval run unless a FINISHED one exists.
    Returns counts: logged runs found, rows in the file, rows imported (or to import)."""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation import agent_dev_probs as esp

    found = esp.find_run(client) is not None
    n_rows = int(esp.file_facts(path)[esp.N_ROWS_PARAM]) if path.exists() else 0
    counts = {"logged_runs": int(found), "file_rows": n_rows, "to_import": 0 if found else n_rows}
    if write and not found and n_rows:
        esp.log_probs(path, client, tags={_IMPORTED_RUN_SOURCE_KEY: _import_source(path)})
        counts["imported"] = counts.pop("to_import")
    log.info("runs:import_early_stopping_probs%s: %s", "" if write else " (dry run)", counts)
    return counts


# ── runs:import_substitute_predictions ────────────────────────────────────────
# The ByT5 multi_lang sh4 runs scored test on Colab and their predictions .npz never left the
# VM. raw_test_robustness re-scored the same checkpoints at home on 2026-10-30 and logged the
# cleaned-test predictions under the same artifact path and file name (per-head macro F1
# within .0005 of each sh4 run's logged value, row_id and y_true in uh4's order). This step
# copies each re-score onto its sh4 run so the paired sh4 tests can read it; the sh4 metrics
# stay the Colab scoring pass. Closed set {raw_test_robustness run: sh4 run}.
_SUBSTITUTE_PREDICTIONS: dict[str, str] = {
    "ddc540f96c12455f83149053213c2a96": "6cb67072fe9544c0b2a87f36c55a465f",  # base
    "d10de9b52db74d27869960ba1ac4cfde": "6fc36302dcdc432e8131b76c3630e2e5",  # replicate 0
    "6dc5cd10d20147d7acce52fbd5b8a18d": "249f357b0cbc418594cac12c0a651b3b",  # replicate 1
    "07fa9668c5ef4693bdbaa96148b1b5f0": "93f4bacc37bc4765ba567a3ae6b00a76",  # replicate 2
}

_PREDICTIONS_SOURCE_KEY = f"predictions{_PROVENANCE_SUFFIX}"

_SUBSTITUTE_STAGE = "sh4"

_SUBSTITUTE_CORPUS = "multi_lang"


def _substitute_guard_failures(raw: Any, target: Any, target_id: str) -> list[str]:
    """Why the raw_test_robustness run `raw` is not a re-score of the sh4 run `target`:
    empty when its source run, stage, corpus and replicate identity all agree. A replicate
    re-score names the sh4 run that trained its checkpoint; the base re-score names the
    model the base sh4 run scored (the target's own source_run_id), so for a base target
    either matches."""
    rt, tt = raw.data.tags, target.data.tags
    base_model = None if REPLICATE_OF_TAG in tt else tt.get(SOURCE_RUN_ID_TAG)
    checks = {
        "source_run_id": rt.get(SOURCE_RUN_ID_TAG) in {target_id, base_model} - {None},
        "source_stage": rt.get("source_stage") == _SUBSTITUTE_STAGE,
        "target_stage": tt.get("stage") == _SUBSTITUTE_STAGE,
        "corpus": rt.get("corpus") == tt.get("corpus") == _SUBSTITUTE_CORPUS,
        "replicate_of": rt.get(REPLICATE_OF_TAG) == tt.get(REPLICATE_OF_TAG),
        "replicate_idx": rt.get(REPLICATE_IDX_TAG) == tt.get(REPLICATE_IDX_TAG),
    }
    return [name for name, ok in checks.items() if not ok]


# Largest |file macro F1 - logged macro F1| (per head and global) at which a re-score may stand
# in for the lost file. A tolerance for numeric drift between the Colab pass (A100, bf16) and
# the home re-score (GTX 1660 Ti, fp32), not a tuned value: the measured drift is about .0005,
# and a file outside it does not reproduce the score the run reports.
_SUBSTITUTE_F1_TOLERANCE = 0.005


def _substitute_score_rows(path: Path, logged: dict[str, float]) -> list[dict[str, Any]]:
    """One row per head plus `global` (the mean over heads, as sh4 logs it): the file's
    test macro F1 and accuracy beside the run's logged `test__f1__<head>__all__m` /
    `test__accuracy__<head>__all__m`, the keys sh4 logs its test scores under (None when
    not logged)."""
    # pylint: disable=import-outside-toplevel
    from src.evaluation.scoring import base_scores
    from src.evaluation.model_predictions import load_predictions_artifact

    scores = {
        head: base_scores(d["y_true"], d["y_pred"])
        for head, d in load_predictions_artifact(path).items()
    }
    scores[HEAD_GLOBAL] = {
        base: sum(s[base] for s in scores.values()) / len(scores) for base in ("f1", "accuracy")
    }
    return [
        {
            "head": head,
            **{f"{base}_file": s[base] for base in ("f1", "accuracy")},
            **{
                f"{base}_logged": logged.get(test_metric_key(base, head))
                for base in ("f1", "accuracy")
            },
        }
        for head, s in scores.items()
    ]


def _substitute_reproduces(rows: list[dict[str, Any]], label: str) -> bool:
    """Log the file-against-logged table of one pair and say whether every head's macro F1
    (and the global one) is logged and within _SUBSTITUTE_F1_TOLERANCE of the file's."""
    ok = True
    for r in rows:
        f1_diff = None if r["f1_logged"] is None else r["f1_file"] - r["f1_logged"]
        acc_logged = "n/a" if r["accuracy_logged"] is None else f"{r['accuracy_logged']:.4f}"
        log.info(
            "runs:import_substitute_predictions %s %-10s F1 file %.4f logged %s (diff %s)  "
            "accuracy file %.4f logged %s",
            label,
            r["head"],
            r["f1_file"],
            "n/a" if r["f1_logged"] is None else f"{r['f1_logged']:.4f}",
            "n/a" if f1_diff is None else f"{f1_diff:+.4f}",
            r["accuracy_file"],
            acc_logged,
        )
        ok = ok and f1_diff is not None and abs(f1_diff) <= _SUBSTITUTE_F1_TOLERANCE
    return ok


def _substitute_one(client: Any, raw_id: str, target_id: str, art_dir: str, write: bool) -> str:
    """The outcome for one {re-score: sh4 run} pair (a key of the step's counts); copies the
    file and tags the sh4 run when `write` and the outcome is `to_import`."""
    raw, target = client.get_run(raw_id), client.get_run(target_id)
    source_value = f"raw_test_robustness:{raw_id}"
    current = target.data.tags.get(_PREDICTIONS_SOURCE_KEY)
    if current is not None:
        return "already_imported" if current == source_value else "other_source"
    failed = _substitute_guard_failures(raw, target, target_id)
    if failed:
        log.warning(
            "runs:import_substitute_predictions %s -> %s: guard failed on %s",
            raw_id,
            target_id,
            ", ".join(failed),
        )
        return "guard_failed"
    name = (
        f"{_SUBSTITUTE_CORPUS}_{raw.data.tags.get(TAG_ARCH)}_"
        f"{raw.data.tags.get('model_family')}_predictions_test.npz"
    )
    if name in {Path(f.path).name for f in client.list_artifacts(target_id, art_dir)}:
        return "original_present"
    if name not in {Path(f.path).name for f in client.list_artifacts(raw_id, art_dir)}:
        log.warning("runs:import_substitute_predictions %s: no %s/%s", raw_id, art_dir, name)
        return "missing_source"
    with tempfile.TemporaryDirectory() as tmp:
        local = client.download_artifacts(raw_id, f"{art_dir}/{name}", tmp)
        rows = _substitute_score_rows(Path(local), target.data.metrics)
        if not _substitute_reproduces(rows, f"{raw_id} -> {target_id}"):
            log.warning(
                "runs:import_substitute_predictions %s -> %s: skipped, the file's macro F1 is "
                "not within %.3f of the logged value on every head",
                raw_id,
                target_id,
                _SUBSTITUTE_F1_TOLERANCE,
            )
            return "score_mismatch"
        if write:
            client.log_artifact(target_id, local, artifact_path=art_dir)
            client.set_tag(target_id, _PREDICTIONS_SOURCE_KEY, source_value)
    return "to_import"


def _import_substitute_predictions(
    client: Any, *, write: bool, pairs: dict[str, str] | None = None
) -> dict[str, int]:
    """Copy each re-score's test predictions file onto its sh4 run under `predictions/`, the
    path significance.log_predictions_artifact writes, and tag the sh4 run
    `predictions__source = raw_test_robustness:<raw run id>`. The gate is that provenance
    value, not the file, so a better source can supersede it; a sh4 run carrying another
    predictions__source, or already holding the file without one (an original), is left
    alone, and so is a file whose scores do not reproduce the run's logged macro F1
    (_SUBSTITUTE_F1_TOLERANCE). Never writes metrics. Returns counts per outcome."""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_predictions import _PREDICTION_ARTIFACT_PATHS

    art_dir = _PREDICTION_ARTIFACT_PATHS["test"]
    outcomes = ("to_import", "already_imported", "other_source", "original_present")
    counts = dict.fromkeys(
        ("pairs", *outcomes, "guard_failed", "missing_source", "score_mismatch"), 0
    )
    for raw_id, target_id in (pairs if pairs is not None else _SUBSTITUTE_PREDICTIONS).items():
        counts["pairs"] += 1
        counts[_substitute_one(client, raw_id, target_id, art_dir, write)] += 1
    if write:
        counts["imported"] = counts.pop("to_import")
    log.info("runs:import_substitute_predictions%s: %s", "" if write else " (dry run)", counts)
    return counts


def _assert_params_run_ids_exist(cur: Any, params_parent: Frame, params_child: Frame) -> None:
    """Guard: every run_id about to be inserted into `params` must exist in `runs`,
    or the INSERT fails on params_run_uuid_fkey without naming the culprit. Raises
    with the offending rows plus their `{key}__source` markers, which name the
    backfill that produced them. Queries `runs` fresh because new parents created
    earlier in this transaction never appear in the Python frames."""
    cur.execute("SELECT run_uuid FROM runs")
    existing = pl.LazyFrame(
        {"run_id": [row[0] for row in cur.fetchall()]}, schema={"run_id": pl.String}
    )
    for name, df in (
        ("params_parent", params_parent.lazy()),
        ("params_child", params_child.lazy()),
    ):
        missing = df.join(existing, on="run_id", how="anti").collect()
        if len(missing):
            provenance = (
                df.join(missing.lazy().select("run_id").unique(), on="run_id", how="semi")
                .filter(pl.col("key").str.ends_with(_PROVENANCE_SUFFIX))
                .collect()
            )
            raise RuntimeError(
                f"{name}: {len(missing)} row(s) reference a run_id absent from `runs`: "
                f"would violate params_run_uuid_fkey. e.g. "
                f"{missing.head(5).select('run_id', 'key', 'value').to_dicts()}. "
                f"Provenance markers for the same run_id(s): "
                f"{provenance.select('run_id', 'key', 'value').to_dicts()}"
            )


# ── metrics:rebuild_latest_from_history ───────────────────────────────────────
# MLflow's search_runs, its UI and every trial_frames reader read `latest_metrics`; the
# `metrics` history is the record. Earlier migration versions inserted history rows without
# their latest_metrics mirror, so on 2026-10-31 about 40,600 TF-IDF tf1/tf2 trials (June 2026)
# had scores only in history and were invisible to those readers. This step inserts the row
# MLflow would have written, by its own rule (sqlalchemy_store._update_latest_metrics_if_
# necessary in mlflow 3.16.0: the greatest (step, timestamp, value)), is_nan included. Inserts
# only; an existing latest_metrics row is never touched. The gate is the row's absence, not a
# provenance marker: the row is a deterministic function of the history, so no better source
# can supersede it (the same reasoning as the ghost purge, _inject step 7b). The run-level tag
# records which runs were rebuilt.
_LATEST_METRICS_SOURCE_KEY = "latest_metrics" + _PROVENANCE_SUFFIX

_LATEST_METRICS_SOURCE = "rebuild:metrics_history"

_LATEST_METRICS_BATCH = 5000

_LATEST_METRICS_GAP_SQL = """
    SELECT m.run_uuid, count(DISTINCT m.key)
    FROM metrics m
    WHERE m.run_uuid = ANY(%s)
      AND NOT EXISTS (
        SELECT 1 FROM latest_metrics lm WHERE lm.run_uuid = m.run_uuid AND lm.key = m.key)
    GROUP BY m.run_uuid
"""

_LATEST_METRICS_REBUILD_SQL = """
    INSERT INTO latest_metrics (run_uuid, key, value, step, timestamp, is_nan)
    SELECT DISTINCT ON (m.run_uuid, m.key)
           m.run_uuid, m.key, m.value, m.step, m.timestamp, m.is_nan
    FROM metrics m
    WHERE m.run_uuid = ANY(%s)
      AND NOT EXISTS (
        SELECT 1 FROM latest_metrics lm WHERE lm.run_uuid = m.run_uuid AND lm.key = m.key)
    ORDER BY m.run_uuid, m.key, m.step DESC, m.timestamp DESC, m.value DESC
    ON CONFLICT DO NOTHING
"""


def _batches(ids: Sequence[str], size: int = _LATEST_METRICS_BATCH) -> list[list[str]]:
    return [list(ids[i : i + size]) for i in range(0, len(ids), size)]


def _find_latest_metrics_gaps(cur: Any, run_ids: Sequence[str]) -> pl.DataFrame:
    """run_id, n_keys: every in-scope run with at least one history key that has no
    latest_metrics row. One set-based query per batch of run ids, read-only."""
    rows: list[tuple[str, int]] = []
    for batch in _batches(run_ids):
        cur.execute(_LATEST_METRICS_GAP_SQL, (batch,))
        rows.extend(cur.fetchall())
    return pl.DataFrame(
        rows, schema={"run_id": pl.String, "n_keys": pl.Int64}, orient="row"
    )


@_lazy_io
def _latest_metrics_provenance_tags(gaps: pl.LazyFrame, tags: pl.LazyFrame) -> pl.LazyFrame:
    """The `latest_metrics__source` tag for every run the rebuild touches, net-new only."""
    return (
        gaps.select(
            "run_id",
            pl.lit(_LATEST_METRICS_SOURCE_KEY).alias("key"),
            pl.lit(_LATEST_METRICS_SOURCE).alias("value"),
        )
        .join(tags.select("run_id", "key"), on=["run_id", "key"], how="anti")
    )


def _rebuild_latest_metrics(cur: Any, run_ids: Sequence[str]) -> int:
    """Insert the missing latest_metrics rows of `run_ids` from the live `metrics` table
    (so history rows this transaction inserted or deleted are already reflected), in
    batches. Returns the number of rows inserted; does nothing for an empty list."""
    inserted = 0
    for batch in _batches(run_ids):
        cur.execute(_LATEST_METRICS_REBUILD_SQL, (batch,))
        inserted += max(cur.rowcount, 0)
    return inserted


def _metric_insert_sql(table: str, step: str) -> str:
    """INSERT of one (run_id, key, value[, step]) row into `table` (metrics or
    latest_metrics), timestamped now; `step` is the literal "0" or the "%s" placeholder."""
    return (
        f"INSERT INTO {table} (run_uuid, key, value, step, timestamp, is_nan)"
        f" VALUES (%s, %s, %s, {step}, (EXTRACT(EPOCH FROM now()) * 1000)::bigint, false)"
        " ON CONFLICT DO NOTHING"
    )


# Already bundles what it reasonably can (_MetricsDelta, _RunLifecycleUpdates)
# - the rest are genuinely distinct migration-output frames, each written by
# this single transactional call site (see MlflowMigrator.commit_or_rollback).
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _inject(
    cur: Any,
    lifecycle: _RunLifecycleUpdates,
    name_updates: Frame,
    metrics: _MetricsDelta,
    params_child: Frame,
    params_parent: Frame,
    tags: Frame,
    db_tags: Frame,
    childless_parents: Frame,
    params_value_changes: Frame,
    params_to_drop: Frame,
    restored_runs: Frame | None = None,
    latest_metrics_gaps: Frame | None = None,
) -> None:
    # 1. runs - status + end_time (MLflow stores end_time as epoch milliseconds). `ended` is
    #    UTC, naive by the module's convention: datetime.timestamp() would read a naive value
    #    as local time and move every end time back by the host's UTC offset.
    #    The corrections (end time and restored status, one merged row per run) come first and
    #    win over the others.
    status_frames = [] if lifecycle.corrected is None else [lifecycle.corrected]
    status_frames += [lifecycle.ended, lifecycle.stale, lifecycle.finished]
    status_rows = (
        pl.concat([_lazy(f) for f in status_frames])
        .unique("run_id", keep="first", maintain_order=True)
        .collect()
    )
    if len(status_rows):
        execute_batch(
            cur,
            "UPDATE runs SET status = %s, end_time = %s WHERE run_uuid = %s",
            [
                (r["status"], _epoch_ms_utc(r["ended"]), r["run_id"])
                for r in status_rows.iter_rows(named=True)
            ],
            page_size=1000,
        )

    # 2. runs - lifecycle_stage
    _exec_many(
        cur,
        "UPDATE runs SET lifecycle_stage = %s WHERE run_uuid = %s",
        lifecycle.failed,
        ["lc", "run_id"],
    )

    # 2b. runs - soft-delete (lifecycle_stage, history preserved) the childless parents
    #     runs:retire_childless_parents condemned and the deletion guard let through.
    _exec_many(
        cur,
        "UPDATE runs SET lifecycle_stage = 'deleted' WHERE run_uuid = %s",
        childless_parents,
        ["run_id"],
    )

    # 2c. runs - un-delete the eval runs a pre-guard pass retired (runs:restore_eval_parents).
    #     After the soft-delete loop, so no condemned frame can win over a restore; the
    #     lifecycle_stage predicate keeps a repeat a no-op. Its provenance tag rides step 4.
    if restored_runs is not None:
        _exec_many(
            cur,
            "UPDATE runs SET lifecycle_stage = 'active', deleted_time = NULL"
            " WHERE run_uuid = %s AND lifecycle_stage = 'deleted'",
            restored_runs,
            ["run_id"],
        )

    # 3. runs - name updates (all sources merged)
    _exec_many(
        cur,
        "UPDATE runs SET name = %s WHERE run_uuid = %s",
        _lazy(name_updates).unique("run_id"),
        ["name", "run_id"],
    )

    # 4. tags - insert net-new rows (enriched tags minus what was already in DB). Both tag
    #    diffs key on run_id and run one run bucket at a time: each side is the whole table.
    tags, db_tags = _lazy(tags), _lazy(db_tags)
    new_tag_rows = _checkpoint_by_run(
        lambda t, d: t.join(d, on=["run_id", "key"], how="anti"), (tags, db_tags), "new_tag_rows"
    )
    _exec_many(
        cur,
        "INSERT INTO tags (run_uuid, key, value) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
        new_tag_rows,
        ["run_id", "key", "value"],
    )

    # 4b. tags - value-only rewrites (same key, changed value: stage codes,
    #     legacy long-form model_family names, etc). The net-new anti-join above
    #     can't apply these since the (run_id, key) pair already exists in
    #     db_tags; UPDATE explicitly for any key whose value actually changed.
    value_changes = _checkpoint_by_run(
        lambda t, d: t.join(d, on=["run_id", "key"], suffix="_old")
        .filter(pl.col("value") != pl.col("value_old"))
        .select("run_id", "key", "value"),
        (tags, db_tags),
        "tag_value_changes",
    )
    _exec_many(
        cur,
        "UPDATE tags SET value = %s WHERE run_uuid = %s AND key = %s",
        value_changes,
        ["value", "run_id", "key"],
    )

    # 5. tags - delete the retired lineage tag (superseded by arch).
    _exec_managed(cur, "DELETE FROM tags x WHERE x.key = %s", (TAG_LINEAGE,))

    # 6. metrics - renamed rows (step 0), then the recovered trial scores (step-indexed;
    #    latest = highest step). Every insert is mirrored into latest_metrics: MLflow's UI
    #    and search_runs read latest_metrics, so rows only in `metrics` are invisible there.
    for table in ("metrics", "latest_metrics"):
        _exec_many(cur, _metric_insert_sql(table, "0"), metrics.renamed, ["run_id", "key", "value"])
    backfill = _eager(_lazy(metrics.backfill))
    if len(backfill):
        cols = ["run_id", "key", "value", "step"]
        _exec_many(cur, _metric_insert_sql("metrics", "%s"), backfill, cols)
        _exec_many(
            cur,
            _metric_insert_sql("latest_metrics", "%s"),
            backfill.sort("step").group_by(["run_id", "key"], maintain_order=True).last(),
            cols,
        )

    # 7. metrics - delete superseded originals (from latest_metrics too, or the
    #    UI/search keeps showing ghosts of the deleted keys)
    _exec_many(
        cur,
        "DELETE FROM metrics WHERE run_uuid = %s AND key = %s",
        metrics.to_drop,
        ["run_id", "key"],
    )
    _exec_many(
        cur,
        "DELETE FROM latest_metrics WHERE run_uuid = %s AND key = %s",
        metrics.to_drop,
        ["run_id", "key"],
    )

    # 7b. latest_metrics - purge pre-existing ghosts: rows whose metrics history
    #     is gone entirely. Earlier production runs of this migration deleted from
    #     `metrics` only, leaving dangling latest_metrics rows (e.g. 43k f1_macro)
    #     that the MLflow UI/search still surfaces. latest_metrics is by
    #     definition derivable from metrics, so this is always safe + idempotent.
    purged = _exec_managed(
        cur,
        "DELETE FROM latest_metrics x WHERE NOT EXISTS ("
        " SELECT 1 FROM metrics m WHERE m.run_uuid = x.run_uuid AND m.key = x.key)",
    )
    log.info("latest_metrics ghost purge: %d rows deleted", purged)

    # 7c. latest_metrics - rebuild rows missing for history keys (metrics:rebuild_latest_from_
    #     history), after every metrics insert/delete above so it reads the final history.
    if latest_metrics_gaps is not None:
        log.info(
            "latest_metrics rebuild: %d rows inserted",
            _rebuild_latest_metrics(cur, _eager(_lazy(latest_metrics_gaps))["run_id"].to_list()),
        )

    # 8. params - drop the keys that do not apply to the run's model
    #    (params:drop_transformer_only_params_from_tfidf). Runs BEFORE the insert below,
    #    which may target the same (run_id, key) and would otherwise no-op against
    #    ON CONFLICT DO NOTHING while the stale row is still present.
    _exec_many(
        cur,
        "DELETE FROM params WHERE run_uuid = %s AND key = %s",
        params_to_drop,
        ["run_id", "key"],
    )

    # 8b. params - insert renamed child and parent params
    for pdf in (params_child, params_parent):
        _exec_many(
            cur,
            "INSERT INTO params (run_uuid, key, value) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            pdf,
            ["run_id", "key", "value"],
        )

    # 8c. params - value-only rewrites for (run_id, key) pairs that already
    #     exist (a plain INSERT ... ON CONFLICT DO NOTHING would silently keep
    #     the stale value): rename targets that happen to already be populated
    #     under the canonical name (e.g. model__l2_cond/model__l2_weight →
    #     model__cascade_mode/model__cascade_weight, byt5__l1_signal →
    #     byt5__parent_signal), the multi_lang cascade_mode soft/hard →
    #     independent coercion, and a provenance-tagged backfill guess being
    #     superseded by a stronger one. See _split_param_upserts.
    _exec_many(
        cur,
        "UPDATE params SET value = %s WHERE run_uuid = %s AND key = %s",
        params_value_changes,
        ["value", "run_id", "key"],
    )

    # 9. params - delete old keys superseded by renames. `seed` is BOTH a retired child key
    #    (-> trial__seed) and a live parent key (_P_PARAMS: the sweep's RNG seed, logged by
    #    every tf1/tf2 parent), so a key parents still use is deleted from CHILDREN only. The
    #    unscoped delete wiped the seed of all 60 tf1/tf2 parents started after the last
    #    migration (production, 2026-10-09: found by reading this step, not by running it).
    old_param_keys = set(_C_PARAMS_RENAMING.keys()) | _PARAM_DROP
    deleted = _exec_managed(
        cur, "DELETE FROM params x WHERE x.key = ANY(%s)", (sorted(old_param_keys - _P_PARAMS),)
    )
    deleted += _exec_managed(
        cur,
        "DELETE FROM params x WHERE x.key = ANY(%s) AND EXISTS ("
        "SELECT 1 FROM tags t WHERE t.run_uuid = x.run_uuid AND t.key = 'mlflow.parentRunId')",
        (sorted(old_param_keys & _P_PARAMS),),
    )
    log.info("old params: %d rows deleted", deleted)


class MlflowMigrator:
    """Orchestrates a db_migrate.py run across four phases: prepare() (open
    the DB connection, spool and scope the working frames), apply_migrations()
    (every transform step plus the gated parent-run creation),
    validate_and_report() (required-tag/param enforcement + optional verbose
    summary), and commit_or_rollback() (the single _inject() write + Postgres
    transaction control). The transforms stay free module-level functions,
    which the tests call directly; phase state lives on self.

    Every working frame is a LazyFrame over spooled parquet (see _checkpoint):
    nothing holds the metric history in memory, and frames are collected only
    to count them (_resolve_change_log) or to write them (_inject).
    """

    # pylint: disable=attribute-defined-outside-init
    # Deliberate: attributes are staged across the four phase methods by design.

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        # --dry-run means "never write to production": it stays fully read-only when
        # MLFLOW_PG_ENV is production (the default, fail-closed), but is allowed to
        # write when explicitly pointed at a non-production target (MLFLOW_PG_ENV=test)
        # so verification can exercise the real _inject() path instead of only previewing it.
        self.should_write = not args.dry_run or not is_production_db()
        # run_id -> experiment name for the deletion guard's scopes; read in prepare(),
        # else _run_scope_attrs derives it through the parent chain.
        self.run_experiments: pl.LazyFrame | None = None
        self.deletion_reports: list[pl.LazyFrame] = []

    def prepare(self) -> None:
        """Open the DB connection, then fetch and stage the working frames."""
        log.info("Target DB: %s", describe_pg_target())
        self.conn = get_pg_connection()
        self.cur = self.conn.cursor()
        # Parallel workers need a posix shared-memory (DSM) segment, and on this
        # host WSL2's memory budget is shared with whatever else is running
        # (GPU training on the Windows side included) - under pressure the DSM
        # allocation fails outright (psycopg2.errors.DiskFull: could not resize
        # shared memory segment). This script has no latency requirement, so
        # just take parallelism off the table for the session.
        self.cur.execute("SET max_parallel_workers_per_gather = 0;")

        self.experiments = _get_experiments(self.cur)
        self.cur.execute(
            "SELECT r.run_uuid, e.name FROM runs r JOIN experiments e"
            " ON e.experiment_id = r.experiment_id WHERE r.experiment_id = ANY(%s::integer[])",
            ([e.id for e in self.experiments],),
        )
        exp_rows = self.cur.fetchall()
        self.run_experiments = pl.LazyFrame(
            {"run_id": [r[0] for r in exp_rows], "experiment": [r[1] for r in exp_rows]},
            schema={"run_id": pl.String, "experiment": pl.String},
        )
        _open_spool()
        runs = _fetch_runs(self.cur, self.experiments)
        all_tags, all_params, all_metrics = _fetch_all(self.cur)
        # One pass over logs/model_pipeline.log for every log-derived backfill
        # (pooling/input, n_iter, pass spans, trial f1).
        self.log_scan = _scan_model_pipeline_log(LOGS_DIR / "model_pipeline.log")
        self._stage_frames(runs, all_tags, all_params, all_metrics)

    def _stage_frames(
        self, runs: Frame, all_tags: Frame, all_params: Frame, all_metrics: Frame
    ) -> None:
        """Scope the whole-table scans to this migration's runs and reduce the metric
        history to latest values, once. Each result is checkpointed to the spool, so
        the history itself is only ever streamed."""
        all_tags, all_params, all_metrics = _lazy(all_tags), _lazy(all_params), _lazy(all_metrics)
        self.df_r = _checkpoint(runs, "runs")
        scope = _ids(self.df_r)
        tags_scoped = all_tags.join(scope, on="run_id", how="semi")
        # Children and orphans drop their mlflow.parentRunId tag row: parent_id is
        # already a column on `runs`, and parents never carry the tag (guaranteed by
        # _get_parent_runs' NOT EXISTS clause).
        parent_tag_rows = tags_scoped.filter(pl.col("key") == "mlflow.parentRunId").join(
            _ids(self.df_r.filter(pl.col("run_type") != "parent")), on="run_id", how="semi"
        )
        self.df_t = _checkpoint(
            tags_scoped.join(parent_tag_rows, on=["run_id", "key", "value"], how="anti"), "tags"
        )
        self.df_p = _checkpoint(all_params.join(scope, on="run_id", how="semi"), "params")

        self.df_m = _checkpoint_by_run(
            _latest_metrics, all_metrics.join(scope, on="run_id", how="semi"), "latest_metrics"
        )
        log.info(
            "Fetched: %d runs  |  %d tags  |  %d params  |  %d metrics",
            _height(self.df_r),
            _height(self.df_t),
            _height(self.df_p),
            _height(self.df_m),
        )

    def _tags_step(self, step: str, tags: pl.LazyFrame, out: pl.LazyFrame) -> pl.LazyFrame:
        """Checkpoint a whole-frame tag rewrite and log how many rows it changed."""
        out = _checkpoint(out, step.replace(":", "_"))
        return _log(step, out, count=_changed_rows(tags, out))

    def _param_upserts(self, step: str, diff: pl.LazyFrame) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        """_split_param_upserts(self.df_p, diff), each half checkpointed."""
        name = step.replace(":", "_")
        new_rows, changed = _split_param_upserts(self.df_p, diff)
        return _checkpoint(new_rows, f"{name}_new"), _checkpoint(changed, f"{name}_updated")

    def _params_step(self, step: str, rows: pl.LazyFrame) -> pl.LazyFrame:
        """Checkpoint a params step's rows and log them: the count, the required-param
        check and the write read the spooled rows instead of re-running the plan."""
        return _log(step, _checkpoint(rows, step.replace(":", "_")))

    def _tags_extend(self, step: str, tags: pl.LazyFrame, delta: pl.LazyFrame) -> pl.LazyFrame:
        """Checkpoint a tag-enrichment step that appends `delta` rows."""
        delta = _checkpoint(delta, step.replace(":", "_"))
        return _log(
            step,
            _checkpoint(pl.concat([tags, delta]), f"{step}_tags".replace(":", "_")),
            count=delta,
        )

    # One migration phase's worth of transform steps, staged as self attributes
    # by design - see the class docstring. ORDER IS LOAD-BEARING throughout.
    # pylint: disable-next=too-many-locals,too-many-statements
    def apply_migrations(self) -> None:
        """Run every transform step, then (if self.should_write) create/reassign
        new parent runs. Leaves the final runs/tags frames, and every frame
        commit_or_rollback()'s _inject() call needs, as self attributes."""
        df_r, df_p = self.df_r, self.df_p

        # ── Runs: restore the eval runs a pre-guard pass retired ───────────────
        # First, so every later step (the language-tag backfill, the PR-AUC
        # candidates, the deletion guard) sees them active.
        self.restored = _checkpoint(
            _log("runs:restore_eval_parents", _find_eval_parents_to_restore(df_r, self.df_t)),
            "restored",
        )
        df_r = self.df_r = _checkpoint(df_r.update(self.restored, on="run_id"), "runs_restored")
        self.manifest_ids = _checkpoint(_manifest_run_ids(), "manifest_ids")

        self.childless_parents = _log(
            "runs:retire_childless_parents", _find_childless_parents(df_r)
        )

        # ── Tags: sequential enrichment (each step sees the growing frame) ─────
        tags = self._tags_step("tags:rewrite_stage", self.df_t, _rewrite_stage_tags(self.df_t))
        tags = self._tags_extend(
            "tags:extend_transformer", tags, _extend_transformer_tags(df_r, tags)
        )
        # Provenance-gated (see _authoritative_run_ids), so this may re-propose a
        # value for a (run_id, key) already in `tags`: split into inserts vs
        # in-place updates instead of a blind concat. _changed_rows first so a
        # byte-identical re-guess is not re-flagged every run.
        lang_delta = _checkpoint(
            _changed_rows(tags, _backfill_missing_lang(df_r, tags)), "lang_delta"
        )
        lang_new, lang_changed = _split_param_upserts(tags, lang_delta)
        tags = _log(
            "tags:backfill_lang",
            _checkpoint(
                pl.concat([tags, lang_new]).update(lang_changed, on=["run_id", "key"]), "tags_lang"
            ),
            count=lang_delta,
        )

        # ── Runs: deletion guard (every finder above has run) ─────────────────
        self.scope_attrs = _checkpoint(
            _run_scope_attrs(df_r, tags, self.experiments, self.run_experiments), "scope_attrs"
        )
        self.protected = _checkpoint(
            _protected_run_ids(df_r, pl.concat([self.df_t, tags]), self.manifest_ids), "protected"
        )
        _log("runs:protected", self.protected, hint="excluded from every deleting step")
        for attr, step in self._DELETING_STEPS:
            setattr(self, attr, self._guarded(step, getattr(self, attr)))

        # ── Runs: status + lifecycle updates ──────────────────────────────────
        # The stored end_time milliseconds of the closed correction sets (read-only, a dry run too).
        stored_ends = _fetch_stored_run_ends(
            self.cur, sorted(set(_RELABELLED_FAILED_PARENTS) | _NAIVE_UTC_SHIFTED_AFTER_START)
        )
        end_time_rows, self.end_time_provenance = _correct_naive_utc_end_times(
            df_r, self.df_t, stored_ends
        )
        failed_status_rows, failed_status_provenance = _restore_relabelled_failed_status(
            stored_ends, self.df_t
        )
        ended = _log("runs:ended_parents", _update_ended_parents(df_r))
        stale = _log("runs:stale_children", _update_stale_children(df_r))
        finished = _log("runs:finished_parents", _update_finished_parents(df_r, tags, self.df_m))
        self.status_provenance = pl.concat(
            [_lazy(failed_status_provenance), _killed_status_provenance(_lazy(finished))]
        )
        self.lifecycle = _RunLifecycleUpdates(
            ended=ended,
            stale=stale,
            finished=finished,
            failed=self._guarded(
                "runs:failed_runs", _log("runs:failed_runs", _update_failed_runs(df_r))
            ).with_columns(pl.lit("deleted").alias("lc")),
            corrected=_merge_run_corrections(
                df_r,
                _log("runs:correct_naive_utc_end_times", end_time_rows),
                _log("runs:restore_relabelled_failed_status", failed_status_rows),
            ),
        )
        lc = self.lifecycle
        runs = df_r.update(
            pl.concat([lc.corrected, lc.ended, lc.stale, lc.finished])
            .select("run_id", "status", "ended")
            .unique("run_id", keep="first", maintain_order=True),
            on="run_id",
        ).update(lc.failed.select("run_id", "lc"), on="run_id")

        # ── Metrics: rename old keys, mark the originals for drop, recover scores
        # Evaluated once, one run bucket at a time (every join keys on run_id), and read
        # back by the count, the verbose summary and both writes. The dedup target is
        # df_m itself: canonical keys pass the rename's identity branch (_M_PAT7) and
        # would otherwise be re-inserted as duplicate rows with a fresh timestamp.
        df_m = self.df_m
        renamed = _log(
            "metrics:rename",
            _checkpoint_by_run(
                lambda r, t, m: _rename_metrics(r, t, m, existing_metrics=m),
                (df_r, tags, df_m),
                "metrics_renamed",
            ),
        )
        to_drop = _log(
            "metrics:drop", _checkpoint_by_run(_drop_metrics, (df_r, tags, df_m), "metrics_to_drop")
        )
        # The f1 scores lost to the 2026-08-22 metric-key regression, local runs
        # only, rounded to the log's %.4f. Provenance-tagged (a full-precision
        # source could supersede it); the markers are params, since a metric row
        # cannot hold a string.
        trial_f1_backfill, self.trial_f1_provenance = _backfill_trial_f1_from_logs(
            df_r, df_m, self.log_scan
        )
        _log("metrics:trial_f1_log_backfill", trial_f1_backfill)
        self.metrics = _MetricsDelta(renamed=renamed, to_drop=to_drop, backfill=trial_f1_backfill)

        # ── Runs: child renaming ───────────────────────────────────────────────
        child_renames = _log("runs:rename_children", _rename_child_runs(runs, tags))
        runs = _checkpoint(
            runs.update(child_renames.select("run_id", "name"), on="run_id"), "runs_final"
        )

        # ── Params: rename child and parent params ─────────────────────────────
        # _changed_rows both sizes the count AND trims the write: the candidate
        # frame can be the whole params table, which _inject would otherwise
        # re-send as ON CONFLICT DO NOTHING no-ops on every run. Both rewrites and
        # their diff key on run_id, so they run one run bucket at a time.
        child_new, child_changed = self._param_upserts(
            "params:rename_child",
            _checkpoint_by_run(
                lambda r, t, p: _changed_rows(p, _rename_child_params(r, t, p)),
                (runs, tags, df_p),
                "params_rename_child_diff",
            ),
        )
        params_child = [_log("params:rename_child", child_new)]
        _log("params:rename_child_value_changes", child_changed)
        parent_new, parent_changed = self._param_upserts(
            "params:rename_parent",
            _checkpoint_by_run(
                lambda r, p: _changed_rows(p, _rename_parent_params(r, p)),
                (runs, df_p),
                "params_rename_parent_diff",
            ),
        )
        _log("params:rename_parent", parent_new)
        _log("params:rename_parent_value_changes", parent_changed)
        params_parent = [parent_new]
        value_changes = [child_changed, parent_changed]

        # ── Params: drops (keys that do not apply to the run's model) ─────────
        # _inject deletes these (8) before it inserts (8b), so a re-inserted key survives.
        self.params_to_drop = self._params_step(
            "params:drop_transformer_only_params_from_tfidf",
            _drop_transformer_only_params_from_tfidf(tags, df_p),
        )

        # ── Params: backfills ──────────────────────────────────────────────────
        # "guess" rows are provenance-tagged (_with_provenance) and may re-propose
        # a value a prior pass guessed, so _apply_guessed_backfill splits them into
        # inserts vs in-place updates; "log" rows are recovered values with a plain
        # presence gate.
        def guess(target: list, step: str, rows: pl.LazyFrame) -> None:
            new, changed = _apply_guessed_backfill(step, rows, df_p)
            target.append(new)
            value_changes.append(changed)

        params_child.append(
            self._params_step(
                "params:backfill_pooling_input_from_logs",
                _backfill_pooling_input_from_logs(runs, tags, df_p, self.log_scan),
            )
        )
        # A correction, not a backfill: the LR the scheduler really peaked at replaces the
        # inert sampled one, riding the provenance machinery so the sampled value survives.
        guess(params_child, "params:applied_lr_peak", _correct_applied_lr_peak(runs, df_p))
        # Provenance markers for metrics:trial_f1_log_backfill, staged with the child
        # params because the metrics table has no string column to hold them.
        params_child.append(self.trial_f1_provenance)

        guess(
            params_parent,
            "params:backfill_tfidf_n_splits",
            _backfill_tfidf_n_splits(runs, tags, df_p),
        )
        # Every trial before the 2026-10-18 cleaning fix read text without the language tag.
        guess(params_child, "params:backfill_language_tag", _backfill_language_tag(runs, df_p))
        n_iter_rows = self._params_step(
            "params:backfill_tfidf_n_iter_from_logs",
            _backfill_tfidf_n_iter_from_logs(runs, tags, df_p, self.log_scan),
        )
        params_parent.append(n_iter_rows)
        # tfidf parent seed: from the children's trial__seed (tf1/tf2) or the parent's own (tf3).
        parent_seed_rows = _checkpoint(
            _backfill_tfidf_parent_seed(runs, tags, df_p), "tfidf_parent_seed_rows"
        )
        guess(params_parent, "params:backfill_tfidf_parent_seed", parent_seed_rows)
        # Whatever those two did not settle, from the pass's banner/complete time span.
        guess(
            params_parent,
            "params:backfill_tfidf_pass_span_from_logs",
            _backfill_tfidf_params_from_pass_spans(
                runs,
                tags,
                df_p,
                self.log_scan,
                pl.concat(
                    [n_iter_rows.select("run_id", "key"), parent_seed_rows.select("run_id", "key")]
                ),
            ),
        )
        # Last of the parent params: on the closed set of June/July parents, whatever every
        # backfill above left missing is marked as having no source.
        guess(
            params_parent,
            "params:mark_unrecoverable_parent_params",
            _mark_unrecoverable_parent_params(
                runs,
                df_p,
                pl.concat(params_child, how="diagonal_relaxed"),
                pl.concat(params_parent, how="diagonal_relaxed"),
                self.params_to_drop,
            ),
        )

        self.params_child = pl.concat(params_child, how="diagonal_relaxed")
        self.params_parent = pl.concat(params_parent, how="diagonal_relaxed")
        self.params_value_changes = pl.concat(value_changes, how="diagonal_relaxed")
        self.runs = runs
        # Provenance of runs:restore_eval_parents (net-new rows, inserted by _inject step 4).
        tags = self._tags_extend(
            "tags:restore_provenance", tags, _restore_provenance_tags(self.restored)
        )
        # Provenance of runs:correct_naive_utc_end_times (net-new rows, _inject step 4).
        tags = self._tags_extend("tags:end_time_provenance", tags, self.end_time_provenance)
        # Provenance of runs:restore_relabelled_failed_status and of the KILLED parents of
        # runs:finished_parents (net-new rows, _inject step 4).
        tags = self._tags_extend("tags:status_provenance", tags, self.status_provenance)
        # metrics:rebuild_latest_from_history: found here (read-only, also in a dry run), the
        # rows written by _inject step 7c, the run tag with the other tags.
        self.latest_metrics_gaps = _log(
            "metrics:rebuild_latest_from_history",
            _find_latest_metrics_gaps(self.cur, _eager(_ids(self.df_r))["run_id"].to_list()),
            hint="runs with history keys missing from latest_metrics",
        )
        log.info(
            "metrics:rebuild_latest_from_history: %d (run, key) rows to rebuild",
            int(self.latest_metrics_gaps["n_keys"].sum()),
        )
        tags = self._tags_extend(
            "tags:latest_metrics_provenance",
            tags,
            _latest_metrics_provenance_tags(self.latest_metrics_gaps.lazy(), tags),
        )
        # Read after the restore; written after the commit (commit_or_rollback).
        self.pr_auc_candidates = _checkpoint(
            _log(
                "metrics:backfill_pr_auc",
                _find_pr_auc_backfill_candidates(runs, tags, df_m),
                hint="candidates; logged through MlflowClient after the commit",
            ),
            "pr_auc_candidates",
        )
        self.tags = tags
        self._all_name_changes = child_renames
        _resolve_change_log()
        _log_deletion_report(
            pl.concat(self.deletion_reports).collect()
            if self.deletion_reports
            else pl.DataFrame(schema={"step": pl.String})
        )

    # (self attribute, step name) of every finder whose run_ids _inject soft-deletes.
    _DELETING_STEPS: tuple[tuple[str, str], ...] = (
        ("childless_parents", "runs:retire_childless_parents"),
    )

    def _guarded(self, step: str, condemned: Frame) -> pl.LazyFrame:
        """`condemned` minus every protected or out-of-scope run (_guard_deletions),
        its verdict rows queued for the deletion report."""
        kept, report = _guard_deletions(
            step, _lazy(condemned), self.scope_attrs, self.protected, _DELETE_SCOPES.get(step)
        )
        self.deletion_reports.append(report)
        return _checkpoint(kept, f"guarded_{step}".replace(":", "_"))

    def _run_pr_auc_backfill(self, write: bool) -> None:
        """metrics:backfill_pr_auc through MlflowClient: after the commit (write) or as a
        read-only report (dry run). A failure here never undoes the committed migration."""
        candidates = _eager(self.pr_auc_candidates)
        if candidates.is_empty():
            log.info("metrics:backfill_pr_auc: no candidate")
            return
        try:
            import mlflow  # pylint: disable=import-outside-toplevel

            _backfill_pr_auc(
                candidates, mlflow.MlflowClient(tracking_uri=build_pg_uri()), write=write
            )
        except Exception:  # pylint: disable=broad-exception-caught
            log.exception("metrics:backfill_pr_auc failed; the migration itself is unaffected")

    def _run_file_imports(self, write: bool) -> None:
        """runs:import_compute_cost_rows, runs:import_early_stopping_probs and
        runs:import_substitute_predictions through MlflowClient: after the commit (write) or
        as a read-only report (dry run). A failure here never undoes the committed migration."""
        import mlflow  # pylint: disable=import-outside-toplevel

        client = mlflow.MlflowClient(tracking_uri=build_pg_uri())
        for step, run_step in (
            ("runs:import_compute_cost_rows", _import_compute_cost_rows),
            ("runs:import_early_stopping_probs", _import_early_stopping_probs),
            ("runs:import_substitute_predictions", _import_substitute_predictions),
        ):
            try:
                run_step(client, write=write)
            # Any failure (unreadable file, store error) is reported; the migration stands.
            except Exception:  # pylint: disable=broad-exception-caught
                log.exception("%s failed; the migration itself is unaffected", step)


    def validate_and_report(self) -> None:
        """Diagnostic-only: required-tag/param enforcement + optional verbose summary.
        Both checks are per run, so they run one run bucket at a time."""
        missing_tags = _log(
            "tags:enforce_required",
            _eager(
                _checkpoint_by_run(
                    _enforce_required_tags, (self.runs, self.tags), "missing_tags"
                ).sort("run_id")
            ),
        )
        if len(missing_tags) > 0:
            log.warning("enforce_required_tags: %d runs still have missing tags", len(missing_tags))
            if self.args.verbose:
                _report_missing_tags(missing_tags, self.tags)

        missing_params = _log(
            "params:enforce_required",
            _eager(
                _checkpoint_by_run(
                    _missing_required_params,
                    (
                        self.runs,
                        self.tags,
                        self.df_p,
                        self.params_child,
                        self.params_parent,
                        self.params_to_drop,
                    ),
                    "missing_params",
                ).sort("run_id")
            ),
        )
        if len(missing_params) > 0:
            log.warning(
                "enforce_required_params: %d runs still have missing params", len(missing_params)
            )
            if self.args.verbose:
                _report_missing_params(missing_params, self.tags)
        marked = _eager(_ids(_unrecoverable_marked_keys(self.df_p, self.params_parent)))
        if len(marked) > 0:
            log.info(
                "enforce_required_params: %d runs carry params marked unrecoverable "
                "(params:mark_unrecoverable_parent_params), not counted above",
                len(marked),
            )

        if self.args.verbose:
            _print_verbose_summary(
                self.experiments,
                self.runs,
                self.df_m,
                self.metrics.renamed,
                self.metrics.to_drop,
                self.metrics.backfill,
                _CHANGE_LOG,
            )

    def _inject_all(self) -> None:
        """The single _inject() write of every frame apply_migrations() staged."""
        _inject(
            self.cur,
            self.lifecycle,
            self._all_name_changes,
            self.metrics,
            self.params_child,
            self.params_parent,
            self.tags,
            self.df_t,
            self.childless_parents,
            self.params_value_changes,
            self.params_to_drop,
            restored_runs=self.restored,
            latest_metrics_gaps=self.latest_metrics_gaps,
        )

    def commit_or_rollback(self) -> None:
        """Dry-run short-circuit, else the single _inject() write + commit/
        rollback, always closing the cursor/connection and the spool."""
        try:
            if not self.should_write:
                log.info("--dry-run: no changes written to PostgreSQL")
                self._run_pr_auc_backfill(write=False)
                self._run_file_imports(write=False)
                return
            if self.args.dry_run:
                log.warning(
                    "[TEST-ENV] --dry-run: MLFLOW_PG_ENV=%r (not production): "
                    "writes ARE being applied",
                    get_pg_env(),
                )
            try:
                _assert_params_run_ids_exist(self.cur, self.params_parent, self.params_child)
                self._inject_all()
                self.conn.commit()
                log.info("Migration committed: %d pipeline steps", len(_CHANGE_LOG))
                self._run_pr_auc_backfill(write=True)
                self._run_file_imports(write=True)
            except Exception:
                self.conn.rollback()
                log.exception("Migration failed, rolled back")
                raise
        finally:
            self.cur.close()
            self.conn.close()
            _close_spool()


def main() -> None:
    """CLI entry point: parse args, then run the migration's
    prepare -> apply -> validate -> commit_or_rollback pipeline."""
    args = _parse()
    migrator = MlflowMigrator(args)
    try:
        migrator.prepare()
        migrator.apply_migrations()
        migrator.validate_and_report()
        migrator.commit_or_rollback()
    finally:
        _close_spool()

if __name__ == "__main__":
    main()
