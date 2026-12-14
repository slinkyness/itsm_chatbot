"""eda/worker_admin.py's DB-integrity audits: run naming, orphaned children, stale runs.

All three share one scoped fetch (`scoped_run_audit`), so a notebook gets every audit from a
single round trip by passing the same frame as `scope=`. Naming conformance is
src/tracking/db_migrate.py's own `run_name_conforms`, so the audit and the migration agree on
what a well-formed name is.

worker_admin.py is a local-only notebook (it needs the live database and is never exported to
WASM), which is why importing db_migrate (mlflow + psycopg2 at module level) is acceptable here.

Dependency ledger (module level): third-party polars, mlflow and psycopg2 (via db_migrate);
first-party src/tracking/db_migrate.py, src/tracking/trial_frames.py.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import polars as pl

from src.tracking.db_migrate import run_name_conforms
from src.tracking.trial_frames import (  # noqa: F401 - load_trial_pair_raw/to_wide re-exported for worker_admin.py
    load_trial_pair_raw,
    pg_cursor,
    to_wide,
)


_AUDIT_SCOPE_COLS = [
    "run_id",
    "run_name",
    "status",
    "start_time",
    "end_time",
    "experiment",
    "exp_lifecycle",
    "parent_id",
    "parent_exists",
]
_AUDIT_SCOPE_SCHEMA = {
    "run_id": pl.Utf8,
    "run_name": pl.Utf8,
    "status": pl.Utf8,
    "start_time": pl.Int64,
    "end_time": pl.Int64,
    "experiment": pl.Utf8,
    "exp_lifecycle": pl.Utf8,
    "parent_id": pl.Utf8,
    "parent_exists": pl.Boolean,
}


def scoped_run_audit(get_pg_connection: Callable[[], Any], exp_names: list[str]) -> pl.DataFrame:
    """The one round trip run_naming_audit/orphan_runs_audit/stale_runs_audit share:
    the `runs JOIN experiments WHERE e.name = ANY(%s) AND r.lifecycle_stage='active'`
    scope that used to be each audit's own separate query (orphan_runs_audit's
    `scoped_runs` CTE *was* exactly this scope). `status` comes back as a plain
    column rather than a WHERE predicate: run_naming_audit deliberately audits
    non-FINISHED runs too, so the filtering-by-status the other two audits need
    happens in Python, downstream of this shared fetch, not in this query.

    The rationale and derivations are recorded with the HPO-statistics design
    decisions (scoped run audit).
    """
    with pg_cursor(get_pg_connection) as _cur:
        _cur.execute(
            """
            WITH scoped_runs AS (
                SELECT r.run_uuid, r.name, r.status, r.start_time, r.end_time,
                       e.name AS experiment, e.lifecycle_stage AS exp_lifecycle
                FROM runs r
                JOIN experiments e ON e.experiment_id = r.experiment_id
                WHERE e.name = ANY(%s) AND r.lifecycle_stage = 'active'
            )
            SELECT sr.run_uuid, sr.name, sr.status, sr.start_time, sr.end_time,
                   sr.experiment, sr.exp_lifecycle, tp.value AS parent_id,
                   (p.run_uuid IS NOT NULL) AS parent_exists
            FROM scoped_runs sr
            LEFT JOIN tags tp ON tp.run_uuid = sr.run_uuid AND tp.key = 'mlflow.parentRunId'
            LEFT JOIN runs p  ON p.run_uuid = tp.value
            """,
            (exp_names,),
        )
        _rows = _cur.fetchall()
    return (
        pl.DataFrame(_rows, schema=_AUDIT_SCOPE_COLS, orient="row")
        if _rows
        else pl.DataFrame(schema=_AUDIT_SCOPE_SCHEMA)
    )


def run_naming_audit(
    get_pg_connection: Callable[[], Any], exp_names: list[str], scope: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Parent/child run-name counts by (experiment, level, naming ok/bad), judged by
    src/tracking/db_migrate.py's `run_name_conforms` (the current stage vocabulary).

    `scope`, when given, is a pre-fetched `scoped_run_audit` result: pass the
    same frame to `orphan_runs_audit`/`stale_runs_audit` to get all three audits
    for one DB round trip instead of three; left `None`, this fetches its own.
    """
    _raw = scope if scope is not None else scoped_run_audit(get_pg_connection, exp_names)
    if _raw.is_empty():
        return pl.DataFrame(
            schema={"experiment": pl.Utf8, "level": pl.Utf8, "naming": pl.Utf8, "len": pl.UInt32}
        )
    _class_rows = [
        {
            "experiment": r["experiment"],
            "level": "child" if r["parent_id"] is not None else "parent",
            "naming": "ok" if run_name_conforms(r["run_name"], r["parent_id"] is not None) else "bad",
        }
        for r in _raw.iter_rows(named=True)
    ]
    return (
        pl.DataFrame(_class_rows)
        .group_by(["experiment", "level", "naming"])
        .len()
        .sort(["experiment", "level", "naming"])
    )


def orphan_runs_audit(
    get_pg_connection: Callable[[], Any], exp_names: list[str], scope: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Grandchildren (parent is itself a child) and children whose parent no longer
    exists: a DB-integrity check across the four model-family experiments.
    See `run_naming_audit`'s docstring for the `scope=` sharing parameter.
    """
    _schema = ["run_id", "run_name", "experiment", "status", "parent_id", "reason"]
    _raw = scope if scope is not None else scoped_run_audit(get_pg_connection, exp_names)
    _active = _raw.filter(pl.col("exp_lifecycle") == "active")
    _children = _active.filter(pl.col("parent_id").is_not_null())
    _children_ids = _children["run_id"].to_list()
    _out = (
        _children.with_columns(
            pl.when(pl.col("parent_id").is_in(_children_ids))
            .then(pl.lit("grandchild"))
            .when(~pl.col("parent_exists"))
            .then(pl.lit("missing_parent"))
            .otherwise(None)
            .alias("reason")
        )
        .filter(pl.col("reason").is_not_null())
        .select(
            pl.col("run_id"),
            pl.col("run_name"),
            pl.col("experiment"),
            pl.col("status"),
            pl.col("parent_id"),
            pl.col("reason"),
        )
    )
    return _out if not _out.is_empty() else pl.DataFrame(schema=_schema)


def stale_runs_audit(
    get_pg_connection: Callable[[], Any], exp_names: list[str], scope: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Failed/killed runs, or RUNNING runs that are stuck (has an end_time despite
    still being marked RUNNING, or been running >24h): top 200, most recent first.
    See `run_naming_audit`'s docstring for the `scope=` sharing parameter.
    """
    _schema = ["experiment", "run_name", "status", "issue", "started"]
    _raw = scope if scope is not None else scoped_run_audit(get_pg_connection, exp_names)
    _active = _raw.filter(pl.col("exp_lifecycle") == "active")
    _now_ms = time.time() * 1000
    _out = (
        _active.with_columns(
            pl.when(pl.col("status").is_in(["FAILED", "KILLED"]))
            .then(pl.lit("failed/killed"))
            .when((pl.col("status") == "RUNNING") & pl.col("end_time").is_not_null())
            .then(pl.lit("stale (has end_time)"))
            .when((pl.col("status") == "RUNNING") & (pl.col("start_time") < (_now_ms - 86_400_000)))
            .then(pl.lit("stale (>24h)"))
            .otherwise(None)
            .alias("issue")
        )
        .filter(pl.col("issue").is_not_null())
        .sort(["experiment", "status", "start_time"], descending=[False, False, True])
        .head(200)
        .with_columns(pl.from_epoch(pl.col("start_time") // 1000, time_unit="s").alias("started"))
        .select("experiment", "run_name", "status", "issue", "started")
    )
    return _out if not _out.is_empty() else pl.DataFrame(schema=_schema)

