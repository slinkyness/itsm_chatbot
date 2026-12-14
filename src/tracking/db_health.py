"""
db_health.py: a read-only health snapshot of the MLflow store for the "Database health" section of
eda/worker_admin.py, staged by scripts/precompute_hpo_cache.py (`--only db_health`), and the run
inventory of the "What data exists" section (`stage_inventory`, `--only inventory`).

Every SQL view runs as a SELECT inside one read-only transaction (`readonly=True` on the
connection from mlflow_db.get_pg_connection), so the snapshot can be taken against production.
db_migrate is only read from (its run scaffold and its own required-key checks, in
db_health_checks.py), never run. The snapshot carries counts and sizes only: no host, user, URI
or path.

db_health.parquet, one row per number (the schema eda/worker_admin.py documents in its cell):

    view        size | space | history | growth | runs | completeness | reader_keys | provenance |
                migration
    experiment  experiment name ("" for a database-wide row)
    stage       stage tag ("" where it does not apply)
    item        what is counted: a table, an index ("<table>.<index>"), a metric key class, a
                week (its Monday), a run status, a key, a migration step
    status      its sub-division: "rows"/"bytes"/"deleted rows", "heap"/"indexes"/"toast"/
                "packed"/"planner rows"/"scans", "rows"/"series"/"beyond 500" (with
                " (deleted)" for soft-deleted runs), "runs"/"metric rows", a lifecycle,
                "missing param"/"missing tag"/"unrecoverable", "<source> (params|tags)",
                "param share"/"tag share", ...
    value       the number (rows, bytes, runs; a share between 0 and 1 for a "... share")

"packed" is an estimate of what a table or index would take freshly rebuilt (row count times
the average entry width from pg_stats, at the default fill), so "bytes" minus "packed" is the
slack a rebuild could return; "planner rows" is the row count the planner believes
(pg_class.reltuples), against the exact count in "size".

db_health_source.json: staged_on, db_bytes, log_pass_at, dry_run, runs_fetched.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import polars as pl

SNAPSHOT_SCHEMA = {
    "view": pl.Utf8, "experiment": pl.Utf8, "stage": pl.Utf8, "item": pl.Utf8, "status": pl.Utf8,
    "value": pl.Float64,
}
TABLES = ("runs", "params", "tags", "metrics", "latest_metrics")
_IN_EXPERIMENT = "JOIN runs r ON r.run_uuid = x.run_uuid JOIN experiments e ON e.experiment_id = r.experiment_id"


def row(view: str, item: str, value: float, experiment: str = "", stage: str = "", status: str = "") -> dict:
    """One snapshot row (SNAPSHOT_SCHEMA); None for experiment, stage or status reads as ""."""
    return {"view": view, "experiment": experiment or "", "stage": stage or "", "item": item,
            "status": status or "", "value": float(value)}


def fetch(cur: Any, sql: str, args: tuple = ()) -> list[tuple]:
    """Every row of one SELECT."""
    cur.execute(sql, args)
    return cur.fetchall()


def size_rows(cur: Any) -> tuple[int, list[dict]]:
    """(database bytes, rows): bytes per table and rows per table per experiment, all runs and
    those of soft-deleted runs ("deleted rows")."""
    db_bytes = int(fetch(cur, "SELECT pg_database_size(current_database())")[0][0])
    rows = [row("size", t, b, status="bytes") for t, b in fetch(
        cur, "SELECT relname, pg_total_relation_size(relid) FROM pg_statio_user_tables WHERE relname = ANY(%s)",
        (list(TABLES),))]
    deleted = "COUNT(*) FILTER (WHERE r.lifecycle_stage = 'deleted')"
    for table in TABLES:
        source = "runs r JOIN experiments e ON e.experiment_id = r.experiment_id" if table == "runs" \
            else f"{table} x {_IN_EXPERIMENT}"
        for e, n, d in fetch(cur, f"SELECT e.name, COUNT(*), {deleted} FROM {source} GROUP BY 1"):
            rows.append(row("size", table, n, experiment=e, status="rows"))
            if d:
                rows.append(row("size", table, d, experiment=e, status="deleted rows"))
    return db_bytes, rows


def space_rows(cur: Any, table_rows: dict[str, float]) -> list[dict]:
    """Per table: heap, index and TOAST bytes, the planner's row estimate and a packed-size
    estimate; per index: bytes, scans since the statistics reset and its packed estimate."""
    rows = []
    for t, heap, toast, est in fetch(cur, """
            SELECT c.relname, pg_relation_size(c.oid), COALESCE(pg_total_relation_size(NULLIF(c.reltoastrelid, 0)), 0),
                   c.reltuples FROM pg_class c WHERE c.relname = ANY(%s) AND c.relkind = 'r'""", (list(TABLES),)):
        width = dict(fetch(cur, "SELECT attname, avg_width FROM pg_stats WHERE schemaname = 'public' AND tablename = %s",
                           (t,)))
        n = table_rows.get(t, 0)
        rows += [row("space", t, heap, status="heap"), row("space", t, toast, status="toast"),
                 row("space", t, est, status="planner rows"),
                 row("space", t, min(heap, _packed(n, 24 + sum(width.values()), 1.0)), status="packed")]
        for idx, size, scans, cols in fetch(cur, """
                SELECT s.indexrelname, pg_relation_size(s.indexrelid), s.idx_scan,
                       array_agg(a.attname::text) FROM pg_stat_user_indexes s JOIN pg_index i ON i.indexrelid = s.indexrelid
                JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
                WHERE s.relname = %s GROUP BY 1, 2, 3""", (t,)):
            # Capped at the real size: deduplicated non-unique indexes are smaller than this estimate.
            packed = min(size, _packed(n, 8 + sum(width.get(c, 8) for c in cols), 0.9))
            rows += [row("space", f"{t}.{idx}", size, status="bytes"), row("space", f"{t}.{idx}", scans, status="scans"),
                     row("space", f"{t}.{idx}", packed, status="packed")]
        rows.append(row("space", t, sum(r["value"] for r in rows if r["item"].startswith(f"{t}.")
                                        and r["status"] == "bytes"), status="indexes"))
    return rows


def _packed(n: float, entry_bytes: float, fill: float) -> float:
    """Bytes for `n` entries of `entry_bytes` (rounded up to 8, plus a 4-byte line pointer) on
    8 kB pages filled to `fill`: a rebuilt table (fill 1.0) or B-tree index (0.9)."""
    per_page = max(1, int((8192 - 40) * fill // (-(-entry_bytes // 8) * 8 + 4)))
    return -(-n // per_page) * 8192


# Metric key classes: the per-batch training curves apart (most of the history), the per-epoch
# loss series, and everything else (values logged once per run, the latest-value keys).
_KEY_CLASS = """CASE WHEN key LIKE 'loss\\_\\_batch\\_%%' THEN key WHEN key LIKE 'loss\\_\\_%%' THEN 'loss__ (per epoch)'
                ELSE 'other (once per run)' END"""
THIN_POINTS = 500


def history_rows(cur: Any) -> list[dict]:
    """One pass over metrics: rows, series (run-key pairs) and rows beyond THIN_POINTS per series,
    per experiment, stage and key class ("history"), and runs and metric rows per start week and
    experiment ("growth")."""
    rows = []
    for exp, stage, deleted, week, cls, n, series, beyond in fetch(cur, f"""
            WITH rk AS (SELECT run_uuid, {_KEY_CLASS} AS cls, key, COUNT(*) AS n FROM metrics GROUP BY 1, 2, 3),
                 pr AS (SELECT run_uuid, cls, SUM(n) AS n, COUNT(*) AS series,
                               SUM(GREATEST(n - {THIN_POINTS}, 0)) AS beyond FROM rk GROUP BY 1, 2)
            SELECT e.name, COALESCE(st.value, ''), r.lifecycle_stage = 'deleted',
                   to_char(date_trunc('week', to_timestamp(r.start_time / 1000.0)), 'YYYY-MM-DD'),
                   pr.cls, SUM(pr.n), SUM(pr.series), SUM(pr.beyond)
            FROM pr JOIN runs r ON r.run_uuid = pr.run_uuid JOIN experiments e ON e.experiment_id = r.experiment_id
            LEFT JOIN tags st ON st.run_uuid = r.run_uuid AND st.key = 'stage'
            GROUP BY 1, 2, 3, 4, 5"""):
        tail = " (deleted)" if deleted else ""
        rows += [row("history", cls, v, experiment=exp, stage=stage, status=s + tail)
                 for s, v in (("rows", n), ("series", series), ("beyond 500", beyond)) if v]
        rows.append(row("growth", week, n, experiment=exp, status="metric rows"))
    rows += [row("growth", week, n, experiment=exp, status="runs") for exp, week, n in fetch(cur, """
        SELECT e.name, to_char(date_trunc('week', to_timestamp(r.start_time / 1000.0)), 'YYYY-MM-DD'), COUNT(*)
        FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id GROUP BY 1, 2""")]
    return rows


def run_rows(cur: Any) -> list[dict]:
    """Runs per experiment, stage, status and lifecycle; soft-deleted runs without deleted_time."""
    rows = []
    for exp, stage, status, lc, n, no_time in fetch(cur, """
            SELECT e.name, COALESCE(st.value, ''), r.status, r.lifecycle_stage, COUNT(*),
                   COUNT(*) FILTER (WHERE r.lifecycle_stage = 'deleted' AND r.deleted_time IS NULL)
            FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id
            LEFT JOIN tags st ON st.run_uuid = r.run_uuid AND st.key = 'stage'
            GROUP BY 1, 2, 3, 4"""):
        rows.append(row("runs", status, n, experiment=exp, stage=stage, status=lc))
        if no_time:
            rows.append(row("runs", "soft_deleted", no_time, experiment=exp, stage=stage, status="deleted_no_time"))
    return rows


def key_coverage_rows(cur: Any, experiments: Iterable[str]) -> list[dict]:
    """Per non-HPO experiment: active FINISHED runs, and the share carrying each param and tag
    key (mlflow.* tags left out)."""
    live = "e.name = %s AND r.lifecycle_stage = 'active' AND r.status = 'FINISHED'"
    rows = []
    for exp in sorted(experiments):
        total = fetch(cur, f"SELECT COUNT(*) FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id "
                           f"WHERE {live}", (exp,))[0][0]
        rows.append(row("reader_keys", "finished runs", total, experiment=exp, status="all"))
        for table in ("params", "tags") if total else ():
            rows += [row("reader_keys", key, n / total, experiment=exp, status=f"{table[:-1]} share")
                     for key, n in fetch(cur, f"SELECT x.key, COUNT(DISTINCT x.run_uuid) FROM {table} x {_IN_EXPERIMENT} "
                                              f"WHERE {live} AND x.key NOT LIKE 'mlflow.%%' GROUP BY 1", (exp,))]
    return rows


def provenance_rows(cur: Any) -> list[dict]:
    """Values carrying a `{key}__source` marker, per marked key (suffix stripped) and source value,
    in params and tags."""
    # pylint: disable-next=import-outside-toplevel
    from src.tracking.db_health_checks import like_suffix
    from src.tracking.db_migrate_transforms import _PROVENANCE_SUFFIX  # pylint: disable=import-outside-toplevel

    return [row("provenance", key.removesuffix(_PROVENANCE_SUFFIX), n, status=f"{value} ({table})")
            for table in ("params", "tags")
            for key, value, n in fetch(cur, f"SELECT key, value, COUNT(*) FROM {table} WHERE key LIKE %s GROUP BY 1, 2",
                                       (like_suffix(_PROVENANCE_SUFFIX),))]


def snapshot(get_pg_connection: Callable[[], Any], log_path: Path, mlflow_client: Optional[Any] = None
             ) -> tuple[pl.DataFrame, dict]:
    """(rows, meta) of the whole snapshot; one read-only transaction for every SQL view."""
    # pylint: disable=import-outside-toplevel
    from src.evaluation.model_cost_bench import logged_rows_mlflow
    from src.schema.mlflow_naming import COMPUTE_COST_EXPERIMENT
    from src.tracking import db_health_checks as checks
    from src.tracking.db_migrate import _NON_HPO_EXPERIMENTS
    from src.tracking.mlflow_db import get_mlflow_client

    conn = get_pg_connection()
    conn.set_session(readonly=True)
    try:
        cur = conn.cursor()
        db_bytes, rows = size_rows(cur)
        exact: dict[str, float] = {}
        for r in rows:
            if r["status"] == "rows":
                exact[r["item"]] = exact.get(r["item"], 0) + r["value"]
        rows += space_rows(cur, exact)
        rows += history_rows(cur)
        rows += run_rows(cur)
        rows += checks.completeness_rows(cur)
        rows += key_coverage_rows(cur, set(_NON_HPO_EXPERIMENTS) - {COMPUTE_COST_EXPERIMENT})
        rows += provenance_rows(cur)
        cur.close()
    finally:
        conn.rollback()
        conn.close()
    rows += checks.compute_cost_rows(logged_rows_mlflow(mlflow_client or get_mlflow_client()))
    meta, migrated = checks.migration_rows(checks.newest_pass_lines(log_path))
    meta = {"staged_on": date.today().isoformat(), "db_bytes": db_bytes, **meta}
    return pl.DataFrame(rows + migrated, schema=SNAPSHOT_SCHEMA), meta


def stage_db_health(out_dir: Path, get_pg_connection: Callable[[], Any], log_path: Path) -> int:
    """Write db_health.parquet and db_health_source.json to `out_dir`; returns the row count."""
    frame, meta = snapshot(get_pg_connection, log_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out_dir / "db_health.parquet")
    (out_dir / "db_health_source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return frame.height


# ── Run inventory (eda/_inventory_helpers.py's "What data exists" table) ──────────────────────

_INVENTORY_KEYS = ["experiment", "stage", "corpus", "family", "target"]
_INVENTORY_SQL = """
    WITH chosen AS (
        SELECT r.run_uuid, r.status, r.start_time, e.name AS experiment
        FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id
        WHERE e.name = ANY(%s) AND e.lifecycle_stage = 'active' AND r.lifecycle_stage = 'active'
    ), parents AS (
        SELECT DISTINCT value AS run_uuid FROM tags WHERE key = 'mlflow.parentRunId'
    ), wide AS (
        SELECT run_uuid,
               max(value) FILTER (WHERE key = 'stage') AS stage,
               max(value) FILTER (WHERE key = 'corpus') AS corpus,
               max(value) FILTER (WHERE key = 'model_family') AS family,
               max(value) FILTER (WHERE key = 'head') AS target
        FROM tags WHERE key IN ('stage', 'corpus', 'model_family', 'head') GROUP BY run_uuid
    )
    SELECT c.experiment, coalesce(w.stage, ''), coalesce(w.corpus, ''),
           regexp_replace(coalesce(w.family, ''), '-ensemble$', ''), coalesce(w.target, ''),
           count(*) FILTER (WHERE c.status = 'FINISHED'),
           count(*) FILTER (WHERE c.status IN ('FAILED', 'KILLED')),
           count(*) FILTER (WHERE c.status NOT IN ('FINISHED', 'FAILED', 'KILLED')),
           to_char(to_timestamp(max(c.start_time) / 1000.0), 'YYYY-MM-DD')
    FROM chosen c
    LEFT JOIN parents p ON p.run_uuid = c.run_uuid
    LEFT JOIN wide w ON w.run_uuid = c.run_uuid
    WHERE p.run_uuid IS NULL
    GROUP BY 1, 2, 3, 4, 5
"""


def _snapshot_counts(trim_dir: Path) -> pl.DataFrame:
    """(experiment, stage, corpus, family, target, n_snapshot): the leaf runs of the staged trimmed
    mirror under `trim_dir` (empty when it is not staged)."""
    if not (trim_dir / "experiments.parquet").exists():
        return pl.DataFrame(schema={**{k: pl.Utf8 for k in _INVENTORY_KEYS}, "n_snapshot": pl.Int64})
    parts = []
    for exp_id, name in pl.read_parquet(trim_dir / "experiments.parquet").iter_rows():
        tags = pl.concat([pl.read_parquet(p) for p in sorted((trim_dir / exp_id).glob("*/tags.parquet"))])
        runs = pl.concat([pl.read_parquet(p) for p in sorted((trim_dir / exp_id).glob("*/runs.parquet"))])
        parents = tags.filter(pl.col("key") == "mlflow.parentRunId")["value"].unique()
        wide = tags.filter(pl.col("key").is_in(["stage", "corpus", "model_family", "head"])).pivot(
            on="key", index="run_uuid", values="value", aggregate_function="first"
        )
        parts.append(
            runs.filter(~pl.col("run_uuid").is_in(parents.implode()))
            .join(wide, on="run_uuid", how="left")
            .select(
                pl.lit(name).alias("experiment"),
                *[(pl.col(src) if src in wide.columns else pl.lit(None, dtype=pl.Utf8)).fill_null("").alias(dst)
                  for src, dst in (("stage", "stage"), ("corpus", "corpus"), ("model_family", "family"),
                                   ("head", "target"))],
            )
        )
    return (
        pl.concat(parts)
        .with_columns(pl.col("family").str.strip_suffix("-ensemble"))
        .group_by(_INVENTORY_KEYS)
        .agg(pl.len().cast(pl.Int64).alias("n_snapshot"))
    )


def stage_inventory(
    out_dir: Path, trim_dir: Path, get_pg_connection: Callable[[], Any],
    experiments: Iterable[str], schema: dict[str, Any],
) -> int:
    """Write inventory.parquet to `out_dir`; returns the row count. Per experiment, stage, corpus,
    family and target: the active leaf runs in the database by outcome, the newest start date and
    how many of them the trimmed mirror under `trim_dir` holds. One read-only aggregate query;
    `experiments` and `schema` are the section's own (eda/_inventory_helpers.py)."""
    from src.schema.staged_columns import check_columns  # pylint: disable=import-outside-toplevel

    conn = get_pg_connection()
    try:
        conn.set_session(readonly=True)
        cur = conn.cursor()
        cur.execute(_INVENTORY_SQL, (list(experiments),))
        rows = cur.fetchall()
    finally:
        conn.close()
    columns = [*_INVENTORY_KEYS, "n_finished", "n_failed", "n_other", "newest"]
    inventory = (
        pl.DataFrame(rows, schema={c: schema[c] for c in columns}, orient="row")
        .join(_snapshot_counts(trim_dir), on=_INVENTORY_KEYS, how="left")
        .with_columns(pl.col("n_snapshot").fill_null(0))
        .select(list(schema))
        .sort(_INVENTORY_KEYS)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    check_columns("inventory", inventory.columns)  # an export ships the file
    inventory.write_parquet(out_dir / "inventory.parquet")
    return inventory.height
