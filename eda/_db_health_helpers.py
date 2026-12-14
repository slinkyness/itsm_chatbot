"""eda/worker_admin.py's "Database health" section: the summary verdicts and the view tables,
drawn from the staged snapshot of src/tracking/db_health.py (db_health.parquet, one row per
number: view, experiment, stage, item, status, value; db_health_source.json for the date, the
database size and the migration pass).

The verdict rules live here, with their thresholds, so the notebook text and the colours cannot
disagree:

    completeness   red when any HPO run still misses a required tag or param that is not marked
                   unrecoverable (the 655 legacy parents are marked and shown apart)
    reader keys    red when a compute_cost cell run lacks a key its reader needs (the check that
                   would have caught the batch_size loss)
    runs           information only for now: soft-deleted runs without a deleted_time (MLflow's own
                   garbage collection cannot see them; cleanup debt, not data loss). Neutral until
                   a retention rule sets how many may wait
    migration      amber when the newest migration pass in the log is older than MIGRATION_DAYS
                   days, or was a dry run
    provenance     information only: how many values a backfill or import wrote
    statistics     amber when the planner's row count of a table is off the exact count by more
                   than STALE_STATS (a recommendation: ANALYZE is overdue)
    slack          amber when rebuilding the indexes and tables would return more than
                   SLACK_SHARE of the database (a recommendation: time to REINDEX)

The size, reduction and growth figures (space_components, reduction_options, weekly_growth)
follow the database-health analysis of 18 Nov 2026, which states each rule; every threshold
there and here is a recommendation the user has not yet accepted.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party polars.
"""

from __future__ import annotations

from datetime import date, datetime

import polars as pl

MIGRATION_DAYS = 7
STALE_STATS = 0.2
SLACK_SHARE = 0.25
GROWTH_WEEKS = 8
GIB = 2**30
GREEN, AMBER, RED, INFO = "green", "amber", "red", "info"
VERDICT_KIND = {GREEN: "success", AMBER: "warn", RED: "danger", INFO: "neutral"}
SNAPSHOT_SCHEMA = {
    "view": pl.Utf8, "experiment": pl.Utf8, "stage": pl.Utf8, "item": pl.Utf8, "status": pl.Utf8,
    "value": pl.Float64,
}
COMPUTE_COST = "compute_cost"


def view(health: pl.DataFrame, name: str) -> pl.DataFrame:
    """The rows of one view, without the view column."""
    return health.filter(pl.col("view") == name).drop("view") if not health.is_empty() else health


def _total(frame: pl.DataFrame) -> int:
    return int(frame["value"].sum()) if not frame.is_empty() else 0


def summary(health: pl.DataFrame, meta: dict, today: date | None = None) -> pl.DataFrame:
    """One row per check: check, verdict (green / amber / red / info) and what it found."""
    today = today or date.today()
    comp = view(health, "completeness")
    open_gaps = _total(comp.filter(pl.col("status").is_in(["missing tag", "missing param"])))
    marked = _total(comp.filter(pl.col("status") == "unrecoverable"))
    cells = view(health, "reader_keys").filter(pl.col("experiment") == COMPUTE_COST)
    n_cells = _total(cells.filter((pl.col("item") == "cell runs") & (pl.col("status") == "all")))
    n_complete = _total(cells.filter((pl.col("item") == "cell runs") & (pl.col("status") == "complete")))
    no_time = _total(view(health, "runs").filter(pl.col("status") == "deleted_no_time"))
    sourced = _total(view(health, "provenance"))
    when = meta.get("log_pass_at")
    age = (today - datetime.strptime(when[:10], "%Y-%m-%d").date()).days if when else None
    stale = age is None or age > MIGRATION_DAYS or bool(meta.get("dry_run"))
    rows = [
        ("Required keys (HPO runs)", RED if open_gaps else GREEN,
         f"{open_gaps:,} run-key gaps not accounted for; {marked:,} run-key pairs marked unrecoverable "
         "(shown apart)."),
        ("Reader keys (compute_cost cells)", RED if n_complete < n_cells else GREEN,
         f"{n_complete} of {n_cells} cell runs carry every key their reader needs."),
        # Neutral until a retention rule says how many may wait for cleanup.
        ("Soft-deleted runs", INFO, f"{no_time:,} soft-deleted runs have no deleted_time."),
        ("Newest migration pass", AMBER if stale else GREEN,
         "no pass found in the model log" if when is None else
         f"{when[:16]}, {age} days old{', a dry run' if meta.get('dry_run') else ''}."),
        ("Provenance markers", INFO, f"{sourced:,} values carry a __source marker."),
    ]
    drift_table, drift = stats_drift(health)
    if drift_table:
        rows.append(("Planner statistics", AMBER if drift > STALE_STATS else GREEN,
                     f"largest gap: {drift_table} row count off by {drift:.0%} (amber above {STALE_STATS:.0%})."))
    slack = _slack(health)
    if slack and meta.get("db_bytes"):
        share = slack / meta["db_bytes"]
        rows.append(("Reclaimable space", AMBER if share > SLACK_SHARE else GREEN,
                     f"{slack / GIB:,.1f} GiB ({share:.0%}) is empty space a rebuild would return "
                     f"(amber above {SLACK_SHARE:.0%})."))
    return pl.DataFrame(rows, schema={"check": pl.Utf8, "verdict": pl.Utf8, "found": pl.Utf8}, orient="row")


def _space(health: pl.DataFrame, status: str, item: str | None = None, prefix: str | None = None) -> float:
    s = view(health, "space").filter(pl.col("status") == status)
    if item is not None:
        s = s.filter(pl.col("item") == item)
    if prefix is not None:
        s = s.filter(pl.col("item").str.starts_with(prefix))
    return float(s["value"].sum()) if not s.is_empty() else 0.0


def exact_rows(health: pl.DataFrame) -> dict[str, float]:
    """Exact rows per table (all experiments)."""
    s = view(health, "size").filter(pl.col("status") == "rows")
    return {} if s.is_empty() else dict(s.group_by("item").agg(pl.col("value").sum()).iter_rows())


def stats_drift(health: pl.DataFrame) -> tuple[str, float]:
    """(table, relative gap) of the table whose planner row count is furthest from the exact one."""
    worst = ("", 0.0)
    for table, n in exact_rows(health).items():
        planner = _space(health, "planner rows", item=table)
        if n and planner and abs(planner - n) / n > worst[1]:
            worst = (table, abs(planner - n) / n)
    return worst


def _table_slack(health: pl.DataFrame, table: str) -> tuple[float, float]:
    """(heap slack, index slack) bytes of one table: actual minus packed estimate."""
    heap = _space(health, "heap", item=table) - _space(health, "packed", item=table)
    idx = _space(health, "bytes", prefix=f"{table}.") - _space(health, "packed", prefix=f"{table}.")
    return max(heap, 0.0), max(idx, 0.0)


def _slack(health: pl.DataFrame) -> float:
    return sum(sum(_table_slack(health, t)) for t in exact_rows(health))


def _metric_rows(health: pl.DataFrame, deleted: bool | None = None, status: str = "rows") -> pl.DataFrame:
    """History rows per key class (summed over experiments and stages)."""
    h = view(health, "history")
    if h.is_empty():
        return pl.DataFrame(schema={"item": pl.Utf8, "value": pl.Float64})
    wanted = [status] if deleted is False else [f"{status} (deleted)"] if deleted else [status, f"{status} (deleted)"]
    return h.filter(pl.col("status").is_in(wanted)).group_by("item").agg(pl.col("value").sum())


def _per_row_packed(health: pl.DataFrame, table: str) -> float:
    """Bytes per row of a table once rebuilt (packed heap and indexes)."""
    n = exact_rows(health).get(table, 0)
    return (_space(health, "packed", item=table) + _space(health, "packed", prefix=f"{table}.")) / n if n else 0.0


def space_components(health: pl.DataFrame, meta: dict) -> pl.DataFrame:
    """What takes the space, in plain words: component, GiB, kind (holds data / empty space)."""
    total = float(meta.get("db_bytes") or 0)
    rows_by = _metric_rows(health)
    if not total or rows_by.is_empty():
        return pl.DataFrame(schema={"component": pl.Utf8, "GiB": pl.Float64, "kind": pl.Utf8})
    n = float(rows_by["value"].sum())
    batch = float(rows_by.filter(pl.col("item").str.starts_with("loss__batch_"))["value"].sum())
    heap_slack, idx_slack = _table_slack(health, "metrics")
    in_use = _space(health, "heap", item="metrics") + _space(health, "toast", item="metrics") \
        + _space(health, "bytes", prefix="metrics.") - heap_slack - idx_slack
    small = sum(_space(health, "heap", item=t) + _space(health, "toast", item=t) + _space(health, "indexes", item=t)
                for t in exact_rows(health) if t != "metrics")
    parts = [
        ("Per-batch training curves (loss, learning rate per step)", in_use * batch / n, "holds data"),
        ("Empty space inside the metrics table and its indexes", heap_slack + idx_slack, "empty space"),
        ("Other metrics (per-epoch losses, final scores)", in_use * (1 - batch / n), "holds data"),
        ("Runs, parameters, tags, latest scores", small, "holds data"),
    ]
    parts.append(("Everything else (MLflow's other tables)", max(total - sum(p[1] for p in parts), 0.0), "holds data"))
    return pl.DataFrame([(c, round(b / GIB, 2), k) for c, b, k in parts],
                        schema={"component": pl.Utf8, "GiB": pl.Float64, "kind": pl.Utf8}, orient="row")


def reduction_options(health: pl.DataFrame) -> pl.DataFrame:
    """What each reduction would free, in the recommended order, each counted after the ones
    above it (so the bars add up): option, GiB, risk (low / medium / high), reversible."""
    if view(health, "space").is_empty():
        return pl.DataFrame(schema={"option": pl.Utf8, "GiB": pl.Float64, "risk": pl.Utf8, "undo": pl.Utf8})
    rebuild = _slack(health)
    beyond = float(_metric_rows(health, deleted=False, status="beyond 500").filter(
        pl.col("item").str.starts_with("loss__batch_"))["value"].sum())
    thin = beyond * _per_row_packed(health, "metrics")
    size = view(health, "size").filter(pl.col("status") == "deleted rows").group_by("item").agg(pl.col("value").sum())
    purge = sum(n * _per_row_packed(health, t) for t, n in size.iter_rows())
    single = _space(health, "bytes", item="metrics.index_metrics_run_uuid")
    rows = [
        ("1 Rebuild bloated indexes and tables (REINDEX, then VACUUM FULL)", rebuild, "low", "nothing to undo"),
        ("2 Thin per-batch curves to 500 points per run", thin, "medium", "from backup only"),
        ("3 Remove the soft-deleted runs for good", purge, "medium", "from backup only"),
        ("4 Drop the duplicate one-column run index on metrics", single, "medium", "re-create the index"),
    ]
    return pl.DataFrame([(o, round(b / GIB, 2), r, u) for o, b, r, u in rows],
                        schema={"option": pl.Utf8, "GiB": pl.Float64, "risk": pl.Utf8, "undo": pl.Utf8}, orient="row")


def weekly_growth(health: pl.DataFrame, meta: dict) -> pl.DataFrame:
    """Per start week (Monday): runs, metric rows and the GiB they take at today's bytes per metric
    row; `partial` marks the week the snapshot was taken in."""
    g = view(health, "growth")
    if g.is_empty():
        return pl.DataFrame(schema={"week": pl.Date, "runs": pl.Float64, "metric rows": pl.Float64,
                                    "GiB": pl.Float64, "partial": pl.Boolean})
    n = exact_rows(health).get("metrics", 0)
    per_row = _space(health, "heap", item="metrics") + _space(health, "indexes", item="metrics")
    per_row = per_row / n if n else 0.0
    wide = g.group_by("item", "status").agg(pl.col("value").sum()).pivot(
        index="item", on="status", values="value").fill_null(0)
    staged = meta.get("staged_on") or "9999-12-31"
    return wide.select(
        pl.col("item").str.to_date().alias("week"), pl.col("runs"), pl.col("metric rows"),
        (pl.col("metric rows") * per_row / GIB).round(3).alias("GiB"),
        ((pl.col("item").str.to_date() + pl.duration(days=7)) > pl.lit(staged).str.to_date()).alias("partial"),
    ).sort("week")


def growth_band(weekly: pl.DataFrame) -> tuple[float, float, float]:
    """(low, median, high) GiB per week over the last GROWTH_WEEKS complete weeks: the 10th and
    90th percentiles, the band a normal week falls in (a recommendation)."""
    done = weekly.filter(~pl.col("partial")).tail(GROWTH_WEEKS)["GiB"] if not weekly.is_empty() else None
    if done is None or done.is_empty():
        return 0.0, 0.0, 0.0
    return float(done.quantile(0.1)), float(done.median()), float(done.quantile(0.9))


def next_step(health: pl.DataFrame, meta: dict) -> str:
    """The one action the snapshot asks for first."""
    checks = summary(health, meta)
    found = dict(zip(checks["check"].to_list(), checks["verdict"].to_list()))
    if found.get("Required keys (HPO runs)") == RED or found.get("Reader keys (compute_cost cells)") == RED:
        return "Fix the missing keys first (section 3): a reader is short of data."
    steps = []
    if found.get("Planner statistics") == AMBER:
        steps.append("run VACUUM (ANALYZE) on the five MLflow tables")
    if found.get("Reclaimable space") == AMBER:
        opts = reduction_options(health)
        steps.append(f"after a fresh backup, rebuild the metrics indexes (frees about {opts['GiB'][0]:,.1f} GiB)")
    if found.get("Newest migration pass") == AMBER:
        steps.append("run a migration pass")
    steps.append("decide the retention rule for soft-deleted runs and per-batch curves")
    return "Next: " + "; ".join(steps) + "."


def overall(rows: pl.DataFrame) -> str:
    """The worst verdict of the summary (info never counts)."""
    verdicts = set(rows["verdict"].to_list()) if not rows.is_empty() else set()
    return RED if RED in verdicts else AMBER if AMBER in verdicts else GREEN


def size_table(health: pl.DataFrame) -> pl.DataFrame:
    """Rows per table (columns) per experiment (rows), and a total line."""
    rows = view(health, "size").filter(pl.col("status") == "rows")
    if rows.is_empty():
        return rows
    wide = rows.pivot(index="experiment", on="item", values="value", aggregate_function="sum").fill_null(0)
    return wide.sort("experiment")


def table_bytes(health: pl.DataFrame) -> pl.DataFrame:
    """On-disk size per table, GiB, largest first."""
    b = view(health, "size").filter(pl.col("status") == "bytes")
    return b.select(pl.col("item").alias("table"), (pl.col("value") / 2**30).round(2).alias("GiB")).sort(
        "GiB", descending=True) if not b.is_empty() else b


def runs_table(health: pl.DataFrame) -> pl.DataFrame:
    """Runs per experiment and lifecycle, by status; plus soft-deleted runs without deleted_time."""
    r = view(health, "runs")
    if r.is_empty():
        return r
    counts = r.filter(pl.col("item") != "soft_deleted").group_by("experiment", "status").agg(
        pl.col("value").sum().alias("runs"))
    wide = counts.pivot(index="experiment", on="status", values="runs").fill_null(0)
    no_time = r.filter(pl.col("status") == "deleted_no_time").group_by("experiment").agg(
        pl.col("value").sum().alias("deleted without deleted_time"))
    return wide.join(no_time, on="experiment", how="left").fill_null(0).sort("experiment")


def runs_by_stage(health: pl.DataFrame) -> pl.DataFrame:
    """Active runs per experiment, stage and status (the detail behind runs_table)."""
    r = view(health, "runs").filter((pl.col("status") == "active") & (pl.col("item") != "soft_deleted"))
    return r.select("experiment", "stage", pl.col("item").alias("run status"), pl.col("value").alias("runs")).sort(
        "experiment", "stage", "run status") if not r.is_empty() else r


def completeness_table(health: pl.DataFrame) -> pl.DataFrame:
    """Runs missing each required key per experiment and stage, open gaps first."""
    c = view(health, "completeness")
    return c.select("experiment", "stage", pl.col("item").alias("key"), "status", pl.col("value").alias("runs")).sort(
        pl.col("status") == "unrecoverable", "experiment", "stage", "key") if not c.is_empty() else c


def reader_table(health: pl.DataFrame) -> pl.DataFrame:
    """compute_cost: cell runs, complete ones, and the runs missing each key."""
    r = view(health, "reader_keys").filter(pl.col("experiment") == COMPUTE_COST)
    return r.select(pl.col("item").alias("what"), "status", pl.col("value").alias("runs")) if not r.is_empty() else r


def coverage_table(health: pl.DataFrame, below: float = 1.0) -> pl.DataFrame:
    """Other non-HPO experiments: keys carried by fewer than `below` of their finished runs."""
    r = view(health, "reader_keys").filter((pl.col("experiment") != COMPUTE_COST) & pl.col("status").str.ends_with("share"))
    return r.filter(pl.col("value") < below).select(
        "experiment", pl.col("item").alias("key"), pl.col("status").alias("kind"),
        (pl.col("value") * 100).round(1).alias("% of finished runs")).sort("experiment", "% of finished runs") \
        if not r.is_empty() else r


def provenance_table(health: pl.DataFrame) -> pl.DataFrame:
    """Values per marked key and source, most first."""
    p = view(health, "provenance")
    return p.select(pl.col("item").alias("key"), pl.col("status").alias("source"), pl.col("value").alias("values")).sort(
        "values", descending=True) if not p.is_empty() else p


def migration_table(health: pl.DataFrame) -> pl.DataFrame:
    """The newest pass's steps with a non-zero row count, and its old-params deletions."""
    m = view(health, "migration")
    return m.select(pl.col("item").alias("step"), pl.col("status").alias("unit"), pl.col("value").alias("rows")).sort(
        "rows", descending=True) if not m.is_empty() else m
