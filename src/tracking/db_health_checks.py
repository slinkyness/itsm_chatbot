"""
db_health_checks.py: the parts of the database-health snapshot (db_health.py) that run another
module's rules rather than a plain count:

    completeness_rows   db_migrate_transforms' own _enforce_required_tags / _missing_required_params
                        on db_migrate's run scaffold, with the required tags and params streamed to
                        db_migrate's disk spool (COPY), never held as Python rows
    compute_cost_rows   compute_cost cell runs against compute_cost_bench.CELL_REQUIRED_KEYS
    newest_pass_lines   the newest db_migrate pass in the shared model log; the migration writes no
    migration_rows      structured pass report, so its block (last "Fetched:" line on) is parsed

All reads; nothing here writes to the store.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import polars as pl

from src.tracking.db_health import fetch, row

# A pass of db_migrate starts with its "Fetched:" line; each step logs "<area>:<step>  N rows".
_PASS_START = re.compile(r"^(\S+ \S+) - INFO - Model: Fetched: (\d+) runs")
_STEP_LINE = re.compile(r"Model: ([a-z_]+:[a-z0-9_]+)\s+(\d+) rows")
_OLD_PARAMS = re.compile(r"Model: old params: (\d+) rows deleted")
_DRY_RUN = "--dry-run: no changes written"
_TAIL_CHUNK = 8 * 2**20
_SHAPE_TAGS = ("stage", "model_family", "model_name", "corpus")


def like_suffix(suffix: str) -> str:
    """A LIKE pattern for keys ending in `suffix`, its `_` escaped (in LIKE `_` is any character,
    so '%__source' would also match keys such as 'resource' or 'data_source')."""
    return "%" + suffix.replace("_", "\\_")


def _sql_list(values: Iterable[str]) -> str:
    """A literal text[] for a COPY query (copy_expert binds no parameters): code constants only."""
    return "ARRAY[" + ",".join("'" + v.replace("'", "''") + "'" for v in sorted(values)) + "]::text[]"


def _required_param_universe(tags: pl.LazyFrame) -> set[str]:
    """Every param key the required-param check can ask for, given the run shapes the tags show
    (the same required_parent_params / required_child_params calls it makes)."""
    # pylint: disable-next=import-outside-toplevel
    from src.hpo.hpo_param_contract import required_child_params, required_parent_params

    wide = tags.filter(pl.col("key").is_in(list(_SHAPE_TAGS))).collect(engine="streaming").pivot(
        index="run_id", on="key", values="value", aggregate_function="first")
    keys: set[str] = set()
    for r in wide.select([c for c in _SHAPE_TAGS if c in wide.columns]).unique().iter_rows(named=True):
        if r.get("stage") and r.get("model_family") and r.get("model_name"):
            keys |= set(required_parent_params(r["model_family"], r["stage"]))
            keys |= set(required_child_params(r["stage"], r["model_family"], r["model_name"],
                                              (r.get("corpus") or "multi_lang") != "multi_lang"))
    return keys


def completeness_rows(cur: Any) -> list[dict]:
    """HPO runs still missing a required tag or param per experiment, stage and key, and the keys
    marked unrecoverable (status "unrecoverable"), apart."""
    # pylint: disable=import-outside-toplevel,protected-access
    from src.tracking import db_migrate as dm
    from src.tracking import db_migrate_transforms as dt

    runs = dm._fetch_runs(cur, dm._get_experiments(cur))
    if runs.is_empty():
        return []
    scope = ("SELECT r.run_uuid FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id "
             f"WHERE e.name <> ALL({_sql_list(dm._NON_HPO_EXPERIMENTS)})")
    kv = {"run_id": pl.Utf8, "key": pl.Utf8, "value": pl.Utf8}
    tag_keys = dt._P_REQUIRED_TAGS | dt._C_REQUIRED_TAGS | set(_SHAPE_TAGS)
    try:
        tags = dm._spool_query(cur, f"SELECT run_uuid, key, value FROM tags WHERE key = ANY({_sql_list(tag_keys)}) "
                                    f"AND run_uuid IN ({scope})", kv, "health_tags")
        tags = tags.join(runs.lazy().select("run_id"), on="run_id", how="semi")
        wanted = _required_param_universe(tags)
        renamed = {**dt._C_PARAMS_RENAMING, **dt._P_PARAMS_RENAMING}
        keys = wanted | {old for old, new in renamed.items() if new in wanted}
        params = dm._spool_query(
            cur, f"SELECT run_uuid, key, value FROM params WHERE run_uuid IN ({scope}) AND (key = ANY({_sql_list(keys)}) "
                 f"OR (key LIKE '{like_suffix(dt._PROVENANCE_SUFFIX)}' AND value = '{dt._UNRECOVERABLE_PARAMS_SOURCE}'))",
            kv, "health_params", parts=4)
        empty = pl.LazyFrame(schema=kv)
        missing_tags = dt._enforce_required_tags(runs.lazy(), tags).collect(engine="streaming")
        missing_params = dt._missing_required_params(runs.lazy(), tags, params, empty, empty, empty).collect(
            engine="streaming")
        marked = dt._unrecoverable_marked_keys(params).collect(engine="streaming")
        where = _run_places(cur, tags.collect(engine="streaming"))
    finally:
        dm._close_spool()
    rows = []
    for frame, col, status in ((missing_tags, "missing_tags", "missing tag"),
                               (missing_params, "missing_params", "missing param")):
        if not frame.is_empty():
            rows += _counted(frame.explode(col).rename({col: "key"}).join(where, on="run_id", how="left"), status)
    if not marked.is_empty():
        rows += _counted(marked.join(where, on="run_id", how="left"), "unrecoverable")
    return rows


def _run_places(cur: Any, tags: pl.DataFrame) -> pl.DataFrame:
    """run_id -> experiment and stage, for grouping the checks' run lists."""
    exps = pl.DataFrame(
        fetch(cur, "SELECT r.run_uuid, e.name FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id"),
        schema={"run_id": pl.Utf8, "experiment": pl.Utf8}, orient="row",
    )
    stages = tags.filter(pl.col("key") == "stage").select("run_id", pl.col("value").alias("stage")).unique("run_id")
    return exps.join(stages, on="run_id", how="left")


def _counted(frame: pl.DataFrame, status: str) -> list[dict]:
    grouped = frame.group_by("experiment", "stage", "key").agg(pl.col("run_id").n_unique().alias("n"))
    return [row("completeness", r["key"], r["n"], experiment=r["experiment"], stage=r["stage"], status=status)
            for r in grouped.iter_rows(named=True)]


def compute_cost_rows(logged: Iterable[dict]) -> list[dict]:
    """compute_cost cell runs with and without every key their reader needs, from the rows as
    logged (compute_cost_bench.logged_rows_mlflow)."""
    # pylint: disable=import-outside-toplevel
    from src.evaluation.model_cost_bench import KIND_CELL, missing_cell_keys
    from src.schema.mlflow_naming import COMPUTE_COST_EXPERIMENT as EXP

    cells = [r for r in logged if r.get("kind", KIND_CELL) == KIND_CELL]
    missing: dict[str, int] = {}
    for r in cells:
        for k in missing_cell_keys(r):
            missing[k] = missing.get(k, 0) + 1
    return [row("reader_keys", "cell runs", len(cells), experiment=EXP, status="all"),
            row("reader_keys", "cell runs", sum(not missing_cell_keys(r) for r in cells), experiment=EXP,
                status="complete"),
            *(row("reader_keys", k, n, experiment=EXP, status="missing") for k, n in missing.items())]


def newest_pass_lines(log_path: Path) -> list[str]:
    """The lines of the newest db_migrate pass in the model log (from its last "Fetched:" line to
    the end), read backwards in chunks so the whole log is never loaded. [] without a pass."""
    if not log_path.exists():
        return []
    size = log_path.stat().st_size
    with log_path.open("rb") as fh:
        pos = size
        while pos > 0:
            pos = max(0, pos - _TAIL_CHUNK)
            fh.seek(pos)
            lines = fh.read(size - pos).decode("utf-8", errors="replace").splitlines()
            starts = [i for i, line in enumerate(lines) if _PASS_START.match(line)]
            if starts and (pos == 0 or starts[-1] > 0):
                return lines[starts[-1]:]
    return []


def migration_rows(lines: list[str]) -> tuple[dict, list[dict]]:
    """(pass meta, rows) of one pass: steps with a non-zero row count and old-params deletions."""
    if not lines:
        return {"log_pass_at": None, "dry_run": None}, []
    start = _PASS_START.match(lines[0])
    meta = {"log_pass_at": start.group(1) if start else None, "dry_run": any(_DRY_RUN in line for line in lines),
            "runs_fetched": int(start.group(2)) if start else None}
    steps: dict[str, int] = {}
    old = 0
    for line in lines:
        if m := _STEP_LINE.search(line):
            steps[m.group(1)] = steps.get(m.group(1), 0) + int(m.group(2))
        if o := _OLD_PARAMS.search(line):
            old += int(o.group(1))
    rows = [row("migration", step, n, status="rows") for step, n in sorted(steps.items()) if n]
    return meta, [*rows, row("migration", "old params", old, status="deleted")]
