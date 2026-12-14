"""Build-time precompute for the DB-backed eda/*.py WASM notebooks.

A `@mo.persistent_cache`d loader that is warm at `--execute` build time does not stay warm for a
viewer of the exported page (the export embeds only the rendered session, and the cache resolves
inside the browser's empty virtual filesystem), and psycopg2 has no WASM wheel. So the DB-backed
notebooks read static files staged here under eda/public/ (fetched via `mo.notebook_location()`)
and filter client-side. Run it with live DB access, before exporting, with .env loaded:

    python -m scripts.precompute_hpo_cache                       # production, every notebook
    python -m scripts.precompute_hpo_cache --only cost_report    # one notebook
    python -m scripts.precompute_hpo_cache --targets production docker_test

It probes the requested targets (production via .env, "docker_test" via the repo root's
.env.test), stages data only for the reachable ones and records that in manifest.json, which
eda/_data_source.py's render_data_source_picker reads to prune its options. The manifest lists
only the requested targets, because an export ships only what it names.

hpo_advisor.py and tfidf_hpo_advisor.py read `mlflow_trim/` (stage_mlflow_trim): a trimmed
copy of the MLflow tables themselves, which their browser branch passes to the same
load_trial_pair_raw call as their native branch (trial_frames.TrialTables), so the browser
sees every trial and the same numbers as a live session.

findings.py reads `findings/<target>/` (stage_findings): the phase-four results as small tables,
computed by src.evaluation.findings_phase4 from the eval runs and their predictions artifacts, and
the assistant's KPIs from the frozen agent test run (plus the threshold trade-off, from the
classifier probabilities logged under agent_eval, when that run exists).

worker_analysis.py reads one small table, `worker_analysis/<target>/phase_summary.parquet`
(stage_worker_analysis): the HPO phase summary, computed here from the same mirror, because
reading every phase (tf1 alone is about 130k trials) in a browser is too slow for an overview.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
from pathlib import Path

import polars as pl

from utils.paths import ROOT_DIR

OUT_ROOT = ROOT_DIR / "eda" / "public" / "precomputed"
MANIFEST_PATH = OUT_ROOT / "manifest.json"

# target name -> ITSM_ENV_FILE override (None = leave unset, i.e. .env's
# own default / whatever the caller's shell already exports).
TARGETS: dict[str, Path | None] = {
    "production": None,
    "docker_test": ROOT_DIR / ".env.test",
}


@contextlib.contextmanager
def _with_env_file(env_file: Path | None):
    """Swap ITSM_ENV_FILE for one target's staging pass; restore the prior value on exit."""
    prior = os.environ.get("ITSM_ENV_FILE")
    try:
        if env_file is not None:
            os.environ["ITSM_ENV_FILE"] = str(env_file)
        else:
            os.environ.pop("ITSM_ENV_FILE", None)
        yield
    finally:
        if prior is None:
            os.environ.pop("ITSM_ENV_FILE", None)
        else:
            os.environ["ITSM_ENV_FILE"] = prior


def probe_target(env_file: Path | None) -> bool:
    """SELECT 1 against whatever ITSM_ENV_FILE (or its absence) resolves to."""
    from src.tracking.mlflow_db import get_pg_connection

    with _with_env_file(env_file):
        try:
            conn = get_pg_connection()
            try:
                conn.cursor().execute("SELECT 1")
            finally:
                conn.close()
            return True
        except Exception as exc:
            print(f"  not reachable: {exc!r}")
            return False


# ── Trimmed MLflow mirror for hpo_advisor.py / tfidf_hpo_advisor.py ─────────────────────────
# Both advisors read src.tracking.trial_frames.TrialTables in the browser and run the same
# load_trial_pair_raw as natively, so a reviewer sees every trial (no sampling) and the same
# numbers as a live session. The mirror keeps only what that loader and the two notebooks
# read; see stage_mlflow_trim's docstring for the cuts.
TRIM_DIR = OUT_ROOT / "mlflow_trim"
# latest_metrics kept: the per-head/global target metrics (lang "all", macro), plus the
# training-control and cost metrics the notebooks read. Per-language and test metrics are cut.
_TRIM_LATEST_METRIC_SQL = (
    "(key ~ '^(f1|accuracy|recall)__[a-z0-9_]+__all__m$' "
    "OR key ~ '^train__' OR key ~ '^peak_vram' "
    # TF-IDF's per-trial fit time (mean over the CV folds): findings_cost's TF-IDF training hours
    "OR key ~ '^fit_seconds__[a-z0-9_]+__all__m$' "
    "OR key IN ('elapsed_seconds', 'param_count', 'loss__train_loss', 'loss__val_loss'))"
)
# Batch-level series are cut to about this many points per run: fewer for runs without the
# LR scheduler (only the loss trajectory reads them), more for scheduler runs, where the
# batch loss x batch LR view must still show warmup, cosine decay and plateau drops.
_TRIM_BATCH_POINTS = 100
_TRIM_SCHED_BATCH_POINTS = 500


def _copy_to_parquet(cur, query: str, schema: dict, out_path: Path) -> int:
    """Stream `query` through Postgres COPY into a CSV on disk, then to parquet with polars'
    streaming engine, so no table is ever held as Python rows (the export runs beside
    training). Same approach as db_migrate's spool reader."""
    import tempfile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as fh:
        cur.copy_expert(f"COPY ({query}) TO STDOUT WITH (FORMAT csv)", fh)
        csv_path = Path(fh.name)
    try:
        if csv_path.stat().st_size == 0:
            pl.DataFrame(schema=schema).write_parquet(out_path)
        else:
            pl.scan_csv(
                csv_path, has_header=False, new_columns=list(schema), schema_overrides=schema
            ).sink_parquet(out_path, compression="zstd")
    finally:
        csv_path.unlink()
    return pl.scan_parquet(out_path).select(pl.len()).collect().item()


def _partition_by_stage(exp_dir: Path, tfr) -> list[str]:
    """Split one experiment's five tables into <exp_dir>/<partition>/: one partition per stage
    (its trial runs, by their `stage` tag) and tfr.PARENTS_PARTITION (every parent run). A
    browser then reads only the stages it shows (TrialTables.from_dir(stages=...)). Returns the
    partitions written; the combined per-experiment files are removed."""
    tags = pl.read_parquet(exp_dir / "tags.parquet")
    parent_ids = tags.filter(pl.col("key") == "mlflow.parentRunId")["value"].unique()
    stage_of = tags.filter(pl.col("key") == "stage").select("run_uuid", pl.col("value").alias("partition"))
    part_of = (
        pl.read_parquet(exp_dir / "runs.parquet")
        .select("run_uuid")
        .join(stage_of, on="run_uuid", how="left")
        .with_columns(
            pl.when(pl.col("run_uuid").is_in(parent_ids.implode()))
            .then(pl.lit(tfr.PARENTS_PARTITION))
            .otherwise(pl.col("partition").fill_null("_unstaged"))
            .alias("partition")
        )
    )
    partitions = sorted(part_of["partition"].unique().to_list())
    for table in tfr._EXPERIMENT_TABLES:
        frame = pl.read_parquet(exp_dir / f"{table}.parquet").join(part_of, on="run_uuid", how="inner")
        for part in partitions:
            (exp_dir / part).mkdir(parents=True, exist_ok=True)
            frame.filter(pl.col("partition") == part).drop("partition").write_parquet(
                exp_dir / part / f"{table}.parquet", compression="zstd"
            )
        (exp_dir / f"{table}.parquet").unlink()
        del frame
    return partitions


def stage_mlflow_trim(target: str) -> bool:
    """Writes eda/public/precomputed/mlflow_trim/<target>/: experiments.parquet plus, per HPO
    experiment, runs/tags/params/latest_metrics/metrics.parquet (trial_frames.TrialTables).

    Cuts against the full store:
    - only the four HPO experiments, only active runs;
    - runs without artifact_uri, and the `mlflow.source.name` tag reduced to the colab/local
      marker device_label() reads, and no param whose value is an absolute path, so no local
      path ships;
    - only the tags the loader reads;
    - no backfill provenance (`{key}__source` params/tags: migration bookkeeping, not data);
    - latest_metrics limited to _TRIM_LATEST_METRIC_SQL;
    - metrics history: per-epoch train/val loss for every run; batch loss, batch LR and the
      per-epoch LR in full for LR-scheduler runs; batch loss of other runs downsampled to
      about _TRIM_BATCH_POINTS points.
    Every table is streamed one experiment at a time (_copy_to_parquet)."""
    import shutil

    from src.schema.cohort import LR_HISTORY_METRIC, LR_SCHED_ON, LR_SCHED_PARAM
    from src.tracking import trial_frames as tfr
    from src.tracking.db_migrate_transforms import _PROVENANCE_SUFFIX
    from src.tracking.mlflow_db import get_pg_connection
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY

    out_dir = TRIM_DIR / target
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    exp_names = sorted(set(EXPERIMENT_BY_FAMILY.values()))
    tag_keys = sorted({*tfr.CHILD_TAG_KEYS, *tfr.PARENT_TAG_KEYS})
    not_provenance = f"right(key, {len(_PROVENANCE_SUFFIX)}) <> '{_PROVENANCE_SUFFIX}'"
    marker = tfr.COLAB_SOURCE_MARKER

    def _sql_list(values) -> str:
        return ", ".join("'" + v.replace("'", "''") + "'" for v in values)

    index_rows: list[tuple[str, str]] = []
    conn = get_pg_connection()
    try:
        cur = conn.cursor()
        _copy_to_parquet(
            cur,
            f"SELECT experiment_id::text, name FROM experiments WHERE name IN ({_sql_list(exp_names)})",
            {"experiment_id": pl.Utf8, "name": pl.Utf8},
            out_dir / "experiments.parquet",
        )
        experiments = pl.read_parquet(out_dir / "experiments.parquet")
        for exp_id, exp_name in experiments.iter_rows():
            exp_dir = out_dir / exp_id
            active = (
                f"SELECT run_uuid FROM runs WHERE experiment_id = {int(exp_id)} "
                "AND lifecycle_stage = 'active'"
            )
            sched_on = (
                f"SELECT run_uuid FROM params WHERE key = '{LR_SCHED_PARAM}' "
                f"AND value = '{LR_SCHED_ON}' AND run_uuid IN ({active})"
            )
            loss_keys = _sql_list(
                ["loss__train_loss", "loss__val_loss", "loss__batch_train_loss", "loss__batch_lr", LR_HISTORY_METRIC]
            )
            sched_keys = _sql_list(["loss__batch_train_loss", "loss__batch_lr", LR_HISTORY_METRIC])
            queries = {
                "runs": (
                    "SELECT run_uuid, name, status, start_time, lifecycle_stage, experiment_id::text "
                    f"FROM runs WHERE experiment_id = {int(exp_id)} AND lifecycle_stage = 'active'",
                    tfr._RUNS_SCHEMA,
                ),
                "tags": (
                    "SELECT run_uuid, key, CASE WHEN key = 'mlflow.source.name' THEN "
                    f"(CASE WHEN position('{marker}' IN value) > 0 THEN '{marker}' ELSE 'local' END) "
                    f"ELSE value END FROM tags WHERE key IN ({_sql_list(tag_keys)}) "
                    f"AND {not_provenance} AND run_uuid IN ({active})",
                    tfr._RUN_KV_SCHEMA,
                ),
                "params": (
                    f"SELECT run_uuid, key, value FROM params WHERE {not_provenance} "
                    # an absolute path as a value (a local model folder) would ship with the export
                    f"AND value !~ '^(/|[A-Za-z]:)' AND run_uuid IN ({active})",
                    tfr._RUN_KV_SCHEMA,
                ),
                "latest_metrics": (
                    "SELECT run_uuid, key, CASE WHEN is_nan THEN NULL ELSE value END "
                    f"FROM latest_metrics WHERE {_TRIM_LATEST_METRIC_SQL} AND run_uuid IN ({active})",
                    tfr._LATEST_METRICS_SCHEMA,
                ),
                "metrics": (
                    "SELECT run_uuid, key, step, value FROM ("
                    " SELECT m.run_uuid, m.key, m.step,"
                    "  CASE WHEN m.is_nan THEN NULL ELSE m.value END AS value,"
                    "  row_number() OVER (PARTITION BY m.run_uuid, m.key ORDER BY m.step, m.timestamp) AS rn,"
                    "  count(*) OVER (PARTITION BY m.run_uuid, m.key) AS n,"
                    f"  m.run_uuid IN ({sched_on}) AS sched"
                    f" FROM metrics m WHERE m.key IN ({loss_keys}) AND m.run_uuid IN ({active})"
                    ") s WHERE key IN ('loss__train_loss', 'loss__val_loss')"
                    f" OR (sched AND key = '{LR_HISTORY_METRIC}')"
                    f" OR (sched AND key IN ({sched_keys})"
                    f"  AND (rn - 1) % GREATEST(n / {_TRIM_SCHED_BATCH_POINTS}, 1) = 0)"
                    " OR (NOT sched AND key = 'loss__batch_train_loss'"
                    f"  AND (rn - 1) % GREATEST(n / {_TRIM_BATCH_POINTS}, 1) = 0)",
                    tfr._METRICS_SCHEMA,
                ),
            }
            counts = {
                table: _copy_to_parquet(cur, query, schema, exp_dir / f"{table}.parquet")
                for table, (query, schema) in queries.items()
            }
            for table in ("tags", "params"):
                leaked = (
                    pl.scan_parquet(exp_dir / f"{table}.parquet")
                    .filter(pl.col("key").str.ends_with(_PROVENANCE_SUFFIX))
                    .select(pl.len())
                    .collect()
                    .item()
                )
                assert leaked == 0, f"{exp_name}/{table}: {leaked} provenance rows would ship"
            print(f"  [mlflow_trim/{target}] {exp_name}: " + ", ".join(f"{t} {n:,}" for t, n in counts.items()))
            index_rows += [(exp_id, p) for p in _partition_by_stage(exp_dir, tfr)]
    finally:
        conn.close()
    pl.DataFrame(index_rows, schema=["experiment_id", "partition"], orient="row").write_parquet(
        out_dir / "partitions.parquet"
    )
    size_mb = sum(p.stat().st_size for p in out_dir.rglob("*.parquet")) / 1e6
    print(f"  [mlflow_trim/{target}] {size_mb:.1f} MB under {out_dir}")
    return True


def stage_worker_analysis(target: str) -> bool:
    """worker_analysis.py's phase summary: one row per (stage, family, corpus, target), built
    by eda/_worker_analysis_helpers.stage_phase_summary from the trimmed mirror
    (stage_mlflow_trim, staged first), so the summary and the advisors read the same rows.
    One experiment and one stage pair (the stage plus its next phase) is read at a time,
    which keeps memory at one tf1-sized partition. Every trial counts: no sampling."""
    import sys

    from src.tracking import trial_frames as tfr
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY

    # eda/ helpers import their siblings by bare name (marimo runs them from eda/).
    sys.path.insert(0, str(ROOT_DIR / "eda"))
    from _worker_analysis_helpers import PHASE_ORDER, next_phase, stage_phase_summary

    out_dir = OUT_ROOT / "worker_analysis" / target
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for exp in sorted(set(EXPERIMENT_BY_FAMILY.values())):
        for stage in PHASE_ORDER:
            stages = [stage, *([next_phase(stage)] if next_phase(stage) else [])]
            tables = tfr.TrialTables.from_dir(TRIM_DIR / target, exp, stages)
            part = stage_phase_summary(tables, exp, stage)
            if not part.is_empty():
                parts.append(part)
            del tables, part
    summary = pl.concat(parts, how="vertical") if parts else pl.DataFrame()
    summary.write_parquet(out_dir / "phase_summary.parquet")
    print(f"  [worker_analysis/{target}] {summary.height} phase-summary rows")
    return not summary.is_empty()


# The to_wide() columns eda/cost_report.py's cost, VRAM and L3-fallback cells read (no run id:
# the page never reads one, and an export ships the file).
_COST_COLUMNS = (
    "model_family", "stage", "corpus", "source_name",
    "elapsed_seconds", "peak_vram_mb", "peak_vram_reserved_mb", "param_count",
)


def stage_cost_report(target: str) -> bool:
    """cost_report.py's four inputs, for its browser export (which has no DB, no
    checkpoints/ and no torch):

    - trials_wide.parquet: the notebook's own load_trial_pair_raw(...) -> to_wide() call over
      every family's experiment and every stage, sliced to `_COST_COLUMNS`;
    - vram_recipe.parquet: src.evaluation.model_peak_vram.recipe_peak_vram, the summary's peak VRAM
      (each family's carried recipe cell, with its device);
    - footprint.parquet: model_footprint.footprint_row for every model latency_bench's
      discover_models finds under checkpoints/ (the same rows the native footprint cell builds);
    - latency.parquet: the `python -m src.tracking.latency_bench` measurements logged onto the
      promoted phase-four runs (latency_bench.logged_rows); empty when none was logged. Latency
      is never measured here: it loads every model onto a device."""
    from src.config.model import ALL_CORPORA
    from src.schema.mlflow_naming import STAGES_INDEPENDENT, STAGES_SHARED, STAGES_TFIDF
    from src.tracking import latency_bench, model_footprint
    from src.tracking import trial_frames as tfr
    from src.tracking.mlflow_db import get_pg_connection
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY

    out_dir = OUT_ROOT / "cost_report" / target
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = list(STAGES_TFIDF) + list(STAGES_SHARED) + list(STAGES_INDEPENDENT)
    # Read from the trimmed mirror (stage_mlflow_trim, staged first), not the live DB: the
    # DB loader returns every latest metric and param of every run (hundreds of keys on
    # ~130k tf1 children), which ran out of memory beside training even one cell at a time.
    # The mirror holds every run with exactly the cost metrics, and only those are pivoted.
    # No sampling: cost totals (GPU hours) need every run.
    parts = []
    cost_metrics = [c for c in _COST_COLUMNS if c not in ("run_id", "model_family", "stage", "corpus", "source_name")]
    for exp in sorted(set(EXPERIMENT_BY_FAMILY.values())):
        tables = tfr.TrialTables.from_dir(TRIM_DIR / target, exp)
        for stage in stages:
            frames = tfr.load_trial_pair_raw(tables, exp, {"stage": stage})
            if frames.runs.is_empty():
                continue
            part = tfr.to_wide(
                tfr.TrialFrames(
                    runs=frames.runs,
                    metrics=frames.metrics.filter(pl.col("metric").is_in(cost_metrics)),
                    params=pl.DataFrame(),
                )
            )
            parts.append(part.select([c for c in _COST_COLUMNS if c in part.columns]))
            del frames, part
        del tables
    wide = pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()
    wide.write_parquet(out_dir / "trials_wide.parquet")
    print(f"  [cost_report/{target}] {wide.height} trial rows, columns {wide.columns}")

    from src.evaluation.model_peak_vram import recipe_peak_vram

    vram = recipe_peak_vram(get_pg_connection)
    vram.write_parquet(out_dir / "vram_recipe.parquet")
    print(f"  [cost_report/{target}] {vram.height} recipe peak-VRAM rows")

    def _stringify(row: dict) -> dict:
        # Paths relative to the repo root: an absolute one names the exporting machine's
        # home directory, and the browser export bakes this table into the page.
        def _rel(v: Path) -> str:
            try:
                return v.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
            except ValueError:
                return v.name

        return {k: (_rel(v) if isinstance(v, Path) else v) for k, v in row.items()}

    footprint = [_stringify(model_footprint.footprint_row(m)) for m in latency_bench.discover_models(ALL_CORPORA)]
    footprint_df = pl.DataFrame(footprint, infer_schema_length=None) if footprint else pl.DataFrame()
    footprint_df.write_parquet(out_dir / "footprint.parquet")
    print(f"  [cost_report/{target}] {footprint_df.height} materialised models")

    latency = latency_bench.logged_rows()
    latency_df = pl.DataFrame(latency, infer_schema_length=None) if latency else pl.DataFrame()
    latency_df.write_parquet(out_dir / "latency.parquet")
    print(f"  [cost_report/{target}] {latency_df.height} logged latency rows")
    return not wide.is_empty()


def stage_findings(
    target: str, allow_reduced: bool = False, cost_training: bool = True, language_mix: bool = False
) -> bool:
    """findings.py's tables: the phase-four results (cells, pairwise macro-F1 differences,
    ByT5 non-inferiority with its margin grid, McNemar per replicate), the shared TF-IDF arm
    against the per-target pipelines, the design probes on the validation trials
    (src.evaluation.findings_probes), the robustness and error
    breakdowns (raw against cleaned text, languages, per class), the assistant's KPIs and
    threshold trade-off, from src.evaluation.findings_phase4, and the cost table
    (src.evaluation.findings_cost). Reads the eval runs, the raw-text
    runs and their predictions artifacts, and the classifier probabilities logged under
    agent_eval; the bootstrap (10,000 rounds per interval) takes several CPU minutes per corpus."""
    from src.evaluation.findings_cost import stage_cost
    from src.evaluation.findings_assistant import stage_assistant
    from src.evaluation.findings_breakdowns import stage_breakdowns
    from src.evaluation.findings_phase4 import (
        stage_phase4,
        stage_phase4_settings,
        stage_shared_tfidf,
    )
    from src.evaluation.findings_probes import stage_design_probes

    out_dir = OUT_ROOT / "findings" / target
    counts = stage_phase4(out_dir, allow_reduced=allow_reduced)
    counts |= stage_phase4_settings(out_dir)
    counts |= stage_shared_tfidf(out_dir)
    counts |= stage_design_probes(out_dir)
    counts |= stage_breakdowns(out_dir, allow_reduced=allow_reduced, with_language_mix=language_mix)
    counts |= stage_assistant(out_dir)
    try:
        counts |= stage_cost(out_dir, trim_dir=TRIM_DIR / target, transformer_training=cost_training)
    except Exception as exc:  # noqa: BLE001 - the cost table is optional: section 7 then reads "pending"
        print(f"  [findings/{target}] cost table not staged: {exc!r}")
    print(f"  [findings/{target}] rows per table: {counts}")
    return counts.get("cells", 0) > 0


def stage_db_health(target: str) -> bool:
    """worker_admin.py's "Database health" section (local only): src.tracking.db_health's read-only
    snapshot of the store (sizes, runs by status, required-key completeness by db_migrate's own
    checks, reader keys of the non-HPO experiments, provenance markers, the newest migration pass
    of the model log) as db_health.parquet + db_health_source.json under db_health/<target>/,
    which no export bundle keeps.
    Aggregate SQL in one read-only transaction (one grouped pass over `metrics`, about three
    minutes on production, for the history and growth views); the two required-key inputs
    stream to db_migrate's disk spool."""
    from src.tracking.db_health import stage_db_health as _stage
    from src.tracking.mlflow_db import get_pg_connection
    from utils.paths import LOGS_DIR

    rows = _stage(OUT_ROOT / "db_health" / target, get_pg_connection, LOGS_DIR / "model_pipeline.log")
    print(f"  [db_health/{target}] {rows} snapshot rows")
    return rows > 0


def stage_inventory(target: str) -> bool:
    """The "What data exists" section's table (eda/_inventory_helpers.py), from
    src.tracking.db_health.stage_inventory: the active leaf runs in the database per experiment,
    stage, corpus, family and target, by outcome, and how many of them the trimmed mirror holds."""
    import sys

    from src.tracking.db_health import stage_inventory as _stage
    from src.tracking.mlflow_db import get_pg_connection

    sys.path.insert(0, str(ROOT_DIR / "eda"))
    from _inventory_helpers import EXPERIMENTS, INVENTORY_SCHEMA

    rows = _stage(OUT_ROOT / "inventory" / target, TRIM_DIR / target, get_pg_connection, EXPERIMENTS, INVENTORY_SCHEMA)
    print(f"  [inventory/{target}] {rows} rows")
    return rows > 0


def stage_lineage(target: str) -> bool:
    """worker_analysis.py's "how this led to the result" table (src.evaluation.hpo_lineage),
    from the trimmed mirror, the phase summary and the staged findings tables (all staged first)
    and the TF-IDF checkpoints phase four scored."""
    from src.evaluation.hpo_lineage import stage_result_lineage

    rows = stage_result_lineage(
        OUT_ROOT / "worker_analysis" / target, TRIM_DIR / target, OUT_ROOT / "findings" / target
    )
    print(f"  [lineage/{target}] {rows} rows")
    return rows > 0


STAGERS = {
    "mlflow_trim": stage_mlflow_trim,  # hpo_advisor + tfidf_hpo_advisor
    "worker_analysis": stage_worker_analysis,
    "inventory": stage_inventory,  # "What data exists" in the advisors and worker_analysis
    "db_health": stage_db_health,  # worker_admin's "Database health" section
    "cost_report": stage_cost_report,
    "findings": stage_findings,
    "lineage": stage_lineage,  # reads the findings tables, so after them
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage eda/public/precomputed/ for the WASM exports.")
    parser.add_argument(
        "--targets", nargs="+", choices=sorted(TARGETS), default=["production"],
        help="DB targets to stage and list in manifest.json (default: production, the one an export ships)",
    )
    parser.add_argument(
        "--only", nargs="+", choices=sorted(STAGERS), default=None,
        help="stage only these notebooks (default: all); the manifest keeps the other notebooks' entries",
    )
    parser.add_argument(
        "--allow-reduced", action="store_true",
        help="findings: leave out a seed copy whose predictions are not synced yet (with a warning) "
             "instead of failing, as the thesis tables' --allow-reduced does",
    )
    parser.add_argument(
        "--with-language-mix", action="store_true",
        help="findings: also stage the ticket language mix of ITSM_LANGUAGE_MIX, for a private presentation; "
             "the staged files ship with an export, so it is off by default",
    )
    parser.add_argument(
        "--cost-without-training", action="store_true",
        help="findings: stage the cost table without the transformers' training hours (left pending); "
             "their trial load is the largest of the stage, too much beside a training run",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Probe each target named by --targets (default production; TARGETS also holds
    docker_test) and run the stagers (all, or those named by --only) against the reachable
    ones, writing under eda/public/precomputed/ and its manifest.json ({target: {"reachable",
    "notebooks": {stager: staged}}}). The manifest lists only this run's targets; with --only,
    the per-notebook entries of earlier runs for those targets are kept."""
    args = _parse_args(argv)
    stagers = {name: fn for name, fn in STAGERS.items() if args.only is None or name in args.only}
    if "findings" in stagers and (args.allow_reduced or args.cost_without_training or args.with_language_mix):
        stagers["findings"] = functools.partial(
            stage_findings, allow_reduced=args.allow_reduced, cost_training=not args.cost_without_training,
            language_mix=args.with_language_mix,
        )
    # Only "reachable" (per target) prunes eda/_data_source.py's picker: a reachable target whose
    # notebook query returned no runs stays selectable. "notebooks" is for logging only; with
    # --only, earlier runs' entries for the same target are kept.
    previous: dict[str, dict] = {}
    if args.only is not None and MANIFEST_PATH.exists():
        previous = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest: dict[str, dict] = {}
    for target in args.targets:
        env_file = TARGETS[target]
        print(f"Probing {target}...")
        with _with_env_file(env_file):
            reachable = probe_target(env_file)
            notebooks = dict(previous.get(target, {}).get("notebooks", {}))
            if not reachable:
                print(f"  {target}: unreachable, skipping (won't appear in the exported picker)")
                notebooks.update({name: False for name in stagers})
                manifest[target] = {"reachable": False, "notebooks": notebooks}
                continue
            print(f"  {target}: reachable")
            for name, stager in stagers.items():
                print(f" staging {name}/{target}...")
                notebooks[name] = stager(target)
            manifest[target] = {"reachable": True, "notebooks": notebooks}

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
