"""Trial loaders over the MLflow Postgres store: the one entrance every HPO consumer
(src/evaluation, src/hpo, the eda/ notebooks' native branch, the precompute scripts) uses
to read finished child trials, plus the frame helpers built on their output.

- `load_trial_pair_raw` -> `TrialFrames(runs, metrics, params)` (long form), with the
  cohort gate (src/schema/cohort.py), optional expected-metric declaration and the
  required-param completeness flag.
- `to_wide` pivots TrialFrames back to one row per run; `train_loss_optimum_frame`
  derives a higher-is-better train-loss metric from the frames already loaded.
- `gpu_hours` / `device_label`: compute accounting by machine (Colab vs local).
- `load_loss_curves_raw` (step history from the `metrics` table) and
  `loss_curves_from_artifacts` (per-epoch train/val from each run's local
  `loss_curve.json`).

Import closure is polars + src.schema/src.config only (psycopg2 arrives through the
caller's `get_pg_connection`, src.hpo.hpo_param_contract is imported lazily), so a
Pyodide-exported notebook may import this module; only calling a loader needs the DB.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import polars as pl

from src.config.etl import CORPUS_SPECS
from src.schema.cohort import (
    FAILED_TRIAL_SUFFIX,
    LR_HISTORY_METRIC,
    LR_SCHED_ON,
    LR_SCHED_PARAM,
    LR_SCHED_PEAK_PARAM,
)
from src.schema.hpo_report import LR_PEAK_HISTORY_COLUMN, TrialFrames
from src.schema.mlflow_naming import AGG_MEAN, HEAD_GLOBAL, LANG_ALL, METRIC_BASES, metric_key

# Substring of `mlflow.source.name` that marks a run executed on Colab (it checks the repo
# out under /content/); the local box runs from its own checkout path.
COLAB_SOURCE_MARKER = "/content/"


def coalesce_str(primary: str, fallback: str, default: str) -> pl.Expr:
    """Expression: column `primary` unless null or "", else column `fallback`, else the
    literal `default` (all String columns)."""
    return (
        pl.when(pl.col(primary).is_null() | (pl.col(primary) == ""))
        .then(pl.col(fallback))
        .otherwise(pl.col(primary))
        .fill_null(default)
    )


def _as_list(value: str | Sequence[str]) -> list[str]:
    """Normalizes a singular-or-plural filter value: load_trial_pair_raw's callers
    pass either one stage/experiment or several, and this is the one place that
    distinction gets resolved instead of every caller wrapping a bare str itself."""
    return [value] if isinstance(value, str) else list(value)


# METRIC_BASES (f1/accuracy/recall) are the three metric bases src/model/training_loop.py logs
# per head (and, for transformer families, as a global mean) - see
# src/tracking/mlflow_logging.py's _M_MEAN_RE/_M_HEAD_RE, which rename exactly these three
# into the canonical `{base}__{head}__{lang}__{agg}` form. Only the lang="all",
# agg="m" (macro) slot is covered by the expected-metric declaration below,
# CorpusSpec has no per-corpus language list, so there's no source to declare an
# expected per-language set without guessing.
# tf-idf only logged f1 before the 2026-08-22 multi-metric-CV rewrite
# (src.model.tfidf_model.TFIDF_SCORING) - declaring accuracy/recall as expected for
# those runs would mark essentially every pre-rewrite trial as incomplete.
# Date-gated rather than permanently loosened: a tfidf run started on/after this
# date DOES produce all three, and no run is launched from the old scripts past
# it (this whole rewrite ships that day).
_TFIDF_MULTI_METRIC_CUTOFF_MS = 1787472000000  # 2026-08-23T00:00:00Z
_TFIDF_METRIC_BASES_LEGACY = ("f1",)


def _expected_metrics(
    model_family: str, corpus: str, corpus_specs: dict, head: str | None = None
) -> list[str]:
    """Every `{base}__{head}__all__m` key a (model_family, corpus) cell should
    produce: one per declared head for every family, plus a global mean for every
    family except tfidf (which trains one independent per-head pipeline and never
    logs a mean, see src.schema.mlflow_naming.resolve_target's docstring).

    `head`, when given, scopes the declaration to that ONE head instead of every
    head the corpus declares: the right scope for tfidf, which trains one
    independent pipeline per head and was never going to log another head's
    metric on this run. Without it (every transformer caller, which trains one
    joint model scoring every head at once), the full per-corpus head set is
    still declared. This is what makes _declare_expected_metrics readable for
    tfidf at all: scoping the corpus's whole head set onto a single-head run
    was flagging the OTHER heads it never touched as missing.
    """
    spec = corpus_specs.get(corpus)
    if spec is None:
        return []
    if model_family == "tfidf":
        slots = [head] if head else list(spec.head_names)
        bases = METRIC_BASES
    else:
        slots = ["global", *spec.head_names]
        bases = METRIC_BASES
    return [metric_key(base, h) for base in bases for h in slots]


def _declare_expected_metrics(runs: pl.DataFrame, metrics: pl.DataFrame) -> pl.DataFrame:
    """Left/full-joins observed metrics onto the full expected set per run's
    (model_family, corpus[, head]), so a head that never converged: sampled,
    trained, but never surfaced a score: shows up as an explicit missing row
    instead of silently vanishing. Confirmed against itsm_test_db this is a
    real, large gap (65-80% of FINISHED tfidf trials missing their own head's
    f1 metric for 3 of 6 heads), not a theoretical one, see the design plan
    this implements. That figure was itself partly an artifact of scoping every
    tfidf run against the WHOLE corpus head set rather than its own single head
    (fixed here, see `_expected_metrics`'s `head` parameter).

    tfidf cells are exploded to one expected-set per (cell, head, era) rather
    than one per cell: `head` scopes the declaration to the run's own head, and
    `era` (pre-/post- `_TFIDF_MULTI_METRIC_CUTOFF_MS`) picks
    `_TFIDF_METRIC_BASES_LEGACY` vs the full `METRIC_BASES`. Transformer cells
    keep the original one-per-(family, corpus) shape.
    """
    if "head" not in runs.columns or "start_time" not in runs.columns:
        cells = runs.select("model_family", "corpus").unique()
        cell_metrics = pl.DataFrame(
            [
                {"model_family": family, "corpus": corpus, "metric": metric}
                for family, corpus in cells.iter_rows()
                for metric in _expected_metrics(family, corpus, CORPUS_SPECS)
            ],
            schema={"model_family": pl.Utf8, "corpus": pl.Utf8, "metric": pl.Utf8},
        )
        if cell_metrics.is_empty():
            return metrics
        expected = (
            runs.select("run_id", "model_family", "corpus")
            .join(cell_metrics, on=["model_family", "corpus"], how="inner")
            .select("run_id", "metric")
        )
        return expected.join(metrics, on=["run_id", "metric"], how="full", coalesce=True).select(
            "run_id", "metric", "value"
        )

    is_legacy_tfidf = (pl.col("model_family") == "tfidf") & (
        pl.col("start_time").is_null() | (pl.col("start_time") < _TFIDF_MULTI_METRIC_CUTOFF_MS)
    )
    cell_keys = (
        runs.select("run_id", "model_family", "corpus", "head", "start_time")
        .with_columns(is_legacy_tfidf.alias("_legacy"))
        .unique(subset=["model_family", "corpus", "head", "_legacy"])
        .select("model_family", "corpus", "head", "_legacy")
    )
    cell_metrics = pl.DataFrame(
        [
            {
                "model_family": family,
                "corpus": corpus,
                "head": head,
                "_legacy": legacy,
                "metric": metric,
            }
            for family, corpus, head, legacy in cell_keys.iter_rows()
            for metric in _expected_metrics(
                family,
                corpus,
                CORPUS_SPECS,
                head=(head if family == "tfidf" else None),
            )
            if not legacy
            or family != "tfidf"
            or metric.split("__")[0] in _TFIDF_METRIC_BASES_LEGACY
        ],
        schema={
            "model_family": pl.Utf8,
            "corpus": pl.Utf8,
            "head": pl.Utf8,
            "_legacy": pl.Boolean,
            "metric": pl.Utf8,
        },
    )
    if cell_metrics.is_empty():
        return metrics
    expected = (
        runs.select("run_id", "model_family", "corpus", "head", "start_time")
        .with_columns(is_legacy_tfidf.alias("_legacy"))
        .join(cell_metrics, on=["model_family", "corpus", "head", "_legacy"], how="inner")
        .select("run_id", "metric")
    )
    return expected.join(metrics, on=["run_id", "metric"], how="full", coalesce=True).select(
        "run_id", "metric", "value"
    )


def _mark_params_complete(runs: pl.DataFrame, params: pl.DataFrame) -> pl.DataFrame:
    """Adds params_complete/params_missing to `runs`: did this run log every param
    its (stage, model_family, model_name, is_hierarchical) cell requires? Distinct
    from design_matrix's own complete-case drop: this is a coarse, per-run,
    load-time trust gate against the FULL required set for that cell; design_matrix's
    is a later, per-statistical-call gate against only the specific declared HP
    axes being fit right now. `required_params` is a plain
    `{(stage, model_family, model_name, is_hierarchical): frozenset[str]}` table the
    caller builds from src.hpo.hpo_param_contract.required_child_params: this module
    stays free of a torch-importing src.model.* import.
    """
    from src.hpo.hpo_param_contract import (
        required_child_params,  # lazy: keeps this module torch-free by default
    )

    logged = (
        params.filter(pl.col("value").is_not_null())
        .group_by("run_id")
        .agg(pl.col("param").unique().alias("logged_params"))
    )
    work = (
        runs.with_columns(
            (pl.col("corpus") != "multi_lang").cast(pl.Boolean).alias("is_hierarchical")
        )
        .join(logged, on="run_id", how="left")
        .with_columns(pl.col("logged_params").fill_null([]))
    )
    cell_cols = ["stage", "model_family", "model_name", "is_hierarchical"]
    cells = work.select(cell_cols).unique()
    required_lookup = pl.DataFrame(
        [
            {**row, "required_params": sorted(required_child_params(**row))}
            for row in cells.iter_rows(named=True)
        ],
        schema={**{c: work.schema[c] for c in cell_cols}, "required_params": pl.List(pl.Utf8)},
    )
    return (
        work.join(required_lookup, on=cell_cols, how="left")
        .with_columns(
            pl.col("required_params")
            .list.set_difference(pl.col("logged_params"))
            .list.sort()
            .alias("params_missing")
        )
        .with_columns((pl.col("params_missing").list.len() == 0).alias("params_complete"))
        .drop("logged_params", "required_params", "is_hierarchical")
    )


@contextmanager
def pg_cursor(get_pg_connection: Callable[[], Any]) -> Iterator[Any]:
    """Opens a connection and cursor and guarantees both are closed on the way out
    - the identical conn/cursor/try/finally boilerplate that used to be duplicated
    at every raw-SQL call site in this module (`_query_db`, the three DB-integrity
    audits, `load_loss_curves_raw`), collapsed into one context manager."""
    _conn = get_pg_connection()
    _cur = _conn.cursor()
    try:
        yield _cur
    finally:
        _cur.close()
        _conn.close()


_KV_SCHEMA = {"src": pl.Utf8, "run_id": pl.Utf8, "key": pl.Utf8, "value": pl.Utf8}


def _empty_lr_history() -> pl.DataFrame:
    return pl.DataFrame(schema={"run_id": pl.Utf8, LR_PEAK_HISTORY_COLUMN: pl.Float64})


@dataclass
class _RawTrialQuery:
    """The three round trips load_trial_pair_raw needs, bundled together purely to
    shrink _query_db's return value into named fields instead of a bare 4-tuple,
    same pattern as src/tracking/db_migrate.py's _MetricsDelta/_RunLifecycleUpdates.
    `meta` is empty when nothing matched a run, in which case `parents`/`mrows`/
    `prows` are empty too (no reason to run the dependent queries against no ids).
    `mrows`/`prows` are already the frames load_trial_pair_raw needs (run_id, key,
    value): nothing happens between the fetch and the frame, so building them here
    instead of handing back bare tuple lists saves load_trial_pair_raw a pointless
    tuple-list -> frame round trip of its own."""

    meta: pl.DataFrame
    parents: pl.DataFrame
    mrows: pl.DataFrame
    prows: pl.DataFrame
    # (run_id, lr_peak_history): max of the per-epoch `loss__lr` history, only for scheduler-on
    # trials that logged no `train__lr_sched_peak` param (the cohort gate's fourth round trip).
    lr_history: pl.DataFrame = field(default_factory=_empty_lr_history)


_RUNS_SCHEMA = {
    "run_uuid": pl.Utf8,
    "name": pl.Utf8,
    "status": pl.Utf8,
    "start_time": pl.Int64,
    "lifecycle_stage": pl.Utf8,
    "experiment_id": pl.Utf8,
}
_RUN_KV_SCHEMA = {"run_uuid": pl.Utf8, "key": pl.Utf8, "value": pl.Utf8}
_LATEST_METRICS_SCHEMA = {"run_uuid": pl.Utf8, "key": pl.Utf8, "value": pl.Float64}
_METRICS_SCHEMA = {"run_uuid": pl.Utf8, "key": pl.Utf8, "step": pl.Int64, "value": pl.Float64}
# Layout: <base>/experiments.parquet, <base>/partitions.parquet (experiment_id, partition) and
# one parquet per table under <base>/<experiment_id>/<partition>/. A partition is a stage (that
# stage's trial runs) or PARENTS_PARTITION (every parent run, which a child's corpus/model_name/
# sample_abs come from), so a reader loads only the stages it asks for.
PARENTS_PARTITION = "_parents"
_EXPERIMENT_TABLES = {
    "runs": _RUNS_SCHEMA,
    "tags": _RUN_KV_SCHEMA,
    "params": _RUN_KV_SCHEMA,
    "latest_metrics": _LATEST_METRICS_SCHEMA,
    "metrics": _METRICS_SCHEMA,
}


@dataclass
class TrialTables:
    """A trimmed, file-backed mirror of the MLflow tables `_query_db` reads, for a context with
    no database (a WASM-exported notebook). Same table and column names as Postgres, so
    `_query_tables` can apply the same filters `_query_db` applies in SQL, and
    `load_trial_pair_raw` returns the same frames from either source.

    What the mirror leaves out is decided by whoever writes it (scripts/precompute_hpo_cache.py):
    a reader gets whatever rows were exported. NaN metrics are stored as null `value`, the way
    `_query_db` already maps `is_nan`."""

    experiments: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema={"experiment_id": pl.Utf8, "name": pl.Utf8})
    )
    runs: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=_RUNS_SCHEMA))
    tags: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=_RUN_KV_SCHEMA))
    params: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=_RUN_KV_SCHEMA))
    latest_metrics: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=_LATEST_METRICS_SCHEMA)
    )
    # The step history (the largest table). None until history() first needs it: from_dir
    # only records where it lives, so a notebook that never draws a loss curve never reads it.
    metrics: pl.DataFrame | None = None
    _metrics_paths: list = field(default_factory=list, repr=False)

    def history(self) -> pl.DataFrame:
        """The `metrics` (step history) table, read on first use."""
        if self.metrics is None:
            parts = []
            for path in self._metrics_paths:
                try:
                    parts.append(pl.read_parquet(str(path)))
                except (FileNotFoundError, OSError):
                    continue
            self.metrics = (
                pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame(schema=_METRICS_SCHEMA)
            )
        return self.metrics

    @classmethod
    def from_dir(
        cls, base: Any, exp_names: str | Sequence[str], stages: str | Sequence[str] | None = None
    ) -> "TrialTables":
        """Reads only the named experiments, and with `stages` only those stages' partitions
        plus the parents: a browser then never parses the runs it was not asked about (tf1 is
        about 90% of the TF-IDF experiment). `base` is a Path locally or the
        `mo.notebook_location()` URLPath in a browser; `pl.read_parquet(str(...))` reads both."""
        experiments = pl.read_parquet(str(base / "experiments.parquet")).filter(
            pl.col("name").is_in(_as_list(exp_names))
        )
        index = pl.read_parquet(str(base / "partitions.parquet")).filter(
            pl.col("experiment_id").is_in(experiments["experiment_id"].to_list())
        )
        if stages is not None:
            index = index.filter(pl.col("partition").is_in([*_as_list(stages), PARENTS_PARTITION]))
        dirs = [base / exp_id / part for exp_id, part in index.select("experiment_id", "partition").iter_rows()]
        eager = {t: s for t, s in _EXPERIMENT_TABLES.items() if t != "metrics"}
        parts: dict[str, list[pl.DataFrame]] = {t: [] for t in eager}
        for d in dirs:
            for table, schema in eager.items():
                try:
                    parts[table].append(pl.read_parquet(str(d / f"{table}.parquet")))
                except (FileNotFoundError, OSError):
                    parts[table].append(pl.DataFrame(schema=schema))
        return cls(
            experiments=experiments,
            **{
                t: (pl.concat(parts[t], how="vertical_relaxed") if parts[t] else pl.DataFrame(schema=s))
                for t, s in eager.items()
            },
            _metrics_paths=[d / "metrics.parquet" for d in dirs],
        )


# Child tags every loader reads, plus any tag a caller filters on.
CHILD_TAG_KEYS = (
    "model_family",
    "stage",
    "corpus",
    "head",
    "model_name",
    "mlflow.parentRunId",
    # Which machine ran the trial. Colab executes from /content/, the local
    # box from the checkout path - see device_label(). Needed because
    # model__precision alone does NOT identify the GPU: fp32 runs exist on
    # both (Colab fp32+tf32, home fp32 without tf32).
    "mlflow.source.name",
)
# Parent tags and params the parent join reads.
PARENT_TAG_KEYS = ("corpus", "model_name")
PARENT_PARAM_KEYS = ("sample_abs",)


def _child_tag_keys(
    tag_filter_lists: dict[str, list[str]], extra_tags: Sequence[str] = ()
) -> list[str]:
    return list({*CHILD_TAG_KEYS, *tag_filter_lists.keys(), *extra_tags})


def _extra_tag_columns(extra_tags: Sequence[str]) -> list[str]:
    """The caller's extra child tags that are not already a `runs` column, in order, once."""
    return [k for k in dict.fromkeys(extra_tags) if k not in CHILD_TAG_KEYS]


def _extra_tag_select(n_extra: int) -> str:
    """The children query's select items for `n_extra` extra tags. Each key is bound as a
    parameter and aliased by position, so no tag key enters the SQL text."""
    return "".join(
        f",\n                   max(t.value) FILTER (WHERE t.key=%s) AS extra_{i}"
        for i in range(n_extra)
    )


def _query_db(
    get_pg_connection: Callable[[], Any],
    exp_names: list[str],
    tag_filter_lists: dict[str, list[str]],
    cohort_gate: bool = True,
    extra_tags: Sequence[str] = (),
) -> _RawTrialQuery:
    """Everything load_trial_pair_raw needs from Postgres, isolated here so that
    function reads as normalize inputs -> query -> shape -> enrich, without the SQL
    text and cursor lifecycle sitting in the middle of that story.

    Three round trips: children (meta), their parents' corpus/model_name/sample_abs,
    and children's metrics+params, see each query's own comment below for why each
    one is a single query rather than several. A fourth, conditional one reads the
    applied-LR history of LR-scheduler trials that did not log their peak.

    `cohort_gate` (default on) adds the hygiene predicates that decide what may be compared
    at all, see the children query. Off only for audits that must see everything.
    `extra_tags` become extra Utf8 columns of `meta`, named by tag key.
    """
    extra = _extra_tag_columns(extra_tags)
    tag_keys = _child_tag_keys(tag_filter_lists, extra)
    with pg_cursor(get_pg_connection) as _cur:
        # Children: only FINISHED, active-lifecycle, tag-matching runs - mid-sweep
        # (RUNNING) and FAILED/KILLED runs never reach the caller.
        _filter_cols = " ".join(
            f"AND max(t.value) FILTER (WHERE t.key='{k}') = ANY(%s)" for k in tag_filter_lists
        )
        # Cohort gate - what may be compared at all (src/schema/cohort.py). Two unambiguous
        # errors that the status/lifecycle filters above let through:
        #   * a child whose PARENT is no longer active (soft-deleted by db_migrate): it would load
        #     with sample_abs NULL and be pooled with sized trials, since the parent query below
        #     already drops inactive parents;
        #   * a `trial__NNN_FAILED` child: mlflow_logging logs it as a normally-finished run, so its
        #     status is FINISHED. (`right(...)` rather than LIKE: this string goes through
        #     psycopg2 parameter substitution, where a literal % must be doubled.)
        _gate_where = (
            f"AND right(lower(coalesce(r.name, '')), {len(FAILED_TRIAL_SUFFIX)}) <> '{FAILED_TRIAL_SUFFIX}'"
            if cohort_gate
            else ""
        )
        _gate_having = (
            "AND max(t.value) FILTER (WHERE t.key='mlflow.parentRunId') IN "
            "(SELECT p.run_uuid FROM runs p WHERE p.lifecycle_stage = 'active')"
            if cohort_gate
            else ""
        )
        _cur.execute(
            f"""
            SELECT r.run_uuid, r.name, r.status, r.start_time, r.artifact_uri,
                   max(t.value) FILTER (WHERE t.key='model_family')       AS model_family,
                   max(t.value) FILTER (WHERE t.key='stage')              AS stage,
                   max(t.value) FILTER (WHERE t.key='corpus')             AS corpus,
                   max(t.value) FILTER (WHERE t.key='head')               AS head,
                   max(t.value) FILTER (WHERE t.key='model_name')         AS model_name,
                   max(t.value) FILTER (WHERE t.key='mlflow.parentRunId') AS parent_run_id,
                   max(t.value) FILTER (WHERE t.key='mlflow.source.name')  AS source_name
                   {_extra_tag_select(len(extra))}
            FROM runs r
            JOIN experiments e ON e.experiment_id = r.experiment_id
            JOIN tags t        ON t.run_uuid = r.run_uuid
            WHERE e.name = ANY(%s) AND r.lifecycle_stage = 'active' AND r.status = 'FINISHED'
              AND t.key = ANY(%s)
              {_gate_where}
            GROUP BY r.run_uuid, r.name, r.status, r.start_time, r.artifact_uri
            HAVING max(t.value) FILTER (WHERE t.key='mlflow.parentRunId') IS NOT NULL
               {_gate_having}
               {_filter_cols}
            """,
            (*extra, exp_names, tag_keys, *tag_filter_lists.values()),
        )
        # Explicit dtypes for the same reason as `parents` below: head/model_name/
        # model_family/source_name are None on plenty of rows (e.g. head is only set
        # for per-head trials), and a long enough leading run of None for one of them
        # can lock polars' row-orient inference onto the wrong dtype before it hits a
        # real str value.
        _meta_schema = {
            "run_id": pl.Utf8,
            "run_name": pl.Utf8,
            "status": pl.Utf8,
            "start_time": pl.Int64,
            "artifact_uri": pl.Utf8,
            "model_family": pl.Utf8,
            "stage": pl.Utf8,
            "corpus": pl.Utf8,
            "head": pl.Utf8,
            "model_name": pl.Utf8,
            "parent_run_id": pl.Utf8,
            "source_name": pl.Utf8,
            **{k: pl.Utf8 for k in extra},
        }
        meta = pl.DataFrame(_cur.fetchall(), schema=_meta_schema, orient="row")
        if meta.is_empty():
            return _RawTrialQuery(
                meta,
                pl.DataFrame(),
                pl.DataFrame(schema=_KV_SCHEMA),
                pl.DataFrame(schema=_KV_SCHEMA),
            )

        _child_ids = meta["run_id"].to_list()
        _parent_ids = meta["parent_run_id"].drop_nulls().unique().to_list()

        # Parent corpus/model_name (tags) and sample_abs (params) in one round trip:
        # both are keyed on the same _parent_ids and both need lifecycle_stage='active'
        # (a soft-deleted parent's values must never leak onto an active child), so one
        # query LEFT JOINing runs to both tags and params - each pre-filtered to just
        # the keys needed in its own ON clause, so the tags x params cross product is
        # at most 2x1 rows per parent before the FILTER aggregates collapse it back.
        #
        # sample_abs is architecturally parent-only (src/hpo/transformer_stage_base.py's
        # _make_parent_run logs it once, on the parent, and nowhere else) - a
        # same-named param on the child (params frame below) is historical junk on
        # unmigrated data (see src/tracking/db_migrate.py's _drop_child_sample_abs) and must
        # never be read as the trial's real sample size. This is the trustworthy source.
        _cur.execute(
            """
            SELECT r.run_uuid,
                   max(t.value) FILTER (WHERE t.key='corpus')     AS corpus_p,
                   max(t.value) FILTER (WHERE t.key='model_name') AS model_name_p,
                   max(p.value) FILTER (WHERE p.key='sample_abs') AS sample_abs
            FROM runs r
            LEFT JOIN tags t   ON t.run_uuid = r.run_uuid AND t.key IN ('corpus', 'model_name')
            LEFT JOIN params p ON p.run_uuid = r.run_uuid AND p.key = 'sample_abs'
            WHERE r.run_uuid = ANY(%s) AND r.lifecycle_stage = 'active'
            GROUP BY r.run_uuid
            """,
            (_parent_ids,),
        )
        # Explicit dtypes, not just column names: sample_abs is None on any parent that
        # never logged it (common - plenty of sh2+ parents have no sample_abs param),
        # and a long enough leading run of None rows locks polars' row-orient inference
        # onto a null-ish dtype for that column, which then raises the first time it
        # hits a real str value further down. All four columns are Postgres text here,
        # so Utf8 for every one sidesteps the inference entirely rather than depending
        # on row order/length. Confirmed against live data: sh2/multi_lang/xlmr parents
        # mix ('str','str','str','NoneType') and ('str','str','str','str') row shapes.
        parents = pl.DataFrame(
            _cur.fetchall(),
            schema={
                "parent_run_id": pl.Utf8,
                "corpus_p": pl.Utf8,
                "model_name_p": pl.Utf8,
                "sample_abs": pl.Utf8,
            },
            orient="row",
        )

        # Child metrics and params in one round trip too, via UNION ALL with a source
        # discriminator - both are keyed on the same _child_ids. latest_metrics.value
        # is numeric and params.value is text, so the metric side casts to text to
        # match (load_trial_pair_raw casts it back to Float64, same as the metrics
        # table's native type).
        _cur.execute(
            """
            SELECT 'm' AS src, run_uuid, key,
                   (CASE WHEN is_nan THEN NULL ELSE value END)::text AS value
            FROM latest_metrics WHERE run_uuid = ANY(%s)
            UNION ALL
            SELECT 'p' AS src, run_uuid, key, value
            FROM params WHERE run_uuid = ANY(%s)
            """,
            (_child_ids, _child_ids),
        )
        _kv_rows = _cur.fetchall()
        _kv = (
            pl.DataFrame(_kv_rows, schema=list(_KV_SCHEMA), orient="row")
            if _kv_rows
            else pl.DataFrame(schema=_KV_SCHEMA)
        )
        _parts = _kv.partition_by("src", as_dict=True)
        mrows = _parts.get(("m",), pl.DataFrame(schema=_KV_SCHEMA)).drop("src")
        prows = _parts.get(("p",), pl.DataFrame(schema=_KV_SCHEMA)).drop("src")

        # Fourth round trip, only when needed: LR-scheduler trials with no logged peak param.
        # `latest_metrics` holds only the LAST `loss__lr` (post-decay), so the applied peak has to
        # come from the history table (`metrics`) - the same read the scheduler-LR
        # evidence (src/config/model.py LR_SCHED_PEAK_EVIDENCE) was derived from.
        # Skipped entirely for a cell with no such trial (every sh1/sh2/tf* cell).
        lr_history = _empty_lr_history()
        if cohort_gate and not prows.is_empty():
            _on = set(
                prows.filter((pl.col("key") == LR_SCHED_PARAM) & (pl.col("value") == LR_SCHED_ON))[
                    "run_id"
                ]
            )
            _peaked = set(prows.filter(pl.col("key") == LR_SCHED_PEAK_PARAM)["run_id"])
            _need = sorted(_on - _peaked)
            if _need:
                _cur.execute(
                    """
                    SELECT run_uuid, max(value) AS lr_peak_history
                    FROM metrics
                    WHERE key = %s AND run_uuid = ANY(%s) AND NOT is_nan
                    GROUP BY run_uuid
                    """,
                    (LR_HISTORY_METRIC, _need),
                )
                lr_history = pl.DataFrame(
                    _cur.fetchall(), schema=_empty_lr_history().schema, orient="row"
                )
        return _RawTrialQuery(meta, parents, mrows, prows, lr_history)


def _pivot_kv(kv: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
    """(run_uuid, key, value) -> one row per run_uuid with one column per key, taking the max
    on duplicates like `_query_db`'s `max(...) FILTER (WHERE key=...)`; keys a run lacks are
    null columns, so every key is present even when no run has it."""
    if kv.is_empty():
        wide = pl.DataFrame(schema={"run_uuid": pl.Utf8})
    else:
        wide = kv.group_by("run_uuid", "key").agg(pl.col("value").max()).pivot(
            index="run_uuid", on="key", values="value"
        )
    missing = [k for k in keys if k not in wide.columns]
    return wide.with_columns([pl.lit(None, dtype=pl.Utf8).alias(k) for k in missing])


def _query_tables(
    tables: TrialTables,
    exp_names: list[str],
    tag_filter_lists: dict[str, list[str]],
    cohort_gate: bool = True,
    extra_tags: Sequence[str] = (),
) -> _RawTrialQuery:
    """`_query_db` over a `TrialTables` mirror instead of Postgres: the same selection,
    expressed in polars, returning the same `_RawTrialQuery` shapes. Keep the two in step;
    tests/src/tracking/test_trial_frames.py checks they agree."""
    extra = _extra_tag_columns(extra_tags)
    tag_keys = _child_tag_keys(tag_filter_lists, extra)
    exp_ids = tables.experiments.filter(pl.col("name").is_in(exp_names))["experiment_id"]
    runs = tables.runs.filter(
        pl.col("experiment_id").is_in(exp_ids.to_list())
        & (pl.col("lifecycle_stage") == "active")
        & (pl.col("status") == "FINISHED")
    )
    if cohort_gate:
        runs = runs.filter(
            ~pl.col("name").fill_null("").str.to_lowercase().str.ends_with(FAILED_TRIAL_SUFFIX)
        )
    tags = tables.tags.filter(
        pl.col("run_uuid").is_in(runs["run_uuid"].to_list()) & pl.col("key").is_in(tag_keys)
    )
    # Inner join: like the SQL's JOIN tags, a run with none of the tag keys never appears.
    meta = runs.join(_pivot_kv(tags, tag_keys), on="run_uuid", how="inner").filter(
        pl.col("mlflow.parentRunId").is_not_null()
    )
    if cohort_gate:
        active = tables.runs.filter(pl.col("lifecycle_stage") == "active")["run_uuid"]
        meta = meta.filter(pl.col("mlflow.parentRunId").is_in(active.to_list()))
    for key, values in tag_filter_lists.items():
        meta = meta.filter(pl.col(key).is_in(values))
    meta = meta.select(
        pl.col("run_uuid").alias("run_id"),
        pl.col("name").alias("run_name"),
        "status",
        "start_time",
        pl.lit(None, dtype=pl.Utf8).alias("artifact_uri"),  # not exported: holds local paths
        "model_family",
        "stage",
        "corpus",
        "head",
        "model_name",
        pl.col("mlflow.parentRunId").alias("parent_run_id"),
        pl.col("mlflow.source.name").alias("source_name"),
        *[pl.col(k).cast(pl.Utf8) for k in extra],
    )
    if meta.is_empty():
        return _RawTrialQuery(
            meta, pl.DataFrame(), pl.DataFrame(schema=_KV_SCHEMA), pl.DataFrame(schema=_KV_SCHEMA)
        )

    child_ids = meta["run_id"].to_list()
    parent_ids = meta["parent_run_id"].drop_nulls().unique().to_list()
    parent_runs = tables.runs.filter(
        pl.col("run_uuid").is_in(parent_ids) & (pl.col("lifecycle_stage") == "active")
    ).select("run_uuid")
    parent_tags = _pivot_kv(
        tables.tags.filter(
            pl.col("run_uuid").is_in(parent_ids) & pl.col("key").is_in(PARENT_TAG_KEYS)
        ),
        PARENT_TAG_KEYS,
    )
    parent_params = _pivot_kv(
        tables.params.filter(
            pl.col("run_uuid").is_in(parent_ids) & pl.col("key").is_in(PARENT_PARAM_KEYS)
        ),
        PARENT_PARAM_KEYS,
    )
    parents = (
        parent_runs.join(parent_tags, on="run_uuid", how="left")
        .join(parent_params, on="run_uuid", how="left")
        .select(
            pl.col("run_uuid").alias("parent_run_id"),
            pl.col("corpus").alias("corpus_p"),
            pl.col("model_name").alias("model_name_p"),
            "sample_abs",
        )
    )

    # Float64 already; load_trial_pair_raw's cast to Float64 is then a no-op (the SQL path
    # needs it because the UNION with params returns text).
    mrows = tables.latest_metrics.filter(pl.col("run_uuid").is_in(child_ids)).select(
        pl.col("run_uuid").alias("run_id"), "key", "value"
    )
    prows = tables.params.filter(pl.col("run_uuid").is_in(child_ids)).select(
        pl.col("run_uuid").alias("run_id"), "key", "value"
    )

    lr_history = _empty_lr_history()
    if cohort_gate and not prows.is_empty():
        on = set(
            prows.filter((pl.col("key") == LR_SCHED_PARAM) & (pl.col("value") == LR_SCHED_ON))[
                "run_id"
            ]
        )
        need = sorted(on - set(prows.filter(pl.col("key") == LR_SCHED_PEAK_PARAM)["run_id"]))
        if need:
            lr_history = (
                tables.history().filter(
                    (pl.col("key") == LR_HISTORY_METRIC)
                    & pl.col("run_uuid").is_in(need)
                    & pl.col("value").is_not_null()
                )
                .group_by("run_uuid")
                .agg(pl.col("value").max().alias(LR_PEAK_HISTORY_COLUMN))
                .rename({"run_uuid": "run_id"})
            )
    return _RawTrialQuery(meta, parents, mrows, prows, lr_history)


def load_trial_pair_raw(
    source: Callable[[], Any] | TrialTables,
    exp_name: str | Sequence[str],
    tag_filters: dict[str, str | Sequence[str]],
    verify_params: bool = False,
    verify_metrics: bool = False,
    cohort_gate: bool = True,
    extra_tags: Sequence[str] = (),
) -> TrialFrames:
    """The singular entrance to the runs table: every eda/marimo notebook's first
    call. One (or several, via list values) experiments' worth of FINISHED,
    active-lifecycle child trial runs, split into TrialFrames(runs, metrics, params).

    `cohort_gate` (default on) keeps out children of a soft-deleted parent and
    `trial__NNN_FAILED` children, and adds a `lr_peak_history` column to `runs` for
    LR-scheduler trials that logged no peak param (`src/schema/cohort.py`). Pass False to
    see every FINISHED child, e.g. when auditing exactly those rows.
    `tag_filters` is e.g. {"stage": ["sh1", "sh2"], "model_family": "mbert"}: a
    plain str or a list works for both `exp_name` and every tag_filters value; every
    key/value pair must match via the same `max(...) FILTER (WHERE key=...) = ANY(...)`
    shape regardless of how many values or tags are given, all resolved by _query_db
    in two round trips rather than a caller-side loop-and-concat.

    `extra_tags` names further child tags to return as Utf8 `runs` columns (e.g. the
    device_name tag), read in the same round trip instead of a side query.

    `source` is the DB connection factory, or a `TrialTables` mirror where there is no DB
    (a WASM-exported notebook); both give the same frames for the rows the mirror holds.
    """
    exp_names = _as_list(exp_name)
    tag_filter_lists = {k: _as_list(v) for k, v in tag_filters.items()}

    if isinstance(source, TrialTables):
        raw = _query_tables(source, exp_names, tag_filter_lists, cohort_gate, extra_tags)
    else:
        raw = _query_db(source, exp_names, tag_filter_lists, cohort_gate, extra_tags)
    if raw.meta.is_empty():
        return TrialFrames(pl.DataFrame(), pl.DataFrame(), pl.DataFrame())

    runs = raw.meta
    if cohort_gate:
        runs = runs.join(raw.lr_history, on="run_id", how="left")
    if not raw.parents.is_empty():
        runs = runs.join(raw.parents, on="parent_run_id", how="left")
    else:
        runs = runs.with_columns(
            corpus_p=pl.lit(None, dtype=pl.Utf8),
            model_name_p=pl.lit(None, dtype=pl.Utf8),
            sample_abs=pl.lit(None, dtype=pl.Utf8),
        )

    runs = (
        runs.with_columns(
            coalesce_str("corpus_p", "corpus", "unknown").alias("corpus"),
            coalesce_str("model_name", "model_name_p", "").alias("model_name"),
            pl.col("run_name").fill_null(""),
            pl.col("sample_abs").cast(pl.Float64, strict=False),
        )
        .drop(["corpus_p", "model_name_p"])
        # run_id breaks start_time ties, so trial_order does not depend on the source's row order
        .sort(["start_time", "run_id"])
        .with_columns(pl.int_range(pl.len()).over("parent_run_id").alias("trial_order"))
    )

    metrics = raw.mrows.rename({"key": "metric"}).with_columns(pl.col("value").cast(pl.Float64))
    if verify_metrics:
        metrics = _declare_expected_metrics(runs, metrics)

    # Params stay Utf8 (MLflow's native storage type) rather than blanket-cast to
    # Float64 the way the old wide frame's every-string-column pass did - that cast
    # ran per WIDE COLUMN, so a categorical param's values never collided with a
    # numeric one's. One long `value` column mixing both kinds can't reuse that
    # trick without risking a categorical param that happens to look numeric-ish
    # (e.g. a "0"/"1" flag) silently losing its categorical meaning. Callers that
    # need a specific param as numeric (design_matrix already does, driven by
    # param_kind) cast that one column explicitly after pivoting it out.
    params = raw.prows.rename({"key": "param"})

    if verify_params:
        runs = _mark_params_complete(runs, params)

    return TrialFrames(runs=runs, metrics=metrics, params=params)


def to_wide(frames: TrialFrames) -> pl.DataFrame:
    """The wide shape: one row per run, the `runs` columns plus one Float64 column per
    metric key and one `param_<stored name>` column per param, for callers that want one
    frame. A param column is cast to Float64 as soon as one value parses as a number
    (values that do not parse become null), else it stays Utf8. Explicit
    NaN-declared metric rows (from load_trial_pair_raw's corpus_specs) collapse back
    into an ordinary null cell here, same as any other missing value in wide form.
    """
    df = frames.runs
    if not frames.metrics.is_empty():
        df = df.join(
            frames.metrics.pivot(index="run_id", on="metric", values="value"),
            on="run_id",
            how="left",
        )
    if not frames.params.is_empty():
        pwide = frames.params.with_columns(("param_" + pl.col("param")).alias("param")).pivot(
            index="run_id", on="param", values="value"
        )
        casts = {}
        for c in pwide.columns:
            if c == "run_id" or pwide[c].dtype != pl.Utf8:
                continue
            cast = pwide[c].cast(pl.Float64, strict=False)
            if cast.null_count() < len(pwide):
                casts[c] = cast
        if casts:
            pwide = pwide.with_columns(**casts)
        df = df.join(pwide, on="run_id", how="left")
    return df


def train_loss_optimum_frame(frames: TrialFrames) -> pl.DataFrame:
    """A `train_loss__global__all__m`-shaped metric frame derived from the
    `loss__train_loss` step-metric `frames.metrics` already carries: MLflow's
    `latest_metrics` table (which `_query_db` reads unfiltered) keeps only the
    highest-step row per key, so this is already each trial's LAST-epoch
    train_loss with zero new queries. Sign-negated (`gp_optimum`/`Reporter`
    both assume higher-is-better; loss is lower-is-better) so the result can be
    `pl.concat`-ed straight onto a copy of `frames.metrics` and consumed exactly
    like any other metric: sh2 sweeps `learning_rate` to find a train_loss
    sweet spot, and nothing today models that relationship (only the per-run
    table row).

    Does not mutate `frames.metrics`; the caller concats a copy. Does not
    itself report missing coverage: older trials predating this logging line
    have no `loss__train_loss` row at all, and how many that is is the call
    site's to compare against its own expected trial count and surface (e.g.
    via `mo.callout`), not this frame-shaping helper's.
    """
    if frames.metrics.is_empty():
        return frames.metrics
    loss = frames.metrics.filter(pl.col("metric") == "loss__train_loss")
    if loss.is_empty():
        return loss
    # Formatted by hand, not via metric_key: "train_loss" is not a logged MetricKey base
    # (MetricKey rejects it), only this in-memory derived objective uses the shape.
    return loss.with_columns(
        pl.lit(f"train_loss__{HEAD_GLOBAL}__{LANG_ALL}__{AGG_MEAN}").alias("metric"),
        (-pl.col("value")).alias("value"),
    )


def device_label(source_name: str | None) -> str:
    """Which machine ran a trial, from its mlflow.source.name path.

    Colab checks out to /content/; the local box runs from the repo path. This
    is the RELIABLE signal: model__precision is not: fp32 appears on both
    (Colab fp32+tf32=True and the home card's fp32+tf32=False), so grouping by
    precision alone silently files Colab fp32 runs under the home GPU.
    tf32=True does imply Ampere+, but it is an opt-in CLI flag, so a Colab run
    launched without --tf32 would be misattributed too.
    """
    if not source_name:
        return "unknown"
    return "colab" if COLAB_SOURCE_MARKER in source_name else "local"


def gpu_hours(df: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    """Sum elapsed_seconds into GPU-hours, grouped by device (+ optional extra keys).

    Adds `device` from source_name and a `numerics` label (precision/tf32) so the
    two are visibly distinct: `device` says WHICH GPU, `numerics` says what it was
    told to compute in. Returns an empty frame when the selection has no timing
    data (elapsed_seconds is a metric, so failed trials simply have none).

    `df` is a wide trial frame (`to_wide`): it needs elapsed_seconds (s) and uses
    source_name, param_model__precision and param_model__tf32 when present; `by` adds
    further grouping columns of `df`.
    """
    if df.is_empty() or "elapsed_seconds" not in df.columns:
        return pl.DataFrame()

    _prec = "param_model__precision"
    _tf32 = "param_model__tf32"
    # source_name is absent on frames served from a marimo persistent_cache
    # written before it was added to load_trial_pair_raw - degrade to "unknown"
    # rather than raising, since the cache key does not track this module.
    _dev = (
        pl.col("source_name").map_elements(device_label, return_dtype=pl.Utf8)
        if "source_name" in df.columns
        else pl.lit("unknown (stale cache — clear eda/__marimo__/cache/)")
    )
    _out = df.with_columns(
        _dev.alias("device"),
        (
            pl.col(_prec).cast(pl.Utf8).fill_null("?")
            + pl.when(pl.col(_tf32).cast(pl.Utf8).str.to_lowercase() == "true")
            .then(pl.lit("+tf32"))
            .otherwise(pl.lit(""))
            if _prec in df.columns and _tf32 in df.columns
            else pl.lit("?")
        ).alias("numerics"),
    )
    _keys = ["device", "numerics", *(by or [])]
    return (
        _out.filter(pl.col("elapsed_seconds").is_not_null())
        .group_by(_keys)
        .agg(
            pl.len().alias("n_trials"),
            (pl.col("elapsed_seconds").sum() / 3600).round(1).alias("gpu_hours"),
            pl.col("elapsed_seconds").median().round(0).alias("median_sec"),
        )
        .sort("gpu_hours", descending=True)
    )


def load_loss_curves_raw(
    source: Callable[[], Any] | TrialTables,
    run_ids: list[str],
    keys: Sequence[str] | None = None,
    max_points: int | None = None,
) -> pl.DataFrame:
    """Loss history (not just the final value) for a set of run ids: queries the
    `metrics` table directly, since `latest_metrics` only keeps the last point. Only
    ever populated for torch-trained trials (shared/independent); TF-IDF's sklearn
    RandomizedSearchCV path has no epochs, so this returns empty for it. `source` is the DB
    connection factory or a `TrialTables` mirror, like `load_trial_pair_raw`'s.

    `keys` limits the result to those `loss__*` series (default: every one). `max_points`
    thins each (run, key) series to about that many evenly spaced steps, first step always
    kept; batch-level series run to thousands of steps per run, which for a whole stage is
    millions of rows. The DB thins in SQL, so the full history is never fetched.
    """
    if not run_ids:
        return pl.DataFrame()
    if isinstance(source, TrialTables):
        out = source.history().filter(
            pl.col("run_uuid").is_in(run_ids)
            & (pl.col("key").is_in(list(keys)) if keys else pl.col("key").str.starts_with("loss__"))
        ).rename({"run_uuid": "run_id"})
        if out.is_empty():
            return pl.DataFrame()
        out = out.sort(["run_id", "key", "step"])
        if max_points:
            out = (
                out.with_columns(
                    pl.int_range(pl.len()).over("run_id", "key").alias("_rn"),
                    pl.len().over("run_id", "key").alias("_n"),
                )
                .filter(pl.col("_rn") % (pl.col("_n") // max_points).clip(lower_bound=1) == 0)
                .drop("_rn", "_n")
            )
        return out
    key_sql = "key = ANY(%s)" if keys else "key LIKE 'loss\\_\\_%%' ESCAPE '\\'"
    params: list[Any] = [run_ids] + ([list(keys)] if keys else [])
    if max_points:
        query = (
            "SELECT run_uuid, key, step, value FROM ("
            " SELECT run_uuid, key, step, value,"
            "  row_number() OVER (PARTITION BY run_uuid, key ORDER BY step, timestamp) AS rn,"
            "  count(*) OVER (PARTITION BY run_uuid, key) AS n"
            f" FROM metrics WHERE run_uuid = ANY(%s) AND {key_sql}"
            ") s WHERE (rn - 1) %% GREATEST(n / %s, 1) = 0"  # %% = modulo under psycopg2
        )
        params.append(int(max_points))
    else:
        query = f"SELECT run_uuid, key, step, value FROM metrics WHERE run_uuid = ANY(%s) AND {key_sql}"
    with pg_cursor(source) as _cur:
        _cur.execute(query, tuple(params))
        _rows = _cur.fetchall()
    if not _rows:
        return pl.DataFrame()
    return pl.DataFrame(_rows, schema=["run_id", "key", "step", "value"], orient="row").sort(
        ["run_id", "key", "step"]
    )


def loss_curves_from_artifacts(df_trials: pl.DataFrame) -> pl.DataFrame:
    """Per-epoch train/val loss read from each run's `loss_curve.json` on disk.

    Distinct from `load_loss_curves_raw` above, which reads the step-indexed `metrics`
    table over Postgres. Both exist because they carry different things: the artifact holds
    the paired train/val series this health check needs, while the metrics table holds
    whatever was logged per step including the batch-level curve. This one is local-disk
    only and silently skips runs whose artifacts are not on this machine: Colab runs, for
    instance, which is why every caller must handle an empty or partial frame.

    `df_trials` is a runs frame (TrialFrames.runs or `to_wide`) with run_id, stage,
    model_family and artifact_uri. Returns columns: run_id, stage, model_family, epoch
    (Int64), train_loss, val_loss (Float64).
    """
    empty = pl.DataFrame(
        schema={
            "run_id": pl.Utf8,
            "stage": pl.Utf8,
            "model_family": pl.Utf8,
            "epoch": pl.Int64,
            "train_loss": pl.Float64,
            "val_loss": pl.Float64,
        }
    )
    if df_trials is None or df_trials.is_empty() or "artifact_uri" not in df_trials.columns:
        return empty

    cols = [
        c for c in ("run_id", "stage", "model_family", "artifact_uri") if c in df_trials.columns
    ]
    rows: list[dict[str, Any]] = []
    for row in df_trials.select(cols).iter_rows(named=True):
        uri = row.get("artifact_uri")
        if not uri:
            continue
        try:
            with open(uri.removeprefix("file://") + "/loss_curve.json", encoding="utf-8") as handle:
                curve = json.load(handle)
        except (OSError, ValueError):
            continue  # not on this machine, or unreadable - expected for remote runs
        for entry in curve:
            rows.append(
                {
                    "run_id": row.get("run_id"),
                    "stage": row.get("stage"),
                    "model_family": row.get("model_family"),
                    "epoch": int(entry["epoch"]),
                    "train_loss": float(entry.get("train_loss", float("nan"))),
                    "val_loss": float(entry.get("val_loss", float("nan"))),
                }
            )
    return pl.DataFrame(rows) if rows else empty
