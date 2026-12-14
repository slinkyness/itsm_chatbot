"""HPO-notebook data helpers shared by eda/hpo_advisor.py and eda/tfidf_hpo_advisor.py: the
coverage tables (declared space, joint space, heads, cells, the exploration bins), the
learning-rate bucket evidence of the advisor's scheduler section, the candidate-axis lists, and
the session loading (`concat_trial_frames`, `combine_tables`) that lets a notebook keep every
loaded (experiment, stage) partition for the session. Their charts are in eda/_hpo_charts.py.

Nothing here mirrors src. The notebooks reach the trial loader and frame helpers
(`TrialFrames`, `to_wide`, `train_loss_optimum_frame`, `gpu_hours`) through re-exports from
src/tracking/trial_frames.py; level canonicalisation, kinds and the reachable grid come from
src/schema/hp_registry.py, src/hpo/hpo_search_space.py and src/hpo/hpo_param_contract.py;
metric names from src/schema/mlflow_naming.py. `resolve_target` is the wide-frame adapter over
mlflow_naming's name-level version.

src.hpo.hpo_search_space and src.hpo.hpo_param_contract (whose closures include scikit-learn,
via the TF-IDF models) are imported lazily inside `param_kind` and the two coverage functions,
so a notebook that uses none of them does not need scikit-learn in its browser bundle.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party numpy, polars; first-party src/schema/{hp_registry,mlflow_naming,hpo_report,cohort,
corpus}.py, src/tracking/trial_frames.py, src/config/{etl,model}.py, utils/paths.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from src.schema.hp_registry import canon_level, is_continuous, is_log_scale  # noqa: F401 - is_log_scale re-exported
from src.schema.mlflow_naming import EARLY_STOPPED_METRIC, NON_HP_PARAMS, metric_key
from src.schema.mlflow_naming import resolve_target as _resolve_target_name
from src.tracking.trial_frames import (  # noqa: F401 - re-exported for the notebooks' hu.* call sites
    TrialFrames,
    TrialTables,
    gpu_hours,
    to_wide,
    train_loss_optimum_frame,
)

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

# Non-hyperparameter params, as wide-frame `param_*` column names.
IGNORE_PARAMS = frozenset(f"param_{p}" for p in NON_HP_PARAMS)


# --------------------------------------------------------------------------------------
# Small pure helpers
# --------------------------------------------------------------------------------------


def param_kind(param_name: str, series: pl.Series | None = None, space: dict[str, str] | None = None) -> str:
    """'log_uniform' | 'uniform' | 'choice' for a `param_*` column: src.hpo.hpo_param_contract's
    registry-derived `param_kind`, imported lazily (see the module docstring)."""
    from src.hpo.hpo_param_contract import param_kind as _param_kind  # pylint: disable=import-outside-toplevel

    return _param_kind(param_name, series, space)


def resolve_target(df: pl.DataFrame, head: str | None = None, metric: str = "f1") -> str | None:
    """Target column of a wide trial frame (global mean for head=None, else that head's
    `{metric}__{head}__all__m`); None for an empty frame or an absent column."""
    if df is None or df.is_empty():
        return None
    return _resolve_target_name(df.columns, head, metric)


def _as_comparable(v: Any) -> object:
    """Normalise a declared space value and a stored param value onto one type, for
    genuine numeric comparison."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def _quantile_bins(values: np.ndarray, n_bins: int) -> list[tuple[float, float, str]]:
    edges = np.quantile(values, np.linspace(0, 1, n_bins + 1))
    return [
        (edges[i], edges[i + 1], f"[{edges[i]:.3g}, {edges[i + 1]:.3g}]") for i in range(n_bins)
    ]


def lr_bucketed_stats(d: pl.DataFrame, lo: float, hi: float, n_bins: int = 8) -> pl.DataFrame:
    """Log-spaced buckets over a FIXED [lo, hi] range, not `d`'s own min/max, unlike the
    axis bins of eda/_hpo_charts.py. A fixed range keeps bucket boundaries identical across
    every family/corpus/head caller, so their bucket tables are directly comparable; `d`'s own
    sample rarely spans the full declared range. Also aggregates two y-columns (F1,
    early-stop rate) in one pass, since two separate binnings would risk different bin edges
    wherever the two metrics' null patterns differ.

    `d`: columns `lr`, `early_stopped`, `f1` (either of the latter two may be null per
    row). Returns one row per bucket with `n >= 3`: `bucket_lo`, `bucket_hi`, `n`,
    `mean_f1`, `mean_early_stopped` (both null-safe -- an all-null column's mean stays
    null, never coerced to 0), sorted by `bucket_lo`.
    """
    if d.is_empty():
        return pl.DataFrame()
    edges = np.linspace(math.log10(lo), math.log10(hi), n_bins + 1)
    work = d.with_columns(pl.col("lr").log10().alias("_log_lr"))
    _labels = [str(i) for i in range(n_bins)]
    work = work.with_columns(
        pl.col("_log_lr").cut(list(edges[1:-1]), labels=_labels).alias("_bin")
    )
    agg = (
        work.group_by("_bin")
        .agg(
            pl.len().alias("n"),
            pl.col("f1").mean().alias("mean_f1"),
            pl.col("early_stopped").mean().alias("mean_early_stopped"),
        )
        .filter(pl.col("n") >= 3)
        .with_columns(pl.col("_bin").cast(pl.Int64).alias("_bin_idx"))
        .sort("_bin_idx")
    )
    if agg.is_empty():
        return pl.DataFrame()
    return agg.with_columns(
        pl.col("_bin_idx").map_elements(lambda i: 10 ** edges[i], return_dtype=pl.Float64).alias("bucket_lo"),
        pl.col("_bin_idx").map_elements(lambda i: 10 ** edges[i + 1], return_dtype=pl.Float64).alias("bucket_hi"),
    ).select("bucket_lo", "bucket_hi", "n", "mean_f1", "mean_early_stopped")


def suggest_lr_peak(
    buckets: pl.DataFrame, f1_frac_of_best: float, max_early_stop_rate: float,
) -> dict | None:
    """Upper edge of the highest-LR bucket where `mean_f1 >= f1_frac_of_best *
    best_bucket_mean_f1` AND `mean_early_stopped <= max_early_stop_rate`. A mechanical
    threshold rule only -- NOT a claim that this reproduces any particular hand-picked
    peak exactly; the judgment call of which head's fragility to protect belongs to the
    caller/notebook text, not this function.

    Returns None if `buckets` is empty or no bucket qualifies. Otherwise a dict with the
    qualifying bucket's own stats alongside the suggested peak, so a caller can show
    both without a second lookup: `suggested_peak`, `bucket_lo`, `bucket_hi`,
    `bucket_f1`, `bucket_early_stop`, `best_f1`.
    """
    if buckets.is_empty():
        return None
    _valid = buckets.filter(pl.col("mean_f1").is_not_null())
    if _valid.is_empty():
        return None
    _best_f1 = _valid["mean_f1"].max()
    _qualifying = _valid.filter(
        (pl.col("mean_f1") >= f1_frac_of_best * _best_f1)
        & (pl.col("mean_early_stopped").fill_null(0.0) <= max_early_stop_rate)
    )
    if _qualifying.is_empty():
        return None
    _row = _qualifying.sort("bucket_lo").tail(1).row(0, named=True)
    return {
        "suggested_peak": _row["bucket_hi"],
        "bucket_lo": _row["bucket_lo"],
        "bucket_hi": _row["bucket_hi"],
        "bucket_f1": _row["mean_f1"],
        "bucket_early_stop": _row["mean_early_stopped"],
        "best_f1": _best_f1,
    }


def filter_instrumented(frames: "TrialFrames", required_param: str = "train__n_epochs_max") -> "TrialFrames":
    """A new TrialFrames narrowed to only run_ids carrying `required_param` in
    `frames.params` -- drops a legacy pre-instrumentation cohort retagged into sh2 by
    the stage-unification migration (for XLM-R, every sh2 trial above ~7e-5 `model__lr`
    turns out to belong to this cohort). Must run BEFORE building any Reporter/
    BayesEvaluator: both take a full TrialFrames and derive their own filtering
    internally, so this exclusion has to happen at the TrialFrames level first.
    """
    if frames.params.is_empty():
        return TrialFrames(runs=frames.runs.clear(), metrics=frames.metrics.clear(), params=frames.params)
    _ok_ids = frames.params.filter(pl.col("param") == required_param)["run_id"].unique()
    return TrialFrames(
        runs=frames.runs.filter(pl.col("run_id").is_in(_ok_ids)),
        metrics=frames.metrics.filter(pl.col("run_id").is_in(_ok_ids)),
        params=frames.params.filter(pl.col("run_id").is_in(_ok_ids)),
    )


def sh2_lr_bucket_frame(
    frames: "TrialFrames",
    stage: str,
    corpus: str | list[str] | None,
    family: str,
    *,
    train_layers: float | None = None,
    head: str | None = None,
    lo: float = 1e-5,
    hi: float = 5e-4,
    n_bins: int = 8,
) -> pl.DataFrame:
    """The one place both `derive_lr_peak_evidence` and `scheduled_vs_prior_stage` get
    their bucket table from -- the latter must reuse this, not reimplement bucketing.

    Filters `frames.runs` to `stage`/`model_name == family`, and to `corpus` (exact
    match if a string, `.is_in(...)` if a list, unfiltered if None -- so a caller can
    pool across every corpus a family has in one call). If `train_layers` is given,
    further restricts to run_ids whose `model__train_layers` param numerically matches
    it (the capacity confound: sh2's entire mBERT/XLM-R evidence base is frozen at
    train_layers=0, since sh2 never sweeps that axis). Pivots `model__lr` and
    `train__early_stopped` (params/metrics) plus the resolved F1 metric
    (`f1__global__all__m` if head is None else `f1__{head}__all__m`) onto run_id, and
    calls `lr_bucketed_stats` on the result. Returns an empty frame if the filtered
    cell has no rows.
    """
    _runs = frames.runs.filter((pl.col("stage") == stage) & (pl.col("model_name") == family))
    if isinstance(corpus, str):
        _runs = _runs.filter(pl.col("corpus") == corpus)
    elif corpus is not None:
        _runs = _runs.filter(pl.col("corpus").is_in(corpus))
    if _runs.is_empty():
        return pl.DataFrame()
    _ids = _runs["run_id"].to_list()

    if train_layers is not None:
        _layers = frames.params.filter(
            pl.col("run_id").is_in(_ids) & (pl.col("param") == "model__train_layers")
        )
        _matching_ids = [
            r["run_id"]
            for r in _layers.select("run_id", "value").rows(named=True)
            if _as_comparable(r["value"]) == _as_comparable(train_layers)
        ]
        _ids = _matching_ids
        if not _ids:
            return pl.DataFrame()

    _lr_col = frames.params.filter(pl.col("run_id").is_in(_ids) & (pl.col("param") == "model__lr"))
    if _lr_col.is_empty():
        return pl.DataFrame()
    _f1_metric = metric_key("f1", head if head is not None else "global")
    _f1_col = frames.metrics.filter(pl.col("run_id").is_in(_ids) & (pl.col("metric") == _f1_metric))
    _es_col = frames.metrics.filter(pl.col("run_id").is_in(_ids) & (pl.col("metric") == EARLY_STOPPED_METRIC))

    _d = (
        _lr_col.select(pl.col("run_id"), pl.col("value").cast(pl.Float64).alias("lr"))
        .join(_f1_col.select(pl.col("run_id"), pl.col("value").alias("f1")), on="run_id", how="left")
        .join(
            _es_col.select(pl.col("run_id"), pl.col("value").alias("early_stopped")),
            on="run_id", how="left",
        )
    )
    return lr_bucketed_stats(_d, lo, hi, n_bins)


# --------------------------------------------------------------------------------------
# Coverage
# --------------------------------------------------------------------------------------


def joint_coverage(
    df: pl.DataFrame, stage: str, family: str, corpus: str,
    stage_spaces: dict, rename: dict,
    stage_corpus_force: dict | None = None,
) -> dict:
    """How many of the REACHABLE hyperparameter combinations have actually been visited."""
    _kind = "byt5" if family == "byt5" else "subword"
    _entry = stage_spaces.get((stage, _kind))
    if _entry is None:
        return {}
    _space = _entry[0] if isinstance(_entry, tuple) else _entry
    _continuous = [k for k, v in _space.items() if not isinstance(v, list)]
    _forced = (stage_corpus_force or {}).get((stage, _kind), {})
    from src.hpo.hpo_search_space import constrained_points  # pylint: disable=import-outside-toplevel  (lazy, see module docstring)

    _axes, _points = constrained_points(_space, stage, corpus, corpus_force=_forced)
    if not _axes:
        return {}

    _cols = {a: "param_" + rename.get(a, a) for a in _axes}
    _unlogged = [
        a for a, c in _cols.items() if c not in df.columns or df[c].drop_nulls().is_empty()
    ]
    _logged = [a for a in _axes if a not in _unlogged]

    def _visited(axes: list[str]) -> tuple[int, set]:
        if not axes or df.is_empty() or any(_cols[a] not in df.columns for a in axes):
            return 0, set()
        _sub = df.select([pl.col(_cols[a]).alias(a) for a in axes]).drop_nulls()
        return _sub.height, {
            tuple(canon_level(r[a]) for a in axes) for r in _sub.rows(named=True)
        }

    _proj = {tuple(p[_axes.index(a)] for a in _logged) for p in _points} if _logged else set()
    _n_logged, _raw_logged = _visited(_logged)
    _n_full, _raw_full = _visited(_axes)
    _seen_full = _raw_full & _points
    _seen_logged = _raw_logged & _proj
    _num, _den = (_n_full, len(_seen_full)) if _seen_full else (_n_logged, len(_seen_logged))
    _stale = len(_raw_logged - _proj)
    # The unvisited reachable points themselves, so a reader sees WHICH combinations are
    # missing, not only how many ("axis=value, axis=value", sorted).
    _missing = sorted(
        ", ".join(f"{a}={v}" for a, v in zip(_axes, _pt)) for _pt in (_points - _seen_full)
    )

    return {
        "family": family, "stage": stage, "corpus": corpus, "trials": df.height,
        "trials_full": _n_full, "trials_logged": _n_logged,
        "possible": len(_points), "covered": len(_seen_full),
        "joint_pct": round(100.0 * len(_seen_full) / max(len(_points), 1), 1),
        "logged_possible": len(_proj), "logged_covered": len(_seen_logged),
        "logged_pct": round(100.0 * len(_seen_logged) / max(len(_proj), 1), 1),
        "unreachable_points": _stale,
        "trials_per_point": round(_num / max(_den, 1), 1),
        "never_logged_axes": ", ".join(sorted(_unlogged)),
        "continuous": ", ".join(_continuous),
        "missing_points": _missing,
    }


def cell_census(
    df: pl.DataFrame, families: list[str], stages: list[str], corpora: list[str]
) -> pl.DataFrame:
    """Expected (family, stage, corpus) grid vs. observed trial counts: zeros INCLUDED."""
    _expected = pl.DataFrame(
        [
            {"model_family": f, "stage": s, "corpus": c}
            for f in families for s in stages for c in corpora
        ],
        schema={"model_family": pl.Utf8, "stage": pl.Utf8, "corpus": pl.Utf8},
    )
    if _expected.is_empty():
        return pl.DataFrame()
    _keys = ["model_family", "stage", "corpus"]
    _obs = (
        df.group_by(_keys).agg(pl.len().alias("n_trials"))
        if not df.is_empty()
        else pl.DataFrame(schema={**{k: pl.Utf8 for k in _keys}, "n_trials": pl.UInt32})
    )
    return (
        _expected.join(_obs, on=_keys, how="left")
        .with_columns(pl.col("n_trials").fill_null(0))
        .with_columns(
            pl.when(pl.col("n_trials") == 0).then(pl.lit("EMPTY"))
            .when(pl.col("n_trials") < 10).then(pl.lit("THIN"))
            .otherwise(pl.lit("ok")).alias("status")
        )
        .sort(["n_trials", "model_family", "stage", "corpus"])
    )


def head_coverage(
    df: pl.DataFrame, corpus: str, corpus_specs: dict, metric: str = "f1"
) -> pl.DataFrame:
    """Heads a corpus DECLARES (CorpusSpec.head_classes) vs. heads with a real metric."""
    _spec = corpus_specs.get(corpus)
    if _spec is None:
        return pl.DataFrame()
    _rows = []
    for _head, _n_classes in _spec.head_classes.items():
        _col = metric_key(metric, _head)
        _n = df[_col].drop_nulls().len() if _col in df.columns else 0
        _rows.append({
            "corpus": corpus, "head": _head, "classes": _n_classes, "metric": _col,
            "trials_with_metric": _n,
            "status": "ok" if _n else "NEVER TRAINED",
        })
    return pl.DataFrame(_rows).sort("trials_with_metric")


def space_coverage(
    df: pl.DataFrame, stage: str, family: str, stage_spaces: dict, rename: dict,
    corpus: str | None = None,
    stage_corpus_force: dict | None = None,
) -> pl.DataFrame:
    """Declared search space vs. what the runs actually contain, one row per axis."""
    _kind = "byt5" if family == "byt5" else "subword"
    _entry = stage_spaces.get((stage, _kind))
    if _entry is None:  # uh*/tf* stages have no declared space table
        return pl.DataFrame()
    _space = _entry[0] if isinstance(_entry, tuple) else _entry

    _forced = (stage_corpus_force or {}).get((stage, _kind), {})
    from src.hpo.hpo_search_space import constrained_points  # pylint: disable=import-outside-toplevel  (lazy, see module docstring)

    _axes, _points = constrained_points(_space, stage, corpus or "", corpus_force=_forced)
    _reachable = {
        _a: {canon_level(p[_i]) for p in _points} for _i, _a in enumerate(_axes)
    }

    _rows = []
    for _hp_key, _spec in _space.items():
        _col = "param_" + rename.get(_hp_key, _hp_key)
        _declared = _spec if isinstance(_spec, list) else None

        if _col not in df.columns:
            _reach = _reachable.get(_hp_key)
            _effective = (
                [v for v in _declared if canon_level(v) in _reach] if _declared and _reach else _declared
            )
            _rows.append({
                "axis": _hp_key, "param": _col.removeprefix("param_"),
                "declared": len(_effective) if _effective is not None else None,
                "observed": 0, "observed_total": 0, "coverage": "0%",
                "status": "N/A" if _reach == {canon_level(None)} else "NEVER LOGGED",
                "missing": ", ".join(str(v) for v in _effective) if _effective else "",
                "declared_range": "" if _declared else f"range {_spec[1]:g}..{_spec[2]:g}",
                "off_space": "",
            })
            continue

        _vals = {_as_comparable(v) for v in df[_col].drop_nulls().to_list()}
        if _declared is None:  # continuous (kind, lo, hi)
            _extra = {
                v for v in _vals
                if not isinstance(v, float) or not _spec[1] <= v <= _spec[2]
            }
            _rows.append({
                "axis": _hp_key, "param": _col.removeprefix("param_"),
                "declared": None, "observed": len(_vals), "observed_total": len(_vals),
                "coverage": f"{len(_vals)} distinct",
                "status": "THIN" if len(_vals) < 10 else ("OFF-SPACE" if _extra else "ok"),
                "missing": "",
                "declared_range": f"range {_spec[1]:g}..{_spec[2]:g}",
                "off_space": ", ".join(sorted((canon_level(v) for v in _extra), key=str)),
            })
            continue

        _want = {_as_comparable(v) for v in _declared}
        _missing = _want - _vals
        _reach = _reachable.get(_hp_key) or {canon_level(v) for v in _declared}
        _extra = {v for v in _vals if canon_level(v) not in _reach}
        _rows.append({
            "axis": _hp_key, "param": _col.removeprefix("param_"),
            "declared": len(_want),
            "observed": len(_want & _vals), "observed_total": len(_vals),
            "coverage": f"{100 * len(_want & _vals) // max(len(_want), 1)}%",
            "status": (
                ("OFF-SPACE" if _extra else "ok") if not _missing
                else ("NEVER LOGGED" if not _vals else "PARTIAL")
            ),
            "missing": ", ".join(
                str(v) for d, v in sorted(zip((_as_comparable(x) for x in _declared), _declared),
                                          key=lambda p: str(p[0])) if d in _missing
            ),
            "declared_range": "",
            "off_space": ", ".join(sorted((canon_level(v) for v in _extra), key=str)),
        })
    return pl.DataFrame(_rows).sort("status", descending=True)


def numeric_candidates(df: pl.DataFrame, min_unique: int = 5) -> list[str]:
    """The `param_*` columns of the trial frame `df` (one row per trial) whose search-space kind is
    continuous (uniform or log_uniform, hp_registry.is_continuous) and that take at least
    `min_unique` distinct non-null values; IGNORE_PARAMS (logged params that are not
    hyperparameters) are left out. The advisor notebooks offer these for analysis."""
    return [
        c for c in df.columns
        if c.startswith("param_") and c not in IGNORE_PARAMS
        and is_continuous(param_kind(c, df[c]))
        and df[c].drop_nulls().n_unique() >= min_unique
    ]


def categorical_candidates(df: pl.DataFrame, min_unique: int = 2) -> list[str]:
    """The counterpart of numeric_candidates for `param_*` columns whose kind is not continuous
    (choice), with at least `min_unique` distinct non-null values; IGNORE_PARAMS left out."""
    return [
        c for c in df.columns
        if c.startswith("param_") and c not in IGNORE_PARAMS
        and not is_continuous(param_kind(c, df[c]))
        and df[c].drop_nulls().n_unique() >= min_unique
    ]


def coverage_cells(
    df: pl.DataFrame, x_col: str, y_col: str, target_col: str, n_bins: int = 4
) -> tuple[list[dict], list[str], list[str]]:
    """The binned cells behind `coverage_grid` (rows x, y, n_trials, mean_f1, under_explored)
    with each axis's bin labels in axis order, for the exploration matrix: continuous axes get
    quantile bins, categorical axes their exact values. Bounds are inclusive on both sides, so a
    trial on a shared quantile edge counts in both neighbouring cells. Empty when nothing bins."""
    _d = df.select([
        pl.col(x_col).alias("x"), pl.col(y_col).alias("y"),
        pl.col(target_col).cast(pl.Float64).alias("z"),
    ]).drop_nulls()
    if _d.is_empty():
        return [], [], []
    _x_cat = not is_continuous(param_kind(x_col, _d["x"]))
    _y_cat = not is_continuous(param_kind(y_col, _d["y"]))
    _x_bins = (
        [(v, v, str(v)) for v in sorted(_d["x"].unique().to_list())] if _x_cat
        else _quantile_bins(_d["x"].cast(pl.Float64).to_numpy(), n_bins)
    )
    _y_bins = (
        [(v, v, str(v)) for v in sorted(_d["y"].unique().to_list())] if _y_cat
        else _quantile_bins(_d["y"].cast(pl.Float64).to_numpy(), n_bins)
    )
    _rows = []
    for _xlo, _xhi, _xlabel in _x_bins:
        for _ylo, _yhi, _ylabel in _y_bins:
            _cell = _d.filter(
                (pl.col("x") >= _xlo) & (pl.col("x") <= _xhi)
                & (pl.col("y") >= _ylo) & (pl.col("y") <= _yhi)
            )
            _n = len(_cell)
            _rows.append({
                "x": _xlabel, "y": _ylabel,
                "n_trials": _n, "mean_f1": round(float(_cell["z"].mean()), 4) if _n else None,
                "under_explored": _n < 3,
            })
    return _rows, [b[2] for b in _x_bins], [b[2] for b in _y_bins]


def coverage_grid(
    df: pl.DataFrame, x_col: str, y_col: str, target_col: str, n_bins: int = 4
) -> pl.DataFrame:
    """Coarse binned coverage table: works for any mix of continuous/categorical axes.
    Continuous axes get quantile bins; categorical axes use their exact values as bins
    (`coverage_cells`), under-explored cells (fewer than 3 trials) first."""
    _rows, _, _ = coverage_cells(df, x_col, y_col, target_col, n_bins)
    if not _rows:
        return pl.DataFrame()
    return pl.DataFrame([
        {f"{x_col}_bin": r["x"], f"{y_col}_bin": r["y"], "n_trials": r["n_trials"], "mean_f1": r["mean_f1"],
         "under_explored": r["under_explored"]}
        for r in _rows
    ]).sort("under_explored", descending=True)


def sample_abs_coverage(
    df: pl.DataFrame, by: list[str], pin_col: str = "sample_abs",
) -> pl.DataFrame:
    """One row per distinct `pin_col` value actually present, with how many distinct
    `by`-groups have at least one row at that value, sorted by broadest cross-group
    coverage first, ties broken by trial count."""
    return (
        df.filter(pl.col(pin_col).is_not_null())
        .group_by(pin_col)
        .agg(pl.struct(by).n_unique().alias("groups_covered"), pl.len().alias("n_trials"))
        .sort(["groups_covered", "n_trials"], descending=True)
    )


# --------------------------------------------------------------------------------------
# Session loading: stage partitions loaded once, combined per selection
# --------------------------------------------------------------------------------------


def concat_trial_frames(parts: list[TrialFrames]) -> TrialFrames:
    """One TrialFrames from several `load_trial_pair_raw` results over disjoint (experiment,
    stage) partitions, runs re-sorted by start time as one call over all of them returns them.
    Every per-run column (trial_order is per parent, and a parent belongs to one stage) is
    unchanged by loading the partitions apart."""
    parts = [p for p in parts if not p.runs.is_empty()]
    if not parts:
        return TrialFrames(runs=pl.DataFrame(), metrics=pl.DataFrame(), params=pl.DataFrame())
    if len(parts) == 1:
        return parts[0]
    return TrialFrames(
        runs=pl.concat([p.runs for p in parts], how="diagonal_relaxed").sort("start_time"),
        metrics=pl.concat([p.metrics for p in parts], how="diagonal_relaxed"),
        params=pl.concat([p.params for p in parts], how="diagonal_relaxed"),
    )


@dataclass
class CombinedTables(TrialTables):
    """Several `TrialTables` mirrors (one per loaded experiment and stage) read as one, for the
    readers that take a single source (`load_loss_curves_raw`, `resolve_stage_config`). The step
    history is each part's own, read once per part and kept there, so a stage loaded earlier
    in the session is never read again."""

    parts: list = field(default_factory=list)

    def history(self) -> pl.DataFrame:
        if self.metrics is None:
            frames = [p.history() for p in self.parts]
            self.metrics = pl.concat(frames, how="vertical_relaxed") if frames else TrialTables().history()
        return self.metrics


def combine_tables(parts: list[TrialTables]) -> TrialTables:
    """`parts` as one TrialTables (a `CombinedTables` when there are several). Every part of an
    experiment carries that experiment's parent runs, so the stacked tables are de-duplicated:
    a repeated parent would otherwise repeat each of its children in a join."""
    if not parts:
        return TrialTables()
    if len(parts) == 1:
        return parts[0]

    def _stacked(name: str) -> pl.DataFrame:
        return pl.concat([getattr(p, name) for p in parts], how="vertical_relaxed").unique(maintain_order=True)

    return CombinedTables(
        experiments=_stacked("experiments"), runs=_stacked("runs"), tags=_stacked("tags"),
        params=_stacked("params"), latest_metrics=_stacked("latest_metrics"), parts=list(parts),
    )


