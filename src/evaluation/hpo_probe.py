"""
hpo_probe.py: planned-contrast read-out for the few-trial stages (sh3, uh1, sh4 replicates).

Why this exists. The factorial engine (`Reporter`: LS means, Tukey/Dunnett, power) needs replicated
levels and residual df. A full-sample stage has 2-6 trials per arm, run as deliberate probes
(one setting changed against a reference recipe). There the engine pools regimes as blocks, leaves
LR unmodelled under four distinct peaks, and gates every axis on power it cannot reach, so a tie can
print as DECISIVE and a real gain as UNDERSWEPT. A probe asks one question per arm instead: is this
arm better than the reference by at least `margin`?

Rules, in order:
  * Rows are matched on the spec (params plus the run columns `stage`, `head`, `model_family`).
    Every arm is the reference with some values overridden.
  * One regime only. A param that varies across the reference and arm rows without being named in
    the spec makes the probe refuse that arm (`MIXED`): pin it, or list it in `allow_differ`.
    Missing run-condition params read as their legacy meaning (`REGIME_MISSING_LEVEL`).
  * On scheduler trials `model__lr` is replaced by the applied peak (`train__lr_sched_peak`, else
    the max of the logged LR history): the sampled value was inert there.
  * Interval: Dunnett's T3 (Dunnett 1980, unequal variances) for mean(arm) - mean(reference).
    Every judgeable arm of one spec (not MIXED, at least 2 trials, reference at least 2 trials)
    is in one family of k comparisons against the one reference. Each comparison keeps its own
    two variances: the Welch standard error and Welch-Satterthwaite df of that pair. The
    critical value is the studentized maximum modulus quantile for k at that df
    (stats_utils.smm_quantile), so the (1 - alpha) coverage holds for the family and each
    interval widens with k. With k = 1 it is the Welch interval. No variance is pooled, so no
    equal-variance check is needed. Arms that need separate families go in separate specs.
  * Verdict from that interval:
        ADOPT       diff >= margin and the interval excludes 0
        WORSE       the interval lies below 0
        EQUIVALENT  the interval lies inside (-margin, +margin)
        NOT_SHOWN   anything else, or fewer than 2 trials on either side (keep the reference)
  * `n_needed` is a planning figure, not part of the verdict: the per-side trial count that
    would resolve a difference of `margin` at 80% power by the normal-approximation two-sample
    formula 2 * ((z_0.975 + z_0.8) * sd / margin)^2, with sd pooled over the arm and the
    reference only. It assumes equal spreads on both sides, one comparison (no multiplicity
    allowance for the other arms of the family) and a known sd, so it understates the trials a
    T3 family needs, most when the spreads differ or the family has several arms.
  * `cost_ratio` is median elapsed_seconds arm / reference.

Rows are trials scored on their own validation split unless both sides share one fixed
`train__data_seed`; `paired_split` says which. Same split leaves only initialisation noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import polars as pl

from src.evaluation.stats_utils import smm_quantile
from src.schema.cohort import (
    DATA_SEED_PARAM,
    DATA_SEED_PER_TRIAL,
    LR_NOMINAL_PARAM,
    LR_SCHED_ON,
    LR_SCHED_PARAM,
    LR_SCHED_PEAK_PARAM,
    REGIME_MISSING_LEVEL,
    UNKNOWN_LEVEL,
)
from src.schema.display_names import ALPHA, MARGIN
from src.schema.hpo_report import LR_PEAK_HISTORY_COLUMN, TrialFrames
from src.schema.mlflow_naming import EARLY_STOPPED_METRIC, EPOCHS_RUN_METRIC, HEAD_GLOBAL, metric_key

ADOPT, WORSE, EQUIVALENT, NOT_SHOWN, MIXED = "ADOPT", "WORSE", "EQUIVALENT", "NOT_SHOWN", "MIXED"
GLOBAL_F1 = metric_key("f1", HEAD_GLOBAL)
COST_METRIC = "elapsed_seconds"
RUN_COLUMNS = ("stage", "head", "model_family", "corpus", "model_name")

# Params that legitimately differ between replicates and say nothing about the arm.
_ALWAYS_IGNORED = frozenset(
    {
        "trial__seed",
        "trial__idx",
        "train__lr_sched_peak_source",
        "train__lr_sched_floor",  # = peak x floor ratio, follows the peak
        EPOCHS_RUN_METRIC,
        EARLY_STOPPED_METRIC,
        "batch_size_effective",
    }
)
_Z_ALPHA, _Z_POWER = 1.959964, 0.841621  # two-sided 5%, 80% power


@dataclass(frozen=True)
class ProbeSpec:
    """`reference`: the recipe cell, e.g. {"model__train_layers": "3", "model__lr": "5e-05"}.
    `arms`: name -> overrides of the reference; all arms of one spec form one Dunnett T3
    family against the reference. `alpha`: the family's simultaneous error rate (interval
    level 1 - alpha). `allow_differ`: params accepted to vary (e.g. the structural params a
    specialist logs and a shared trial does not)."""

    reference: Mapping[str, str]
    arms: Mapping[str, Mapping[str, str]]
    target: str = GLOBAL_F1
    margin: float = MARGIN
    alpha: float = ALPHA
    allow_differ: Sequence[str] = field(default_factory=tuple)


def values_equal(a: str | None, b: str) -> bool:
    """Stored param strings compared as numbers when both parse ("5e-05" == "0.00005"), else
    as strings; a missing value (None) never matches."""
    if a is None:
        return False
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=0.0)
    except ValueError:
        return a == b


def trial_table(frames: TrialFrames, target: str) -> pl.DataFrame:
    """One row per trial: run columns, every param (Utf8), `y` = target, `cost` = elapsed seconds.
    `model__lr` is the applied peak on scheduler trials."""
    runs = frames.runs
    if runs.is_empty():
        return pl.DataFrame()
    keep = ["run_id", *[c for c in RUN_COLUMNS if c in runs.columns]]
    if LR_PEAK_HISTORY_COLUMN in runs.columns:
        keep.append(LR_PEAK_HISTORY_COLUMN)
    out = runs.select(keep)
    if not frames.params.is_empty():
        wide = frames.params.pivot(
            on="param", index="run_id", values="value", aggregate_function="first"
        )
        out = out.join(wide, on="run_id", how="left")
    m = frames.metrics.filter(pl.col("metric").is_in([target, COST_METRIC]))
    if not m.is_empty():
        mw = m.pivot(on="metric", index="run_id", values="value", aggregate_function="first")
        out = out.join(mw, on="run_id", how="left")
    out = out.rename({target: "y"} if target in out.columns else {}).rename(
        {COST_METRIC: "cost"} if COST_METRIC in out.columns else {}
    )
    for col in ("y", "cost"):
        if col not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))
    if LR_SCHED_PARAM in out.columns:
        peak = pl.col(LR_SCHED_PEAK_PARAM) if LR_SCHED_PEAK_PARAM in out.columns else pl.lit(None)
        hist = (
            pl.col(LR_PEAK_HISTORY_COLUMN).cast(pl.Utf8)
            if LR_PEAK_HISTORY_COLUMN in out.columns
            else pl.lit(None)
        )
        nominal = pl.col(LR_NOMINAL_PARAM) if LR_NOMINAL_PARAM in out.columns else pl.lit(None)
        out = out.with_columns(
            pl.when(pl.col(LR_SCHED_PARAM) == LR_SCHED_ON)
            .then(pl.coalesce(peak, hist, nominal))
            .otherwise(nominal)
            .cast(pl.Utf8)
            .alias(LR_NOMINAL_PARAM)
        )
    for stored, missing in REGIME_MISSING_LEVEL.items():
        if stored in out.columns:
            out = out.with_columns(pl.col(stored).fill_null(missing))
        else:
            out = out.with_columns(pl.lit(missing).alias(stored))
    return out.drop(LR_PEAK_HISTORY_COLUMN, strict=False).filter(pl.col("y").is_not_null())


def match_rows(table: pl.DataFrame, spec: Mapping[str, str]) -> pl.DataFrame:
    """The rows of a `trial_table` whose columns equal every `spec` value (values_equal);
    no rows when a spec key is not a column."""
    if table.is_empty():
        return table
    mask = np.ones(table.height, dtype=bool)
    for key, want in spec.items():
        if key not in table.columns:
            return table.head(0)
        col = table[key].cast(pl.Utf8).to_list()
        mask &= np.array([values_equal(v, str(want)) for v in col])
    return table.filter(pl.Series(mask))


# The recipe cell of a scheduler stage: the axes a probe varies. The most-replicated cell is the
# carried recipe (the reference is re-run with every probe arm).
RECIPE_KEYS = (
    "model__train_layers",
    "model__lr",
    "train__n_epochs_max",
    "train__lr_sched_plateau_patience",
    "model__fusion_mode",
)


def scheduler_on(table: pl.DataFrame) -> pl.DataFrame:
    """The current regime of a scheduler stage: trials with the LR scheduler on. Constant-LR
    trials (before 2026-09-20) ran a different protocol and say nothing about today's pins."""
    return (
        table.filter(pl.col(LR_SCHED_PARAM) == LR_SCHED_ON)
        if LR_SCHED_PARAM in table.columns
        else table.head(0)
    )


def recipe_cells(table: pl.DataFrame) -> list[dict[str, str]]:
    """Every `RECIPE_KEYS` combination tied for the most scheduler-on trials. One cell = the
    carried recipe; several = it cannot be read off the replicate counts and must be named."""
    keys = [k for k in RECIPE_KEYS if k in table.columns]
    on = scheduler_on(table) if not table.is_empty() else table
    if on.is_empty() or not keys:
        return []
    counts = on.group_by(keys).len()
    top = counts.filter(pl.col("len") == counts["len"].max()).sort(keys)
    return [{k: row[k] for k in keys} for row in top.iter_rows(named=True)]


def recipe_cell(table: pl.DataFrame) -> dict[str, str] | None:
    """The carried recipe cell, or None when no single cell is the most replicated."""
    cells = recipe_cells(table)
    return cells[0] if len(cells) == 1 else None


# Params that only act under a condition: ignored when no compared row meets it. ens__soft_detach
# (logged on uh trials since 2026-10-17) changes the combiner's SOFT cascade only; on independent
# cascades, e.g. every multi_lang specialist, it is a marker, and would otherwise split old from new.
_CONDITIONAL = {"ens__soft_detach": ("model__cascade_mode", "soft")}


def _uncontrolled(rows: pl.DataFrame, named: set[str], allowed: set[str]) -> list[str]:
    skip = {"run_id", "y", "cost", *named, *allowed, *_ALWAYS_IGNORED}
    if LR_NOMINAL_PARAM in named:  # model__lr IS the applied peak here (trial_table)
        skip.add(LR_SCHED_PEAK_PARAM)
    for param, (cond_col, cond_value) in _CONDITIONAL.items():
        active = cond_col in rows.columns and (rows[cond_col].cast(pl.Utf8) == cond_value).any()
        if not active:
            skip.add(param)
    out = []
    for col in rows.columns:
        if col in skip or col.endswith("__source"):
            continue
        levels = set(rows[col].cast(pl.Utf8).fill_null(UNKNOWN_LEVEL).to_list())
        if len(levels) > 1:
            out.append(f"{col}={sorted(levels)}")
    return out


def _t3(a: np.ndarray, b: np.ndarray, k: int, alpha: float) -> tuple[float, float, float] | None:
    """(diff, lo, hi) of mean(a) - mean(b) by Dunnett's T3 in a family of `k` comparisons:
    the Welch standard error and df of this pair, the studentized maximum modulus quantile
    for k at that df. None when neither side varies (a zero-width interval is no evidence)."""
    diff = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    if se == 0.0:
        return None
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    half = smm_quantile(k, dof, alpha) * se
    return diff, diff - half, diff + half


def _verdict(n_a: int, n_b: int, diff: float, lo: float, hi: float, margin: float) -> str:
    if n_a < 2 or n_b < 2:
        return NOT_SHOWN
    if diff >= margin and lo > 0:
        return ADOPT
    if hi < 0:
        return WORSE
    if lo > -margin and hi < margin:
        return EQUIVALENT
    return NOT_SHOWN


def probe(frames: TrialFrames, spec: ProbeSpec) -> pl.DataFrame:
    """One row per arm (see module docstring)."""
    return probe_table(trial_table(frames, spec.target), spec)


def probe_table(table: pl.DataFrame, spec: ProbeSpec) -> pl.DataFrame:
    """`probe` on an already-built `trial_table` (its `y` is the target). The judgeable arms are
    one Dunnett T3 family against the reference (module docstring)."""
    ref = match_rows(table, spec.reference)
    rows = []
    judged: dict[str, np.ndarray] = {}
    b = ref["y"].to_numpy().astype(float) if ref.height else np.array([])
    for name, overrides in spec.arms.items():
        arm_spec = {**spec.reference, **overrides}
        arm = match_rows(table, arm_spec)
        named = set(arm_spec)
        both = pl.concat([ref, arm], how="diagonal_relaxed") if arm.height or ref.height else ref
        mixed = _uncontrolled(both, named, set(spec.allow_differ)) if both.height else []
        a = arm["y"].to_numpy().astype(float) if arm.height else np.array([])
        row: dict = {
            "arm": name,
            "n": len(a),
            "mean": float(a.mean()) if len(a) else None,
            "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
            "ref_n": len(b),
            "ref_mean": float(b.mean()) if len(b) else None,
            "ref_sd": float(b.std(ddof=1)) if len(b) > 1 else None,
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_needed": None,
            "cost_ratio": None,
            "paired_split": False,
            "verdict": NOT_SHOWN,
            "note": "",
        }
        if mixed:
            row.update(verdict=MIXED, note="uncontrolled: " + "; ".join(mixed))
            rows.append(row)
            continue
        seeds = set(both[DATA_SEED_PARAM].to_list()) if DATA_SEED_PARAM in both.columns else set()
        row["paired_split"] = len(seeds) == 1 and DATA_SEED_PER_TRIAL not in seeds
        if len(a) and len(b):
            row["diff"] = float(a.mean() - b.mean())
        if len(a) >= 2 and len(b) >= 2:
            judged[name] = a
            sd = math.sqrt(
                (a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1))
                / (len(a) + len(b) - 2)
            )
            row["n_needed"] = max(2, math.ceil(2 * ((_Z_ALPHA + _Z_POWER) * sd / spec.margin) ** 2))
        else:
            row["note"] = "fewer than 2 trials on one side: no interval"
        if "cost" in arm.columns and "cost" in ref.columns:
            ca, cb = arm["cost"].drop_nulls(), ref["cost"].drop_nulls()
            if len(ca) and len(cb) and float(cb.median()) > 0:
                row["cost_ratio"] = float(ca.median()) / float(cb.median())
        rows.append(row)
    for row in rows:
        if row["arm"] not in judged:
            continue
        interval = _t3(judged[row["arm"]], b, len(judged), spec.alpha)
        if interval is None:
            # no variance on either side: a zero-width interval is no evidence, never ADOPT
            row["note"] = "no variance on either side: no interval"
            continue
        diff, lo, hi = interval
        row.update(diff=diff, ci_lo=lo, ci_hi=hi)
        row["verdict"] = _verdict(len(judged[row["arm"]]), len(b), diff, lo, hi, spec.margin)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
