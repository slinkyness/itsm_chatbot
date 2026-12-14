"""src/schema/cohort.py: run-condition vocabulary shared by the trial loader (SQL cohort gate)
and the HPO statistics engines: plain strings and one small record, no imports, so both sides
can depend on it without pulling in each other (or mlflow/psycopg2).

Why this exists. A swept hyper-parameter is not the only thing that decides what a trial's
result means. Two trials with identical swept values are NOT replicates when they ran under
different run conditions: LR scheduler on/off, early stopping on/off with a different
min_delta, fp32 vs bf16, which the statistics engines must therefore keep apart rather than
pool. The names below are the READER side of what the trial loggers write: most keys as
literals in `src/tracking/mlflow_logging.py::log_transformer_trial` (and log_trial_failure),
`data__language_tag` via `mlflow_naming.language_tag_params`, on TF-IDF runs too.

The LR scheduler needs special care and is why `LR_*` live here. In stages `LR_SCHED_STAGES`
(sh3, uh1) with `train__lr_sched='on'`, the trial's own sampled `learning_rate` is NOT consulted
(`src/schema/training.py`, `TrainRuntime.lr_sched_peak_by_head`): `model__lr` is an inert
nominal value and the LR the optimiser saw is the resolved schedule peak,
`train__lr_sched_peak`. Fitting F1 on `model__lr` there fits noise as if it were a dose-response.
Only the PEAK is a valid covariate: the realised trajectory (plateau shrinks, early-stop
truncation of the cosine) is a function of the outcome, so any summary of it (mean or final LR)
is a mediator, never a covariate: the same guard decision A5 applies to `epochs_run`.
"""

from __future__ import annotations

from dataclasses import dataclass

# ── LR scheduler ──────────────────────────────────────────────────────────────
LR_AXIS = "learning_rate"  # canonical hp key; stored as `model__lr`
LR_NOMINAL_PARAM = "model__lr"  # the sampled value, whatever the scheduler did with it
LR_SCHED_PARAM = "train__lr_sched"  # 'on' | 'off'; no row at all on runs before 2026-09-20
LR_SCHED_PEAK_PARAM = "train__lr_sched_peak"  # the LR the schedule actually peaked at ('on' only)
LR_SCHED_FLOOR_PARAM = "train__lr_sched_floor"  # absolute floor = peak x floor_ratio ('on' only)
LR_SCHED_PATIENCE_PARAM = "train__lr_sched_plateau_patience"
LR_HISTORY_METRIC = "loss__lr"  # per-epoch applied LR; its max ~ the peak (warmup is ~1 epoch)
LR_SCHED_ON = "on"
LR_SCHED_OFF = "off"
LR_SCHED_LEGACY = "legacy"  # no `train__lr_sched` param: the pre-scheduler regime (constant LR)

# ── data protocol (src/schema/training.py TrainRuntime.data_seed / .val_frac) ─
DATA_SEED_PARAM = "train__data_seed"  # absent: trial__seed drew the subsample + validation split
DATA_SEED_PER_TRIAL = "per_trial"
VAL_FRAC_PARAM = "train__val_frac"  # absent: the legacy 10% hold-out
LEGACY_VAL_FRAC = "0.1"  # repr(0.1), the spelling log_transformer_trial writes
# Whether the `<xx>` language prefix reached the model (src/etl/transform_cleaning.py). Same
# literal as mlflow_naming.PARAM_LANGUAGE_TAG (this module imports nothing). Absent: every
# trial before c5db1c5 (2026-10-18), whose cleaning stripped the prefix.
LANGUAGE_TAG_PARAM = "data__language_tag"
LANGUAGE_TAG_LEGACY = "false"

# Derived (not stored) regime column: floor / peak, rounded - shape of the schedule's tail.
LR_SCHED_FLOOR_RATIO = "lr_sched_floor_ratio"

# ── run conditions that change what a result means at identical swept hp ─────
# (stored param name -> short factor name used in `blk__<name>` columns and the audit)
REGIME_PARAMS: dict[str, str] = {
    LR_SCHED_PARAM: "lr_sched",
    "train__early_stop": "early_stop",
    "train__es_min_delta": "es_min_delta",
    "model__precision": "precision",
    "model__tf32": "tf32",
    LR_SCHED_PATIENCE_PARAM: "lr_plateau_patience",
    DATA_SEED_PARAM: "data_seed",
    VAL_FRAC_PARAM: "val_frac",
    LANGUAGE_TAG_PARAM: "language_tag",
}

# What a MISSING value of a run-condition param means, where that is known rather than
# unknown ("∅"): no `train__lr_sched` row is the pre-scheduler regime; no `train__data_seed`
# row means each trial's own seed drew its split (`per_trial`); no `train__val_frac` row is
# the 10% hold-out every trial used before the param existed. Under ADJUST each shared data
# seed is its own block, so trials scored on the same validation subset are compared within
# it and legacy trials pool in `per_trial`.
REGIME_MISSING_LEVEL: dict[str, str] = {
    LR_SCHED_PARAM: LR_SCHED_LEGACY,
    DATA_SEED_PARAM: DATA_SEED_PER_TRIAL,
    VAL_FRAC_PARAM: LEGACY_VAL_FRAC,
    LANGUAGE_TAG_PARAM: LANGUAGE_TAG_LEGACY,
}
UNKNOWN_LEVEL = "∅"

# Trial children named `trial__NNN_FAILED` exit normally and so carry MLflow status FINISHED;
# a loader that filters only on status lets them in.
FAILED_TRIAL_SUFFIX = "_failed"

# Strategies for run conditions that vary inside one cell.
ADJUST = "adjust"  # keep every trial; the condition enters the model as a block (+ own curves)
FILTER = "filter"  # keep only trials at one level of the condition
AUTO = "auto"  # adjust where no axis interacts with the condition, else filter


@dataclass(frozen=True)
class CohortPolicy:
    """What to do about run conditions (`REGIME_PARAMS`) that vary within a cell.

    `strategy` is `ADJUST` or `FILTER` for `Reporter.build`; `AUTO` is resolved by
    `src.evaluation.hpo_cohort.build_with_policy`, which builds the adjusted Reporter, asks its
    own `interactions()` whether any axis or covariate behaves differently across a condition's
    levels, and falls back to `FILTER` only for the conditions where one does.
    `keep` pins the level to retain per factor name under `FILTER` (e.g. `(("lr_sched", "off"),)`);
    a varying factor with no entry keeps its most frequent level. `only` limits `FILTER` to the
    named factors and adjusts for the rest (empty = filter every varying factor).

    `strict` makes every `keep` level REQUIRED: the cell is restricted to it even when the
    factor does not vary, or is missing altogether (read as its `REGIME_MISSING_LEVEL`), and a
    cell without that level comes out empty with a note instead of falling back to the most
    frequent level. That is how a scheduler stage asks for "scheduler-on trials only" without a
    legacy-only cell silently standing in for it."""

    strategy: str = ADJUST
    keep: tuple[tuple[str, str], ...] = ()
    only: tuple[str, ...] = ()
    strict: bool = False

    def __post_init__(self) -> None:
        if self.strategy not in (ADJUST, FILTER, AUTO):
            raise ValueError(f"strategy must be one of adjust/filter/auto, got {self.strategy!r}")
