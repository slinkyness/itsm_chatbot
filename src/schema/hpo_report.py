"""src/schema/hpo_report.py: shared vocabulary, options and frame shapes for the HPO Reporter.

`src/evaluation/hpo_report.py`'s `Reporter` answers seven questions about one
`(stage, corpus, model_name[, head])` HPO cell (plus a cross-model comparison at
`(stage, corpus)`), and emits both a numerical frame to visualize and a human-readable
report. This module holds the shared vocabulary (the enums that keep the naming consistent
across every evaluation), the options, the frame shapes and the config-selection results;
the per-question result records are in the sibling `src/schema/hpo_report_rows.py`.

Convention, matching `src/schema/training.py`: stdlib `@dataclass(frozen=True)`, not pydantic
(pydantic is kept for process boundaries, see `src/schema/__init__.py`). Every record reuses
`RowMixin` below, so `records_frame(rows, Record)` is the single way a frame is built from
records, and a degenerate/thin-input result is always a correctly-typed *zero-row* frame
with the same schema as the happy path (never a bare `pl.DataFrame()`, whose missing columns
break every downstream concat and filter).

Verdict/action/class fields are stored as their enum *value* (a plain `str`) so a polars frame
stays clean; the enums below are the allowed-value vocabulary the producing code validates
against and the report layer renders from.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any, ClassVar

import polars as pl

from src.schema.cohort import CohortPolicy
from src.schema.display_names import ALPHA

# Resampling seed every HPO statistics default starts from (`ReportOptions`, `hpo_probe.ProbeSpec`,
# `BayesOptions`); their family-wise error rate is display_names.ALPHA.
DEFAULT_SEED = 20260824
# `runs` column the SQL cohort gate adds: max of the per-epoch `loss__lr` history, the fallback
# for scheduler-on trials that logged no `train__lr_sched_peak` param.
LR_PEAK_HISTORY_COLUMN = "lr_peak_history"


@dataclass
class TrialFrames:
    """`src.tracking.trial_frames.load_trial_pair_raw`'s return shape: three normalized frames
    instead of one wide, sparse one. `runs` stays wide (one row per trial, a fixed column set);
    `metrics`/`params` are long (run_id, metric|param, value) because most metric/param keys only
    apply to a fraction of runs (a tfidf run has no global metric; different stages declare
    different params): pivoting them all into columns up front means most cells are null.
    Callers that need a wide slice (chiefly design_matrix) filter to the keys they need and
    pivot just those.

    The one definition: the loader, the statistics engines and the eda/ notebooks (whose
    browser export can import this polars-only module directly) all use it.

    Attributes:
        runs: One row per child trial. Utf8 columns run_id, run_name, status, artifact_uri,
            model_family, stage, corpus (the parent's, else the child's, else "unknown"),
            head (null for joint-model trials), model_name, parent_run_id, source_name
            (mlflow.source.name, see `device_label`), plus one per requested extra tag;
            start_time (Int64, epoch ms), sample_abs (Float64, the parent's sample size, null
            when the parent logged none), trial_order (0-based by start_time within the
            parent); lr_peak_history (Float64, often null) when the cohort gate is on;
            params_missing (List[Utf8]) / params_complete (Boolean) when params are verified.
            Empty (no columns) when nothing matched.
        metrics: Long (run_id: Utf8, metric: Utf8, value: Float64), `metric` a
            `{base}__{head}__{lang}__{agg}` key; declared-but-missing metrics appear as
            null-value rows when the loader verifies metrics.
        params: Long (run_id: Utf8, param: Utf8, value: Utf8), values left as MLflow's
            strings; callers cast the params they pivot out.
    """

    runs: pl.DataFrame
    metrics: pl.DataFrame
    params: pl.DataFrame


def _default_n_boot() -> int:
    """2000 resamples natively; 200 under Pyodide. `power_sufficiency`'s bootstrap
    (`src/evaluation/hpo_report_noise.py::_boot_omega2_vals`) costs O(n_boot * n_rows * n_axis_cols^2)
    per axis per Reporter.build() cell: confirmed directly to still take 9+ minutes of CPU on a
    real, uncapped live-DB pull (~28K runs) even with this module's own vectorized (BLAS
    matmul, not per-draw loop) implementation. Native sessions have real multi-core CPU to
    spend on that for a one-off comprehensive analysis; Pyodide's single-threaded WASM sandbox
    does not, and unlike the *input* row count (which a viewer should be able to trust is the
    real, full data), n_boot only controls the CI's own precision: a smaller value costs
    nothing but a slightly wider interval, so it's the right lever to cut for WASM specifically."""
    return 200 if sys.platform == "emscripten" else 2000


class RowMixin:
    """`as_row()` derived from the dataclass's own field list.

    Every record here emits a polars row whose keys are exactly its field names, in
    declaration order, so hand-writing `as_row` meant restating the field list a second
    time. `dataclasses.fields` already holds that list in the right order; the two places a
    record deviates are declared as class attributes instead:

    `_AS_ROW_FLATTEN`: nested records merged INTO the parent row rather than nested under
    their own key. Their keys are appended after every plain field. Column order is part of
    the emitted frame's contract, so the mixin reproduces that placement rather than the
    declaration position.

    `_AS_ROW_LIST`: fields holding a `list` of records, mapped through each element's own
    `as_row()` so the value is a list of plain dicts polars can store.

    Anything not named in either is passed through untouched.
    """

    _AS_ROW_FLATTEN: ClassVar[tuple[str, ...]] = ()
    _AS_ROW_LIST: ClassVar[tuple[str, ...]] = ()

    def as_row(self) -> dict[str, Any]:
        """The record as one polars-ready row: {field name: value} in declaration order,
        list-of-record fields mapped to lists of dicts, flattened records' keys last."""
        row: dict[str, Any] = {}
        for f in fields(self):  # type: ignore[arg-type]
            if f.name in self._AS_ROW_FLATTEN:
                continue
            value = getattr(self, f.name)
            row[f.name] = (
                [item.as_row() for item in value] if f.name in self._AS_ROW_LIST else value
            )
        for name in self._AS_ROW_FLATTEN:
            row.update(getattr(self, name).as_row())
        return row


def empty_records_frame(record_cls: Any) -> pl.DataFrame:
    """The zero-row frame of a record class: one column per dataclass field, in order."""
    return pl.DataFrame({f.name: [] for f in fields(record_cls)})


def records_frame(rows: list, record_cls: Any) -> pl.DataFrame:
    """Typed frame from records: always the record's full schema, even when `rows` is empty,
    so a degenerate result never crashes a downstream select or join."""
    return pl.DataFrame([r.as_row() for r in rows]) if rows else empty_records_frame(record_cls)


# ── shared vocabulary ─────────────────────
# One vocabulary for every evaluation, so a level verdict on one axis reads the same as on
# another and the report's language never drifts between sections.


class LevelVerdict(str, Enum):
    """Per-axis (and per-configuration) verdict. Decision order is fixed and not negotiable
    (a design decision of the HPO statistics engine): the first that applies wins, top to bottom.

      FIXED, only one level was ever run AND the declared space admits only that one
                     (e.g. fusion_mode on the flat corpus): nothing to choose, so nothing
                     unsettled. A single observed level of an axis that could vary is
                     INSUFFICIENT.
      INSUFFICIENT: aliased / too few replicated levels / no residual df. Nothing can be said.
      UNSTABLE: a real effect whose winner moves across the rest of the config
                     (a strong interaction the additive ranking can't be trusted through).
      FLAT: equivalence asserted inside the margin. Safe to freeze.
      DECISIVE: significant AND adequately powered.
      UNDERSWEPT: interval wider than the margin: neither "different" nor "the same".
    """

    DECISIVE = "DECISIVE"
    FLAT = "FLAT"
    UNDERSWEPT = "UNDERSWEPT"
    UNSTABLE = "UNSTABLE"
    INSUFFICIENT = "INSUFFICIENT"
    FIXED = "FIXED"


class RangeAction(str, Enum):
    """What to do with a continuous axis's sampled range next sweep. Precedence
    (the resolve-ranges decision): hug→WIDEN, flat→FREEZE, confidently-narrower→CLIP,
    else HOLD."""

    WIDEN = "WIDEN"
    CLIP = "CLIP"
    HOLD = "HOLD"
    FREEZE = "FREEZE"


# Partial-omega^2 targets the power / sufficiency check evaluates against, so Q2's
# "high enough for a medium effect" has one shared definition of small/medium/large.
EFFECT_SIZE_TARGETS: dict[str, float] = {"small": 0.01, "medium": 0.06, "large": 0.14}


class EffectClass(str, Enum):
    """Cohen's conventional bands for partial omega^2 (`EFFECT_SIZE_TARGETS`, .01/.06/.14 =
    small/medium/large), the same benchmark `DEFAULT_INTERACTION_OMEGA2` is set against. Below
    .01 is NEGLIGIBLE, an effect too small to have been worth sweeping for."""

    NEGLIGIBLE = "negligible"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"

    @classmethod
    def classify(cls, omega2: float) -> "EffectClass":
        """The band of one partial omega^2 estimate; None or NaN reads as NEGLIGIBLE."""
        if omega2 is None or omega2 != omega2:  # NaN
            return cls.NEGLIGIBLE
        if omega2 >= EFFECT_SIZE_TARGETS["large"]:
            return cls.LARGE
        if omega2 >= EFFECT_SIZE_TARGETS["medium"]:
            return cls.MEDIUM
        if omega2 >= EFFECT_SIZE_TARGETS["small"]:
            return cls.SMALL
        return cls.NEGLIGIBLE


class ConfoundAction(str, Enum):
    """How the Reporter handled a non-swept factor that varied across a cell's trials.
    `PARTITION`: an inherited base-config axis; split the cell by it (`build_partitioned`).
    `COVARY` (`sample_abs`, ANCOVA-adjusted by default. `PIN`) `sample_abs` restricted to one
    value at read time. `REPORT`: flagged only (e.g. a mid-cell head-set change,
    `kind="head_set"`, which nothing else corrects, or a learning rate the LR scheduler made
    inert). `ADJUST`: a run condition (`kind="regime"`: LR scheduler on/off, early stopping,
    precision…) that varied, kept in the cell as a block so the comparison is within-condition.
    `FILTER` (the same, but the cell was restricted to one level (`CohortPolicy`). `NONE`) the
    factor was homogeneous, nothing to do."""

    PARTITION = "partition"
    COVARY = "covary"
    PIN = "pin"
    REPORT = "report"
    ADJUST = "adjust"
    FILTER = "filter"
    NONE = "none"


class SolverAction(str, Enum):
    """Cross-head solver-selection recommendation for a tfidf solver (the fan-out over
    `model_name`). BEST is the solver that wins or ties for best in the most heads; DROP is a
    solver significantly beaten by the head winner in EVERY head it appears (never in any head's
    winner set): safe to drop from future sweeps; KEEP is competitive in at least one head;
    INSUFFICIENT means the solver never reached the minimum rep count in ANY head (too few
    completed trials to compare at all): distinct from KEEP, which asserts it WAS measured and
    held its own."""

    BEST = "BEST"
    KEEP = "KEEP"
    DROP = "DROP"
    INSUFFICIENT = "INSUFFICIENT"


@dataclass(frozen=True)
class ReportOptions(RowMixin):
    """Tuning knobs shared across the Reporter's evaluations, one place instead of scattered
    magic numbers. Defaults keep the retired hpo_stats engine's module constants so results
    stay comparable with its earlier reports: `margin=0.01` F1 (the freeze/swing threshold every verdict is judged
    against), `alpha=0.05`, `power=0.80`, `interaction_omega2=0.02` (below Cohen-small,
    deliberately conservative), and reduced resample counts callers can splat for fast tests."""

    margin: float = 0.01
    alpha: float = ALPHA
    power: float = 0.80
    interaction_omega2: float = 0.02
    conformal_alpha: float = 0.10
    n_boot: int = field(default_factory=_default_n_boot)
    n_mc: int = field(default_factory=_default_n_boot)
    seed: int = DEFAULT_SEED
    # Fold the aliased layer_aggregation x n_layers pair into one `layer_spec` factor (levels
    # like "concat_h@2", with "last@1" a single level) - the honest encoding, since
    # normalize_layer_agg forces n_layers=1 when layer_aggregation=="last", making the two
    # collinear. False keeps them as separate axes so the aliasing can be inspected directly.
    combine_layer_spec: bool = True
    # Widen ONLY the noise-floor ANCOVA (_fit_noise's point-dummy-saturated design) with
    # epochs_run/early_stopped covariates (decision A5) - never the axis-effect adjustment
    # set, which would risk mediator bias (epochs_run is plausibly caused by some of the very
    # axes being tested, not an exogenous confound like sample_abs). Off switch for direct
    # before/after comparison, not a permanent dual code path.
    adjust_noise_for_epochs: bool = True
    # Give a factor its OWN covariate curve where the data show the covariate effect differs by
    # level (ngram x C, regime x learning rate): without it that heterogeneity sits in the error
    # term and inflates every interval, so a null axis cannot be declared FLAT. Selection is by
    # the family-wise `alpha` (see `_select_heterogeneity`). Off switch for before/after comparison.
    model_heterogeneity: bool = True
    # What to do about run conditions that vary inside the cell (LR scheduler on/off, early
    # stopping, precision…). Default: keep every trial and adjust for the condition. `filter`
    # restricts the cell to one level; `auto` is resolved by hpo_cohort.build_with_policy.
    cohort: CohortPolicy = field(default_factory=CohortPolicy)
    # Fit the learning-rate axis on the LR the optimiser saw (the scheduler's peak where one ran)
    # rather than on the sampled value. Off only to reproduce the naive fit for comparison.
    effective_lr: bool = True
    # Drop trials whose value on a declared discrete axis is none of its declared levels (with
    # an `off_space` cohort note) instead of one-hot encoding each stray value as its own level.
    drop_off_space: bool = True
    # Verdict rules (2026-10-14). The defaults reproduce the original engine; selection
    # (hpo_config_selection.selection_options) opts into the alternatives.
    # decisive_rule: "mde" = significant axis AND winner-to-worst gap >= the MDE (the axis
    # matters); "winner_set" = significant axis AND every level Dunnett cannot separate from
    # the winner is equivalent to it within the margin (the carried level loses at most the
    # margin to any alternative: a clear winner, or a practically tied top).
    decisive_rule: str = "mde"
    # unstable_rule: "argmax" = any partner level whose raw local argmax differs flips the axis
    # to UNSTABLE; "tested" = only a local winner that beats the global winner there by a
    # one-sided pooled-sd t-test (Holm over the axis's partner levels) does.
    unstable_rule: str = "argmax"
    # settle_rule (config_winner): "conformal" = the conformal PREDICTION-interval width of one
    # fresh run must fall inside the margin (unreachable unless sd_within < ~margin/3.3);
    # "mean_ci" = the CI half-width of the best configuration's MEAN must.
    settle_rule: str = "conformal"

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("decisive_rule", self.decisive_rule, ("mde", "winner_set")),
            ("unstable_rule", self.unstable_rule, ("argmax", "tested")),
            ("settle_rule", self.settle_rule, ("conformal", "mean_ci")),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


@dataclass(frozen=True)
class HpoReport(RowMixin):
    """The Reporter's whole numerical output for one cell: the frames a visualizer renders,
    one per question, each carrying the four cell-key columns. `numerical()` concatenates
    these into one tidy long frame; this bundle keeps them addressable by question too. No
    `as_row()` use (it bundles frames, not one row's fields), but subclassing RowMixin keeps
    the module's one-base-class convention."""

    _AS_ROW_FLATTEN: ClassVar[tuple[str, ...]] = ()
    _AS_ROW_LIST: ClassVar[tuple[str, ...]] = ()

    coverage: "object" = None
    power: "object" = None
    range_resolution: "object" = None
    config_winner: "object" = None
    axis_levels: "object" = None
    interactions: "object" = None
    stable_winners: "object" = None
    lack_of_fit: "object" = None


# ── config-selection result shapes ─────────────────────
# hpo/hpo_config_selection.py's own results - what a (stage, corpus, model_name[, head]) cell's
# Reporter evaluation gets BOILED DOWN TO for the next stage's launch (one resolved
# base_config/range_overrides), as opposed to the per-question rows (Reporter's raw,
# un-boiled-down numerical output). Kept here, not in hpo_config_selection.py itself, for the
# same reason as every other record in this module: a caller reading a resolved config's shape
# shouldn't have to import the (heavier, Reporter-importing) module that produces it.


@dataclass(frozen=True)
class PoolingResolution:
    """What `Reporter.interactions()` said about whether pooling was safe for each axis a
    resolution needed a winner/range for, and what was done about it. `tested_against` is every
    base_key/covariate name checked at all; `flagged` is axis -> which of those it actually
    interacted with; `fallback_used` is axis -> "pooled" | "partitioned:<base_key>" |
    "sliced:sample_abs=<value>" | "region:<covariate>=[lo,hi],..." (a swept continuous
    covariate: the verdict is read inside its near-optimal region, see
    hpo_config_selection._resolve_region_fallback), the last two joined by "+" when both apply."""

    tested_against: list[str] = field(default_factory=list)
    flagged: dict[str, list[str]] = field(default_factory=dict)
    fallback_used: dict[str, str] = field(default_factory=dict)

    def render(self) -> str:
        """One-line summary for logs and tags, e.g. "lr<-batch_size=partitioned:batch_size"."""
        if not self.flagged:
            return "pooled (no interaction flagged)"
        parts = [
            f"{axis}<-{','.join(partners)}={self.fallback_used.get(axis, '?')}"
            for axis, partners in sorted(self.flagged.items())
        ]
        return "; ".join(parts)


@dataclass(frozen=True)
class InheritedStageConfig:
    """`hpo_config_selection.resolve_stage_config`'s result. `base_config`/`range_overrides`
    slot directly into `hpo_search_space.sample_stage_hp(base_config=..., range_overrides=...)`,
    unchanged shape from what `load_best_stage_config` used to hand `base_config` alone.
    `tags`/`params`/`metrics` are pre-split for `mlflow.set_tags`/`log_params`/`log_metrics`
    respectively."""

    base_config: dict[str, Any]
    range_overrides: dict[str, Any]
    settled: bool
    pooling: PoolingResolution
    tags: dict[str, str]
    params: dict[str, str]
    metrics: dict[str, float]
    # axis -> why it's unresolved (empty when settled) - structured, for
    # downstream reports; every finding is also logged directly
    # at the point it's discovered (hpo_config_selection._resolve_cell), not
    # carried as text here.
    unresolved_axes: dict[str, str] = field(default_factory=dict)


def skipped_stage_config(*, settled: bool = False) -> InheritedStageConfig:
    """The empty `InheritedStageConfig` `hpo_config_selection.resolve_sweep_config` returns when
    there's nothing to resolve, either no prior stage exists at all (settled=True: there was
    never anything unsettled about it) or --fixed_params already pins every axis the prior stage
    would resolve (settled=False: genuinely unresolved, just not worth a Reporter build to prove
    it). Either way base_config/range_overrides stay empty: --fixed_params/--clip_ranges are
    what populate the real per-trial config, applied downstream by
    hpo_search_space.sample_stage_hp/resolve_effective_space, not duplicated here."""
    return InheritedStageConfig(
        base_config={},
        range_overrides={},
        settled=settled,
        pooling=PoolingResolution(),
        tags={},
        params={},
        metrics={},
    )


@dataclass(frozen=True)
class TfidfInheritedBounds:
    """`hpo_config_selection.resolve_tfidf_overrides`'s result. `continuous_bounds` slots into
    `src.model.tfidf_model.resolve_distributions(proposed_bounds=...)` (WIDEN/CLIP/HOLD axes only);
    `fixed_continuous` is the FREEZE-collapsed axes, meant to remove that axis from the sampled
    distribution entirely rather than pass it a (now pointless) narrow range;
    `discrete_overrides` slots into the same function's `discrete_overrides` param."""

    continuous_bounds: dict[str, tuple[float, float]]
    fixed_continuous: dict[str, float]
    discrete_overrides: dict[str, list]
    settled: bool
    pooling: PoolingResolution
    tags: dict[str, str]
    params: dict[str, str]
    metrics: dict[str, float]
    unresolved_axes: dict[str, str] = field(default_factory=dict)
