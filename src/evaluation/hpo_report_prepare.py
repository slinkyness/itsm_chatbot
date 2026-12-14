"""src/evaluation/hpo_report_prepare.py: the HPO Reporter's prepared design and frame transforms.

`_Prepared` is the equal-grounds design `Reporter.build` resolves once (one row per
complete-case trial) with its derived views (`pinned`, `sliced`, `windowed`, `partitions`);
`_CohortNote` the audit line `confounds()` renders. The frame transforms `hpo_report_build`
applies on the way: the effective learning rate under the LR scheduler, the strict cohort
prefilter, the run-condition regime factors, the `layer_spec` fold and the `fusion_mode`
reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
import polars as pl

from src.evaluation.hpo_report_design import _cov_block, _cov_columns, _het_block, _onehot, _stack
from src.evaluation.hpo_report_noise import _fit_noise
from src.hpo.hpo_search_space import fold_fusion_mode_expr
from src.schema.cohort import (
    FILTER,
    LR_AXIS,
    LR_SCHED_FLOOR_PARAM,
    LR_SCHED_FLOOR_RATIO,
    LR_SCHED_ON,
    LR_SCHED_PARAM,
    LR_SCHED_PEAK_PARAM,
    REGIME_MISSING_LEVEL,
    REGIME_PARAMS,
    UNKNOWN_LEVEL,
    CohortPolicy,
)
from src.schema.hpo_report import LR_PEAK_HISTORY_COLUMN, ConfoundAction
from src.schema.mlflow_naming import _TRIAL_PARAM_RENAME

# The aliased sh1 pair folded into one `layer_spec` factor (see _prepare / _fold_layer_spec).
_LAYER_AGG = "layer_aggregation"
_N_LAYERS = "n_layers"
_LAYER_SPEC = "layer_spec"
# The sh3 conditioning pair folded into one `fusion_mode` factor - the same aliasing
# problem layer_spec solves, in the other direction. Since 2026-09-04 the sampler
# draws fusion_mode and DERIVES the pair (hpo_search_space.unfold_fusion_mode), so
# new runs log all three; runs from before then log only the pair, and would drop out
# of every sh3 report on the complete-case filter if fusion_mode were not reconstructed.
# See _derive_fusion_mode (history comparability of the narrowed fusion axis).
_FUSION_POINT = "fusion_point"
_CASCADE_MODE = "cascade_mode"
_FUSION_MODE = "fusion_mode"
# Observed levels an audit line lists (most frequent first) before it stops.
_SHOWN_LEVELS = 8
# Tolerance (relative to the bound) a modelling-scale value may sit outside a range edge.
_BOUND_TOL = 1e-9


@dataclass(frozen=True)
class _CohortNote:
    """One audit line `Reporter.confounds()` renders for a run condition (`kind="regime"`) or for
    the learning-rate axis under the LR scheduler (`kind="runtime"`): what varied and what was
    done about it (`handling`). `values` carries the observed levels as `"level:count"` strings,
    or a single explanatory string."""

    column: str
    kind: str
    handling: ConfoundAction
    values: tuple[str, ...]
    n_levels: int = 1


@dataclass(frozen=True)
class _Prepared:
    """The equal-grounds design, resolved once. `dm` has one row per complete-case trial:
    `run_id`, `y` (the resolved target), `y_adj` (covariate+block-adjusted), `point_id`, one
    `ax__<axis>` string column per discrete axis, one `cov__<name>` float column (modeling scale,
    log10 for log axes) per continuous covariate (declared continuous axes plus `sample_abs` when
    it varies), and one `blk__<axis>` string column per inherited base-config axis carried from a
    prior stage. `base_key` labels each trial's whole inherited base; `sample_abs` is the raw
    training size for the read-time pin."""

    family: str
    target: str
    dm: pl.DataFrame
    discrete_axes: list[str]
    continuous_axes: list[str]
    cont_specs: dict[str, tuple[str, float, float]]  # axis -> (kind, declared_lo, declared_hi)
    reachable_axes: list[str]
    reachable_points: set[tuple[str, ...]]
    ms_error: float
    df_error: int
    sd_within: float
    cov_cols: list[str] = field(default_factory=list)  # cov__ columns for the ANCOVA
    base_axes: list[str] = field(default_factory=list)  # inherited base-config axes (blk__ cols)
    sample_abs_varies: bool = False
    # Noise-floor-ONLY covariates (decision A5) - widen _fit_noise's point-dummy design but
    # never cov_cols/y_adj. See _fit_noise's docstring for the mediator-bias reasoning.
    noise_quad_cov_cols: list[str] = field(default_factory=list)
    noise_linear_cov_cols: list[str] = field(default_factory=list)
    # Head-set-change audit (decision A2) - only ever set on a global-target Reporter.
    head_set_varies: bool = False
    head_set_n_distinct: int = 0
    head_set_values: list[str] = field(default_factory=list)
    # (factor column, covariate column) pairs that carry their own covariate curve - chosen once
    # by `_select_heterogeneity` and carried through every derived view (pinned/sliced/partition).
    het_pairs: tuple[tuple[str, str], ...] = ()
    # Run conditions (src/schema/cohort.py::REGIME_PARAMS) adjusted for as `blk__` columns. They sit
    # in `base_axes` so every adjustment/reference-row path treats them as blocks, but are NOT part
    # of `base_key` - `partitions()` / `base_homogeneous()` are about inherited base configs only.
    regime_axes: list[str] = field(default_factory=list)
    # Audit lines `Reporter.confounds()` renders for the run conditions and the LR axis.
    cohort_notes: tuple["_CohortNote", ...] = ()

    @property
    def n(self) -> int:
        """Number of complete-case trials (rows of dm)."""
        return self.dm.height

    def _y(self, adjusted: bool = True) -> np.ndarray:
        return self.dm["y_adj" if adjusted else "y"].to_numpy()

    @cached_property
    def _cov_parts(self) -> tuple[np.ndarray, np.ndarray]:
        """(shared-curve columns, heterogeneity columns) of the covariate block. Cached per
        instance: `replace()` builds a new instance, so a derived view never sees a parent's."""
        covs = {c: self.dm[c].to_numpy() for c in self.cov_cols}
        return _cov_block(covs, self.n), _het_block(self.dm, self.het_pairs)

    def _cov_matrix(self, include_het: bool = True) -> np.ndarray:
        """The covariate adjustment block: shared curves, plus (by default) the per-level curves
        of the factors `_select_heterogeneity` flagged. `include_het=False` is the baseline the
        axis x covariate interaction test is measured against."""
        shared, het = self._cov_parts
        return _stack([shared, het] if include_het else [shared], self.n)

    def cov_slice(self, cov_col: str) -> slice:
        """Columns of `_cov_matrix()` holding `cov_col`'s shared curve (its heterogeneity columns
        sit after all shared ones and are located by `het_pairs`)."""
        start = 0
        for c in self.cov_cols:
            width = _cov_columns(self.dm[c].to_numpy()).shape[1]
            if c == cov_col:
                return slice(start, start + width)
            start += width
        raise KeyError(cov_col)

    def cov_reference(self) -> np.ndarray:
        """Covariate part of an equal-weight reference row, aligned with `_cov_matrix()`:
        the column means of the shared curves, and zero for every heterogeneity column: those
        are a factor's dummy times a curve centred over all rows, so averaged over the pooled
        covariate distribution at any weighting of the factor's levels they vanish. (The plain
        column mean would instead weight the levels by how often they were sampled.)"""
        shared, het = self._cov_parts
        return np.concatenate(
            [shared.mean(axis=0) if shared.shape[1] else np.empty(0), np.zeros(het.shape[1])]
        )

    def _discrete_dummies(self, axes: list[str]) -> np.ndarray:
        blocks = [_onehot(self.dm[f"ax__{a}"].to_numpy()) for a in axes]
        blocks = [b for b in blocks if b.shape[1] > 0]
        return np.column_stack(blocks) if blocks else np.empty((self.n, 0))

    def _block_dummies(self) -> np.ndarray:
        """Dummies for the inherited base-config axes: always included in the adjustment set so a
        cell that pools different bases estimates stage-axis effects WITHIN base. Constant (single
        base) → empty, so the partitioned path pays nothing."""
        blocks = [_onehot(self.dm[f"blk__{b}"].to_numpy()) for b in self.base_axes]
        blocks = [b for b in blocks if b.shape[1] > 0]
        return np.column_stack(blocks) if blocks else np.empty((self.n, 0))

    def _adjust_block(self, exclude_axis: str | None = None) -> np.ndarray:
        """The full adjustment block [other discrete axes + base blocks + covariates] used to
        control everything except `exclude_axis` (None → include every discrete axis)."""
        others = [a for a in self.discrete_axes if a != exclude_axis]
        parts = [self._discrete_dummies(others), self._block_dummies(), self._cov_matrix()]
        parts = [p for p in parts if p.shape[1] > 0]
        return np.column_stack(parts) if parts else np.empty((self.n, 0))

    def pinned(self, value: float) -> "_Prepared":
        """A view restricted to one `sample_abs` value: the size becomes constant, so its
        covariate drops out and the noise floor is refit on the subset. Returns self unchanged
        when `sample_abs` is absent or already constant, or an empty-dm view when nothing matches.
        """
        if "sample_abs" not in self.dm.columns or not self.sample_abs_varies:
            return self
        dm = self.dm.filter(pl.col("sample_abs") == value)
        cov_cols = [c for c in self.cov_cols if c != "cov__sample_abs"]
        het_pairs = tuple(p for p in self.het_pairs if p[1] in cov_cols)
        if dm.is_empty():
            return replace(
                self, dm=dm, cov_cols=cov_cols, het_pairs=het_pairs, sample_abs_varies=False
            )
        ms_error, df_error, sd_within, y_adj = _fit_noise(
            dm,
            self.base_axes,
            cov_cols,
            noise_quad_cov_cols=tuple(self.noise_quad_cov_cols),
            noise_linear_cov_cols=tuple(self.noise_linear_cov_cols),
            het_pairs=het_pairs,
        )
        dm = dm.with_columns(pl.Series("y_adj", y_adj))
        return replace(
            self,
            dm=dm,
            cov_cols=cov_cols,
            het_pairs=het_pairs,
            sample_abs_varies=False,
            ms_error=ms_error,
            df_error=df_error,
            sd_within=sd_within,
        )

    def sliced(self, axis: str, level: str) -> "_Prepared":
        """A view restricted to one LEVEL of one discrete axis: a stage's own `ax__` axis or
        an inherited `blk__` base axis: refitting the noise floor on the subset, the same
        pattern `pinned()` uses for a `sample_abs` value. The execution mechanism behind
        `Reporter.sliced`: conditions any accessor (most usefully `range_resolution()`) on one
        level of an axis a continuous covariate may interact with (`interactions()`'s
        axis×covariate rows say when that matters), instead of reading one marginal answer
        across every level. `discrete_axes`/`continuous_axes` are left unchanged: same choice
        `pinned()` makes for `cov_cols` staying put where it's still meaningful; the now-constant
        axis just yields a degenerate, harmless single-level row wherever it's still evaluated."""
        col = (
            f"ax__{axis}"
            if f"ax__{axis}" in self.dm.columns
            else f"blk__{axis}" if f"blk__{axis}" in self.dm.columns else None
        )
        if col is None:
            raise ValueError(f"{axis!r} is not a discrete axis or base axis on this Reporter")
        dm = self.dm.filter(pl.col(col) == level)
        if dm.is_empty():
            return replace(self, dm=dm)
        ms_error, df_error, sd_within, y_adj = _fit_noise(
            dm,
            self.base_axes,
            self.cov_cols,
            noise_quad_cov_cols=tuple(self.noise_quad_cov_cols),
            noise_linear_cov_cols=tuple(self.noise_linear_cov_cols),
            het_pairs=self.het_pairs,
        )
        dm = dm.with_columns(pl.Series("y_adj", y_adj))
        return replace(self, dm=dm, ms_error=ms_error, df_error=df_error, sd_within=sd_within)

    def windowed(self, bounds: dict[str, tuple[float, float]]) -> "_Prepared":
        """A view restricted to the trials whose continuous covariates all lie inside `bounds`
        ({covariate: (lo, hi)} on the modelling scale, `cov__` prefix omitted), refitting the
        noise floor on the subset like `sliced()`. The covariates keep varying inside their
        window, so they stay in the adjustment set. The execution mechanism behind
        `Reporter.in_region`."""
        expr = pl.lit(True)
        for cov, (lo, hi) in bounds.items():
            col = f"cov__{cov}"
            if col not in self.dm.columns:
                raise ValueError(f"{cov!r} is not a continuous covariate on this Reporter")
            tol = _BOUND_TOL * max(1.0, abs(lo), abs(hi))
            expr = expr & pl.col(col).is_between(lo - tol, hi + tol)
        dm = self.dm.filter(expr)
        if dm.is_empty():
            return replace(self, dm=dm)
        ms_error, df_error, sd_within, y_adj = _fit_noise(
            dm,
            self.base_axes,
            self.cov_cols,
            noise_quad_cov_cols=tuple(self.noise_quad_cov_cols),
            noise_linear_cov_cols=tuple(self.noise_linear_cov_cols),
            het_pairs=self.het_pairs,
        )
        dm = dm.with_columns(pl.Series("y_adj", y_adj))
        return replace(self, dm=dm, ms_error=ms_error, df_error=df_error, sd_within=sd_within)

    def partitions(self) -> dict[str, "_Prepared"]:
        """Split by the inherited base-config tuple, one `_Prepared` per distinct base with its
        noise floor refit on the subset. `{"" : self}` when there is no base (single-launch cell,
        sh1, tfidf), so a caller always gets a dict, one entry in the common homogeneous case."""
        if not self.base_axes or self.dm.is_empty() or self.dm["base_key"].n_unique() <= 1:
            key = self.dm["base_key"][0] if self.dm.height else ""
            return {key: self}
        out: dict[str, _Prepared] = {}
        for bk in sorted(self.dm["base_key"].unique().to_list()):
            sub = self.dm.filter(pl.col("base_key") == bk)
            ms, dfe, sd, y_adj = _fit_noise(
                sub,
                self.base_axes,
                self.cov_cols,
                noise_quad_cov_cols=tuple(self.noise_quad_cov_cols),
                noise_linear_cov_cols=tuple(self.noise_linear_cov_cols),
                het_pairs=self.het_pairs,
            )
            sub = sub.with_columns(pl.Series("y_adj", y_adj))
            out[bk] = replace(self, dm=sub, ms_error=ms, df_error=dfe, sd_within=sd)
        return out


def _reference_row(
    prep: _Prepared,
    axis: str,
    level: str,
    *,
    other_axes: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """The equal-weight-over-other-factors reference row `Reporter._ls_means` evaluates each
    level at, factored out so `src/evaluation/hpo_bayes.py` can reconstruct an absolute level mean from
    its OWN model's coefficients (e.g. `BayesianRidge`) fit over the identical column layout:
    `axis` set to `level` (a drop-first dummy selecting it, or the implicit dropped-first
    reference level when `level` is that one), every OTHER discrete axis (and inherited base
    axis, unless `other_axes` narrows this) at an EQUAL-weight mixture across its own levels
    (`1/n_levels` per drop-first dummy, not the observed frequency, so a level that happened
    to co-occur with a good setting more often in sweep history is not credited for it), and
    every continuous covariate at its cell mean. Returns `(row, column_names)` so a caller can
    verify alignment against whichever design matrix used this exact column order to fit its
    coefficients: column order is [intercept, axis's own drop-first dummies, other-axes'/base
    drop-first dummies in `other_cols` order, covariates in `prep.cov_cols` order]."""
    a_vals = prep.dm[f"ax__{axis}"].to_numpy().astype(str)
    a_levels = sorted(set(a_vals))
    a_rest = a_levels[1:] if len(a_levels) > 1 else []
    a_row = [1.0 if c == level else 0.0 for c in a_rest]
    names = ["intercept"] + [f"ax__{axis}={c}" for c in a_rest]
    other = other_axes if other_axes is not None else [a for a in prep.discrete_axes if a != axis]
    other_cols = [f"ax__{a}" for a in other] + [f"blk__{b}" for b in prep.base_axes]
    o_row: list[float] = []
    for col in other_cols:
        vals = prep.dm[col].to_numpy().astype(str)
        lv = sorted(set(vals))
        if len(lv) < 2:
            continue
        for c in lv[1:]:
            o_row.append(1.0 / len(lv))
            names.append(f"{col}={c}")
    c_mean = prep.cov_reference()
    names.extend(prep.cov_cols)
    row = np.concatenate([[1.0], np.array(a_row), np.array(o_row), c_mean])
    return row, names


def _empty_prep(
    family, target, discrete_axes, continuous_axes, cont_specs, reachable_axes, reachable_points
) -> _Prepared:
    empty_schema = {"run_id": pl.Utf8, "y": pl.Float64, "y_adj": pl.Float64, "point_id": pl.Utf8}
    for a in discrete_axes:
        empty_schema[f"ax__{a}"] = pl.Utf8
    for a in continuous_axes:
        empty_schema[f"cov__{a}"] = pl.Float64
    return _Prepared(
        family=family,
        target=target,
        dm=pl.DataFrame(schema=empty_schema),
        discrete_axes=[],
        continuous_axes=[],
        cont_specs={},
        reachable_axes=reachable_axes,
        reachable_points=reachable_points,
        ms_error=float("nan"),
        df_error=0,
        sd_within=float("nan"),
    )


def _apply_effective_lr(dm: pl.DataFrame) -> tuple[pl.DataFrame, int, int]:
    """Replace the `learning_rate` column with the LR the optimiser actually saw: the schedule's
    peak (`train__lr_sched_peak`, else the SQL gate's `lr_peak_history`) for trials that ran under
    the scheduler, the sampled value otherwise (scheduler off, or a run from before the
    scheduler existed: its LR was constant and equal to the sampled one). Returns
    `(dm, n_scheduler_on, n_on_without_a_recoverable_peak)`; the latter get a null LR and fall out
    of the complete-case filter, rather than being fitted at a value that never reached the optimiser.

    Only the PEAK is used: the realised per-epoch trajectory depends on plateau shrinks and
    early stopping, i.e. on the outcome (see src/schema/cohort.py)."""
    null = pl.lit(None, dtype=pl.Float64)

    def num(col: str) -> pl.Expr:
        return pl.col(col).cast(pl.Float64, strict=False) if col in dm.columns else null

    on = (pl.col(LR_SCHED_PARAM) == LR_SCHED_ON) if LR_SCHED_PARAM in dm.columns else pl.lit(False)
    applied = pl.coalesce([num(LR_SCHED_PEAK_PARAM), num(LR_PEAK_HISTORY_COLUMN)])
    n_on, n_unrecoverable = dm.select(
        on.sum().fill_null(0).alias("n_on"),
        (on & applied.is_null()).sum().fill_null(0).alias("n_u"),
    ).row(0)
    out = dm.with_columns(pl.when(on).then(applied).otherwise(num(LR_AXIS)).alias(LR_AXIS))
    return out, int(n_on), int(n_unrecoverable)


def _strict_prefilter(
    dm: pl.DataFrame, policy: CohortPolicy
) -> tuple[pl.DataFrame, list[_CohortNote], set[str]]:
    """Apply `policy`'s REQUIRED levels (`strict` FILTER keeps) before anything else in
    `_prepare` looks at the trials: the learning-rate decision (how many distinct applied peaks
    exist) must be made on the trials that will actually be modelled, not on legacy trials a
    scheduler-only cell is about to drop. A missing param reads as its `REGIME_MISSING_LEVEL`,
    so a legacy-only cell is emptied rather than skipped. Returns (dm, notes, factors applied)."""
    if policy.strategy != FILTER or not policy.strict:
        return dm, [], set()
    short_to_stored = {short: stored for stored, short in REGIME_PARAMS.items()}
    notes: list[_CohortNote] = []
    applied: set[str] = set()
    for short, level in policy.keep:
        if policy.only and short not in policy.only:
            continue
        stored = short_to_stored.get(short)
        if stored is None:
            continue
        missing = REGIME_MISSING_LEVEL.get(stored, UNKNOWN_LEVEL)
        expr = (
            pl.col(stored).cast(pl.Utf8).fill_null(missing)
            if stored in dm.columns
            else pl.lit(missing)
        )
        counts = dm.select(expr.alias("v")).group_by("v").len()
        by_freq = sorted(
            zip(counts["v"].to_list(), counts["len"].to_list()), key=lambda t: (-t[1], t[0])
        )
        before = dm.height
        dm = dm.filter(expr == level)
        notes.append(
            _CohortNote(
                short,
                "regime",
                ConfoundAction.FILTER,
                (
                    *(f"{lv}:{n}" for lv, n in by_freq[:_SHOWN_LEVELS]),
                    f"required {level}, dropped {before - dm.height}"
                    + ("; no trial at the required level" if dm.is_empty() else ""),
                ),
                len(by_freq),
            )
        )
        applied.add(short)
    return dm, notes, applied


def _regime_factors(
    dm: pl.DataFrame,
    policy: CohortPolicy,
    extra: dict[str, pl.Expr] | None = None,
    skip: set[str] | frozenset[str] = frozenset(),
) -> tuple[pl.DataFrame, list[str], list[_CohortNote]]:
    """Turn the run conditions that VARY inside the cell into `blk__<name>` factor columns
    (`ADJUST`, the default) or restrict the cell to one level of each (`FILTER`). Returns
    `(dm, adjusted factor names, audit notes)`: a note per condition that exists at all, so a
    constant condition is on the record too (handling NONE).

    A missing value takes its known meaning from `REGIME_MISSING_LEVEL` (no `train__lr_sched` is
    "legacy", the pre-scheduler constant-LR regime, distinct from an explicit "off"; no
    `train__data_seed` is "per_trial"; no `train__val_frac` is the legacy 0.1); any other
    missing value is "∅". `extra` adds
    factor expressions the caller derived (the distinct applied LRs of a scheduler cell)."""
    exprs: dict[str, pl.Expr] = {}
    for stored, short in REGIME_PARAMS.items():
        if stored in dm.columns and dm[stored].drop_nulls().len() > 0:
            fill = REGIME_MISSING_LEVEL.get(stored, UNKNOWN_LEVEL)
            exprs[short] = pl.col(stored).cast(pl.Utf8).fill_null(fill)
    if LR_SCHED_FLOOR_PARAM in dm.columns and LR_SCHED_PEAK_PARAM in dm.columns:
        ratio = (
            pl.col(LR_SCHED_FLOOR_PARAM).cast(pl.Float64, strict=False)
            / pl.col(LR_SCHED_PEAK_PARAM).cast(pl.Float64, strict=False)
        ).round(4)
        exprs[LR_SCHED_FLOOR_RATIO] = ratio.cast(pl.Utf8).fill_null(UNKNOWN_LEVEL)
    exprs.update(extra or {})

    keep = dict(policy.keep)
    for short in skip:
        exprs.pop(short, None)  # already restricted by _strict_prefilter, which noted it
    axes: list[str] = []
    notes: list[_CohortNote] = []
    for short, expr in exprs.items():
        counts = dm.select(expr.alias("v")).group_by("v").len()
        by_freq = sorted(
            zip(counts["v"].to_list(), counts["len"].to_list()), key=lambda t: (-t[1], t[0])
        )
        shown = tuple(f"{lv}:{n}" for lv, n in by_freq[:_SHOWN_LEVELS])
        if len(by_freq) < 2:
            notes.append(_CohortNote(short, "regime", ConfoundAction.NONE, shown, len(by_freq)))
            continue
        if policy.strategy == FILTER and (not policy.only or short in policy.only):
            levels = [lv for lv, _ in by_freq]
            chosen = keep[short] if keep.get(short) in levels else levels[0]
            before = dm.height
            dm = dm.filter(expr == chosen)
            notes.append(
                _CohortNote(
                    short,
                    "regime",
                    ConfoundAction.FILTER,
                    (*shown, f"kept {chosen}, dropped {before - dm.height}"),
                    len(by_freq),
                )
            )
        else:  # ADJUST (and AUTO, which build_with_policy resolves before it gets here)
            dm = dm.with_columns(expr.alias(f"blk__{short}"))
            axes.append(short)
            notes.append(_CohortNote(short, "regime", ConfoundAction.ADJUST, shown, len(by_freq)))
    return dm, axes, notes


def _fold_layer_spec_column(dm: pl.DataFrame, prefix: str) -> pl.DataFrame:
    """Fold the {prefix}layer_aggregation/{prefix}n_layers pair of columns (assumed
    already present: callers check both halves of the pair before calling) into one
    {prefix}layer_spec column ("last@1" or "{agg}@{n}").

    The DataFrame half of the layer_aggregation x n_layers fold _prepare applies
    twice: once to this stage's own declared axes (ax__ prefix) and once to its
    inherited base-config axes (blk__ prefix): previously two near-identical inline
    `pl.when(...).then("last@1").otherwise(pl.concat_str(...))` blocks differing only
    in this prefix. See _fold_layer_spec for the matching fold over the
    reachable-point registry (ax__ side only: base-config axes have no reachable-grid
    concept of their own)."""
    return dm.with_columns(
        pl.when(pl.col(f"{prefix}{_LAYER_AGG}") == "last")
        .then(pl.lit("last@1"))
        .otherwise(pl.concat_str([f"{prefix}{_LAYER_AGG}", f"{prefix}{_N_LAYERS}"], separator="@"))
        .alias(f"{prefix}{_LAYER_SPEC}")
    )


def _fold_layer_spec(
    axes: list[str], points: set[tuple[str, ...]]
) -> tuple[list[str], set[tuple[str, ...]]]:
    """Fold the layer_aggregation/n_layers positions of a reachable point set into one
    `layer_spec` level ("last@1" or "{agg}@{n}"), deduping, so the reachable grid uses the same
    combined axis dm does and coverage counts the same 7 levels, not the aliased cross-product."""
    if _LAYER_AGG not in axes or _N_LAYERS not in axes:
        return axes, points
    la_i, nl_i = axes.index(_LAYER_AGG), axes.index(_N_LAYERS)
    keep = [a for a in axes if a not in (_LAYER_AGG, _N_LAYERS)]
    new_axes = sorted(keep + [_LAYER_SPEC])
    folded: set[tuple[str, ...]] = set()
    for pt in points:
        spec = "last@1" if pt[la_i] == "last" else f"{pt[la_i]}@{pt[nl_i]}"
        base = {a: pt[i] for i, a in enumerate(axes) if a not in (_LAYER_AGG, _N_LAYERS)}
        base[_LAYER_SPEC] = spec
        folded.add(tuple(base[a] for a in new_axes))
    return new_axes, folded


def _derive_fusion_mode(pw: pl.DataFrame) -> pl.DataFrame:
    """Fill a missing/null `fusion_mode` from the stored (fusion_point, cascade_mode) pair.

    The branching rule itself (fusion_point == "post" -> "post", else cascade_mode,
    including the deliberate historical "hard" fourth level) is
    `hpo_search_space.fold_fusion_mode_expr`: the exact inverse of that module's
    `unfold_fusion_mode`, shared with `db_migrate._backfill_fusion_mode`'s equivalent
    derivation so the rule can't drift between the two. This function only owns
    resolving which columns (canonical or stored `model__` spellings) to feed it, and
    the flat-corpus case: a flat corpus stores no fusion_point at all (corpus_force
    omits it), so the null falls through to cascade_mode and yields "independent",
    the same value the sampler forces there.

    There is no opt-out flag, unlike `combine_layer_spec`. Turning this off would not
    give a more granular view; it would empty every sh3 report over pre-2026-09-04
    history, because `fusion_mode` is a declared axis and `_prepare` complete-cases on
    the declared axes. A toggle whose "off" position silently drops the data is worse
    than no toggle.
    """
    have = {c for c in (_FUSION_MODE, _FUSION_POINT, _CASCADE_MODE) if c in pw.columns}
    # Also accept the stored spellings: fusion_point/cascade_mode are not declared
    # axes at sh3 any more, so _prepare pivots them under their model__ names.
    stored = {
        _FUSION_POINT: _TRIAL_PARAM_RENAME[_FUSION_POINT],
        _CASCADE_MODE: _TRIAL_PARAM_RENAME[_CASCADE_MODE],
    }
    src = {c: (c if c in have else stored[c]) for c in (_FUSION_POINT, _CASCADE_MODE)}
    if src[_CASCADE_MODE] not in pw.columns:
        return pw  # nothing to derive from - leave it to the caller's complete-case
    fp = (
        pl.col(src[_FUSION_POINT])
        if src[_FUSION_POINT] in pw.columns
        else pl.lit(None, dtype=pl.Utf8)
    )
    derived = fold_fusion_mode_expr(fp, pl.col(src[_CASCADE_MODE]))
    if _FUSION_MODE in pw.columns:
        # Coalesce, never overwrite: a run that logged fusion_mode itself is
        # authoritative over anything reconstructed from its own derived outputs.
        return pw.with_columns(pl.col(_FUSION_MODE).fill_null(derived).alias(_FUSION_MODE))
    return pw.with_columns(derived.alias(_FUSION_MODE))
