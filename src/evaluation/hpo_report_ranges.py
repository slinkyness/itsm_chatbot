"""src/evaluation/hpo_report_ranges.py: continuous ranges, lack of fit, training-size checks.

`_RangesMixin` answers Q3 (`range_resolution`: widen, clip, hold or freeze each continuous
axis), the lack-of-fit diagnostic of the additive model, and whether the winners and the noise
floor hold across `sample_abs` sizes.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy.stats import binomtest
from scipy.stats import f as f_dist
from scipy.stats import levene, norm, tukey_hsd

from src.evaluation.hpo_report_base import _MIN_REGION_DRAWS, _MIN_TOP_TRIALS, _TOP_PCT
from src.evaluation.hpo_report_conformal import _ConfigWinnerMixin
from src.evaluation.hpo_report_design import (
    _MIN_REPS,
    _descale,
    _fit_spline,
    _rss,
    _spline_df,
    _stack,
)
from src.evaluation.hpo_report_noise import _single_threaded_blas
from src.evaluation.hpo_report_prepare import _BOUND_TOL
from src.schema.hp_registry import is_log_scale
from src.schema.hpo_report import RangeAction, records_frame
from src.schema.hpo_report_rows import LackOfFitRow, RegionRow, StableWinnerRow, VarianceDriftRow

# The boundary band a top trial must fall inside to count as hugging a bound.
_BOUNDARY_FRAC = 0.10
# A range is clipped when the region worth keeping is narrower than this share of what was sampled.
_CLIP_SPAN_FRAC = 0.6
# Quantile edges of the bins the flatness check compares (5 edges: quartile bins).
_FLAT_BIN_EDGES = 5
# Points of the grid the eps-optimal range is read off.
_RANGE_GRID_POINTS = 200


class _RangesMixin(_ConfigWinnerMixin):
    """Q3 (`range_resolution`) for the continuous axes, the lack-of-fit diagnostic, and the two
    training-size checks (`sample_abs_stability`, `sample_abs_variance_drift`)."""

    def lack_of_fit(self) -> LackOfFitRow:
        """Whole-cell diagnostic: compares the additive-only model's residual (the source
        `_axis_effect` used to draw its error term from) against the point-dummy pure-error
        term `_fit_noise` computes (the source `_axis_effect` uses now). A `sigma_ratio` near
        1 means the additive model already captures the structure; well above 1 means real,
        unmodeled lack-of-fit (typically an interaction) is present, so every DECISIVE verdict
        in this cell should be read with that in mind. Pure diagnostic: does not gate any
        verdict itself."""
        p = self._prep
        keys = self._keys()
        nan = float("nan")
        if p.n == 0 or p.df_error <= 0:
            return LackOfFitRow(
                **keys,
                ss_lack_of_fit=nan,
                df_lack_of_fit=0,
                ms_lack_of_fit=nan,
                ss_pure_error=nan,
                df_pure_error=p.df_error,
                ms_pure_error=p.ms_error,
                f_stat=nan,
                p_value=nan,
                lack_of_fit_detected=False,
                sigma_ratio=nan,
            )
        y = p._y(adjusted=False)
        axes = p.discrete_axes
        # Same three-line additive-model construction interactions() already builds - the
        # model nested inside _fit_noise's point-dummy design, so RSS_additive - SS_pure_error
        # is the classical (always non-negative) lack-of-fit sum of squares.
        additive_base = _stack(
            [np.ones((p.n, 1)), p._discrete_dummies(axes), p._block_dummies(), p._cov_matrix()],
            p.n,
        )
        rss_add = _rss(additive_base, y)
        rank_add = int(np.linalg.matrix_rank(additive_base)) if additive_base.shape[1] else 1
        df_add_error = max(0, p.n - rank_add)
        ss_pure_error = p.ms_error * p.df_error
        df_lof = df_add_error - p.df_error
        if df_lof <= 0:
            return LackOfFitRow(
                **keys,
                ss_lack_of_fit=0.0,
                df_lack_of_fit=0,
                ms_lack_of_fit=nan,
                ss_pure_error=ss_pure_error,
                df_pure_error=p.df_error,
                ms_pure_error=p.ms_error,
                f_stat=nan,
                p_value=nan,
                lack_of_fit_detected=False,
                sigma_ratio=nan,
            )
        ss_lof = max(0.0, rss_add - ss_pure_error)
        ms_lof = ss_lof / df_lof
        f_stat = ms_lof / p.ms_error if p.ms_error == p.ms_error and p.ms_error > 0 else nan
        p_val = float(f_dist.sf(f_stat, df_lof, p.df_error)) if f_stat == f_stat else nan
        detected = bool(p_val == p_val and p_val < self.options.alpha)
        sigma_ratio = (
            math.sqrt(ms_lof / p.ms_error)
            if p.ms_error == p.ms_error and p.ms_error > 0 and ms_lof == ms_lof and ms_lof >= 0
            else nan
        )
        return LackOfFitRow(
            **keys,
            ss_lack_of_fit=ss_lof,
            df_lack_of_fit=df_lof,
            ms_lack_of_fit=ms_lof,
            ss_pure_error=ss_pure_error,
            df_pure_error=p.df_error,
            ms_pure_error=p.ms_error,
            f_stat=f_stat,
            p_value=p_val,
            lack_of_fit_detected=detected,
            sigma_ratio=sigma_ratio,
        )

    def range_resolution(self) -> pl.DataFrame:
        """Q3: per continuous axis, how the top trials spread over the sampled span (span ratio
        with bootstrap CI), whether they hug a bound, whether the range is flat, and the
        resulting RangeAction (WIDEN | CLIP | HOLD | FREEZE) with proposed bounds (RegionRow
        frame). `effective_*` are on the modelling scale (log10 for log-uniform axes),
        `proposed_*` in natural units. An axis with fewer than 8 trials or no spread gets a
        HOLD row with reason "too few/degenerate draws"."""
        p = self._prep
        rows: list[RegionRow] = []
        if not p.continuous_axes:
            return records_frame([], RegionRow)
        rng = np.random.default_rng(self.options.seed)
        y = p._y(adjusted=False)
        for axis in p.continuous_axes:
            x = p.dm[f"cov__{axis}"].to_numpy()  # modeling scale (log10 for log axes)
            kind, dec_lo, dec_hi = p.cont_specs[axis]
            eff_lo, eff_hi = float(np.min(x)), float(np.max(x))
            dec_lo_s = math.log10(dec_lo) if is_log_scale(kind) and dec_lo > 0 else dec_lo
            dec_hi_s = math.log10(dec_hi) if is_log_scale(kind) and dec_hi > 0 else dec_hi
            span = eff_hi - eff_lo
            if span <= 0 or len(x) < _MIN_REGION_DRAWS:
                rows.append(
                    self._null_region(axis, kind, eff_lo, eff_hi, "too few/degenerate draws")
                )
                continue
            n_top = max(_MIN_TOP_TRIALS, int(math.ceil(_TOP_PCT * len(x))))
            top_idx = np.argsort(y)[-n_top:]
            top_x = x[top_idx]
            span_ratio = float((top_x.max() - top_x.min()) / span)
            # bootstrap CI on span_ratio - pure order statistics, batched over all n_boot
            # draws at once instead of resampling/argsorting one draw per loop iteration.
            span_lo: float
            span_hi: float
            bi = rng.integers(0, len(x), size=(self.options.n_boot, len(x)))
            yt, xt = y[bi], x[bi]
            ti = np.argsort(yt, axis=1)[:, -n_top:]
            tx = np.take_along_axis(xt, ti, axis=1)
            s = xt.max(axis=1) - xt.min(axis=1)
            num = tx.max(axis=1) - tx.min(axis=1)
            boots = np.divide(num, s, out=np.full(s.shape, np.nan), where=s > 0)
            span_lo, span_hi = np.nanquantile(
                boots, [self.options.alpha / 2, 1 - self.options.alpha / 2]
            )
            # boundary hug (top trials pressed against an effective bound)
            band = _BOUNDARY_FRAC * span
            hug_lo = self._binom_hug((top_x <= eff_lo + band).sum(), n_top)
            hug_hi = self._binom_hug((top_x >= eff_hi - band).sum(), n_top)
            # flatness - are binned means equivalent within the margin
            flat = self._range_flat(x, y)
            action, plo, phi = self._range_action(
                kind,
                eff_lo,
                eff_hi,
                dec_lo_s,
                dec_hi_s,
                top_x,
                span_hi,
                hug_lo,
                hug_hi,
                flat,
                eps_hull=self._eps_optimal_range(axis),
            )
            rows.append(
                RegionRow(
                    **self._keys(),
                    axis=axis,
                    range_action=action.value,
                    proposed_lo=plo,
                    proposed_hi=phi,
                    effective_lo=eff_lo,
                    effective_hi=eff_hi,
                    span_ratio=span_ratio,
                    span_ci_lo=float(span_lo),
                    span_ci_hi=float(span_hi),
                    hug_lo=hug_lo,
                    hug_hi=hug_hi,
                    flat=flat,
                    reason="",
                )
            )
        return records_frame(rows, RegionRow)

    def _null_region(self, axis, kind, lo, hi, reason) -> RegionRow:
        """HOLD row for an axis too thin to resolve. `lo`/`hi` arrive in modelling scale
        (log10 on log axes); `proposed_*` go out in natural units like every `_range_action`
        row, `effective_*` stay in modelling scale like theirs."""
        return RegionRow(
            **self._keys(),
            axis=axis,
            range_action=RangeAction.HOLD.value,
            proposed_lo=_descale(kind, lo),
            proposed_hi=_descale(kind, hi),
            effective_lo=lo,
            effective_hi=hi,
            span_ratio=float("nan"),
            span_ci_lo=float("nan"),
            span_ci_hi=float("nan"),
            hug_lo=False,
            hug_hi=False,
            flat=False,
            reason=reason,
        )

    def _binom_hug(self, hits: int, n: int) -> bool:
        """A boundary hug: more top trials sit in the boundary band than the band's width would
        produce by chance (one-sided binomial against the expected _BOUNDARY_FRAC rate)."""
        if n == 0:
            return False
        pv = binomtest(int(hits), n, _BOUNDARY_FRAC, alternative="greater").pvalue
        return bool(pv < self.options.alpha)

    def _range_flat(self, x: np.ndarray, y: np.ndarray) -> bool:
        """Quantile-bin the axis and ask whether the bin means are equivalent within the margin
        (the continuous counterpart of a discrete axis's TOST flatness). Reuses the Tukey
        simultaneous bound over the bins."""
        try:
            edges = np.quantile(x, np.linspace(0, 1, _FLAT_BIN_EDGES))
            edges = np.unique(edges)
            if len(edges) < 3:
                return False
            bins = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            samples = [y[bins == b] for b in range(len(edges) - 1)]
            samples = [s for s in samples if len(s) >= _MIN_REPS]
            if len(samples) < 2:
                return False
            tk = tukey_hsd(*samples)
            ci = tk.confidence_interval(confidence_level=1 - self.options.alpha)
            return bool(float(np.max(np.abs(ci.high))) < self.options.margin)
        except Exception:
            return False

    def _eps_optimal_range(self, axis: str) -> tuple[float, float] | None:
        """Hull (modelling scale) of the confidence set of epsilon-optimal values of a continuous
        axis: every x that cannot be ruled out, at the family-wise alpha, from being within
        `options.margin` of the best value. The proposal is an estimate of {x : f(x) >= f* - eps},
        so it must keep that whole set (recall: it feeds checkpoint deletion) and drop what is
        clearly worse (precision).

        f is the axis's own spline curve in the additive adjustment model (every other discrete
        axis, base block, covariate curve and selected per-level curve fitted alongside it, held at
        the equal-weight / pooled-covariate reference), with pointwise SE from that fit.
        The set is `{x : f(x) + z*se(x) >= max_x'(f(x') - z*se(x')) - margin}`: the LOWER bound at
        the maximiser, not its point estimate, because the maximum of a noisy curve is biased up
        by selection and a point-estimate threshold lands on the recall edge.

        None where the data cannot support a spline in this covariate (fewer than
        `_SPLINE_MIN_ROWS_PER_DF * 3` rows, or tied x): the caller falls back to the top-trial hull.
        """
        p = self._prep
        cov = f"cov__{axis}"
        if cov not in p.dm.columns or cov not in p.cov_cols:
            return None
        xs = p.dm[cov].to_numpy()
        df = _spline_df(xs)
        spline = _fit_spline(xs, df) if df else None
        if spline is None:
            return None
        st, mean = spline
        y = p._y(adjusted=False)
        n = p.n
        design = _stack(
            [
                np.ones((n, 1)),
                p._discrete_dummies(p.discrete_axes),
                p._block_dummies(),
                p._cov_matrix(),
            ],
            n,
        )
        # reference row: equal weight over every other factor's levels (same convention as
        # _reference_row), covariates at their pooled reference - then this axis's columns swapped
        # for the spline evaluated on a grid
        ref: list[float] = [1.0]
        for col in [f"ax__{a}" for a in p.discrete_axes] + [f"blk__{b}" for b in p.base_axes]:
            n_lv = len(set(p.dm[col].to_numpy().astype(str)))
            if n_lv > 1:
                ref.extend([1.0 / n_lv] * (n_lv - 1))
        ref_row = np.concatenate([np.array(ref), p.cov_reference()])
        if len(ref_row) != design.shape[1]:
            return None
        own = p.cov_slice(cov)
        grid = np.linspace(float(xs.min()), float(xs.max()), _RANGE_GRID_POINTS)
        grid_rows = np.tile(ref_row, (len(grid), 1))
        grid_rows[:, len(ref) + own.start : len(ref) + own.stop] = (
            st.transform(grid.reshape(-1, 1)) - mean
        )

        with _single_threaded_blas():
            beta, *_ = np.linalg.lstsq(design, y, rcond=None)
            resid = y - design @ beta
            rank = int(np.linalg.matrix_rank(design))
            if n - rank <= 0:
                return None
            sigma2 = float(resid @ resid) / (n - rank)
            cov_beta = sigma2 * np.linalg.pinv(design.T @ design)
        fhat = grid_rows @ beta
        se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", grid_rows, cov_beta, grid_rows), 0.0))
        z = float(norm.ppf(1 - self.options.alpha / 2))
        keep = grid[(fhat + z * se) >= (fhat - z * se).max() - self.options.margin]
        if keep.size == 0:
            return None
        return float(keep.min()), float(keep.max())

    def _range_action(
        self,
        kind,
        eff_lo,
        eff_hi,
        dec_lo,
        dec_hi,
        top_x,
        span_hi,
        hug_lo,
        hug_hi,
        flat,
        eps_hull: tuple[float, float] | None = None,
    ) -> tuple[RangeAction, float, float]:
        clipped = eff_lo > dec_lo + _BOUND_TOL or eff_hi < dec_hi - _BOUND_TOL
        # precedence: hug → WIDEN, flat → FREEZE, confidently-narrower → CLIP, else HOLD
        if hug_lo or hug_hi:
            lo = dec_lo if (hug_lo and clipped) else eff_lo
            hi = dec_hi if (hug_hi and clipped) else eff_hi
            return RangeAction.WIDEN, _descale(kind, lo), _descale(kind, hi)
        if flat:
            return RangeAction.FREEZE, _descale(kind, eff_lo), _descale(kind, eff_hi)
        if eps_hull is not None:
            # the epsilon-optimal set is already a confidence set, so no further bootstrap gate:
            # clip iff it is materially narrower than what was sampled
            lo, hi = eps_hull
            if (hi - lo) < _CLIP_SPAN_FRAC * (eff_hi - eff_lo):
                return RangeAction.CLIP, _descale(kind, lo), _descale(kind, hi)
            return RangeAction.HOLD, _descale(kind, eff_lo), _descale(kind, eff_hi)
        if span_hi == span_hi and span_hi < _CLIP_SPAN_FRAC:
            return (
                RangeAction.CLIP,
                _descale(kind, float(top_x.min())),
                _descale(kind, float(top_x.max())),
            )
        return RangeAction.HOLD, _descale(kind, eff_lo), _descale(kind, eff_hi)

    def sample_abs_stability(self) -> pl.DataFrame:
        """Does an axis's winner change across the observed `sample_abs` sizes? The existing
        axis×`cov__sample_abs` row in `interactions()` only tests the LINEAR trend of F1 on
        log10(sample_abs): weak power against a non-monotonic rank flip with the 2-3 sizes
        typically observed. Reuses `stable_winners()`'s own reference-point convention rather
        than inventing a new one: the reference is NOT the largest single size (which may
        itself have the sparsest grid coverage and fewest replicates per point, since bigger
        runs are typically fewer and pricier) but the winner from the full, unpinned,
        sample_abs-covaried `axis_levels()`: the same "maximal-data global, conditioned-subset
        local" shape `stable_winners()` already uses for axis×axis partners. Expensive
        (per-size `axis_levels()` fan-out), not run by default in `bundle()`/`numerical()`/
        `report()`."""
        p = self._prep
        if not p.sample_abs_varies or "sample_abs" not in p.dm.columns:
            return records_frame([], StableWinnerRow)
        global_levels = self.axis_levels()
        rows: list[StableWinnerRow] = []
        sizes = sorted(p.dm["sample_abs"].drop_nulls().unique().to_list())
        for axis in p.discrete_axes:
            g_sub = global_levels.filter(pl.col("axis") == axis)
            if g_sub.is_empty():
                continue
            g_win = g_sub.filter(pl.col("is_winner"))
            global_winner = g_win["level"][0] if not g_win.is_empty() else ""
            for size in sizes:
                local = self.view(size).axis_levels()
                l_sub = local.filter(pl.col("axis") == axis)
                if l_sub.is_empty():
                    continue
                l_win = l_sub.filter(pl.col("is_winner"))
                local_winner = l_win["level"][0] if not l_win.is_empty() else ""
                local_mean = float(l_win["ls_mean"][0]) if not l_win.is_empty() else float("nan")
                g_here = l_sub.filter(pl.col("level") == global_winner)
                global_mean_here = (
                    float(g_here["ls_mean"][0]) if not g_here.is_empty() else float("nan")
                )
                rows.append(
                    StableWinnerRow(
                        **self._keys(),
                        axis=axis,
                        partner="sample_abs",
                        partner_level=str(size),
                        global_winner=global_winner,
                        local_winner=local_winner,
                        winner_holds=bool(local_winner == global_winner),
                        local_best_mean=local_mean,
                        global_winner_mean_here=global_mean_here,
                    )
                )
        return records_frame(rows, StableWinnerRow)

    def sample_abs_variance_drift(self) -> VarianceDriftRow:
        """Does the noise floor itself change with `sample_abs`? Brown-Forsythe
        (`scipy.stats.levene(center="median")`) on within-point deviations computed
        SEPARATELY per `sample_abs` group (y minus that group's OWN per-point_id mean),
        never on raw y, so a genuine between-size mean shift is never mistaken for a variance
        change. A standard `scipy.stats` test applied fresh to a new grouping variable: no code from
        the retired hpo_stats engine involved."""
        p = self._prep
        keys = self._keys()
        if not p.sample_abs_varies or "sample_abs" not in p.dm.columns:
            return VarianceDriftRow(
                **keys,
                n_sizes=0,
                sizes=[],
                stat=float("nan"),
                p_value=float("nan"),
                variance_drift=False,
                sd_within_by_size=[],
            )
        sizes = sorted(p.dm["sample_abs"].drop_nulls().unique().to_list())
        deviations: list[np.ndarray] = []
        sd_by_size: list[float] = []
        for size in sizes:
            sub = p.dm.filter(pl.col("sample_abs") == size)
            y = sub["y"].to_numpy()
            pids = sub["point_id"].to_numpy()
            dev = (
                np.concatenate([y[pids == pid] - y[pids == pid].mean() for pid in set(pids)])
                if len(pids)
                else np.empty(0)
            )
            deviations.append(dev)
            sd_by_size.append(float(np.std(dev, ddof=0)) if len(dev) else float("nan"))
        usable = [d for d in deviations if len(d) >= 2]
        if len(usable) < 2:
            return VarianceDriftRow(
                **keys,
                n_sizes=len(sizes),
                sizes=[str(s) for s in sizes],
                stat=float("nan"),
                p_value=float("nan"),
                variance_drift=False,
                sd_within_by_size=sd_by_size,
            )
        stat, p_val = levene(*usable, center="median")
        return VarianceDriftRow(
            **keys,
            n_sizes=len(sizes),
            sizes=[str(s) for s in sizes],
            stat=float(stat),
            p_value=float(p_val),
            variance_drift=bool(p_val == p_val and p_val < self.options.alpha),
            sd_within_by_size=sd_by_size,
        )
