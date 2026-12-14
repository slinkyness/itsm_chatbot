"""src/evaluation/hpo_report_contrasts.py: power and level contrasts of the HPO Reporter.

`dunnett` (scipy's test with its precision warning kept as a log line) and `_ContrastsMixin`:
Q2 (`power_sufficiency`) and the per-axis tests, LS means, partial residuals and Tukey/Dunnett
groupings the level verdicts of `hpo_report_levels` are built from.
"""

from __future__ import annotations

import logging
import math
import warnings

import numpy as np
import polars as pl
from scipy.stats import dunnett as _scipy_dunnett
from scipy.stats import f as f_dist
from scipy.stats import ncf
from scipy.stats import t as t_dist
from scipy.stats import tukey_hsd

from src.evaluation.hpo_report_base import _ReporterBase
from src.evaluation.hpo_report_design import _MIN_REPS, _onehot, _rss, _stack
from src.evaluation.hpo_report_noise import _boot_omega2_vals, _partial_omega2
from src.evaluation.hpo_report_prepare import _reference_row
from src.evaluation.stats_utils import holm_correct
from src.schema.hpo_report import EFFECT_SIZE_TARGETS, EffectClass, records_frame
from src.schema.hpo_report_rows import PowerRow

log = logging.getLogger(__name__)

# Bisection of the minimum detectable effect and of the trials/point it needs: the F1 gap
# searched from _MDE_BRACKET_LO, the per-point count up to _MAX_TRIALS_PER_POINT (beyond it the
# margin counts as unreachable and _UNREACHABLE_TRIALS more trials are reported).
_BISECT_STEPS = 60
_MDE_BRACKET_LO = 1e-6
_MAX_TRIALS_PER_POINT = 1e6
_UNREACHABLE_TRIALS = 10**9


def dunnett(*samples, control):
    """scipy's Dunnett test, with its precision RuntimeWarning (near-identical groups) kept as
    a log line: the warning text starts with scipy's install path, which a notebook export
    would bake into its output."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res = _scipy_dunnett(*samples, control=control)
    for w in caught:
        if issubclass(w.category, RuntimeWarning):
            log.info("Dunnett: %s", w.message)
        else:
            warnings.warn(w.message, w.category, stacklevel=2)
    return res


class _ContrastsMixin(_ReporterBase):
    """Q2 (`power_sufficiency`) and the contrasts every verdict is built from: the per-axis
    Type-II F test and its bootstrap partial omega^2 interval, the minimum detectable effect,
    LS means at an equal-weight reference row, partial residuals, Tukey/Dunnett level groupings
    and the one-sided flip test."""

    def _axis_effect(self, axis: str) -> tuple[float, int, float, float, float]:
        """(ss_effect, df_effect, F, p, partial_omega2) for one discrete axis, adjusted for
        every other discrete axis and the continuous covariates (additive model, Type-II SS via
        full-vs-reduced RSS). The F-test denominator is Reporter's own pure-error term
        (`self._prep.ms_error`/`.df_error`, from `_fit_noise`'s point-dummy ANCOVA) rather than
        a fresh residual off this additive-only model: the standard ANOVA convention once true
        replicates exist (decision A3: previously this and `axis_levels()`'s displayed MDE/CI
        could disagree, since they used two different noise estimates). See `lack_of_fit()` for
        a diagnostic on how much the additive model's own residual would have differed."""
        p = self._prep
        y = p._y(adjusted=False)
        this = _onehot(p.dm[f"ax__{axis}"].to_numpy())
        df_effect = this.shape[1]
        if df_effect == 0 or p.df_error <= 0:
            return 0.0, 0, float("nan"), float("nan"), 0.0
        # adjustment = every other discrete axis + inherited base blocks + covariates
        reduced = _stack([np.ones((len(y), 1)), p._adjust_block(exclude_axis=axis)], len(y))
        full = np.column_stack([reduced, this])
        rss_reduced, rss_full = _rss(reduced, y), _rss(full, y)
        ss_effect = max(0.0, rss_reduced - rss_full)
        ms_error, df_err = p.ms_error, p.df_error
        f_stat = (
            (ss_effect / df_effect) / ms_error
            if ms_error == ms_error and ms_error > 0
            else float("nan")
        )
        p_val = float(f_dist.sf(f_stat, df_effect, df_err)) if f_stat == f_stat else float("nan")
        omega2 = _partial_omega2(ss_effect, df_effect, ms_error, len(y))
        return ss_effect, df_effect, f_stat, p_val, omega2

    def _axis_stats(self) -> dict[str, dict[str, float]]:
        """Every discrete axis's (ss, df, f, p_raw, omega2) via `_axis_effect`, Holm-corrected
        ONCE across every axis in this cell (decision A1): the one family `power_sufficiency()`
        and `axis_levels()` must both judge significance against, so a config never reads
        DECISIVE under one method's correction and UNDERSWEPT under the other's."""
        p = self._prep
        stats: dict[str, dict[str, float]] = {}
        for axis in p.discrete_axes:
            ss, df, f_stat, p_val, omega2 = self._axis_effect(axis)
            stats[axis] = {"ss": ss, "df": float(df), "f": f_stat, "p_raw": p_val, "omega2": omega2}
        p_holm = holm_correct(
            [stats[a]["p_raw"] for a in p.discrete_axes], alpha=self.options.alpha
        )
        for axis, ph in zip(p.discrete_axes, p_holm):
            stats[axis]["p_holm"] = ph
        return stats

    def _omega2_ci(self, axis: str) -> tuple[float, float]:
        """Percentile bootstrap CI on partial omega^2: resample rows with replacement and
        recompute. A resample is just a weighted repeat of the original rows, so all
        `n_boot` draws are solved at once as batched weighted-least-squares problems
        (`_boot_omega2_vals`) instead of one `lstsq`/`matrix_rank` call per draw."""
        p = self._prep
        rng = np.random.default_rng(self.options.seed)
        n = p.n
        y = p._y(adjusted=False)
        this = _onehot(p.dm[f"ax__{axis}"].to_numpy())
        if this.shape[1] == 0:
            return float("nan"), float("nan")
        base = _stack([np.ones((n, 1)), p._adjust_block(exclude_axis=axis)], n)
        full = np.column_stack([base, this])
        vals = _boot_omega2_vals(rng, self.options.n_boot, n, y, base, full, this.shape[1])
        lo, hi = np.quantile(vals, [self.options.alpha / 2, 1 - self.options.alpha / 2])
        return lo, hi

    def power_sufficiency(self) -> pl.DataFrame:
        """Q2: one PowerRow per discrete axis: partial omega^2 with bootstrap CI, its Cohen
        band, noncentral-F power at small/medium/large effects, the minimum detectable effect
        and the trials per point still needed (options.alpha, options.power)."""
        p = self._prep
        rows: list[PowerRow] = []
        n = p.n
        alpha, target_power = self.options.alpha, self.options.power
        axis_stats = self._axis_stats()
        for axis in p.discrete_axes:
            levels = p.dm[f"ax__{axis}"].to_numpy()
            k = len({str(v) for v in levels})
            st = axis_stats[axis]
            omega2 = st["omega2"]
            lo, hi = self._omega2_ci(axis)
            df1 = max(1, k - 1)
            df2 = p.df_error
            # power at small/medium/large via Cohen's f^2 = omega2/(1-omega2), lambda = f^2 * N
            powers: dict[str, float] = {}
            if df2 > 0:
                f_crit = float(f_dist.ppf(1 - alpha, df1, df2))
                for name, w in EFFECT_SIZE_TARGETS.items():
                    f2 = w / (1 - w)
                    lam = f2 * n
                    powers[name] = float(ncf.sf(f_crit, df1, df2, lam))
            else:
                powers = {name: float("nan") for name in EFFECT_SIZE_TARGETS}
            mde, per_point_needed, add_needed = self._mde(axis, k, df1, df2)
            n_reps = int(np.min(np.unique(levels, return_counts=True)[1])) if k else 0
            rows.append(
                PowerRow(
                    **self._keys(),
                    axis=axis,
                    effect_size=float(omega2),
                    effect_class=EffectClass.classify(omega2).value,
                    effect_ci_lo=lo,
                    effect_ci_hi=hi,
                    power_small=powers["small"],
                    power_medium=powers["medium"],
                    power_large=powers["large"],
                    mde_f1=mde,
                    n_reps=n_reps,
                    trials_per_point_needed=per_point_needed,
                    n_additional_needed=add_needed,
                    powered_medium=(
                        bool(powers["medium"] >= target_power)
                        if powers["medium"] == powers["medium"]
                        else False
                    ),
                    p_raw=st["p_raw"],
                    p_holm=st["p_holm"],
                )
            )
        return records_frame(rows, PowerRow)

    def _mde(self, axis: str, k: int, df1: int, df2: int) -> tuple[float, float, int]:
        """Minimum detectable effect (an F1 range between the two extreme levels) at
        DEFAULT_POWER, and how many trials/point would reach it. Worst-case configuration: two
        extreme levels at ±delta/2, the rest at the grand mean, so lambda = n_l * delta^2 /
        (2*sigma^2): a lower bound on power, i.e. an upper bound on the MDE
        (the power-at-a-vector decision)."""
        p = self._prep
        if df2 <= 0 or not (p.sd_within == p.sd_within) or p.sd_within <= 0 or k < 2:
            return float("nan"), float("nan"), 0
        sigma2 = p.sd_within**2
        f_crit = float(f_dist.ppf(1 - self.options.alpha, df1, df2))
        counts = np.unique(p.dm[f"ax__{axis}"].to_numpy(), return_counts=True)[1]
        n_l = float(np.min(counts))

        def power_of(delta: float, n_per: float) -> float:
            lam = n_per * delta**2 / (2 * sigma2)
            return float(ncf.sf(f_crit, df1, df2, lam))

        # MDE: bisect delta at the observed n_l
        lo_d, hi_d = _MDE_BRACKET_LO, 1.0
        for _ in range(_BISECT_STEPS):
            mid = (lo_d + hi_d) / 2
            if power_of(mid, n_l) < self.options.power:
                lo_d = mid
            else:
                hi_d = mid
        mde = (lo_d + hi_d) / 2
        # trials/point to reach the margin at target power
        margin = self.options.margin
        lo_n, hi_n = 1.0, _MAX_TRIALS_PER_POINT
        if power_of(margin, hi_n) < self.options.power:
            return mde, float("inf"), _UNREACHABLE_TRIALS
        for _ in range(_BISECT_STEPS):
            mid = (lo_n + hi_n) / 2
            if power_of(margin, mid) < self.options.power:
                lo_n = mid
            else:
                hi_n = mid
        per_point_needed = (lo_n + hi_n) / 2
        n_points = int(p.dm["point_id"].n_unique())
        add = max(0, int(math.ceil((per_point_needed - n_l))) * max(1, n_points))
        return mde, per_point_needed, add

    def _ls_means(self, axis: str) -> dict[str, float]:
        """Equal-weight, model-based least-squares means per level of `axis`: fit the additive
        model (this axis + every other discrete axis + base blocks + covariates), then evaluate
        each level at a reference row that gives every OTHER factor's levels EQUAL weight
        (`1/n_levels` per drop-first dummy) and covariates at their mean. Equal, not observed,
        weights, so a level that happened to co-occur with a good setting more often (sweep
        history) is not credited for it (as the retired hpo_stats engine's `_ls_mean_rows` did)."""
        p = self._prep
        y = p._y(adjusted=False)
        n = p.n
        a_vals = p.dm[f"ax__{axis}"].to_numpy().astype(str)
        a_levels = sorted(set(a_vals))
        if not a_levels:
            return {}
        if len(a_levels) == 1:
            return {a_levels[0]: float(y.mean())}
        a_rest = a_levels[1:]
        A = np.column_stack([(a_vals == c).astype(float) for c in a_rest])
        other_cols = [f"ax__{a}" for a in p.discrete_axes if a != axis] + [
            f"blk__{b}" for b in p.base_axes
        ]
        o_blocks: list[np.ndarray] = []
        for col in other_cols:
            vals = p.dm[col].to_numpy().astype(str)
            lv = sorted(set(vals))
            if len(lv) < 2:
                continue
            for c in lv[1:]:
                o_blocks.append((vals == c).astype(float))
        O = np.column_stack(o_blocks) if o_blocks else np.empty((n, 0))
        C = p._cov_matrix()
        X = _stack([np.ones((n, 1)), A, O, C], n)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        out: dict[str, float] = {}
        for level in a_levels:
            # _reference_row builds the identical [intercept, A-cols, O-cols, C-cols] row this
            # X uses (equal-weight over every other factor, covariates at their mean) - shared
            # with src/evaluation/hpo_bayes.py so a Bayesian model fit over the same layout can
            # reconstruct an absolute level mean from its own coefficients the same way.
            row, _ = _reference_row(p, axis, level)
            out[level] = float(row @ beta)
        return out

    def _partial_resid(self, axis: str) -> np.ndarray:
        """Partial-residual response for `axis`: y with the fitted contribution of everything
        ELSE (other axes + base blocks + covariates) removed but this axis's own contribution
        added back, recentred on the grand mean. Grouping this by level and running Tukey/Dunnett
        gives an ADJUSTED simultaneous comparison rather than a marginal one: the significance
        counterpart of the equal-weight LS-mean."""
        p = self._prep
        y = p._y(adjusted=False)
        n = p.n
        this = _onehot(p.dm[f"ax__{axis}"].to_numpy())
        if this.shape[1] == 0:
            return y.copy()
        adj = p._adjust_block(exclude_axis=axis)
        X = _stack([np.ones((n, 1)), adj, this], n)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        k = 1 + adj.shape[1]
        contrib = this @ beta[k : k + this.shape[1]]
        return (y - X @ beta) + contrib + float(y.mean())

    def _rank_groups(
        self, group_col: str, values: np.ndarray, winner: str | None = None
    ) -> dict | None:
        """Tukey-HSD all-pairwise + Dunnett-vs-best over adjusted values grouped by
        `group_col`. Returns per-group means/CIs, the winner, each group's gap to the winner
        with its simultaneous Tukey CI and Dunnett p, and the winner-set (groups Dunnett cannot
        separate from the argmax). None when fewer than two groups have >= _MIN_REPS."""
        p = self._prep
        codes = p.dm[group_col].to_numpy().astype(str)
        groups: dict[str, np.ndarray] = {}
        for c in sorted(set(codes)):
            v = values[codes == c]
            if len(v) >= _MIN_REPS:
                groups[c] = v
        if len(groups) < 2:
            return None
        names = list(groups)
        samples = [groups[c] for c in names]
        means = {c: float(np.mean(v)) for c, v in groups.items()}
        # winner can be fixed by the caller (e.g. the LS-mean argmax) so the displayed winner and
        # the Dunnett control agree; otherwise the adjusted-mean argmax.
        winner = (
            winner
            if (winner is not None and winner in groups)
            else max(means, key=lambda k: means[k])
        )
        conf = 1 - self.options.alpha

        tk = tukey_hsd(*samples)
        ci = tk.confidence_interval(confidence_level=conf)
        wi = names.index(winner)
        # dunnett vs the winner as control
        others = [c for c in names if c != winner]
        dunnett_p = {c: float("nan") for c in names}
        if others:
            res = dunnett(*[groups[c] for c in others], control=groups[winner])
            for c, pv in zip(others, np.atleast_1d(res.pvalue)):
                dunnett_p[c] = float(pv)

        per_group = {}
        for i, c in enumerate(names):
            diff = means[c] - means[winner]
            per_group[c] = {
                "mean": means[c],
                "n": len(groups[c]),
                "diff_vs_winner": diff,
                "tukey_lo": float(ci.low[i, wi]),
                "tukey_hi": float(ci.high[i, wi]),
                "dunnett_p": dunnett_p[c],
                # a group stays in the winner set when it is NOT significantly below the best
                "in_winner_set": (c == winner) or (dunnett_p[c] >= self.options.alpha),
            }
        # simultaneous upper bound on the largest pairwise gap (for TOST-style flatness)
        max_gap_hi = float(np.max(np.abs(ci.high)))
        return {
            "winner": winner,
            "per_group": per_group,
            "winner_set": [c for c in names if per_group[c]["in_winner_set"]],
            "max_gap_hi": max_gap_hi,
        }

    def _flip_p(
        self, means: dict[str, float], counts: dict[str, int], local: str, global_winner: str
    ) -> float:
        """One-sided p that `local` beats `global_winner` within one partner level, using the
        cell's pooled replicate sd on df_error. NaN when the two coincide or it is untestable."""
        p = self._prep
        if local == global_winner or global_winner not in means:
            return float("nan")
        s = p.sd_within
        if not (s == s and s > 0) or p.df_error <= 0:
            return float("nan")
        se = s * math.sqrt(1.0 / counts[local] + 1.0 / counts[global_winner])
        tstat = (means[local] - means[global_winner]) / se
        return float(t_dist.sf(tstat, p.df_error))
