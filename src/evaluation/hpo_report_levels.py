"""src/evaluation/hpo_report_levels.py: axis levels, interactions and stable winners.

`_LevelsMixin` answers Q5 (`axis_levels`: the winning level of each discrete axis and its
verdict), Q6 (`interactions`: which axes interact with another axis, a covariate or an
inherited base axis) and Q7 (`stable_winners`: whether a winner survives those interactions).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import polars as pl
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist

from src.evaluation.hpo_report_contrasts import _ContrastsMixin
from src.evaluation.hpo_report_design import _MIN_REPS, _onehot, _rss, _stack
from src.evaluation.hpo_report_noise import _partial_omega2
from src.evaluation.stats_utils import holm_correct
from src.schema.hpo_report import LevelVerdict, records_frame
from src.schema.hpo_report_rows import AxisLevelRow, InteractionRow, StableWinnerRow


class _LevelsMixin(_ContrastsMixin):
    """Q5 (`axis_levels`), Q6 (`interactions`) and Q7 (`stable_winners`): which level of each
    discrete axis wins, which axes interact with each other, a covariate or an inherited base
    axis, and whether a winner survives the interactions."""

    def _null_interaction(self, a: str, b: str, partner_kind: str = "axis") -> InteractionRow:
        return InteractionRow(
            **self._keys(),  # type: ignore[arg-type]
            axis_a=a,
            axis_b=b,
            partner_kind=partner_kind,
            f=float("nan"),
            p=float("nan"),
            omega2_partial=0.0,
            interacts=False,
        )

    def _pair_interaction(
        self,
        a: str,
        b: str,
        partner_kind: str,
        da: np.ndarray,
        db: np.ndarray,
        additive: np.ndarray,
        y: np.ndarray,
        rss_add: float,
    ) -> InteractionRow:
        """Full-vs-reduced Type-II SS test for one pair. `da`/`db` are one-hot dummy blocks for
        an "axis"/"base" partner, or a single raw covariate column reshaped to (n, 1) for a
        "covariate" partner: the cross-product-columns math below is identical either way,
        since a covariate is just a partner with one column instead of k-1. `rss_add` is the
        additive model's RSS, computed once by the caller since `additive`/`y` are invariant
        across every pair `interactions()` checks: refitting it per pair was pure waste."""
        if da.shape[1] == 0 or db.shape[1] == 0:
            return self._null_interaction(a, b, partner_kind)
        inter = np.column_stack(
            [da[:, x] * db[:, z] for x in range(da.shape[1]) for z in range(db.shape[1])]
        )
        full = np.column_stack([additive, inter])
        rss_full = _rss(full, y)
        ss = max(0.0, rss_add - rss_full)
        df1 = inter.shape[1]
        rank_full = int(np.linalg.matrix_rank(full))
        df2 = max(1, len(y) - rank_full)
        ms_error = rss_full / df2
        f_stat = (ss / df1) / ms_error if ms_error > 0 and df1 else float("nan")
        p_val = float(f_dist.sf(f_stat, df1, df2)) if f_stat == f_stat else float("nan")
        omega2 = _partial_omega2(ss, df1, ms_error, len(y))
        # `interacts` is decided in interactions()'s post-pass, Holm-corrected across every
        # pair the cell returns (decision A1) - this raw p is not the family-wise-correct
        # basis for that gate, so it is left False here and overwritten there.
        return InteractionRow(
            **self._keys(),  # type: ignore[arg-type]
            axis_a=a,
            axis_b=b,
            partner_kind=partner_kind,
            f=f_stat,
            p=p_val,
            omega2_partial=float(omega2),
            interacts=False,
        )

    def interactions(self) -> pl.DataFrame:
        """Q6: every unordered pair worth checking: axis×axis (does one swept axis's winner
        depend on another's level: the only kind this method tested before), axis×covariate
        (does it depend on a continuous covariate such as `learning_rate` or `sample_abs`,
        the sh3 learning_rate×unfrozen_layers question, and how `src/hpo/hpo_config_selection.py`
        decides whether pooling across sample_abs is safe instead of assuming it), and
        axis×base (does it depend on which inherited base-config this cell pooled: the same
        pooling-safety decision for `build_partitioned`). All three share one full-vs-reduced
        Type-II SS test (`_pair_interaction`); only which two blocks get cross-multiplied
        differs: a covariate partner is just a one-column block instead of a one-hot one.
        `_interacting_partners`/`stable_winners` (Q7) filter this back down to `partner_kind ==
        "axis"` only, since conditioning a winner on a partner's *levels* only makes sense for
        another discrete axis, not a continuous covariate or an inherited base."""
        p = self._prep
        rows: list[InteractionRow] = []
        axes = p.discrete_axes
        y = p._y(adjusted=False)
        # additive model over ALL discrete axes + base blocks + covariates (adjust for
        # everything else), then each pair's cross-product columns on top of that
        additive_base = _stack(
            [np.ones((p.n, 1)), p._discrete_dummies(axes), p._block_dummies(), p._cov_matrix()], p.n
        )
        # axis x covariate rows are measured against the SHARED-curve baseline: the per-level
        # curves `_select_heterogeneity` added to the nuisance model are exactly the
        # interactions this row exists to detect, so they must not be in its reference model.
        shared_base = (
            additive_base
            if not p.het_pairs
            else _stack(
                [
                    np.ones((p.n, 1)),
                    p._discrete_dummies(axes),
                    p._block_dummies(),
                    p._cov_matrix(include_het=False),
                ],
                p.n,
            )
        )
        # Fixed across every pair below (depends only on the baseline/y) - fit once rather than
        # once per pair.
        rss_add = _rss(additive_base, y)
        rss_shared = rss_add if shared_base is additive_base else _rss(shared_base, y)
        for i in range(len(axes)):
            da_i = _onehot(p.dm[f"ax__{axes[i]}"].to_numpy())
            for j in range(i + 1, len(axes)):
                db_j = _onehot(p.dm[f"ax__{axes[j]}"].to_numpy())
                rows.append(
                    self._pair_interaction(
                        axes[i], axes[j], "axis", da_i, db_j, additive_base, y, rss_add
                    )
                )
            for cov in p.cov_cols:
                dc = p.dm[cov].to_numpy().reshape(-1, 1)
                rows.append(
                    self._pair_interaction(
                        axes[i],
                        cov[len("cov__") :],
                        "covariate",
                        da_i,
                        dc,
                        shared_base,
                        y,
                        rss_shared,
                    )
                )
            for b_axis in p.base_axes:
                db_blk = _onehot(p.dm[f"blk__{b_axis}"].to_numpy())
                rows.append(
                    self._pair_interaction(
                        axes[i], b_axis, "base", da_i, db_blk, additive_base, y, rss_add
                    )
                )
        # Holm-Bonferroni ONCE across every pair this cell returns (decision A1) - axis×axis +
        # axis×covariate + axis×base together, one family - then decide `interacts` for real.
        alpha, thr = self.options.alpha, self.options.interaction_omega2
        p_holm = holm_correct([r.p for r in rows], alpha=alpha)
        rows = [
            replace(
                r,
                p_holm=ph,
                interacts=bool(ph == ph and ph < alpha and r.omega2_partial >= thr),
            )
            for r, ph in zip(rows, p_holm)
        ]
        return records_frame(rows, InteractionRow)

    def _interacting_partners(self, inter: pl.DataFrame | None = None) -> dict[str, list[str]]:
        inter = self.interactions() if inter is None else inter
        partners: dict[str, list[str]] = {a: [] for a in self._prep.discrete_axes}
        if inter.is_empty():
            return partners
        axis_pairs = inter.filter(pl.col("interacts") & (pl.col("partner_kind") == "axis"))
        for r in axis_pairs.iter_rows(named=True):
            partners.setdefault(r["axis_a"], []).append(r["axis_b"])
            partners.setdefault(r["axis_b"], []).append(r["axis_a"])
        return partners

    def stable_winners(self, interactions: pl.DataFrame | None = None) -> pl.DataFrame:
        """Q7: for each axis with a flagged axis x axis interaction, its winning level within
        each level of the partner axis and whether the global winner holds there
        (StableWinnerRow frame). `interactions` is a precomputed `interactions()` frame;
        None computes it."""
        p = self._prep
        partners = self._interacting_partners(interactions)
        y_adj = p._y(adjusted=True)
        rows: list[StableWinnerRow] = []
        for axis, plist in partners.items():
            if not plist:
                continue
            global_rank = self._rank_groups(f"ax__{axis}", y_adj)
            if global_rank is None:
                continue
            global_winner = global_rank["winner"]
            axis_levels = p.dm[f"ax__{axis}"].to_numpy().astype(str)
            axis_rows: list[StableWinnerRow] = []
            flip_p: list[float] = []
            for partner in sorted(set(plist)):
                partner_levels = p.dm[f"ax__{partner}"].to_numpy().astype(str)
                for pl_level in sorted(set(partner_levels)):
                    mask = partner_levels == pl_level
                    sub_axis = axis_levels[mask]
                    sub_y = y_adj[mask]
                    means: dict[str, float] = {}
                    counts: dict[str, int] = {}
                    for lv in sorted(set(sub_axis)):
                        vv = sub_y[sub_axis == lv]
                        if len(vv) >= 1:
                            means[lv] = float(np.mean(vv))
                            counts[lv] = len(vv)
                    if not means:
                        continue
                    local_winner = max(means, key=lambda k: means[k])
                    flip_p.append(self._flip_p(means, counts, local_winner, global_winner))
                    axis_rows.append(
                        StableWinnerRow(
                            **self._keys(),
                            axis=axis,
                            partner=partner,
                            partner_level=pl_level,
                            global_winner=global_winner,
                            local_winner=local_winner,
                            winner_holds=bool(local_winner == global_winner),
                            local_best_mean=means[local_winner],
                            global_winner_mean_here=means.get(global_winner, float("nan")),
                        )
                    )
            if self.options.unstable_rule == "tested" and axis_rows:
                # a flip counts only where the local winner is significantly better than the
                # global winner at that partner level, Holm-corrected over this axis's rows;
                # an untestable row (global winner absent there, no replicate sd) holds
                p_holm = holm_correct(flip_p, alpha=self.options.alpha)
                axis_rows = [
                    replace(
                        r,
                        flip_p_holm=ph,
                        winner_holds=bool(
                            r.local_winner == r.global_winner
                            or not (ph == ph and ph < self.options.alpha)
                        ),
                    )
                    for r, ph in zip(axis_rows, p_holm)
                ]
            rows.extend(axis_rows)
        return records_frame(rows, StableWinnerRow)

    def _unstable_axes(self, stable: pl.DataFrame | None = None) -> set[str]:
        stable = self.stable_winners() if stable is None else stable
        if stable.is_empty():
            return set()
        flips = stable.filter(~pl.col("winner_holds"))
        return set(flips["axis"].unique().to_list())

    def axis_levels(
        self,
        stable: pl.DataFrame | None = None,
        power: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """Q5: per discrete axis, the level means (LS-means), the winner, Tukey/Dunnett
        comparisons, the TOST equivalence check and the LevelVerdict (AxisLevelRow frame).
        `stable` / `power` are precomputed stable_winners() / power_sufficiency() frames
        (None computes them), so the verdict's significance gate matches Q2's."""
        p = self._prep
        raw_y = p._y(adjusted=False)
        unstable = self._unstable_axes(stable)
        rows: list[AxisLevelRow] = []
        # decision A1: Holm-corrected p/omega2 for every axis, computed ONCE across the cell
        # (via the passed-in `power` frame when the caller already has one - bundle()/
        # numerical()/report() thread it through - else computed locally here) so
        # axis_verdict()'s significance gate always agrees with power_sufficiency()'s.
        if power is not None and not power.is_empty():
            stats_by_axis = {
                r["axis"]: {"p_holm": r["p_holm"], "omega2": r["effect_size"]}
                for r in power.iter_rows(named=True)
            }
        else:
            axis_stats = self._axis_stats()
            stats_by_axis = {
                a: {"p_holm": s["p_holm"], "omega2": s["omega2"]} for a, s in axis_stats.items()
            }
        for axis in p.discrete_axes:
            a_vals = p.dm[f"ax__{axis}"].to_numpy().astype(str)
            ls = self._ls_means(axis)  # equal-weight, model-based
            raw = {lv: float(np.mean(raw_y[a_vals == lv])) for lv in sorted(set(a_vals))}
            n_by = {lv: int((a_vals == lv).sum()) for lv in raw}
            # Winner's curse: the maximum of many noisy means is biased upward by selection alone,
            # so a level supported by fewer than _MIN_REPS trials may not be THE winner while
            # replicated levels exist (it still gets its row, CI and diff). All levels compete
            # only when none is replicated - the same condition under which _rank_groups returns None.
            eligible = {lv: v for lv, v in ls.items() if n_by.get(lv, 0) >= _MIN_REPS} or ls
            winner = max(eligible, key=lambda k: eligible[k]) if eligible else (next(iter(raw), ""))
            # adjusted simultaneous comparison on partial residuals, winner fixed to the LS argmax
            pr = self._partial_resid(axis)
            rank = self._rank_groups(f"ax__{axis}", pr, winner=winner)
            # decision A4: does the partial-residual argmax (what Tukey/Dunnett actually rank)
            # agree with the LS-means argmax (the pinned `winner`)? Flagged, not corrected,
            # `_partial_resid`'s established weighting is left untouched.
            pr_means = {lv: float(np.mean(pr[a_vals == lv])) for lv in sorted(set(a_vals))}
            pr_eligible = {lv: v for lv, v in pr_means.items() if lv in eligible} or pr_means
            pr_argmax = max(pr_eligible, key=lambda k: pr_eligible[k]) if pr_eligible else winner
            ls_pr_agree = bool(pr_argmax == winner)
            st = stats_by_axis.get(axis, {"p_holm": float("nan"), "omega2": 0.0})
            verdict = self._axis_verdict(axis, rank, st["p_holm"], st["omega2"], axis in unstable)
            for lv in sorted(raw):
                g = (rank["per_group"].get(lv) if rank else None) or {}
                diff = g.get(
                    "diff_vs_winner", ls.get(lv, float("nan")) - ls.get(winner, float("nan"))
                )
                tlo, thi = g.get("tukey_lo", float("nan")), g.get("tukey_hi", float("nan"))
                se = (
                    p.sd_within / math.sqrt(n_by[lv])
                    if p.sd_within == p.sd_within and n_by[lv]
                    else float("nan")
                )
                tcrit = (
                    t_dist.ppf(1 - self.options.alpha / 2, max(1, p.df_error))
                    if p.df_error > 0
                    else float("nan")
                )
                ci_lo = (
                    ls.get(lv, float("nan")) - tcrit * se
                    if se == se and tcrit == tcrit
                    else float("nan")
                )
                ci_hi = (
                    ls.get(lv, float("nan")) + tcrit * se
                    if se == se and tcrit == tcrit
                    else float("nan")
                )
                equivalent = bool(
                    tlo == tlo
                    and thi == thi
                    and tlo > -self.options.margin
                    and thi < self.options.margin
                )
                rows.append(
                    self._level_row(
                        axis,
                        lv,
                        lv == winner,
                        ls.get(lv, float("nan")),
                        raw[lv],
                        n_by[lv],
                        diff,
                        tlo,
                        thi,
                        g.get("dunnett_p", float("nan")),
                        equivalent,
                        st["omega2"],
                        verdict,
                        ci_lo,
                        ci_hi,
                        ls_pr_agree,
                    )
                )
        return records_frame(rows, AxisLevelRow)

    def _level_row(
        self,
        axis,
        level,
        is_winner,
        ls_mean,
        raw_mean,
        n,
        diff,
        tlo,
        thi,
        dp,
        equiv,
        omega2,
        verdict,
        ci_lo=float("nan"),
        ci_hi=float("nan"),
        ls_pr_agree=True,
    ) -> AxisLevelRow:
        return AxisLevelRow(
            **self._keys(),
            axis=axis,
            level=level,
            is_winner=is_winner,
            ls_mean=ls_mean,
            raw_mean=raw_mean,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            n_reps=n,
            diff_vs_winner=diff,
            tukey_ci_lo=tlo,
            tukey_ci_hi=thi,
            dunnett_p=dp,
            equivalent=equiv,
            omega2_partial=float(omega2),
            axis_verdict=verdict.value,
            ls_pr_agree=ls_pr_agree,
        )

    def _axis_verdict(self, axis, rank, p_val, omega2, is_unstable) -> LevelVerdict:
        p = self._prep
        # 0 FIXED - one observed level of an axis the declared (corpus-forced) space admits only
        # one value for: there is no choice to settle (before INSUFFICIENT, which would otherwise
        # mark every flat-corpus sh3 cell unsettled via fusion_mode). One observed level of an
        # axis that could have varied is an unswept axis, not a settled one: INSUFFICIENT below.
        if p.dm[f"ax__{axis}"].n_unique() <= 1:
            if axis not in p.reachable_axes:
                return LevelVerdict.FIXED
            i = p.reachable_axes.index(axis)
            if len({pt[i] for pt in p.reachable_points}) <= 1:
                return LevelVerdict.FIXED
        # 1 INSUFFICIENT
        if rank is None or p.df_error <= 0:
            return LevelVerdict.INSUFFICIENT
        # 2 UNSTABLE
        if is_unstable:
            return LevelVerdict.UNSTABLE
        # 3 FLAT - simultaneous max gap inside the margin
        if rank["max_gap_hi"] < self.options.margin:
            return LevelVerdict.FLAT
        # 4 DECISIVE - significant AND adequately powered (observed gap clears the MDE)
        observed_gap = max(abs(g["diff_vs_winner"]) for g in rank["per_group"].values())
        k = len(rank["per_group"])
        mde, _, _ = self._mde(axis, k, max(1, k - 1), p.df_error)
        significant = p_val == p_val and p_val < self.options.alpha
        if self.options.decisive_rule == "winner_set":
            # the carried level must be at least as good as every alternative up to the margin:
            # each level Dunnett cannot separate from it (its winner set) must be shown
            # equivalent to it (simultaneous Tukey CI of the gap inside +-margin). Either the
            # winner is clearly best, or what ties with it is practically the same.
            margin = self.options.margin
            tied = [
                g
                for c, g in rank["per_group"].items()
                if g["in_winner_set"] and c != rank["winner"]
            ]
            if significant and all(
                g["tukey_lo"] > -margin and g["tukey_hi"] < margin for g in tied
            ):
                return LevelVerdict.DECISIVE
        elif significant and mde == mde and observed_gap >= mde:
            return LevelVerdict.DECISIVE
        # 5 UNDERSWEPT
        return LevelVerdict.UNDERSWEPT
