"""src/evaluation/hpo_report_conformal.py: the config winner and its conformal interval.

`_ConfigWinnerMixin` answers Q4 (`config_winner`): the best configuration, the Dunnett set it
cannot be separated from, and the distribution-free check, crepes' out-of-bag conformal
regressor around a random-forest surrogate.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from crepes import WrapRegressor
from scipy.stats import t as t_dist
from sklearn.ensemble import RandomForestRegressor

from src.evaluation.hpo_report_contrasts import dunnett
from src.evaluation.hpo_report_design import _MIN_REPS
from src.evaluation.hpo_report_levels import _LevelsMixin
from src.schema.hpo_report_rows import ConfigWinnerRow

# Random-forest surrogate size for the conformal winner set - containers for OOB calibration,
# not a tuned model, so the count is modest and depth unbounded.
_SURROGATE_TREES = 200
# Fewest complete-case trials the OOB conformal interval is computed from.
_MIN_CONFORMAL_ROWS = 10


class _ConfigWinnerMixin(_LevelsMixin):
    """Q4 (`config_winner`): the whole cell's best configuration, its Dunnett winner set, the
    crepes OOB conformal interval of a random-forest surrogate, and the replication behind it."""

    def config_winner(self, power: pl.DataFrame | None = None) -> ConfigWinnerRow:
        """Q4: the best configuration (design point), its runner-up, the set of configs it
        cannot be separated from, the conformal prediction-set size and replication counts
        (ConfigWinnerRow). `power` is a precomputed power_sufficiency() frame."""
        p = self._prep
        conf_size, conf_width, conf_reason = self._conformal()
        winner = self._config_winner_set()  # keeps n=1 configs (pooled-sd extension)
        n_unrep, reps_min, reps_median, reps_max = self._replication()
        if winner is None:
            return ConfigWinnerRow(
                **self._keys(),
                best_point_id="",
                best_mean=float("nan"),
                runner_up_point_id="",
                runner_up_mean=float("nan"),
                winner_set_size=0,
                winner_set="",
                conformal_set_size=conf_size,
                conformal_width=conf_width,
                settle=False,
                tied=False,
                reason="no configurations",
                n_points_unreplicated=n_unrep,
                reps_min=reps_min,
                reps_median=reps_median,
                reps_max=reps_max,
            )
        best, runner = winner["best"], winner["runner_up"]
        winner_set_size = winner["winner_set_size"]
        powered_all = self.power_sufficiency() if power is None else power
        powered = bool(powered_all["powered_medium"].all()) if not powered_all.is_empty() else False
        # The two share every condition except set size, so derive them together,
        # a `tied` that could disagree with `settle` about power or margin would be a
        # second definition of "resolved" free to drift from the first.
        if self.options.settle_rule == "mean_ci":
            width = self._best_mean_halfwidth(best)
        else:
            width = conf_width
        resolved = bool(width == width and width < self.options.margin and powered)
        interval = (
            "CI of the best mean" if self.options.settle_rule == "mean_ci" else "conformal interval"
        )
        settle = bool(resolved and winner_set_size == 1)
        tied = bool(resolved and winner_set_size > 1)
        if settle:
            reason = f"single winner, {interval} inside margin, adequately powered"
        elif tied:
            reason = (
                f"tied set of {winner_set_size} — practically indistinguishable "
                f"({interval} inside margin, adequately powered): "
                f"{', '.join(winner['winner_set'])}"
            )
        else:
            reason = f"winner set size {winner_set_size}; {conf_reason or 'not settled'}"
        return ConfigWinnerRow(
            **self._keys(),
            best_point_id=best,
            best_mean=winner["best_mean"],
            runner_up_point_id=runner,
            runner_up_mean=winner["runner_up_mean"],
            winner_set_size=winner_set_size,
            winner_set="|".join(winner["winner_set"]),
            conformal_set_size=conf_size,
            conformal_width=conf_width,
            settle=settle,
            tied=tied,
            reason=reason,
            n_points_unreplicated=n_unrep,
            reps_min=reps_min,
            reps_median=reps_median,
            reps_max=reps_max,
        )

    def _best_mean_halfwidth(self, point_id: str) -> float:
        """Half-width of the (1-alpha) t-interval of one configuration's mean F1, from the pooled
        replicate sd: the precision of what selection compares, unlike the conformal interval,
        which bounds a single fresh run and does not shrink with replicates."""
        p = self._prep
        n = int((p.dm["point_id"].to_numpy().astype(str) == point_id).sum())
        if n == 0 or p.df_error <= 0 or not (p.sd_within == p.sd_within):
            return float("nan")
        tcrit = float(t_dist.ppf(1 - self.options.alpha / 2, p.df_error))
        return tcrit * p.sd_within / math.sqrt(n)

    def _replication(self) -> tuple[int, int, float, int]:
        """(n_points_unreplicated, reps_min, reps_median, reps_max): an unbalanced sweep and an
        'n=1 best' are real, common failure modes, so surface how many configs ran once and the
        spread of replicate counts."""
        p = self._prep
        if p.n == 0 or "point_id" not in p.dm.columns:
            return 0, 0, 0.0, 0
        counts = p.dm.group_by("point_id").len()["len"].to_numpy()
        return (
            int((counts == 1).sum()),
            int(counts.min()),
            float(np.median(counts)),
            int(counts.max()),
        )

    def _config_winner_set(self) -> dict | None:
        """Winner set over configurations that KEEPS single-trial points. Points with n>=2 are
        compared with Tukey/Dunnett (adjusted response); each n=1 point borrows the pooled
        `sd_within` and is tested against the best config with a Bonferroni-adjusted t-test on
        `df_error`, added to the set unless significantly below, rather than being dropped, since
        an n=1 argmax is a real result to surface (the noise-floor decision)."""
        p = self._prep
        y_adj = p._y(adjusted=True)
        ids = p.dm["point_id"].to_numpy().astype(str)
        uniq = sorted(set(ids))
        means = {pid: float(np.mean(y_adj[ids == pid])) for pid in uniq}
        counts = {pid: int((ids == pid).sum()) for pid in uniq}
        if not means:
            return None
        best = max(means, key=lambda k: means[k])
        ordered = sorted(means, key=lambda k: means[k], reverse=True)
        runner = ordered[1] if len(ordered) > 1 else ""
        winner_set = {best}
        rep_points = [pid for pid in uniq if counts[pid] >= _MIN_REPS]
        # Dunnett vs best over the replicated points (needs the best to be replicated too)
        if counts[best] >= _MIN_REPS and len(rep_points) >= 2:
            others = [pid for pid in rep_points if pid != best]
            res = dunnett(*[y_adj[ids == pid] for pid in others], control=y_adj[ids == best])
            for pid, pv in zip(others, np.atleast_1d(res.pvalue)):
                if float(pv) >= self.options.alpha:
                    winner_set.add(pid)
        # singletons (and any point when best is unreplicated): pooled-sd t-test vs best
        s = p.sd_within
        if s == s and s > 0 and p.df_error > 0:
            m = max(1, len(uniq) - 1)  # Bonferroni over comparisons-with-best
            for pid in uniq:
                if pid == best or (counts[pid] >= _MIN_REPS and counts[best] >= _MIN_REPS):
                    continue
                se = s * math.sqrt(1.0 / counts[pid] + 1.0 / counts[best])
                tstat = (means[best] - means[pid]) / se if se > 0 else float("inf")
                pv = float(t_dist.sf(tstat, p.df_error))  # one-sided: is pid below best
                if pv >= self.options.alpha / m:
                    winner_set.add(pid)
        return {
            "best": best,
            "best_mean": means[best],
            "runner_up": runner,
            "runner_up_mean": means[runner] if runner else float("nan"),
            "winner_set_size": len(winner_set),
            # Ranked by adjusted mean, argmax first - the caller reports the tie
            # itself, not just how big it was. Callers that only need the count keep
            # reading winner_set_size.
            "winner_set": sorted(winner_set, key=lambda k: means[k], reverse=True),
        }

    def _conformal(self) -> tuple[int, float, str]:
        """Out-of-bag split-conformal winner set over configurations (crepes `WrapRegressor`,
        OOB calibration: the same pattern the retired hpo_stats engine used, and the OOB-over-split
        choice of the conformal-config-intervals decision validates at this repo's cell
        sizes). Each configuration gets a prediction interval that covers a fresh run at least
        1-alpha of the time with no assumption on the error's shape; the winner set is the
        configs whose interval overlaps the best's. Returns (winner_set_size, mean_width,
        reason). Conformal is LESS assumption-dependent than the Tukey/Dunnett set, so it should
        come out the same size or LARGER: a smaller one is a calibration bug the tests assert
        against."""
        p = self._prep
        n = p.n
        alpha = self.options.conformal_alpha
        if n < _MIN_CONFORMAL_ROWS or alpha < 1 / (n + 1):
            return 0, float("nan"), "too few trials for split-conformal at this alpha"
        X = np.column_stack(
            [b for b in [p._discrete_dummies(p.discrete_axes), p._cov_matrix()] if b.shape[1] > 0]
            or [np.ones((n, 1))]
        )
        y = p._y(adjusted=False)
        rf = RandomForestRegressor(
            n_estimators=_SURROGATE_TREES,
            oob_score=True,
            bootstrap=True,
            random_state=self.options.seed,
            n_jobs=1,
        )
        wrap = WrapRegressor(rf)
        try:
            wrap.fit(X, y)
            wrap.calibrate(X, y, oob=True)
            # one representative feature row per configuration (dummies constant within a point,
            # covariate at its within-point mean), then a distribution-free interval for each
            point_ids = p.dm["point_id"].to_numpy()
            uniq = sorted(set(point_ids))
            reps = np.vstack([X[point_ids == pid].mean(axis=0) for pid in uniq])
            intervals = np.asarray(wrap.predict_int(reps, confidence=1.0 - alpha))
        except Exception as exc:  # noqa: BLE001 - degrade rather than raise on a surrogate failure
            return 0, float("nan"), f"conformal unavailable ({type(exc).__name__})"
        lo, hi = intervals[:, 0], intervals[:, 1]
        centre = (lo + hi) / 2
        best = int(np.argmax(centre))
        in_set = hi >= lo[best]
        return int(in_set.sum()), float(np.mean(hi - lo)), ""

    def point_means(self) -> dict[str, float]:
        """Covariate-adjusted mean of the target at each configuration (`point_id`): the raw
        material `config_winner` ranks, exposed so a cross-head caller can look up how one head's
        design point scores under another head's target."""
        p = self._prep
        if p.n == 0:
            return {}
        ya = p._y(adjusted=True)
        ids = p.dm["point_id"].to_numpy()
        return {pid: float(np.mean(ya[ids == pid])) for pid in set(ids)}
