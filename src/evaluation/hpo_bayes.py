"""src/evaluation/hpo_bayes.py: `BayesEvaluator`, the probabilistic counterpart to
`src/evaluation/hpo_report.py`'s `Reporter`.

Grounds the same `(stage, corpus, model_name[, head])` HPO-cell decisions `Reporter` answers
classically, but probabilistically:

  1. Hierarchical (partial-pooling) Bayesian ANOVA for per-axis-level effects and pairwise
     interactions (via PyMC: a real MCMC posterior, not a closed-form approximation), plus a
     fast `sklearn.linear_model.BayesianRidge` cross-check fit once per cell.
  2. Surrogate-based HPO reasoning: Optuna's `FanovaImportanceEvaluator`/
     `PedAnovaImportanceEvaluator`, reimplemented fresh here (no code imported from the
     retired hpo_stats engine, deleted 2026-09-09, which used the same pattern), plus a Gaussian-Process
     posterior over a continuous axis for optimum-LOCATION inference: the one question
     Reporter structurally cannot answer (`range_resolution()` only proposes a region).
  3. A calibrated decision layer: the posterior probability that each configuration is the
     true best, from the same hierarchical model, grouped by `point_id`: a genuinely
     Bayesian quantity nothing else in this repo produces.

Design contract, matching `hpo_report.py`: polars in / polars out, no `marimo` import. Reuses
`Reporter`'s already-resolved design (`Reporter.prepared`, a `_Prepared` instance) instead of
re-deriving axis-resolution/complete-case logic: the ONE new construction here is
`_multi_axis_reference_row`, needed because this module fits its OWN designs (all axes in
`prep.discrete_axes` sorted order, in ONE joint model) whose column layout differs from
`Reporter._ls_means`'s per-axis-singled-out design that `hpo_report_prepare._reference_row`
serves.

`pymc`/`arviz` are imported LAZILY inside the methods that need them (not at module scope),
`eda/hpo_advisor.py` imports `Reporter` at module scope for interactive marimo notebooks, and a
heavy MCMC-library import there would slow every notebook reactivity cycle even when no
Bayesian method is ever called. `optuna`/`sklearn`/`scipy`/`numpy`/`polars` are cheap and
imported normally, matching `hpo_report.py`'s own precedent (it already imports
`sklearn.ensemble`/`crepes` at module scope).

The surrogate reads (the Gaussian-process fit behind `gp_optimum`/`gp_curve` and the Optuna
importances) live in the sibling `hpo_bayes_gp`, as the mixin `BayesEvaluator` inherits.
"""

from __future__ import annotations

import importlib.util
import logging
import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import polars as pl
from sklearn.linear_model import BayesianRidge

from src.evaluation.hpo_bayes_gp import _SurrogateMixin
from src.evaluation.hpo_report import Reporter
from src.evaluation.hpo_report_design import _stack
from src.evaluation.hpo_report_prepare import _Prepared
from src.schema.hpo_bayes import (
    BayesianRidgeCoefficientRow,
    BayesOptions,
    ConfigWinProbabilityRow,
    HierarchicalInteractionRow,
    HierarchicalLevelRow,
)
from src.schema.hpo_report import ReportOptions, TrialFrames, empty_records_frame, records_frame

log = logging.getLogger(__name__)


# A design point needs at least this many rows before a hierarchical fit is worth running as a
# real MCMC model rather than degenerate closed-form (matches Reporter's own _MIN_REPS intent,
# but this module still fits a real model even at n=1/group - no special-casing needed, unlike
# Reporter's ad hoc pooled-t/Bonferroni treatment of n=1 config points).
_MIN_GROUPS_FOR_MCMC = 2
# Floor of the hierarchical model's prior scale: a cell without spread still gets a proper prior.
_MIN_PRIOR_SCALE = 1e-4


def mcmc_available() -> bool:
    """True when PyMC and ArviZ (the `eval` extra) are importable. The hierarchical models and
    config P(best) need them; without them those methods return an empty frame and log why,
    instead of raising ModuleNotFoundError from inside a report."""
    return all(importlib.util.find_spec(m) is not None for m in ("pymc", "arviz"))


def _mcmc_or_warn(method: str) -> bool:
    if mcmc_available():
        return True
    log.warning(
        "BayesEvaluator.%s skipped: pymc/arviz are not installed (pyproject `eval` extra)", method
    )
    return False


def _multi_axis_reference_row(prep: _Prepared, fixed: dict[str, str]) -> np.ndarray:
    """Reference row for the JOINT additive design this module fits once per cell,
    `[intercept, discrete_dummies(prep.discrete_axes, sorted order), block_dummies,
    cov_matrix]`, matching `_Prepared._discrete_dummies`/`._block_dummies`/`._cov_matrix`'s
    exact column order/one-hot convention. Every axis named in `fixed` is set to its given
    level (a one-hot indicator, or the implicit dropped-first reference level); every other
    discrete axis and inherited base axis is held at the equal-weight mixture across its own
    levels; covariates at their cell mean. Generalizes `_reference_row` (which fixes
    exactly one axis, for `_ls_means`'s DIFFERENT per-axis-singled-out design) to fix an
    arbitrary subset against THIS module's joint design: the two are not interchangeable,
    since the column orders differ."""
    parts: list[float] = [1.0]
    for axis in prep.discrete_axes:
        vals = prep.dm[f"ax__{axis}"].to_numpy().astype(str)
        levels = sorted(set(vals))
        rest = levels[1:] if len(levels) > 1 else []
        if axis in fixed:
            parts.extend(1.0 if c == fixed[axis] else 0.0 for c in rest)
        else:
            parts.extend([1.0 / len(levels)] * len(rest))
    for b in prep.base_axes:
        vals = prep.dm[f"blk__{b}"].to_numpy().astype(str)
        levels = sorted(set(vals))
        parts.extend([1.0 / len(levels)] * (len(levels) - 1) if len(levels) > 1 else [])
    parts.extend(prep.cov_reference().tolist())
    return np.array(parts)


def _fit_hierarchical(
    y: np.ndarray,
    group_idx: np.ndarray,
    group_names: list[str],
    *,
    sigma_prior: float,
    pool_target: np.ndarray | None,
    options: BayesOptions,
):
    """Two-level Gaussian hierarchical (partial-pooling / empirical-Bayes) model, the shared
    core reused for per-axis-level effects, pairwise interactions, and whole-config posteriors:

        tau   ~ HalfNormal(scale)                       # between-group SD
        sigma ~ HalfNormal(2 * scale)                    # observation noise
        z     ~ Normal(0, 1), one per group               # non-centered parametrization
        group_mean = (pool_target or mu0) + tau * z
        obs   ~ Normal(group_mean[group_idx], sigma)

    `pool_target` (per-group, same order as `group_names`) pools each group toward its OWN
    target (e.g. an additive-model prediction, for the interaction variant) instead of one
    shared `mu0`: the posterior spread of `tau` then directly measures how far real groups
    deviate from that target. Non-centered parametrization avoids funnel-shaped posterior
    geometry with few/small groups (n=1 groups included: no special-casing needed, unlike
    `Reporter`'s ad hoc pooled-t/Bonferroni treatment of n=1 config points). `sigma`'s prior
    is anchored near Reporter's own noise floor (`sigma_prior`, typically `prep.sd_within` or
    `prep.ms_error`): a deliberate cross-engine consistency point, not an independent
    from-nothing noise estimate; the likelihood can still update it given real replicates.
    """
    import pymc as pm

    n_groups = len(group_names)
    scale = (
        float(sigma_prior) if sigma_prior == sigma_prior and sigma_prior > 0 else float(np.std(y))
    )
    scale = max(scale, _MIN_PRIOR_SCALE)
    coords = {"group": group_names}
    with pm.Model(coords=coords):
        tau = pm.HalfNormal("tau", sigma=scale)
        sigma = pm.HalfNormal("sigma", sigma=scale * 2)
        z = pm.Normal("z", mu=0.0, sigma=1.0, dims="group")
        if pool_target is not None:
            group_mean = pm.Deterministic("group_mean", pool_target + tau * z, dims="group")
        else:
            mu0 = pm.Normal("mu0", mu=float(np.mean(y)), sigma=scale * 4)
            group_mean = pm.Deterministic("group_mean", mu0 + tau * z, dims="group")
        pm.Normal("obs", mu=group_mean[group_idx], sigma=sigma, observed=y)
        idata = pm.sample(
            draws=options.mcmc_draws,
            tune=options.mcmc_tune,
            chains=options.mcmc_chains,
            target_accept=options.target_accept,
            random_seed=options.seed,
            progressbar=False,
        )
    return idata


def _hierarchical_summary(
    idata, group_names: list[str], alpha: float
) -> dict[str, dict[str, float]]:
    """Per-group (posterior_mean, hdi_lo, hdi_hi, p_is_best, r_hat, ess_bulk) from a
    `_fit_hierarchical` result. `p_is_best`: the fraction of posterior draws where this
    group's sampled mean is the max across every group in the SAME model: is read directly
    off the posterior samples already drawn, not a separate Monte-Carlo layer."""
    import arviz as az

    post = idata.posterior["group_mean"]
    samples = post.values.reshape(-1, len(group_names))  # (n_chains*n_draws, n_groups)
    # arviz-stats 1.0 renamed az.hdi's `hdi_prob` kwarg to `prob`.
    hdi = az.hdi(idata, var_names=["group_mean"], prob=1 - alpha)["group_mean"]
    summ = az.summary(idata, var_names=["group_mean"])
    argmax_idx = samples.argmax(axis=1)
    out: dict[str, dict[str, float]] = {}
    for i, g in enumerate(group_names):
        row_name = f"group_mean[{g}]"
        bounds = hdi.sel(group=g).values
        out[g] = {
            "posterior_mean": float(samples[:, i].mean()),
            "hdi_lo": float(bounds[0]),
            "hdi_hi": float(bounds[1]),
            "p_is_best": float((argmax_idx == i).mean()),
            "r_hat": float(summ.loc[row_name, "r_hat"]) if row_name in summ.index else float("nan"),
            "ess_bulk": (
                float(summ.loc[row_name, "ess_bulk"]) if row_name in summ.index else float("nan")
            ),
        }
    return out


@dataclass(frozen=True)
class BayesEvaluator(_SurrogateMixin):
    """One HPO cell's probabilistic report. Build with `BayesEvaluator.build(frames, stage,
    corpus, model_name, head=..., options=...)`, mirroring `Reporter.build`'s own signature.
    Frozen, like `Reporter`: every evaluation reads `self.reporter.prepared` rather than
    re-deriving it, and no evaluation mutates state."""

    stage: str
    corpus: str
    model_name: str
    head: str
    options: BayesOptions
    reporter: Reporter

    @classmethod
    def build(
        cls,
        frames: TrialFrames | None,
        stage: str,
        corpus: str,
        model_name: str,
        *,
        head: str | None = None,
        metric: str = "f1",
        options: BayesOptions | None = None,
        reporter: Reporter | None = None,
        reporter_options: ReportOptions | None = None,
    ) -> "BayesEvaluator":
        """Build from trial frames (Reporter.build with `reporter_options`) or reuse a prebuilt
        `reporter`; one of the two is required (ValueError). head None takes the Reporter's head;
        `options` defaults to BayesOptions()."""
        options = options or BayesOptions()
        if reporter is None and frames is None:
            raise ValueError("BayesEvaluator.build needs either `frames` or a prebuilt `reporter`")
        rep = reporter or Reporter.build(
            cast(TrialFrames, frames),
            stage,
            corpus,
            model_name,
            head=head,
            metric=metric,
            options=reporter_options,
        )
        resolved_head = head if head is not None else rep.head
        return cls(stage, corpus, model_name, resolved_head, options, rep)

    def coverage_summary(self):
        """Convenience passthrough to `Reporter.coverage()`: "has the full range been
        covered" is purely descriptive, not disputed as incorrect, so nothing new is computed
        here."""
        return self.reporter.coverage()

    def range_summary(self, axis: str) -> pl.DataFrame:
        """Convenience passthrough to `Reporter.range_resolution()`, filtered to one axis,
        "does narrowing degrade performance" is exactly what Reporter's FREEZE/CLIP/WIDEN
        verdict already answers classically; this module's own effort goes to (c), below."""
        return self.reporter.range_resolution().filter(pl.col("axis") == axis)

    def hierarchical_level_effects(self, axis: str) -> pl.DataFrame:
        """One row per level of `axis`: the posterior mean/HDI of its true effect under a
        two-level Gaussian hierarchical model fit over `Reporter._partial_resid(axis)`: the
        SAME adjusted quantity Reporter's own Tukey/Dunnett already ranks, so the two engines
        compare level-for-level on identical footing."""
        prep = self.reporter.prepared
        if axis not in prep.discrete_axes:
            return empty_records_frame(HierarchicalLevelRow)
        pr = self.reporter._partial_resid(axis)
        a_vals = prep.dm[f"ax__{axis}"].to_numpy().astype(str)
        levels = sorted(set(a_vals))
        if not levels:
            return empty_records_frame(HierarchicalLevelRow)
        n_by = {lv: int((a_vals == lv).sum()) for lv in levels}
        if len(levels) < _MIN_GROUPS_FOR_MCMC:
            lv = levels[0]
            mean = float(pr[a_vals == lv].mean())
            return records_frame(
                [
                    HierarchicalLevelRow(
                        axis=axis,
                        level=lv,
                        n=n_by[lv],
                        raw_mean=mean,
                        posterior_mean=mean,
                        hdi_lo=mean,
                        hdi_hi=mean,
                        p_is_best=1.0,
                        r_hat=float("nan"),
                        ess_bulk=float("nan"),
                    )
                ],
                HierarchicalLevelRow,
            )
        if not _mcmc_or_warn("hierarchical_level_effects"):
            return empty_records_frame(HierarchicalLevelRow)
        group_idx = np.array([levels.index(v) for v in a_vals])
        idata = _fit_hierarchical(
            pr,
            group_idx,
            levels,
            sigma_prior=prep.sd_within,
            pool_target=None,
            options=self.options,
        )
        summary = _hierarchical_summary(idata, levels, self.options.alpha)
        rows = [
            HierarchicalLevelRow(
                axis=axis,
                level=lv,
                n=n_by[lv],
                raw_mean=float(pr[a_vals == lv].mean()),
                posterior_mean=summary[lv]["posterior_mean"],
                hdi_lo=summary[lv]["hdi_lo"],
                hdi_hi=summary[lv]["hdi_hi"],
                p_is_best=summary[lv]["p_is_best"],
                r_hat=summary[lv]["r_hat"],
                ess_bulk=summary[lv]["ess_bulk"],
            )
            for lv in levels
        ]
        return records_frame(rows, HierarchicalLevelRow)

    def hierarchical_interaction(self, axis_a: str, axis_b: str) -> pl.DataFrame:
        """One row per (level_a, level_b) cell: pooled toward its ADDITIVE-MODEL prediction
        (fit once via the plain OLS additive model `Reporter.interactions()` already builds)
        rather than one global grand mean: the posterior spread of `tau` then directly
        quantifies how much real interaction is here, as a continuous, shrinkage-aware
        credible interval rather than the classical test's binary significant/not framing."""
        prep = self.reporter.prepared
        if axis_a not in prep.discrete_axes or axis_b not in prep.discrete_axes or axis_a == axis_b:
            return empty_records_frame(HierarchicalInteractionRow)
        y = prep._y(adjusted=False)
        axes = prep.discrete_axes
        additive = _stack(
            [
                np.ones((prep.n, 1)),
                prep._discrete_dummies(axes),
                prep._block_dummies(),
                prep._cov_matrix(),
            ],
            prep.n,
        )
        beta, *_ = np.linalg.lstsq(additive, y, rcond=None)
        a_vals = prep.dm[f"ax__{axis_a}"].to_numpy().astype(str)
        b_vals = prep.dm[f"ax__{axis_b}"].to_numpy().astype(str)
        cell = np.array([f"{a}\x00{b}" for a, b in zip(a_vals, b_vals)])
        cells = sorted(set(cell))
        if len(cells) < _MIN_GROUPS_FOR_MCMC:
            return empty_records_frame(HierarchicalInteractionRow)
        n_by = {c: int((cell == c).sum()) for c in cells}
        pool_target = np.array(
            [
                float(_multi_axis_reference_row(prep, {axis_a: la, axis_b: lb}) @ beta)
                for c in cells
                for la, lb in [c.split("\x00")]
            ]
        )
        if not _mcmc_or_warn("hierarchical_interaction"):
            return empty_records_frame(HierarchicalInteractionRow)
        group_idx = np.array([cells.index(c) for c in cell])
        idata = _fit_hierarchical(
            y,
            group_idx,
            cells,
            sigma_prior=prep.sd_within,
            pool_target=pool_target,
            options=self.options,
        )
        summary = _hierarchical_summary(idata, cells, self.options.alpha)
        tau_mean = float(idata.posterior["tau"].values.mean())
        rows = [
            HierarchicalInteractionRow(
                axis_a=axis_a,
                axis_b=axis_b,
                level_a=c.split("\x00")[0],
                level_b=c.split("\x00")[1],
                n=n_by[c],
                posterior_mean=summary[c]["posterior_mean"],
                hdi_lo=summary[c]["hdi_lo"],
                hdi_hi=summary[c]["hdi_hi"],
                additive_prediction=float(pt),
                tau_posterior_mean=tau_mean,
                r_hat=summary[c]["r_hat"],
            )
            for c, pt in zip(cells, pool_target)
        ]
        return records_frame(rows, HierarchicalInteractionRow)

    def bayesian_ridge_levels(self, axis: str) -> pl.DataFrame:
        """Secondary, fast cross-check: one row per level of `axis`, the absolute posterior
        mean/SD from a `BayesianRidge` fit ONCE per cell on the full joint design (every
        axis's dummies + block dummies + covariates), evaluated at the equal-weight
        `_multi_axis_reference_row` for that level. The posterior SD is the FULL quadratic
        form through the coefficient covariance matrix, taken about the training mean of the
        design (sklearn fits on centred columns), not `sqrt(diag(model.sigma_))`
        per-coefficient: the latter would ignore covariance terms and understate the true
        uncertainty."""
        prep = self.reporter.prepared
        if axis not in prep.discrete_axes:
            return empty_records_frame(BayesianRidgeCoefficientRow)
        y = prep._y(adjusted=False)
        axes = prep.discrete_axes
        X = _stack(
            [prep._discrete_dummies(axes), prep._block_dummies(), prep._cov_matrix()], prep.n
        )
        if X.shape[1] == 0:
            return empty_records_frame(BayesianRidgeCoefficientRow)
        model = BayesianRidge(fit_intercept=True)
        model.fit(X, y)
        a_vals = prep.dm[f"ax__{axis}"].to_numpy().astype(str)
        levels = sorted(set(a_vals))
        from scipy.stats import norm

        zcrit = float(norm.ppf(1 - self.options.alpha / 2))
        # sklearn fits on column-centred X, so `sigma_` is the coefficient covariance IN THAT
        # CENTRED SPACE and the prediction at x is ybar + (x - xbar) @ coef: the variance of a
        # level mean is (x - xbar)' Sigma (x - xbar) plus the uncertainty of ybar itself. Using
        # the raw reference row instead (as this once did) charges every level for the shared
        # uncertainty of the equal-weight mixture of all OTHER factors - correlated across levels,
        # absent from any difference between them, and large exactly when the nuisance model is rich.
        x_bar = X.mean(axis=0)
        ybar_var = 1.0 / (float(model.alpha_) * prep.n)
        rows = []
        for level in levels:
            row = _multi_axis_reference_row(prep, {axis: level})
            row_no_intercept = row[1:]  # X has no explicit ones-column; intercept_ covers it
            mean = float(row_no_intercept @ model.coef_ + model.intercept_)
            centred = row_no_intercept - x_bar
            var = float(centred @ model.sigma_ @ centred) + ybar_var
            sd = math.sqrt(max(var, 0.0))
            rows.append(
                BayesianRidgeCoefficientRow(
                    axis=axis,
                    level=level,
                    absolute_posterior_mean=mean,
                    absolute_posterior_sd=sd,
                    ci_lo=mean - zcrit * sd,
                    ci_hi=mean + zcrit * sd,
                )
            )
        return records_frame(rows, BayesianRidgeCoefficientRow)

    def config_win_probabilities(self) -> pl.DataFrame:
        """`p_best` per configuration (`point_id`): the fraction of posterior draws from a
        hierarchical model: the SAME `_fit_hierarchical` core as Goal 1, grouped by config
        instead of axis level, where this config's sampled true mean is the max across
        every config in the cell. Correctly propagates joint uncertainty in the model's
        shared `tau`/`sigma`, rather than plugging in point estimates and treating configs as
        independent. `in_winner_set` cross-references `Reporter.config_winner().winner_set`
        (the parametric Tukey-HSD/Dunnett set); `crepes`/`WrapRegressor` is never re-fit here
        - `p_best` is the new contribution."""
        prep = self.reporter.prepared
        if prep.n == 0:
            return empty_records_frame(ConfigWinProbabilityRow)
        y = prep._y(adjusted=True)
        ids = prep.dm["point_id"].to_numpy().astype(str)
        configs = sorted(set(ids))
        cw = self.reporter.config_winner()
        winner_set = set(cw.winner_set.split("|")) if cw.winner_set else set()
        if len(configs) < _MIN_GROUPS_FOR_MCMC:
            c = configs[0] if configs else ""
            mean = float(y[ids == c].mean()) if c else float("nan")
            rows = (
                [
                    ConfigWinProbabilityRow(
                        point_id=c,
                        posterior_mean=mean,
                        hdi_lo=mean,
                        hdi_hi=mean,
                        p_best=1.0,
                        in_winner_set=c in winner_set,
                    )
                ]
                if c
                else []
            )
            return records_frame(rows, ConfigWinProbabilityRow)
        if not _mcmc_or_warn("config_win_probabilities"):
            return empty_records_frame(ConfigWinProbabilityRow)
        group_idx = np.array([configs.index(c) for c in ids])
        idata = _fit_hierarchical(
            y,
            group_idx,
            configs,
            sigma_prior=prep.sd_within,
            pool_target=None,
            options=self.options,
        )
        summary = _hierarchical_summary(idata, configs, self.options.alpha)
        rows = [
            ConfigWinProbabilityRow(
                point_id=c,
                posterior_mean=summary[c]["posterior_mean"],
                hdi_lo=summary[c]["hdi_lo"],
                hdi_hi=summary[c]["hdi_hi"],
                p_best=summary[c]["p_is_best"],
                in_winner_set=c in winner_set,
            )
            for c in configs
        ]
        return records_frame(rows, ConfigWinProbabilityRow)
