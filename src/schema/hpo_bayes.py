"""src/schema/hpo_bayes.py: typed result records + options for src/evaluation/hpo_bayes.py.

`src/evaluation/hpo_bayes.py`'s `BayesEvaluator` grounds the same HPO decisions `src/evaluation/hpo_report.py`'s
`Reporter` answers classically, but probabilistically: hierarchical (partial-pooling) Bayesian
ANOVA for per-axis-level and per-config posteriors, a Gaussian-Process posterior for
continuous-axis optimum-location inference, and Optuna's importance evaluators reimplemented
fresh as a surrogate-based cross-check. This module holds the frozen dataclasses each
evaluation returns, following `src/schema/hpo_report.py`'s own convention exactly: stdlib
`@dataclass(frozen=True)`, every record reuses `RowMixin` from `src/schema/hpo_report.py` so
`pl.DataFrame([r.as_row() for r in rs])` is the one way a frame is built from records.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.schema.display_names import ALPHA
from src.schema.hpo_report import DEFAULT_SEED, RowMixin, _default_n_boot


@dataclass(frozen=True)
class HierarchicalLevelRow(RowMixin):
    """Goal 1 (primary): one row per (axis, level): the posterior mean/HDI of that level's
    true effect under a two-level Gaussian hierarchical (partial-pooling / empirical-Bayes)
    model fit over the SAME adjusted quantity (`Reporter._partial_resid(axis)`) Reporter's own
    Tukey/Dunnett already ranks, so the two engines compare level-for-level on identical
    footing. `p_is_best` is the fraction of posterior draws where this level's sampled group
    mean is the max across levels: a genuine Bayesian "probability this level is best,"
    which the classical engine cannot produce. `r_hat`/`ess_bulk` are MCMC convergence
    diagnostics (ArviZ): treat a level's numbers as provisional if `r_hat` is not close to
    1.0."""

    axis: str
    level: str
    n: int
    raw_mean: float
    posterior_mean: float
    hdi_lo: float
    hdi_hi: float
    p_is_best: float
    r_hat: float
    ess_bulk: float


@dataclass(frozen=True)
class HierarchicalInteractionRow(RowMixin):
    """Goal 1: one row per (axis_a level, axis_b level) cell of a two-way interaction check,
    pooled toward its ADDITIVE-MODEL prediction (`additive_prediction`, fit once via the plain
    OLS additive model `Reporter.interactions()` already builds) rather than a single global
    grand mean. `tau_posterior_mean` is the posterior between-cell SD around that additive
    prediction: its magnitude is a continuous, shrinkage-aware measure of "how much real
    interaction is here," in contrast to the classical test's binary significant/not
    framing."""

    axis_a: str
    axis_b: str
    level_a: str
    level_b: str
    n: int
    posterior_mean: float
    hdi_lo: float
    hdi_hi: float
    additive_prediction: float
    tau_posterior_mean: float
    r_hat: float


@dataclass(frozen=True)
class BayesianRidgeCoefficientRow(RowMixin):
    """Goal 1 (secondary, fast cross-check): one row per (axis, level): the absolute
    posterior mean/SD of that level, evaluated at the same equal-weight `_reference_row`
    Reporter's own `_ls_means` uses, from a `sklearn.linear_model.BayesianRidge` fit ONCE per
    cell on the full joint design (every axis's dummies + block dummies + covariates). The
    posterior SD is the FULL quadratic form through the coefficient covariance matrix
    (`row @ model.sigma_ @ row.T`), not `sqrt(diag(model.sigma_))` per-coefficient: the
    latter would ignore covariance terms and the intercept's own contribution and understate
    the true uncertainty."""

    axis: str
    level: str
    absolute_posterior_mean: float
    absolute_posterior_sd: float
    ci_lo: float
    ci_hi: float


@dataclass(frozen=True)
class GPOptimumRow(RowMixin):
    """Goal 2(c): the one question Reporter structurally cannot answer (it only proposes a
    CLIP region via `range_resolution()`, never a point estimate). A Gaussian Process
    (`sklearn.gaussian_process.GaussianProcessRegressor`, a genuinely Bayesian model: a
    posterior over functions, closed-form under a Gaussian prior/likelihood) fit on this
    continuous axis (plus the other discrete axes at their equal-weight mixture) gives
    `posterior_mean_argmax`, the grid location maximizing the posterior mean; `hdi_lo/hdi_hi`
    are NOT a credible interval on F1: they are the 2.5/97.5 percentiles of the ARGMAX
    LOCATION's own empirical distribution, built by sampling functions from the GP posterior
    (`sample_y`) and taking each sample's own grid-argmax."""

    axis: str
    posterior_mean_argmax: float
    ci_lo: float
    ci_hi: float
    grid_lo: float
    grid_hi: float
    n_samples: int
    in_declared_range: bool
    agrees_with_reporter_range: bool
    # True when the data pin the optimum's location on the SAMPLED part of the axis: status
    # `identified`, or `boundary` (pinned at the sampled edge: widen the range there). The
    # estimate and its interval are reported either way (2026-10-14: no more NaN rows), so a
    # consumer that acts on a location must gate on this flag or on `status`.
    identified: bool = True
    # identified | boundary | broad | flat | degenerate | no_fit (see GP_STATUS_* in hpo_bayes):
    # `flat` = the curve varies less than one observation's noise, so any location in the
    # interval is as good; `broad` = it varies but the argmax draws spread over most of the
    # support; `degenerate` = the fit itself is not trustworthy (a zero-width interior interval
    # from a fit whose noise sits at the floor set from the replicate sd).
    status: str = ""
    # Share of argmax draws on the first/last sampled grid point; high = optimum at an edge.
    p_edge: float = float("nan")
    # Range of the posterior mean over one observation's predictive sd (the flatness check).
    snr: float = float("nan")


@dataclass(frozen=True)
class GPCurve(RowMixin):
    """The full GP posterior `gp_optimum()` fits but discards, keeping only the argmax,
    `gp_curve()`'s sibling result, needed to draw a mean line + uncertainty band across the
    whole grid (`continuous_optimum_chart`) rather than a single point estimate. Same fit,
    same declared-range grid as `gp_optimum()` for the same `axis` and `BayesOptions`; the two
    are never guaranteed numerically identical only because each call refits its own GP
    (`sample_y`'s RNG draws differ run to run), not because the underlying model differs.
    `grid` is already descaled to the axis's own original units (e.g. raw learning_rate, not
    log10(learning_rate)); `mean`/`std` are in the target metric's own units (never
    log-scaled, only the axis being swept is)."""

    axis: str
    grid: list[float]
    mean: list[float]
    std: list[float]


@dataclass(frozen=True)
class OptunaImportanceRow(RowMixin):
    """Goal 2 (surrogate-based reasoning): Optuna's `FanovaImportanceEvaluator`/
    `PedAnovaImportanceEvaluator`, reimplemented fresh (a minimal in-memory `optuna.Study`
    rebuilt from this cell's trials: no code from the retired hpo_stats engine, which
    used the same pattern, is imported or copied) as a cross-check against Reporter's
    frequentist partial-omega^2 rankings. Both evaluators answer different questions (global
    variance-explained vs. top-quantile narrowing) so a caller reads both, never just one.
    `importance_mean`/`importance_std` come from resampling the TRIAL ROWS (not just the
    evaluator's internal seed) across `n_boot` refits: seed-only variance gives a
    misleadingly tiny, overconfident uncertainty band."""

    axis: str
    evaluator: str
    importance_mean: float
    importance_std: float
    n_boot: int


@dataclass(frozen=True)
class ConfigWinProbabilityRow(RowMixin):
    """Goal 3: `p_best` is the fraction of posterior draws (from the SAME hierarchical model
    Goal 1 fits, grouped by `point_id` instead of one axis's levels) where this configuration's
    sampled true mean is the max across every configuration in the cell: correctly propagating
    joint uncertainty in the model's shared `tau`/`sigma` across configs, rather than plugging
    in point estimates and treating each config as independent. `in_winner_set` cross-
    references membership in `Reporter.config_winner().winner_set` (the parametric
    Tukey-HSD/Dunnett winner set: Reporter's `_conformal()` never exposes per-config
    membership, only an aggregate set size/width, so that is the one available cross-check).
    `p_best` is the new contribution here, which nothing else in the repo produces."""

    point_id: str
    posterior_mean: float
    hdi_lo: float
    hdi_hi: float
    p_best: float
    in_winner_set: bool


@dataclass(frozen=True)
class BayesOptions(RowMixin):
    """Tuning knobs for `BayesEvaluator`, mirroring `src.schema.hpo_report.ReportOptions`'s own
    shape and defaults where the same concept applies (`alpha`, `seed`)."""

    seed: int = DEFAULT_SEED
    alpha: float = ALPHA
    # GP posterior-sample count for gp_optimum()'s argmax-location credible interval, and the
    # Monte-Carlo draw count import boundary shared with n_importance_boot's default scale.
    # Same platform-conditional default as ReportOptions.n_boot (src/schema/hpo_report.py) and
    # for the identical reason: this only controls the credible interval's own precision, not
    # what data the GP itself was fit on, so it's a free lever to cut under Pyodide.
    n_mc: int = field(default_factory=_default_n_boot)
    n_importance_boot: int = 50
    gp_grid_size: int = 300
    mcmc_draws: int = 1000
    mcmc_tune: int = 1000
    mcmc_chains: int = 4
    target_accept: float = 0.9
