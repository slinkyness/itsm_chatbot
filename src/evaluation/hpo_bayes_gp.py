"""src/evaluation/hpo_bayes_gp.py: the Gaussian-process and Optuna surrogates of `BayesEvaluator`.

The GP over one continuous axis's partial residual (`_fit_gp_for_axis`: the standardised
response, a Matern kernel with bounded length-scale, and a white-noise floor set from the
Reporter's replicate sd), the latent posterior its optimum interval is drawn from, the status
vocabulary of `GPOptimumRow`, and `_SurrogateMixin`, which serves `gp_optimum`, `gp_curve` and
`optuna_importance` to `src/evaluation/hpo_bayes.py`'s `BayesEvaluator`.
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from src.evaluation.hpo_report import Reporter
from src.evaluation.hpo_report_design import _descale, _stack
from src.evaluation.hpo_report_noise import _single_threaded_blas
from src.evaluation.hpo_report_prepare import _Prepared
from src.schema.hp_registry import is_log_scale
from src.schema.hpo_bayes import BayesOptions, GPCurve, GPOptimumRow, OptunaImportanceRow
from src.schema.hpo_report import empty_records_frame, records_frame

log = logging.getLogger(__name__)


# GaussianProcessRegressor's exact (Cholesky-based) fit is O(n^3) per restart, and
# _fit_gp_for_axis's n_restarts_optimizer=5 means 6 full refits per call - measured directly
# against this exact kernel config: ~4s at n=300, ~10s at n=500, ~50s at n=981. A single
# (stage, corpus, model, head) bucket can hold close to a thousand trials for a cheap-to-run
# pipeline (TF-IDF's tf1 stage in particular), and gp_optimum()/gp_curve() are each called
# fresh (no cross-call caching) from multiple cells per (corpus, axis) pair - an unbounded fit
# there was observed to run for over a day of continuous CPU with no error, just never
# finishing. Uniformly subsampling preserves the (x, y) joint relationship the regression
# actually needs - unlike Reporter's own oversized-stage cap, there's no "most recent"/"best"
# bias to preserve here, only fit speed, so a plain seeded random sample is the right shape.
_MAX_GP_FIT_SAMPLES = 300


@dataclass(frozen=True)
class _GPFit:
    """The GP fit shared by `gp_optimum()` (Goal 2c's point estimate) and `gp_curve()`
    (the full posterior mean/std curve `gp_optimum()` computes but discards): extracted so
    the two never drift into two subtly different fits of "the same" model. `grid`/`X_grid`
    are in the SCALED space the GP was actually fit in (log10(x) for a log-scale axis, so the
    kernel's single length-scale sees evenly-spaced decades rather than a wildly skewed raw
    range); `_descale(kind, v)` converts a scaled value back to the axis's original units.

    The GP models the axis's PARTIAL RESIDUAL: y with every other axis, base block and
    covariate removed: standardised to zero mean / unit variance by `y_mu`/`y_sd`; all of
    `gp`'s own quantities (mean, covariance, learned noise) are in those standardised units.
    `on_support` marks the grid points inside the sampled [min, max] of the axis: the declared
    range can extend past it, and the posterior there is the prior, not evidence."""

    gp: GaussianProcessRegressor
    grid: np.ndarray  # scaled, shape (gp_grid_size,)
    X_grid: np.ndarray  # scaled, shape (gp_grid_size, 1)
    kind: str
    dec_lo: float
    dec_hi: float
    lo_s: float  # scaled grid_lo
    hi_s: float  # scaled grid_hi
    on_support: np.ndarray  # bool, shape (gp_grid_size,)
    y_mu: float
    y_sd: float


# Length-scale bounds as a share of the declared (scaled) span: the floor stops a collapsed
# kernel from fitting wiggles through the noise, the ceiling is the "effectively constant" limit.
_GP_LENGTH_SCALE_FLOOR = 0.04
_GP_LENGTH_SCALE_CEIL = 3.0
# A partial residual needs this many residual degrees of freedom left after the nuisance fit,
# and at least this share of the rows.
_GP_MIN_RESIDUAL_DF = 10
_GP_MIN_RESIDUAL_FRAC = 0.2
# Fewest trials a GP is fitted to.
_GP_MIN_TRIALS = 5
# Kernel start values (length-scale as a share of the scaled span, white noise in standardised
# units), the Matern smoothness and the optimiser restarts.
_GP_INIT_LENGTH_SCALE = 0.17
_GP_INIT_NOISE = 0.1
_GP_MATERN_NU = 2.5
_GP_RESTARTS = 3
# An optimum is "identified" when the fitted curve spans at least this many predictive sds of one
# observation, and the 95% interval of the argmax draws covers at most this share of the support.
# Calibrated on the synthetic cells of tests/src/evaluation/test_hpo_stats_contract.py: a flat
# response gives snr <= 0.26 and a draw interval over 64-100 % of the support (8 seeds); a rising
# response across a short support (the edge case) gives snr 0.80-1.42 and 0-39 % (4 seeds); the
# bump cells of the contract (sigma 0.01-0.10 against a 0.30 height, three peak locations)
# give snr >= 2.8 and an interval of <= 7 % of the support.
_GP_IDENTIFIED_MIN_SNR = 0.5
_GP_IDENTIFIED_MAX_CI_FRAC = 0.5
# Kernel bounds in standardised units. The constant's ceiling was 1e2, and real sh2 cells pinned
# it there (sklearn ConvergenceWarning), so it is 1e3. The noise FLOOR is not lowered: a fit at
# the floor wants LESS noise than the data can have, so the floor comes from the Reporter's
# measured replicate noise instead (_GP_NOISE_FLOOR_SHARE of sd_within, squared, in the GP's
# standardised units), never below _GP_NOISE_FLOOR_MIN.
_GP_CONSTANT_BOUNDS = (1e-2, 1e3)
_GP_NOISE_FLOOR_MIN = 1e-5
_GP_NOISE_FLOOR_SHARE = 0.5
_GP_NOISE_CEIL = 1.0
# A learned noise within this factor of its floor counts as pinned to the floor.
_GP_AT_FLOOR_FACTOR = 1.05
# gp_optimum's status vocabulary (GPOptimumRow.status).
GP_STATUS_IDENTIFIED = "identified"
GP_STATUS_BOUNDARY = "boundary"
GP_STATUS_BROAD = "broad"
GP_STATUS_FLAT = "flat"
GP_STATUS_DEGENERATE = "degenerate"
GP_STATUS_NO_FIT = "no_fit"
_GP_LOCATED = frozenset({GP_STATUS_IDENTIFIED, GP_STATUS_BOUNDARY})


def _partial_residual(prep: _Prepared, cov_col: str) -> np.ndarray:
    """y with everything EXCEPT the intercept and `cov_col`'s own shared curve removed: every
    discrete axis, inherited base block, other covariate and selected per-level curve is fitted
    jointly with `cov_col`'s curve (so that curve cannot leak into them) and subtracted. What is
    left is level + the axis's pooled response curve + noise: the thing a 1-D GP should model.
    Falls back to the raw response when the nuisance model would leave too few residual degrees
    of freedom (tiny cells), where partialling out would just memorise the data."""
    y = prep._y(adjusted=False)
    n = prep.n
    dummies, blocks = prep._discrete_dummies(prep.discrete_axes), prep._block_dummies()
    design = _stack([np.ones((n, 1)), dummies, blocks, prep._cov_matrix()], n)
    with _single_threaded_blas():  # tall, thin least squares: threads only add contention
        if n - int(np.linalg.matrix_rank(design)) < max(_GP_MIN_RESIDUAL_DF, _GP_MIN_RESIDUAL_FRAC * n):
            return y
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    own = prep.cov_slice(cov_col)
    offset = 1 + dummies.shape[1] + blocks.shape[1]
    keep = np.ones(design.shape[1], dtype=bool)
    keep[0] = False
    keep[offset + own.start : offset + own.stop] = False
    return y - design[:, keep] @ beta[keep]


def _gp_noise_floor(sd_within: float, y_sd: float) -> float:
    """Lower bound of the GP's white noise in its standardised units: half the Reporter's
    replicate sd, squared. Trials at identical settings already show that much noise, so a
    curve that explains it away is fitting noise as structure."""
    if not (sd_within == sd_within and sd_within > 0 and y_sd > 0):
        return _GP_NOISE_FLOOR_MIN
    floor = (_GP_NOISE_FLOOR_SHARE * sd_within / y_sd) ** 2
    return float(np.clip(floor, _GP_NOISE_FLOOR_MIN, 0.5 * _GP_NOISE_CEIL))


def _fit_gp_for_axis(prep: _Prepared, axis: str, options: BayesOptions) -> _GPFit | None:
    """The setup `gp_optimum()` used to do inline, factored out so `gp_curve()` can reuse
    the identical fit rather than a second hand-maintained copy. Returns `None` exactly where
    `gp_optimum()` used to return its NaN-filled `GPOptimumRow` early: `axis` isn't continuous,
    or there are too few trials (< `_GP_MIN_TRIALS`) to fit a real GP: each caller decides its own empty-result
    shape for that case.

    Three properties the earlier fit lacked, each of which made the optimum collapse onto the
    declared lower bound: (1) the response is standardised HERE and the noise is LEARNED in those
    units: it used to be held at `prep.ms_error` in raw units while `normalize_y` rescaled y, so a
    noise level of the same order as the signal flattened the posterior; (2) one isotropic
    length-scale now acts on one input (the axis), not on the axis plus 0/1 dummy columns of
    other axes; (3) the length-scale is bounded below, so noise cannot be fitted as structure."""
    if axis not in prep.continuous_axes:
        return None
    cov_col = f"cov__{axis}"
    x = prep.dm[cov_col].to_numpy()
    if len(x) < _GP_MIN_TRIALS:
        return None
    kind, dec_lo, dec_hi = prep.cont_specs[axis]
    lo_s = math.log10(dec_lo) if is_log_scale(kind) and dec_lo > 0 else dec_lo
    hi_s = math.log10(dec_hi) if is_log_scale(kind) and dec_hi > 0 else dec_hi
    span = hi_s - lo_s
    if not span > 0:
        return None

    resid = _partial_residual(prep, cov_col)
    y_mu = float(resid.mean())
    y_sd = float(resid.std())
    if not y_sd > 0:
        y_sd = 1.0
    z = (resid - y_mu) / y_sd
    if len(x) > _MAX_GP_FIT_SAMPLES:
        idx = np.random.default_rng(options.seed).choice(
            len(x), size=_MAX_GP_FIT_SAMPLES, replace=False
        )
        x_fit, z_fit = x[idx], z[idx]
    else:
        x_fit, z_fit = x, z

    ls_lo, ls_hi = _GP_LENGTH_SCALE_FLOOR * span, _GP_LENGTH_SCALE_CEIL * span
    noise_lo = _gp_noise_floor(prep.sd_within, y_sd)
    kernel = ConstantKernel(1.0, _GP_CONSTANT_BOUNDS) * Matern(
        length_scale=float(np.clip(_GP_INIT_LENGTH_SCALE * span, ls_lo, ls_hi)),
        length_scale_bounds=(ls_lo, ls_hi),
        nu=_GP_MATERN_NU,
    ) + WhiteKernel(
        noise_level=float(np.clip(_GP_INIT_NOISE, noise_lo, _GP_NOISE_CEIL)),
        noise_level_bounds=(noise_lo, _GP_NOISE_CEIL),
    )
    gp = GaussianProcessRegressor(
        kernel=kernel, normalize_y=False, n_restarts_optimizer=_GP_RESTARTS, random_state=options.seed
    )
    # A kernel parameter pinned at its bound (ConvergenceWarning) is a real diagnostic (see
    # _GP_CONSTANT_BOUNDS), so it is kept, but as a log line: the warning's own text starts
    # with sklearn's install path, which a notebook export would bake into its output.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        gp.fit(x_fit.reshape(-1, 1), z_fit)
    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            log.info("GP kernel fit: %s", w.message)
        else:
            warnings.warn(w.message, w.category, stacklevel=2)

    grid = np.linspace(lo_s, hi_s, options.gp_grid_size)
    on_support = (grid >= x.min()) & (grid <= x.max())
    if not on_support.any():
        on_support = np.ones_like(grid, dtype=bool)
    return _GPFit(
        gp=gp,
        grid=grid,
        X_grid=grid.reshape(-1, 1),
        kind=kind,
        dec_lo=dec_lo,
        dec_hi=dec_hi,
        lo_s=lo_s,
        hi_s=hi_s,
        on_support=on_support,
        y_mu=y_mu,
        y_sd=y_sd,
    )


def _gp_status(
    snr: float, ci_frac: float, at_edge: bool, zero_width: bool, noise_at_floor: bool
) -> str:
    """Classify one fit (GPOptimumRow.status). Order matters: a flat curve has no optimum to
    trust whatever else holds; an argmax pinned at the sampled edge is a real answer (widen the
    range there), and its draw interval legitimately collapses to that edge. An interior
    interval may also be one or two grid points wide on a strong, well-sampled curve; it is
    `degenerate` only when the fit ALSO pushes its noise down to the floor set from the
    replicate sd, i.e. claims less noise than trials at identical settings show."""
    if snr < _GP_IDENTIFIED_MIN_SNR:
        return GP_STATUS_FLAT
    if at_edge:
        return GP_STATUS_BOUNDARY
    if zero_width and noise_at_floor:
        return GP_STATUS_DEGENERATE
    if ci_frac <= _GP_IDENTIFIED_MAX_CI_FRAC:
        return GP_STATUS_IDENTIFIED
    return GP_STATUS_BROAD


def _latent_posterior(fit: _GPFit) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and covariance of the LATENT curve over the grid (standardised units).
    `GaussianProcessRegressor.predict(return_cov=True)` returns the covariance of a noisy
    observation, i.e. with the learned white noise on the diagonal; subtracting it gives the
    function itself, which is what an argmax-location interval is about: sampling noisy
    functions would let single-point noise spikes pick the argmax."""
    mean, cov = fit.gp.predict(fit.X_grid, return_cov=True)
    noise = float(fit.gp.kernel_.k2.noise_level)
    return mean, cov - noise * np.eye(len(fit.grid))


class _SurrogateMixin:
    """The surrogate-based reads of `BayesEvaluator`: the Gaussian-process posterior over one
    continuous axis (`gp_optimum`, `gp_curve`) and Optuna's fANOVA / PED-ANOVA importances
    (`optuna_importance`). Reads only the evaluator's `options` and `reporter` fields."""

    options: BayesOptions
    reporter: Reporter

    def gp_optimum(self, axis: str) -> GPOptimumRow:
        """The one question Reporter structurally cannot answer: a Gaussian Process
        (genuinely Bayesian: a posterior over functions, closed-form under a Gaussian
        prior/likelihood) fit on this continuous axis (plus the other discrete axes' RAW
        per-trial values, so the GP sees real rows) gives `posterior_mean_argmax`, the grid
        location maximizing the posterior mean over the declared range (other axes held at
        their equal-weight combination when predicting, matching Reporter's own equal-weight
        LS-mean philosophy). The credible interval is on the ARGMAX LOCATION itself, not on
        F1: built by sampling functions from the GP posterior and taking each sample's own
        grid-argmax: Phase 2's "(c) can we infer the optimal value?".

        Both the point estimate and the draws are restricted to the SAMPLED support of the axis
        (the grid still spans the declared range, for `gp_curve`): where no trial ran, the
        posterior is the prior, and reporting an optimum there, or the declared lower bound, which
        is where a constant mean puts its argmax: is a statement about nothing.

        Every axis with a fit gets an estimate and its interval (never NaN since 2026-10-14);
        `status` says how far to trust it (`_gp_status`): on a `flat` or `broad` axis the
        interval spans most of the support, which is itself the answer ("anywhere in here"),
        and `identified` is True only for `identified`/`boundary`, the statuses a consumer may
        act on. NaN remains only for `no_fit` (not a continuous axis, or under 5 trials)."""
        prep = self.reporter.prepared
        nan = float("nan")
        fit = _fit_gp_for_axis(prep, axis, self.options)
        if fit is None:
            return GPOptimumRow(
                axis=axis,
                posterior_mean_argmax=nan,
                ci_lo=nan,
                ci_hi=nan,
                grid_lo=nan,
                grid_hi=nan,
                n_samples=0,
                in_declared_range=False,
                agrees_with_reporter_range=False,
                identified=False,
                status=GP_STATUS_NO_FIT,
            )
        mean, cov = _latent_posterior(fit)
        on = fit.on_support
        draws = np.random.default_rng(self.options.seed).multivariate_normal(
            mean, cov, size=self.options.n_mc, method="eigh", check_valid="ignore"
        )
        draw_idx = np.where(on[None, :], draws, -np.inf).argmax(axis=1)
        draw_locs = fit.grid[draw_idx]
        q_lo, q_hi = np.quantile(draw_locs, [self.options.alpha / 2, 1 - self.options.alpha / 2])
        support_idx = np.flatnonzero(on)
        edge_idx = {int(support_idx[0]), int(support_idx[-1])}
        p_edge = float(np.isin(draw_idx, list(edge_idx)).mean())
        support_span = float(fit.grid[on].max() - fit.grid[on].min())

        # flatness: the fitted curve varies by less than one observation's predictive sd
        noise = float(fit.gp.kernel_.k2.noise_level)
        sd_pred = np.sqrt(np.maximum(np.diag(cov), 0.0) + noise)
        snr = float(np.ptp(mean[on]) / sd_pred[on].mean())
        ci_frac = (float(q_hi - q_lo) / support_span) if support_span > 0 else 1.0
        point_idx = int(np.argmax(np.where(on, mean, -np.inf)))
        grid_step = float(fit.grid[1] - fit.grid[0]) if len(fit.grid) > 1 else 0.0
        at_edge = point_idx in edge_idx or p_edge >= 0.5
        zero_width = float(q_hi - q_lo) <= grid_step
        noise_floor = float(fit.gp.kernel_.k2.noise_level_bounds[0])
        noise_at_floor = noise <= noise_floor * _GP_AT_FLOOR_FACTOR
        status = _gp_status(snr, ci_frac, at_edge, zero_width, noise_at_floor)

        grid_lo, grid_hi = _descale(fit.kind, fit.lo_s), _descale(fit.kind, fit.hi_s)
        point_est = _descale(fit.kind, float(fit.grid[point_idx]))
        ci_lo, ci_hi = sorted([_descale(fit.kind, float(q_lo)), _descale(fit.kind, float(q_hi))])
        in_range = bool(min(fit.dec_lo, fit.dec_hi) <= point_est <= max(fit.dec_lo, fit.dec_hi))
        rr = self.reporter.range_resolution().filter(pl.col("axis") == axis)
        agrees = False
        if not rr.is_empty():
            plo, phi = float(rr["proposed_lo"][0]), float(rr["proposed_hi"][0])
            agrees = bool(min(plo, phi) <= point_est <= max(plo, phi))
        return GPOptimumRow(
            axis=axis,
            posterior_mean_argmax=point_est,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            grid_lo=grid_lo,
            grid_hi=grid_hi,
            n_samples=self.options.n_mc,
            in_declared_range=in_range,
            agrees_with_reporter_range=agrees,
            identified=status in _GP_LOCATED,
            status=status,
            p_edge=p_edge,
            snr=snr,
        )

    def gp_curve(self, axis: str) -> GPCurve:
        """The full GP posterior mean/std curve `gp_optimum()` fits but discards, keeping only
        the argmax: everything `continuous_optimum_chart` needs to draw a mean line + band
        across the whole grid rather than a single point. Same fit as `gp_optimum()`
        (`_fit_gp_for_axis`); the only new work is keeping `gp.predict(..., return_std=True)`'s
        full arrays instead of collapsing straight to an argmax. Empty (`grid=mean=std=[]`)
        wherever `gp_optimum()` would have returned its NaN row: `axis` not continuous, or
        too few trials to fit."""
        prep = self.reporter.prepared
        fit = _fit_gp_for_axis(prep, axis, self.options)
        if fit is None:
            return GPCurve(axis=axis, grid=[], mean=[], std=[])
        mean_pred, std_pred = fit.gp.predict(fit.X_grid, return_std=True)
        grid_descaled = [_descale(fit.kind, float(v)) for v in fit.grid]
        # back to the metric's own units (the GP works on the standardised partial residual);
        # `std` stays the predictive sd of one observation, noise included, as before
        return GPCurve(
            axis=axis,
            grid=grid_descaled,
            mean=[float(v * fit.y_sd + fit.y_mu) for v in mean_pred],
            std=[float(v * fit.y_sd) for v in std_pred],
        )

    def optuna_importance(self, evaluator: str = "fanova") -> pl.DataFrame:
        """Optuna's `FanovaImportanceEvaluator`/`PedAnovaImportanceEvaluator`, reimplemented
        fresh (a minimal in-memory `optuna.Study` rebuilt from this cell's trials - as a surrogate-based cross-check against Reporter's frequentist
        partial-omega^2 rankings. `importance_mean`/`importance_std` come from resampling the
        TRIAL ROWS (not just the evaluator's own internal seed) across `n_importance_boot`
        refits: seed-only variance gives a misleadingly tiny, overconfident band."""
        import optuna
        from optuna.distributions import CategoricalDistribution, FloatDistribution
        from optuna.importance import FanovaImportanceEvaluator, PedAnovaImportanceEvaluator
        from optuna.trial import TrialState, create_trial

        prep = self.reporter.prepared
        if prep.n == 0 or (not prep.discrete_axes and not prep.continuous_axes):
            return empty_records_frame(OptunaImportanceRow)
        evaluator_cls = {
            "fanova": FanovaImportanceEvaluator,
            "ped_anova": PedAnovaImportanceEvaluator,
        }.get(evaluator)
        if evaluator_cls is None:
            raise ValueError(f"unknown evaluator {evaluator!r} — use 'fanova' or 'ped_anova'")

        distributions: dict[str, object] = {}
        for a in prep.discrete_axes:
            levels = sorted(set(prep.dm[f"ax__{a}"].to_numpy().astype(str).tolist()))
            distributions[a] = CategoricalDistribution(levels)
        for a in prep.continuous_axes:
            kind, lo, hi = prep.cont_specs[a]
            distributions[a] = FloatDistribution(lo, hi, log=is_log_scale(kind))

        y = prep._y(adjusted=False)
        n = prep.n
        rng = np.random.default_rng(self.options.seed)
        rows_per_axis: dict[str, list[float]] = {a: [] for a in distributions}
        for _ in range(max(1, self.options.n_importance_boot)):
            idx = rng.integers(0, n, size=n)
            study = optuna.create_study(direction="maximize")
            trials = []
            for i in idx:
                params: dict[str, object] = {}
                for a in prep.discrete_axes:
                    params[a] = str(prep.dm[f"ax__{a}"][int(i)])
                for a in prep.continuous_axes:
                    # the raw (pre-log10) stored value always survives alongside cov__{a}
                    # (_prepare adds cov__{a} as a NEW column, never renaming the original).
                    params[a] = float(prep.dm[a][int(i)])
                trials.append(
                    create_trial(
                        state=TrialState.COMPLETE,
                        value=float(y[int(i)]),
                        params=params,
                        distributions=distributions,
                    )
                )
            study.add_trials(trials)
            try:
                importances = optuna.importance.get_param_importances(
                    study, evaluator=evaluator_cls(seed=self.options.seed)
                )
            except Exception:  # noqa: BLE001 - degrade rather than raise on a surrogate failure
                continue
            for a in distributions:
                rows_per_axis[a].append(float(importances.get(a, 0.0)))

        rows = [
            OptunaImportanceRow(
                axis=a,
                evaluator=evaluator,
                importance_mean=float(np.mean(vals)) if vals else float("nan"),
                importance_std=float(np.std(vals)) if vals else float("nan"),
                n_boot=len(vals),
            )
            for a, vals in rows_per_axis.items()
        ]
        return records_frame(rows, OptunaImportanceRow)
