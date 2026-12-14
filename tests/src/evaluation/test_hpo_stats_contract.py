"""Contract the HPO statistics engines must satisfy: `Reporter` and `BayesEvaluator`.

These tests state what is ASKED of the engines, on synthetic cells whose generating process
(`hpo_sim.make_tf1_cell`) is known, so each expectation is checked against ground truth rather
than against another estimate. They were written from two failures seen on real tf1/sh2 data:

  * a null axis (max_df, true effect ~0, ~380 trials per level) came back UNDERSWEPT instead of
    FLAT, and the C range stayed at its full declared span, because the noise floor was inflated
    (0.047 vs 0.021 once the dead low-C decades were removed);
  * `BayesEvaluator.gp_optimum` reported the LOWER BOUND of the axis for learning_rate and C
    whenever the fitted GP's length-scale collapsed (a flat posterior mean has argmax index 0).

Statistical ideas each section leans on (all textbook, none invented here):

  Equivalence testing (TOST / ROPE)  "no practical difference" needs the whole interval of the
        gap inside +-margin; its width is set by the residual variance, so an analysis that
        leaves explainable structure in the error term cannot reach it (ANCOVA precision).
  Type-I error control               a null axis must not be called different more often than the
        nominal alpha allows (Holm / family-wise error).
  Winner's curse                     the maximum of many noisy unreplicated means is biased up, so
        a level supported by one trial cannot be "the winner".
  Epsilon-optimal set                a range proposal is an estimate of {x : f(x) >= f* - eps};
        it must keep the whole set (recall) and drop what is clearly worse (precision).
  Scale equivariance, identifiability  an optimum's LOCATION cannot depend on the metric's units,
        and a response with no optimum must not be reported to have one.

Conventions: the margin, alpha and minimum replicates come from the production
`ReportOptions`/`hpo_report` (never restated); every assert states the domain rule. Cases are
`parametrize` rows (each failing case is its own test id), so the repo's fail-complete
`checked` pattern is unnecessary here. A contract the CURRENT engine violates is marked
`known_gap`: a strict xfail plus the `xfail_known_gap` marker, so the suite stays green and a
strict XPASS forces removing the mark once the rewrite fixes it. (2026-10-01: all 22 marks were
removed when the engines were repaired; the helpers stay for the next gap.) The only engine-specific code
is the adapters at the top; `reference_optimum`/`oracle_range` further down are independent
estimators that satisfy the same checks, proving the contract is satisfiable.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
import polars as pl
import pytest
from scipy.stats import binom, norm, studentized_range
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from src.evaluation.hpo_bayes import BayesEvaluator
from src.evaluation.hpo_report import Reporter
from src.evaluation.hpo_report_design import _MIN_REPS
from src.hpo.hpo_search_space import tfidf_stage_space
from src.schema.hpo_bayes import BayesOptions
from src.schema.hpo_report import LevelVerdict, ReportOptions
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import (
    AXIS_C,
    AXIS_MAX_DF,
    CORPUS,
    HEAD,
    MODEL,
    STAGE,
    Truth,
    declared_log_range,
    make_tf1_cell,
)

pytestmark = pytest.mark.slow  # every case builds a Reporter on hundreds of trials

REPORT_OPTS = ReportOptions(n_boot=40, n_mc=40, seed=20261001)
BAYES_OPTS = BayesOptions(n_mc=100, seed=20261001)
MARGIN, ALPHA = ReportOptions().margin, ReportOptions().alpha
SIGMA = 0.01  # irreducible per-trial noise in the equivalence cells
GRID_STEP = 0.05  # decades - the resolution an optimum location is judged at


def known_gap(reason: str):
    """Marks for a contract the current engine is known to violate (see module docstring).
    Usable as `marks=known_gap(...)` on a `pytest.param` or as a decorator via `.apply`."""
    return [pytest.mark.xfail_known_gap, pytest.mark.xfail(strict=True, reason=reason)]


def gap_test(reason: str):
    def decorate(fn):
        for mark in known_gap(reason):
            fn = mark(fn)
        return fn

    return decorate


# ───────────────────────────── cells (cached: building a Reporter is the slow part) ─────────────


@functools.cache
def cell(shape: str, n_per_point: int, gap: float = 0.0, singletons: int = 0, seed: int = 0):
    """`shape`: control (flat response, no nuisance structure) | shape_only (sigmoid response in
    C) | interaction (sigmoid response AND an ngram x C interaction). `gap` is a true max_df
    effect on its first level (0 = null axis)."""
    levels = tfidf_stage_space(STAGE, MODEL)[AXIS_MAX_DF]
    return make_tf1_cell(
        n_per_point=n_per_point, sigma=SIGMA, seed=seed, singleton_max_df=singletons,
        response="flat" if shape == "control" else "sigmoid", interaction=shape == "interaction",
        max_df_effects={levels[0]: gap} if gap else None,
    )


@functools.cache
def reporter(shape: str, n_per_point: int, gap: float = 0.0, singletons: int = 0) -> Reporter:
    return Reporter.build(
        cell(shape, n_per_point, gap, singletons)[0], STAGE, CORPUS, MODEL, head=HEAD,
        options=REPORT_OPTS,
    )


# ───────────────────────────── engine adapters (the only engine-specific code) ──────────────────


class Decision(str, Enum):
    EQUIVALENT = "equivalent"  # interval of every level gap lies inside +-margin
    DIFFERENT = "different"  # some gap is significant (and the levels are not equivalent)
    UNDECIDED = "undecided"  # neither: the data cannot say


class ReporterEngine:
    """`Reporter.axis_levels()` verdicts: FLAT -> EQUIVALENT, DECISIVE -> DIFFERENT."""

    def __init__(self, rep: Reporter):
        self.rep = rep

    def levels(self, axis: str) -> pl.DataFrame:
        return self.rep.axis_levels().filter(pl.col("axis") == axis)

    def decision(self, axis: str) -> Decision:
        verdict = self.levels(axis)["axis_verdict"][0]
        return {LevelVerdict.FLAT.value: Decision.EQUIVALENT,
                LevelVerdict.DECISIVE.value: Decision.DIFFERENT}.get(verdict, Decision.UNDECIDED)

    def halfwidth(self, axis: str) -> float:
        lv = self.levels(axis)
        return float(((lv["tukey_ci_hi"] - lv["tukey_ci_lo"]) / 2).max())

    def winner(self, axis: str) -> tuple[str, int]:
        w = self.levels(axis).filter(pl.col("is_winner"))
        return str(w["level"][0]), int(w["n_reps"][0])

    def proposed_range_log10(self, axis: str) -> tuple[float, float]:
        rr = self.rep.range_resolution().filter(pl.col("axis") == axis)
        return math.log10(float(rr["proposed_lo"][0])), math.log10(float(rr["proposed_hi"][0]))


class RidgeEngine:
    """`BayesEvaluator.bayesian_ridge_levels()` as a ROPE decision. Level means are compared
    pairwise with a Bonferroni-corrected normal interval (the ridge posterior carries no
    between-level covariance, so the pairwise sd is the conservative sqrt(sd_i^2 + sd_j^2))."""

    def __init__(self, rep: Reporter):
        self.ev = BayesEvaluator.build(None, STAGE, CORPUS, MODEL, head=HEAD,
                                       options=BAYES_OPTS, reporter=rep)

    def _pairs(self, axis: str) -> list[tuple[float, float]]:
        lv = self.ev.bayesian_ridge_levels(axis)
        mu, sd = lv["absolute_posterior_mean"].to_numpy(), lv["absolute_posterior_sd"].to_numpy()
        n_pairs = len(mu) * (len(mu) - 1) // 2
        z = norm.ppf(1 - ALPHA / (2 * n_pairs))
        return [(abs(mu[i] - mu[j]), z * math.hypot(sd[i], sd[j]))
                for i in range(len(mu)) for j in range(i + 1, len(mu))]

    def decision(self, axis: str) -> Decision:
        pairs = self._pairs(axis)
        if max(gap + half for gap, half in pairs) < MARGIN:
            return Decision.EQUIVALENT
        if any(gap - half > 0 for gap, half in pairs):
            return Decision.DIFFERENT
        return Decision.UNDECIDED

    def halfwidth(self, axis: str) -> float:
        return max(half for _, half in self._pairs(axis))


ENGINES = {"reporter": ReporterEngine, "bayes_ridge": RidgeEngine}


def engine(kind: str, shape: str, n_per_point: int, gap: float = 0.0, singletons: int = 0):
    return ENGINES[kind](reporter(shape, n_per_point, gap, singletons))


# ───────────────────────────── 1. equivalence testing (TOST / ROPE) ─────────────────────────────

N_NUISANCE, N_SHAPE_ONLY = 20, 40  # trials per design point (50 points)


def test_scenario_is_resolvable_by_an_oracle():
    """Precondition for everything below: with the TRUE noise a correctly specified analysis has
    a simultaneous (studentized-range) half-width small enough to call a 0.5*margin gap
    equivalent. If this fails the scenario, not the engine, is wrong."""
    truth = cell("interaction", N_NUISANCE)[1]
    k = len(tfidf_stage_space(STAGE, MODEL)[AXIS_MAX_DF])
    n_design_points = truth.n_rows // N_NUISANCE
    q = studentized_range.ppf(1 - ALPHA, k, truth.n_rows - n_design_points)
    half = q * SIGMA / math.sqrt(truth.n_per_max_df_level)
    assert half + 0.5 * MARGIN < MARGIN, (
        f"oracle half-width {half:.4f} + a half-margin gap must stay inside the margin {MARGIN}"
    )


@pytest.mark.parametrize("kind, shape, n_per_point", [
    pytest.param("reporter", "shape_only", N_SHAPE_ONLY, id="reporter-smooth_shape_only"),
    pytest.param("reporter", "interaction", N_NUISANCE, id="reporter-shape_plus_interaction"),
    pytest.param("bayes_ridge", "shape_only", N_SHAPE_ONLY, id="bayes_ridge-smooth_shape_only"),
    pytest.param("bayes_ridge", "interaction", N_NUISANCE, id="bayes_ridge-shape_plus_interaction"),
])
def test_null_axis_is_declared_equivalent_despite_structured_nuisance(kind, shape, n_per_point):
    """A discrete axis with NO true effect must be declared equivalent when the experiment is
    large enough for a correctly specified analysis to show it (see the oracle test). The
    nuisance (a sigmoid response in C, and an ngram x C interaction) is explainable structure;
    leaving it in the error term must not cost the equivalence conclusion."""
    got = engine(kind, shape, n_per_point).decision(AXIS_MAX_DF)
    assert got is Decision.EQUIVALENT, (
        f"max_df has no true effect and ~{cell(shape, n_per_point)[1].n_per_max_df_level} trials "
        f"per level, so it must be EQUIVALENT, got {got.value}"
    )


@pytest.mark.parametrize("kind", ["reporter", "bayes_ridge"])
@pytest.mark.parametrize("shape, n_per_point", [
    pytest.param("shape_only", N_SHAPE_ONLY, id="smooth_shape_only"),
    pytest.param("interaction", N_NUISANCE, id="shape_plus_interaction"),
])
def test_structured_nuisance_costs_at_most_half_again_the_interval_width(kind, shape, n_per_point):
    """ANCOVA efficiency, measured directly: the SAME experiment without nuisance structure
    (flat response) gives the best attainable interval; modelling the nuisance correctly must
    leave the interval within 1.5x of it. Catches inflated noise even where a verdict still
    passes by luck."""
    nuisance = engine(kind, shape, n_per_point).halfwidth(AXIS_MAX_DF)
    control = engine(kind, "control", n_per_point).halfwidth(AXIS_MAX_DF)
    assert nuisance <= 1.5 * control, (
        f"interval half-width {nuisance:.4f} vs {control:.4f} without nuisance "
        f"(ratio {nuisance / control:.1f}, allowed 1.5)"
    )


# ───────────────────────────── 2. validity both ways: not a lazy FLAT ────────────────────────────


@pytest.mark.parametrize("kind", ["reporter", "bayes_ridge"])
@pytest.mark.parametrize("gap_in_margins, expected", [
    pytest.param(0.0, Decision.EQUIVALENT, id="no_effect"),
    pytest.param(0.5, Decision.EQUIVALENT, id="half_margin"),
    pytest.param(2.0, Decision.DIFFERENT, id="two_margins"),
    pytest.param(5.0, Decision.DIFFERENT, id="five_margins"),
])
def test_decision_tracks_the_true_gap(kind, gap_in_margins, expected):
    """TOST decides on the interval, not the p-value: a true gap of half the margin, measured
    precisely, is practically equivalent; gaps of two or more margins are different. The same
    nuisance as above: a rewrite must not buy its FLAT by losing the ability to say DIFFERENT."""
    got = engine(kind, "interaction", N_NUISANCE, gap=gap_in_margins * MARGIN).decision(AXIS_MAX_DF)
    assert got is expected, f"true gap {gap_in_margins} margins must read {expected.value}, got {got.value}"


REPLICATES = 30


@functools.cache
def null_replicate(seed: int) -> Reporter:
    """A small null experiment (max_df has no effect) under the interaction nuisance."""
    frames, _ = make_tf1_cell(n_per_point=8, sigma=SIGMA, interaction=True, seed=seed)
    return Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=REPORT_OPTS)


@pytest.mark.parametrize("kind", ["reporter", "bayes_ridge"])
def test_null_axis_false_positive_rate_respects_alpha(kind):
    """Family-wise error control: across replicated null experiments the share called DIFFERENT
    may not exceed what alpha allows. The bound is the 99.9th binomial percentile, so a correctly
    calibrated engine fails this test about once in a thousand runs. Guards against 'fixing' the
    equivalence gap by loosening the test."""
    replicates = REPLICATES
    false_positives = sum(
        ENGINES[kind](null_replicate(seed)).decision(AXIS_MAX_DF) is Decision.DIFFERENT
        for seed in range(replicates)
    )
    allowed = int(binom.ppf(0.999, replicates, ALPHA))
    assert false_positives <= allowed, (
        f"{false_positives}/{replicates} null axes called DIFFERENT, alpha={ALPHA} allows {allowed}"
    )


# ───────────────────────────── 3. levels supported by one trial ───────────────────────────────────

SINGLETONS = 100  # real tf1 data carries ~100 off-grid max_df values, one trial each


def test_axis_winner_is_supported_by_replicates():
    """Winner's curse: the best of many unreplicated means is biased upward by selection alone.
    A level with fewer than the minimum replicates cannot be reported as the axis winner while
    replicated levels exist."""
    level, n_reps = ReporterEngine(reporter("control", N_NUISANCE, singletons=SINGLETONS)).winner(AXIS_MAX_DF)
    assert n_reps >= _MIN_REPS, f"winner {level!r} rests on {n_reps} trial(s); need >= {_MIN_REPS}"


def test_unreplicated_levels_do_not_change_the_decision_on_replicated_ones():
    """Data monotonicity: adding observations that carry no information about the replicated
    levels must not change the conclusion they support."""
    base = ReporterEngine(reporter("control", N_NUISANCE)).decision(AXIS_MAX_DF)
    padded = ReporterEngine(reporter("control", N_NUISANCE, singletons=SINGLETONS)).decision(AXIS_MAX_DF)
    assert padded is base, f"adding {SINGLETONS} one-trial levels changed {base.value} to {padded.value}"


# ───────────────────────────── 4. continuous range = epsilon-optimal set ─────────────────────────

N_RANGE = 40


def _range_truth() -> Truth:
    return cell("shape_only", N_RANGE)[1]


def test_range_proposal_keeps_the_epsilon_optimal_region():
    """Recall: never discard a value whose true response is within one margin of the best,
    narrowing past it risks losing the optimum."""
    lo, hi = ReporterEngine(reporter("shape_only", N_RANGE)).proposed_range_log10(AXIS_C)
    want_lo, want_hi = _range_truth().near_optimal(MARGIN)
    assert lo <= want_lo and hi >= want_hi, (
        f"proposal log10 C [{lo:.2f}, {hi:.2f}] must contain the 1-margin-optimal "
        f"[{want_lo:.2f}, {want_hi:.2f}]"
    )


def test_range_proposal_excludes_clearly_worse_regions():
    """Precision: nothing whose true response is more than two margins below the best may be
    re-swept. (The kept window is ~0.3 decade wide on the low side: the strictest the data
    supports; `oracle_range` below shows it is attainable.)"""
    lo, hi = ReporterEngine(reporter("shape_only", N_RANGE)).proposed_range_log10(AXIS_C)
    ok_lo, ok_hi = _range_truth().near_optimal(2 * MARGIN)
    assert lo >= ok_lo and hi <= ok_hi, (
        f"proposal log10 C [{lo:.2f}, {hi:.2f}] re-sweeps regions >2 margins below the optimum; "
        f"it must stay inside [{ok_lo:.2f}, {ok_hi:.2f}]"
    )


# ───────────────────────────── 5. GP optimum (learning_rate / C location) ────────────────────────


@dataclass(frozen=True)
class Optimum:
    """An optimum-location estimate in log10 units; `identified` is False when the engine says
    the response has no determinable optimum."""

    argmax: float
    ci_lo: float
    ci_hi: float
    identified: bool


@functools.cache
def gp_cell(response: str, sigma: float, peak: float = -0.5, scale: float = 1.0,
            offset: float = 0.0, support: tuple[float, float] | None = None):
    return make_tf1_cell(n_per_point=20, sigma=sigma, response=response, peak=peak,
                         metric_scale=scale, metric_offset=offset, support=support)


def current_optimum(frames) -> Optimum:
    """`BayesEvaluator.gp_optimum`, log10-scaled. An unidentified row carries NaN for the
    location, which `value` maps to NaN."""
    ev = BayesEvaluator.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=BAYES_OPTS,
                              reporter_options=REPORT_OPTS)
    row = ev.gp_optimum(AXIS_C)
    value = lambda v: math.log10(v) if v == v and v > 0 else float("nan")
    return Optimum(value(row.posterior_mean_argmax), value(row.ci_lo), value(row.ci_hi), row.identified)


def check_recovers(opt: Optimum, truth: Truth, label: str = "") -> None:
    """The three things a usable optimum estimate must do: locate it, bracket it, and be
    informative (a CI spanning most of the range is a non-answer)."""
    span = truth.declared[1] - truth.declared[0]
    want = truth.argmax()
    assert opt.identified, f"{label}optimum reported as unidentified although the response has a clear peak"
    assert abs(opt.argmax - want) <= 0.5, (
        f"{label}argmax log10 C {opt.argmax:.2f} is {abs(opt.argmax - want):.2f} decades from the "
        f"true {want:.2f}"
        + (" — pinned to the lower bound" if abs(opt.argmax - truth.declared[0]) < GRID_STEP else "")
    )
    assert opt.ci_lo <= want <= opt.ci_hi, f"{label}95% CI [{opt.ci_lo:.2f}, {opt.ci_hi:.2f}] misses the true optimum {want:.2f}"
    assert opt.ci_hi - opt.ci_lo <= span / 2, (
        f"{label}95% CI width {opt.ci_hi - opt.ci_lo:.1f} decades covers over half the "
        f"{span:.0f}-decade range — an uninformative interval"
    )


NOISE_SWEEP = [
    pytest.param(peak, sigma, id=f"peak{peak:+.1f}_sigma{sigma}")
    for peak in (-3.0, -0.5, 2.0) for sigma in (0.01, 0.05, 0.10)
]


@pytest.mark.parametrize("peak, sigma", NOISE_SWEEP)
def test_gp_optimum_is_recovered_at_any_peak_location_and_noise_level(peak, sigma):
    """The optimum must be found wherever it is, near either edge or inside, at the noise
    levels real F1 sweeps have (a normalised noise of 0.1-0.4 of the metric's variance). An
    answer pinned to a grid edge unless the true optimum is there is the failure seen on
    learning_rate and C."""
    frames, truth = gp_cell("bump", sigma, peak=peak)
    check_recovers(current_optimum(frames), truth)


@pytest.mark.parametrize("scale, offset", [
    pytest.param(0.1, 0.0, id="x0.1"),
    pytest.param(10.0, 0.2, id="x10_plus_0.2"),
])
def test_optimum_location_does_not_depend_on_the_metrics_units(scale, offset):
    """Scale equivariance: y -> a*y + b cannot move where the optimum is. (An engine that mixes
    raw-unit and standardised-unit quantities fails exactly this.)"""
    base = current_optimum(gp_cell("bump", 0.05)[0])
    rescaled = current_optimum(gp_cell("bump", 0.05, scale=scale, offset=offset)[0])
    assert abs(rescaled.argmax - base.argmax) <= 3 * GRID_STEP, (
        f"argmax moved from {base.argmax:.2f} to {rescaled.argmax:.2f} log10 C under y -> {scale}*y + {offset}"
    )


def test_a_response_with_no_optimum_is_reported_as_unidentified():
    """Identifiability: with a flat response any location is equally good, so no 'optimum'
    exists. Reporting a boundary value invites the user to act on noise."""
    opt = current_optimum(gp_cell("flat", 0.05)[0])
    assert not opt.identified, f"flat response reported an optimum at log10 C {opt.argmax:.2f}"


RISING_SUPPORT = (declared_log_range()[0], declared_log_range()[0] + 0.7)


def test_optimum_beyond_the_sampled_edge_is_reported_at_the_edge_not_the_far_end():
    """Data cover only the bottom 0.7 decade of the declared range and F1 rises across it (the
    sh2 mbert/linux_bugs shape): the best EVIDENCE is at the upper edge of what was sampled.
    The estimate must lie inside the sampled support and in its upper half."""
    violations: list[str] = []
    frames, truth = gp_cell("rising", 0.05, support=RISING_SUPPORT)
    opt = current_optimum(frames)
    lo, hi = truth.support
    with checked(violations, "argmax"):
        if not (lo <= opt.argmax <= hi):
            violations.append(f"argmax: argmax {opt.argmax:.2f} lies outside the sampled support [{lo:.2f}, {hi:.2f}]")
    with checked(violations, "response_rises_across_support_yet_argmax"):
        if not (opt.argmax >= (lo + hi) / 2):
            violations.append(f"response_rises_across_support_yet_argmax: response rises across the support yet argmax {opt.argmax:.2f} is in its lower half")

    if violations:
        raise AssertionError(
            f"Validation def optimum_beyond_the_sampled_edge_is_reported_at_the_edge_not_the_far_end failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ───────────────────────────── independent estimators: the contract is satisfiable ───────────────


def reference_optimum(frames, seed: int = 0) -> Optimum:
    """A GP estimate built the way the proposed fix describes: a 1-D GP on the partial residual
    (additive discrete / other-covariate effects removed), noise learned in standardised units,
    length-scale bounded below, argmax and CI restricted to the sampled support, and
    'identified' only if the curve's range is large against its own uncertainty."""
    prep = Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=REPORT_OPTS).prepared
    x, y = prep.dm[f"cov__{AXIS_C}"].to_numpy(), prep.dm["y"].to_numpy()
    kind, dec_lo, dec_hi = prep.cont_specs[AXIS_C]
    lo, hi = math.log10(dec_lo), math.log10(dec_hi)
    parts = [np.ones((len(y), 1))]
    parts.append(prep.dm.select([f"ax__{a}" for a in prep.discrete_axes]).to_dummies(drop_first=True).to_numpy().astype(float))
    for col in prep.cov_cols:
        if col != f"cov__{AXIS_C}":
            v = prep.dm[col].to_numpy() - prep.dm[col].mean()
            parts += [v[:, None], (v**2)[:, None]]
    design = np.column_stack(parts)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design[:, 1:] @ beta[1:]
    idx = np.random.default_rng(seed).choice(len(x), min(300, len(x)), replace=False)
    kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * Matern(1.0, length_scale_bounds=(0.25, 3 * (hi - lo)), nu=2.5)
              + WhiteKernel(0.1, (1e-3, 1.0)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=3,
                                  random_state=seed).fit(x[idx, None], resid[idx])
    grid = np.linspace(lo, hi, 300)
    on_support = (grid >= x.min()) & (grid <= x.max())
    mean, sd = gp.predict(grid[:, None], return_std=True)
    draws = np.where(on_support[:, None], gp.sample_y(grid[:, None], 200, random_state=seed), -np.inf)
    ci_lo, ci_hi = np.quantile(grid[draws.argmax(axis=0)], [ALPHA / 2, 1 - ALPHA / 2])
    identified = float(np.ptp(mean[on_support]) / sd[on_support].mean()) >= 1.0
    return Optimum(float(grid[np.argmax(np.where(on_support, mean, -np.inf))]), float(ci_lo), float(ci_hi), identified)


@pytest.mark.parametrize("peak, sigma", [(p.values[0], p.values[1]) for p in NOISE_SWEEP])
def test_reference_estimator_recovers_the_optimum_at_every_peak_and_noise(peak, sigma):
    frames, truth = gp_cell("bump", sigma, peak=peak)
    check_recovers(reference_optimum(frames), truth, label="reference: ")


def test_reference_estimator_is_unit_free_and_flags_the_flat_and_edge_cases():
    violations: list[str] = []
    base = reference_optimum(gp_cell("bump", 0.05)[0])
    for scale, offset in ((0.1, 0.0), (10.0, 0.2)):
        moved = reference_optimum(gp_cell("bump", 0.05, scale=scale, offset=offset)[0])
        with checked(violations, f"reference_moved_under[{(scale, offset)!r}]"):
            if not (abs(moved.argmax - base.argmax) <= 3 * GRID_STEP):
                violations.append(f"reference_moved_under[{(scale, offset)!r}]: reference moved under y -> {scale}*y + {offset}")
    with checked(violations, "reference_flag_flat_response"):
        if not (not reference_optimum(gp_cell("flat", 0.05)[0]).identified):
            violations.append("reference_flag_flat_response: reference must flag a flat response")
    frames, truth = gp_cell("rising", 0.05, support=RISING_SUPPORT)
    edge = reference_optimum(frames)
    lo, hi = truth.support
    with checked(violations, "reference_argmax"):
        if not ((lo + hi) / 2 <= edge.argmax <= hi):
            violations.append(f"reference_argmax: reference argmax {edge.argmax:.2f} not in the upper half of [{lo:.2f}, {hi:.2f}]")

    if violations:
        raise AssertionError(
            f"Validation def reference_estimator_is_unit_free_and_flags_the_flat_and_edge_cases failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def oracle_range(truth: Truth, frames, bin_width: float = 0.1, within: float = 1.5 * MARGIN) -> tuple[float, float]:
    """Binned-mean range estimate: keep every bin whose mean F1 is within 1.5 margins of the
    best bin. Halfway between the recall (1x) and exclusion (2x) thresholds, so it only passes
    if the contract's window is wide enough for a sensible estimator."""
    x = np.log10(frames.params.filter(pl.col("param") == AXIS_C)["value"].cast(pl.Float64).to_numpy())
    y = frames.metrics["value"].to_numpy()
    edges = np.arange(truth.support[0], truth.support[1] + bin_width, bin_width)
    which = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    means = np.array([y[which == b].mean() if (which == b).any() else -np.inf for b in range(len(edges) - 1)])
    keep = np.flatnonzero(means >= means.max() - within)
    return float(edges[keep.min()]), float(edges[keep.max() + 1])


def test_oracle_range_estimator_meets_both_range_thresholds():
    violations: list[str] = []
    frames, truth = cell("shape_only", N_RANGE)
    lo, hi = oracle_range(truth, frames)
    recall_lo, recall_hi = truth.near_optimal(MARGIN)
    ok_lo, ok_hi = truth.near_optimal(2 * MARGIN)
    with checked(violations, "oracle"):
        if not (lo <= recall_lo and hi >= recall_hi):
            violations.append(f"oracle: oracle [{lo:.2f}, {hi:.2f}] loses the 1-margin region")
    with checked(violations, "oracle_2"):
        if not (lo >= ok_lo and hi <= ok_hi):
            violations.append(f"oracle_2: oracle [{lo:.2f}, {hi:.2f}] keeps regions >2 margins below the optimum")

    if violations:
        raise AssertionError(
            f"Validation def oracle_range_estimator_meets_both_range_thresholds failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
