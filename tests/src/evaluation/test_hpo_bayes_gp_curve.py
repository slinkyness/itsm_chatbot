"""Tests for the Phase 3 sh2 `learning_rate`/`train_loss` pieces:
`src.tracking.trial_frames.train_loss_optimum_frame` and `src.evaluation.hpo_bayes.BayesEvaluator`'s
`gp_curve()`/`gp_optimum()` pair (the same `_fit_gp_for_axis` fit, one collapsing to an
argmax, the other keeping the full posterior mean/std curve).

Reuses tests/src/conftest.py's `make_trials` factory for a real `TrialFrames` shape.
"""

from __future__ import annotations

import math

import polars as pl
import pytest

from src.evaluation.hpo_bayes import BayesEvaluator
from src.evaluation.hpo_report import Reporter
from src.schema.hpo_bayes import BayesOptions, GPCurve, GPOptimumRow
from src.schema.hpo_report import ReportOptions, TrialFrames
from src.tracking.trial_frames import train_loss_optimum_frame
from tests.conftest import checked


@pytest.fixture
def fast_bayes_opts() -> BayesOptions:
    return BayesOptions(seed=20260914, n_mc=80, gp_grid_size=30)


# ── train_loss_optimum_frame ─────────────────────


def test_train_loss_optimum_frame_sign_flips_and_renames():
    violations: list[str] = []
    metrics = pl.DataFrame({
        "run_id": ["r1", "r2", "r3"],
        "metric": ["loss__train_loss", "loss__train_loss", "f1__global__all__m"],
        "value": [0.5, 1.2, 0.8],
    })
    frames = TrialFrames(runs=pl.DataFrame(), metrics=metrics, params=pl.DataFrame())
    out = train_loss_optimum_frame(frames)
    # only the loss__train_loss rows, not f1
    with checked(violations, "only_loss_train_loss_rows_may_kept_not"):
        if not (out.height == 2):
            violations.append(f"only_loss_train_loss_rows_may_kept_not: only the loss__train_loss rows may be kept, not f1, got {out.height}")
    with checked(violations, "train_loss_renamed_global_objective"):
        if not (set(out["metric"].unique().to_list()) == {"train_loss__global__all__m"}):
            violations.append("train_loss_renamed_global_objective: train loss must be renamed to the global objective shape, got "
                f"{out['metric'].unique().to_list()}")
    by_run = dict(zip(out["run_id"].to_list(), out["value"].to_list()))
    with checked(violations, "train_loss_sign_flipped_higher_better"):
        if not (by_run["r1"] == pytest.approx(-0.5)):
            violations.append(f"train_loss_sign_flipped_higher_better: train loss must be sign-flipped so higher is better, got {by_run['r1']}")
    with checked(violations, "train_loss_sign_flipped_higher_better_2"):
        if not (by_run["r2"] == pytest.approx(-1.2)):
            violations.append(f"train_loss_sign_flipped_higher_better_2: train loss must be sign-flipped so higher is better, got {by_run['r2']}")

    if violations:
        raise AssertionError(
            f"Validation def train_loss_optimum_frame_sign_flips_and_renames failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_train_loss_optimum_frame_empty_metrics_returns_empty():
    frames = TrialFrames(runs=pl.DataFrame(), metrics=pl.DataFrame(), params=pl.DataFrame())
    assert train_loss_optimum_frame(frames).is_empty(), (
        "no train-loss rows must give an empty frame"
    )


def test_train_loss_optimum_frame_no_train_loss_rows_returns_empty():
    metrics = pl.DataFrame({"run_id": ["r1"], "metric": ["f1__global__all__m"], "value": [0.8]})
    frames = TrialFrames(runs=pl.DataFrame(), metrics=metrics, params=pl.DataFrame())
    assert train_loss_optimum_frame(frames).is_empty(), (
        "no train-loss rows must give an empty frame"
    )


def test_train_loss_optimum_frame_does_not_mutate_input():
    violations: list[str] = []
    metrics = pl.DataFrame({"run_id": ["r1"], "metric": ["loss__train_loss"], "value": [0.5]})
    frames = TrialFrames(runs=pl.DataFrame(), metrics=metrics, params=pl.DataFrame())
    train_loss_optimum_frame(frames)
    with checked(violations, "input_frame_metric_names_not_mutated"):
        if not (frames.metrics["metric"][0] == "loss__train_loss"):
            violations.append("input_frame_metric_names_not_mutated: the input frame's metric names must not be mutated")
    with checked(violations, "input_frame_values_not_mutated"):
        if not (frames.metrics["value"][0] == 0.5):
            violations.append("input_frame_values_not_mutated: the input frame's values must not be mutated")

    if violations:
        raise AssertionError(
            f"Validation def train_loss_optimum_frame_does_not_mutate_input failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── gp_curve / gp_optimum ─────────────────────

_LR_PEAK = 3e-5  # where the injected learning-rate response peaks


def _with_lr_bump(trials: TrialFrames, height: float = 0.15, width_decades: float = 0.35) -> TrialFrames:
    """`make_trials` draws learning_rate but gives F1 no dependence on it (a flat response, for
    which an optimum is, rightly, not identified). Add a log-normal bump at `_LR_PEAK` to the
    target so the optimum has somewhere to be."""
    lr = (
        trials.params.filter(pl.col("param") == "model__lr")
        .select("run_id", pl.col("value").cast(pl.Float64).log10().alias("log_lr"))
    )
    bump = height * (-((pl.col("log_lr") - math.log10(_LR_PEAK)) ** 2) / (2 * width_decades**2)).exp()
    metrics = (
        trials.metrics.join(lr, on="run_id", how="left")
        .with_columns((pl.col("value") + bump.fill_null(0.0)).alias("value"))
        .drop("log_lr")
    )
    return TrialFrames(runs=trials.runs, metrics=metrics, params=trials.params)


def test_gp_curve_matches_gp_optimum_shape_and_descaling(make_trials, fast_bayes_opts):
    violations: list[str] = []
    trials = _with_lr_bump(make_trials(
        stage="sh2", family="xlmr", model_name="xlmr",
        continuous={"learning_rate": (1e-5, 5e-4)}, reps=3, seed=1,
    ))
    rep = Reporter.build(trials, "sh2", "multi_lang", "xlmr", options=ReportOptions(n_boot=60, n_mc=60))
    ev = BayesEvaluator.build(trials, "sh2", "multi_lang", "xlmr", options=fast_bayes_opts, reporter=rep)
    with checked(violations, "learning_rate_continuous_axis"):
        if not ("learning_rate" in rep.prepared.continuous_axes):
            violations.append(f"learning_rate_continuous_axis: learning_rate must be a continuous axis, got {rep.prepared.continuous_axes}")

    curve = ev.gp_curve("learning_rate")
    with checked(violations, "gp_curve_return_gpcurve"):
        if not (isinstance(curve, GPCurve)):
            violations.append(f"gp_curve_return_gpcurve: gp_curve must return a GPCurve, got {type(curve).__name__}")
    with checked(violations, "grid_have_gp_grid_size_points"):
        if not (len(curve.grid) == fast_bayes_opts.gp_grid_size):
            violations.append(f"grid_have_gp_grid_size_points: the grid must have gp_grid_size points, got {len(curve.grid)}")
    with checked(violations, "one_posterior_mean_per_grid_point"):
        if not (len(curve.mean) == fast_bayes_opts.gp_grid_size):
            violations.append(f"one_posterior_mean_per_grid_point: one posterior mean per grid point, got {len(curve.mean)}")
    with checked(violations, "one_posterior_std_per_grid_point"):
        if not (len(curve.std) == fast_bayes_opts.gp_grid_size):
            violations.append(f"one_posterior_std_per_grid_point: one posterior std per grid point, got {len(curve.std)}")
    # descaled to raw learning_rate units, not log10(learning_rate)
    with checked(violations, "grid_de_scaled_sampled_lower_bound"):
        if not (min(curve.grid) >= 1e-5 * 0.999):
            violations.append(f"grid_de_scaled_sampled_lower_bound: the grid must be de-scaled to the sampled lower bound, got {min(curve.grid)}")
    with checked(violations, "grid_de_scaled_sampled_upper_bound"):
        if not (max(curve.grid) <= 5e-4 * 1.001):
            violations.append(f"grid_de_scaled_sampled_upper_bound: the grid must be de-scaled to the sampled upper bound, got {max(curve.grid)}")
    with checked(violations, "posterior_std_non_negative"):
        if not (all(s >= 0 for s in curve.std)):
            violations.append("posterior_std_non_negative: posterior std must be non-negative")

    optimum = ev.gp_optimum("learning_rate")
    with checked(violations, "gp_optimum_return_gpoptimumrow"):
        if not (isinstance(optimum, GPOptimumRow)):
            violations.append(f"gp_optimum_return_gpoptimumrow: gp_optimum must return a GPOptimumRow, got {type(optimum).__name__}")
    # both methods fit the same grid off the same declared range
    with checked(violations, "curve_optimum_share_grid_lower_end"):
        if not (curve.grid[0] == pytest.approx(optimum.grid_lo, rel=1e-6)):
            violations.append("curve_optimum_share_grid_lower_end: the curve and the optimum must share the grid's lower end")
    with checked(violations, "curve_optimum_share_grid_upper_end"):
        if not (curve.grid[-1] == pytest.approx(optimum.grid_hi, rel=1e-6)):
            violations.append("curve_optimum_share_grid_upper_end: the curve and the optimum must share the grid's upper end")
    # curve's own argmax location must land close to gp_optimum's argmax (same
    # underlying fit; the two differ only because sample_y's RNG draws are per-call)
    argmax_idx = curve.mean.index(max(curve.mean))
    with checked(violations, "planted_lr_peak_identified"):
        if not (optimum.identified):
            violations.append(f"planted_lr_peak_identified: a planted LR peak must be identified, got status {optimum.status!r}")
    with checked(violations, "curve_argmax_match_optimum"):
        if not (curve.grid[argmax_idx] == pytest.approx(optimum.posterior_mean_argmax, rel=0.05)):
            violations.append("curve_argmax_match_optimum: the curve's argmax must match the optimum's")
    # and both land on the injected peak, within a third of a decade
    with checked(violations, "optimum_sit_within_0_35_decades_planted"):
        if not (abs(math.log10(optimum.posterior_mean_argmax) - math.log10(_LR_PEAK)) <= 0.35):
            violations.append("optimum_sit_within_0_35_decades_planted: the optimum must sit within 0.35 decades of the planted peak, got "
                f"{optimum.posterior_mean_argmax}")

    if violations:
        raise AssertionError(
            f"Validation def gp_curve_matches_gp_optimum_shape_and_descaling failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_gp_optimum_is_unidentified_when_learning_rate_has_no_effect(make_trials, fast_bayes_opts):
    """`make_trials` gives F1 no dependence on learning_rate, so there is no optimum to find:
    the row says so through `identified`/`status` while still reporting an estimate whose
    interval covers most of the sampled range ("anywhere in here"), and `gp_curve` still
    returns its full grid for the chart."""
    violations: list[str] = []
    trials = make_trials(
        stage="sh2", family="xlmr", model_name="xlmr",
        continuous={"learning_rate": (1e-5, 5e-4)}, reps=3, seed=1,
    )
    rep = Reporter.build(trials, "sh2", "multi_lang", "xlmr", options=ReportOptions(n_boot=60, n_mc=60))
    ev = BayesEvaluator.build(trials, "sh2", "multi_lang", "xlmr", options=fast_bayes_opts, reporter=rep)
    optimum = ev.gp_optimum("learning_rate")
    with checked(violations, "lr_with_no_effect_not_identified"):
        if not (not optimum.identified):
            violations.append(f"lr_with_no_effect_not_identified: an LR with no effect must not be identified, got status {optimum.status!r}")
    with checked(violations, "lr_with_no_effect_read_flat_or_broad"):
        if not (optimum.status in ("flat", "broad")):
            violations.append(f"lr_with_no_effect_read_flat_or_broad: an LR with no effect must read flat or broad, got {optimum.status!r}")
    # an estimate on every fitted axis, never NaN - but one that does not pin a location
    with checked(violations, "posterior_argmax_still_number_never_nan"):
        if not (not math.isnan(optimum.posterior_mean_argmax)):
            violations.append("posterior_argmax_still_number_never_nan: the posterior argmax must still be a number, never NaN")
    with checked(violations, "argmax_lie_inside_interval"):
        if not (optimum.ci_lo <= optimum.posterior_mean_argmax <= optimum.ci_hi):
            violations.append("argmax_lie_inside_interval: the argmax must lie inside its interval")
    span = math.log10(optimum.grid_hi) - math.log10(optimum.grid_lo)
    sampled = math.log10(5e-4) - math.log10(1e-5)
    with checked(violations, "unidentified_optimum_interval_wide"):
        if not (math.log10(optimum.ci_hi) - math.log10(optimum.ci_lo) >= 0.25 * min(span, sampled)):
            violations.append("unidentified_optimum_interval_wide: an unidentified optimum's interval must be wide")
    with checked(violations, "curve_still_drawn_for_unidentified"):
        if not (len(ev.gp_curve("learning_rate").grid) == fast_bayes_opts.gp_grid_size):
            violations.append("curve_still_drawn_for_unidentified: the curve must still be drawn for an unidentified optimum")

    if violations:
        raise AssertionError(
            f"Validation def gp_optimum_is_unidentified_when_learning_rate_has_no_effect failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_gp_curve_empty_for_non_continuous_axis(make_trials, fast_bayes_opts):
    trials = make_trials(stage="sh1", family="mbert", reps=3, seed=1)
    rep = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=ReportOptions(n_boot=60, n_mc=60))
    ev = BayesEvaluator.build(trials, "sh1", "multi_lang", "mbert", options=fast_bayes_opts, reporter=rep)
    discrete_axis = rep.prepared.discrete_axes[0]
    curve = ev.gp_curve(discrete_axis)
    assert curve.grid == [] and curve.mean == [] and curve.std == [], (
        "no curve can be drawn here, so every series must be empty"
    )


def test_gp_curve_empty_when_too_few_trials(make_trials, fast_bayes_opts):
    trials = make_trials(
        stage="sh2", family="xlmr", model_name="xlmr",
        continuous={"learning_rate": (1e-5, 5e-4)}, reps=1, seed=1,
    )
    # Force down to under _fit_gp_for_axis's 5-row floor by scoping to one config point.
    one_run = trials.runs.head(3)
    run_ids = one_run["run_id"].to_list()
    scoped = TrialFrames(
        runs=one_run,
        metrics=trials.metrics.filter(pl.col("run_id").is_in(run_ids)),
        params=trials.params.filter(pl.col("run_id").is_in(run_ids)),
    )
    rep = Reporter.build(scoped, "sh2", "multi_lang", "xlmr", options=ReportOptions(n_boot=60, n_mc=60))
    ev = BayesEvaluator.build(scoped, "sh2", "multi_lang", "xlmr", options=fast_bayes_opts, reporter=rep)
    curve = ev.gp_curve("learning_rate")
    assert curve.grid == [] and curve.mean == [] and curve.std == [], (
        "no curve can be drawn here, so every series must be empty"
    )
