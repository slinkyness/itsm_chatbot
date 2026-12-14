"""Building blocks of the Reporter's nuisance model (from the HPO-engine repair):
the spline covariate basis, the selected per-level covariate curves, the equal-weight reference row
that goes with them, the epsilon-optimal range set, and the applied-LR / run-condition handling.
The statistical *contract* these serve is `test_hpo_stats_contract.py`; here each piece is pinned
on its own with small, fast inputs.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from src.evaluation import hpo_report_design
from src.evaluation.hpo_report import Reporter
from src.evaluation.hpo_report_design import (
    _SPLINE_DF_MAX,
    _cov_columns,
    _het_block,
    _poly_columns,
    _spline_df,
)
from src.evaluation.hpo_report_noise import _select_heterogeneity
from src.evaluation.hpo_report_prepare import _apply_effective_lr, _regime_factors
from src.schema.cohort import ADJUST, FILTER, CohortPolicy
from src.schema.hpo_report import ReportOptions, TrialFrames
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import (
    AXIS_C,
    AXIS_NGRAM,
    CORPUS,
    HEAD,
    MODEL,
    STAGE,
    make_tf1_cell,
)

OPTS = ReportOptions(n_boot=20, n_mc=20, seed=7)


def _x(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-4.0, 2.0, n)


# ───────────────────────── the covariate basis ─────────────────────────


def test_small_cells_keep_the_original_quadratic_basis():
    violations: list[str] = []
    x = _x(100)
    with checked(violations, "this_covariate_keep_quadratic_basis"):
        if not (_spline_df(x) == 0):
            violations.append(f"this_covariate_keep_quadratic_basis: this covariate must keep the quadratic basis (spline df 0), got {_spline_df(x)}")
    with checked(violations, "small_cell_keep_original_quadratic"):
        if not (np.allclose(_cov_columns(x), _poly_columns(x))):
            violations.append("small_cell_keep_original_quadratic: a small cell must keep the original quadratic columns")

    if violations:
        raise AssertionError(
            f"Validation def small_cells_keep_the_original_quadratic_basis failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_large_cell_gets_a_centred_spline_of_the_capped_width():
    violations: list[str] = []
    x = _x(1000)
    with checked(violations, "large_cell_get_capped_spline_width"):
        if not (_spline_df(x) == _SPLINE_DF_MAX):
            violations.append(f"large_cell_get_capped_spline_width: a large cell must get the capped spline width, got {_spline_df(x)}")
    cols = _cov_columns(x)
    with checked(violations, "one_column_per_spline_df"):
        if not (cols.shape == (1000, _SPLINE_DF_MAX)):
            violations.append(f"one_column_per_spline_df: one column per spline df, got {cols.shape}")
    # centred: the marginal of every column over the rows is zero, which is what lets the
    # equal-weight reference row use 0 for every per-level curve
    with checked(violations, "spline_columns_centred"):
        if not (np.allclose(cols.mean(axis=0), 0.0, atol=1e-12)):
            violations.append("spline_columns_centred: the spline columns must be centred")

    if violations:
        raise AssertionError(
            f"Validation def a_large_cell_gets_a_centred_spline_of_the_capped_width failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_heavily_tied_covariate_falls_back_instead_of_failing():
    violations: list[str] = []
    x = np.repeat([0.0, 1.0, 2.0], 200)  # 600 rows, 3 distinct values: a spline has no room
    with checked(violations, "this_covariate_keep_quadratic_basis"):
        if not (_spline_df(x) == 0):
            violations.append(f"this_covariate_keep_quadratic_basis: this covariate must keep the quadratic basis (spline df 0), got {_spline_df(x)}")
    with checked(violations, "fallback_2_column_quadratic"):
        if not (_cov_columns(x).shape == (600, 2)):
            violations.append(f"fallback_2_column_quadratic: the fallback must be the 2-column quadratic, got {_cov_columns(x).shape}")

    if violations:
        raise AssertionError(
            f"Validation def a_heavily_tied_covariate_falls_back_instead_of_failing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_the_spline_follows_a_sigmoid_the_quadratic_cannot():
    x = _x(1000)
    y = 1 / (1 + np.exp(-(x + 1.0) / 0.4))  # a steep step over 6 decades
    def resid_sd(basis):
        design = np.column_stack([np.ones(len(x)), basis])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        return float(np.std(y - design @ beta))

    assert resid_sd(_cov_columns(x)) < 0.25 * resid_sd(_poly_columns(x)), (
        "the spline must follow a sigmoid the quadratic cannot"
    )


# ───────────────────────── per-level covariate curves ─────────────────────────


@pytest.fixture(scope="module")
def interaction_reporter() -> Reporter:
    frames, _ = make_tf1_cell(n_per_point=20, sigma=0.01, interaction=True, seed=1)
    return Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=OPTS)


def test_the_selector_finds_exactly_the_axis_whose_curve_differs(interaction_reporter):
    pairs = interaction_reporter.prepared.het_pairs
    assert pairs == ((f"ax__{AXIS_NGRAM}", f"cov__{AXIS_C}"),), (
        f"the selector must find exactly the axis whose curve differs, got {pairs!r}"
    )


def test_no_per_level_curve_is_added_when_nothing_interacts():
    frames, _ = make_tf1_cell(n_per_point=20, sigma=0.01, response="flat", seed=1)
    rep = Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=OPTS)
    assert rep.prepared.het_pairs == (), (
        f"no per-level curve may be added here, got {rep.prepared.het_pairs!r}"
    )


def test_the_selector_leaves_cells_too_small_for_a_spline_alone():
    frames, _ = make_tf1_cell(n_per_point=1, sigma=0.01, interaction=True, seed=1)  # 50 trials
    rep = Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=OPTS)
    assert rep.prepared.het_pairs == (), (
        f"no per-level curve may be added here, got {rep.prepared.het_pairs!r}"
    )


def test_the_selector_respects_its_column_budget(interaction_reporter, monkeypatch):
    violations: list[str] = []
    p = interaction_reporter.prepared
    factors = [f"ax__{a}" for a in p.discrete_axes]
    with checked(violations, "selected_with_default_budget"):
        if not (_select_heterogeneity(p.dm, factors, p.cov_cols, 0.05)):
            violations.append("selected_with_default_budget: selected with the default budget")
    # 1 % of 1000 rows = 10 columns, which cannot hold the 24-column curve family of a 5-level axis
    monkeypatch.setattr(hpo_report_design, "_HET_MAX_COL_FRAC", 0.01)
    with checked(violations, "selector_respect_column_budget"):
        if not (_select_heterogeneity(p.dm, factors, p.cov_cols, 0.05) == ()):
            violations.append("selector_respect_column_budget: the selector must respect its column budget")

    if violations:
        raise AssertionError(
            f"Validation def the_selector_respects_its_column_budget failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_the_reference_row_is_zero_for_every_per_level_curve(interaction_reporter):
    violations: list[str] = []
    p = interaction_reporter.prepared
    ref = p.cov_reference()
    shared, het = p._cov_parts
    with checked(violations, "reference_row_cover_every_shared_per"):
        if not (len(ref) == p._cov_matrix().shape[1] == shared.shape[1] + het.shape[1]):
            violations.append("reference_row_cover_every_shared_per: the reference row must cover every shared and per-level column")
    with checked(violations, "reference_row_zero_for_every_per_level"):
        if not (het.shape[1] > 0 and np.all(ref[shared.shape[1]:] == 0.0)):
            violations.append("reference_row_zero_for_every_per_level: the reference row must be zero for every per-level curve")

    if violations:
        raise AssertionError(
            f"Validation def the_reference_row_is_zero_for_every_per_level_curve failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_per_level_curves_vanish_in_a_slice_that_fixes_the_factor(interaction_reporter):
    sub = interaction_reporter.prepared.dm.filter(pl.col(f"ax__{AXIS_NGRAM}") == pl.col(f"ax__{AXIS_NGRAM}").first())
    assert _het_block(sub, interaction_reporter.prepared.het_pairs).shape[1] == 0, (
        "per-level curves must vanish in a slice that fixes the factor"
    )


def test_the_axis_by_covariate_row_is_measured_against_the_shared_curve_baseline(interaction_reporter):
    """The per-level curve absorbs ngram x C in the nuisance model; the interaction table must still
    report it, since config selection reads that row as 'is pooling over C safe for this axis'."""
    inter = interaction_reporter.interactions()
    row = inter.filter((pl.col("axis_a") == AXIS_NGRAM) & (pl.col("axis_b") == AXIS_C))
    assert row.height == 1 and bool(row["interacts"][0]), (
        "the axis x covariate row must be measured against the shared-curve baseline and flag the "
        "interaction"
    )


# ───────────────────────── the epsilon-optimal range ─────────────────────────


def test_the_range_proposal_keeps_a_bump_and_drops_the_dead_tails():
    violations: list[str] = []
    frames, truth = make_tf1_cell(n_per_point=20, sigma=0.01, response="bump", peak=-0.5, seed=2)
    rep = Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=OPTS)
    lo, hi = rep._eps_optimal_range(AXIS_C)
    want_lo, want_hi = truth.near_optimal(OPTS.margin)
    with checked(violations, "recall_epsilon_optimal_region_kept"):
        if not (lo <= want_lo and hi >= want_hi):
            violations.append("recall_epsilon_optimal_region_kept: recall: the epsilon-optimal region is kept")
    span = truth.declared[1] - truth.declared[0]
    with checked(violations, "precision_most_declared_span_dropped"):
        if not (hi - lo < 0.5 * span):
            violations.append("precision_most_declared_span_dropped: precision: most of the declared span is dropped")
    row = rep.range_resolution().filter(pl.col("axis") == AXIS_C).row(0, named=True)
    with checked(violations, "bump_with_dead_tails_clipped"):
        if not (row["range_action"] == "CLIP"):
            violations.append(f"bump_with_dead_tails_clipped: a bump with dead tails must be clipped, got {row['range_action']!r}")
    with checked(violations, "proposed_lower_bound_where_epsilon"):
        if not (math.isclose(math.log10(row["proposed_lo"]), lo, abs_tol=1e-9)):
            violations.append("proposed_lower_bound_where_epsilon: the proposed lower bound must be where the epsilon-optimal set starts, got "
                f"{row['proposed_lo']}")

    if violations:
        raise AssertionError(
            f"Validation def the_range_proposal_keeps_a_bump_and_drops_the_dead_tails failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_cell_too_small_for_a_spline_has_no_epsilon_set_and_keeps_the_old_gate(make_trials):
    violations: list[str] = []
    full = make_trials(stage="sh2", family="mbert", continuous={"learning_rate": (1e-5, 5e-4)}, reps=3, seed=1)
    keep = full.runs["run_id"].head(60).to_list()  # below the 3 x 40 rows a spline needs
    trials = TrialFrames(
        full.runs.filter(pl.col("run_id").is_in(keep)),
        full.metrics.filter(pl.col("run_id").is_in(keep)),
        full.params.filter(pl.col("run_id").is_in(keep)),
    )
    rep = Reporter.build(trials, "sh2", "multi_lang", "mbert", options=OPTS)
    with checked(violations, "fixture_60_trial_cell_with_learning_rate"):
        if not (rep.prepared.n == 60 and "learning_rate" in rep.prepared.continuous_axes):
            violations.append("fixture_60_trial_cell_with_learning_rate: the fixture must be a 60-trial cell with learning_rate continuous")
    with checked(violations, "cell_too_small_for_spline_has_no_epsilon"):
        if not (rep._eps_optimal_range("learning_rate") is None):
            violations.append("cell_too_small_for_spline_has_no_epsilon: a cell too small for a spline has no epsilon-optimal set")

    if violations:
        raise AssertionError(
            f"Validation def a_cell_too_small_for_a_spline_has_no_epsilon_set_and_keeps_the_old_gate failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ───────────────────────── applied LR and run conditions ─────────────────────────


def _lr_frame(**cols) -> pl.DataFrame:
    return pl.DataFrame({"learning_rate": ["1e-4"] * 4, **cols})


def test_scheduler_on_trials_are_fitted_at_the_applied_peak_not_the_sampled_value():
    violations: list[str] = []
    dm = _lr_frame(
        train__lr_sched=["on", "on", "off", None],
        train__lr_sched_peak=["4e-05", None, None, None],
        lr_peak_history=[None, 5e-05, None, None],
    )
    out, n_on, n_unrecoverable = _apply_effective_lr(dm)
    # peak, history, sampled, sampled (legacy)
    with checked(violations, "scheduler_on_trials_fitted_at_applied"):
        if not (out["learning_rate"].to_list() == [4e-05, 5e-05, 1e-4, 1e-4]):
            violations.append("scheduler_on_trials_fitted_at_applied: scheduler-on trials must be fitted at the applied peak (param, then history), got "
                f"{out['learning_rate'].to_list()}")
    with checked(violations, "two_scheduler_trials_both_recoverable"):
        if not ((n_on, n_unrecoverable) == (2, 0)):
            violations.append(f"two_scheduler_trials_both_recoverable: two scheduler trials, both recoverable, got {(n_on, n_unrecoverable)}")

    if violations:
        raise AssertionError(
            f"Validation def scheduler_on_trials_are_fitted_at_the_applied_peak_not_the_sampled_value failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_scheduler_trial_with_no_recoverable_peak_is_not_fitted_at_a_value_that_never_reached_the_optimiser():
    out, n_on, n_unrecoverable = _apply_effective_lr(_lr_frame(train__lr_sched=["on", "off", "off", "off"]))
    assert out["learning_rate"].to_list()[0] is None and (n_on, n_unrecoverable) == (1, 1), (
        "an unrecoverable peak must be left empty, not the sampled value"
    )


def test_a_cell_without_the_scheduler_params_is_untouched():
    out, n_on, n_unrecoverable = _apply_effective_lr(_lr_frame())
    assert out["learning_rate"].to_list() == [1e-4] * 4 and (n_on, n_unrecoverable) == (0, 0), (
        "a cell without the scheduler params must be untouched"
    )


def _regime_dm() -> pl.DataFrame:
    return pl.DataFrame({
        "train__lr_sched": ["off"] * 6 + ["on"] * 3 + [None],
        "model__precision": ["fp32"] * 10,
    })


def test_a_varying_condition_becomes_a_block_and_a_constant_one_is_only_noted():
    violations: list[str] = []
    dm, axes, notes = _regime_factors(_regime_dm(), CohortPolicy(ADJUST))
    with checked(violations, "varying_condition_become_block_factor"):
        if not (axes == ["lr_sched"] and "blk__lr_sched" in dm.columns and dm.height == 10):
            violations.append(f"varying_condition_become_block_factor: a varying condition must become a block factor and keep every row, got axes {axes!r}")
    with checked(violations, "missing_param_own_level_not_off"):
        if not (dm["blk__lr_sched"].to_list().count("legacy") == 1):
            violations.append("missing_param_own_level_not_off: a missing param is its own level, not 'off'")
    by_name = {n.column: n for n in notes}
    with checked(violations, "varying_condition_adjusted_over_3_levels"):
        if not (by_name["lr_sched"].handling.value == "adjust" and by_name["lr_sched"].n_levels == 3):
            violations.append("varying_condition_adjusted_over_3_levels: the varying condition must be adjusted over its 3 levels")
    with checked(violations, "constant_condition_only_noted"):
        if not (by_name["precision"].handling.value == "none"):
            violations.append("constant_condition_only_noted: a constant condition must only be noted")

    if violations:
        raise AssertionError(
            f"Validation def a_varying_condition_becomes_a_block_and_a_constant_one_is_only_noted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_filtering_keeps_the_pinned_level_or_else_the_most_frequent():
    violations: list[str] = []
    dm, axes, _ = _regime_factors(_regime_dm(), CohortPolicy(FILTER, keep=(("lr_sched", "on"),)))
    with checked(violations, "filtering_pinned_level_leave_3_rows_no"):
        if not (axes == [] and dm.height == 3):
            violations.append("filtering_pinned_level_leave_3_rows_no: filtering to the pinned level must leave its 3 rows and no block")
    dm, _, notes = _regime_factors(_regime_dm(), CohortPolicy(FILTER))
    with checked(violations, "without_pin_most_frequent_level_kept"):
        if not (dm.height == 6):
            violations.append(f"without_pin_most_frequent_level_kept: without a pin the most frequent level must be kept, got {dm.height} rows")
    with checked(violations, "filter_note_what_kept_dropped"):
        if not ("kept off, dropped 4" in next(n for n in notes if n.column == "lr_sched").values[-1]):
            violations.append("filter_note_what_kept_dropped: the filter must note what it kept and dropped")

    if violations:
        raise AssertionError(
            f"Validation def filtering_keeps_the_pinned_level_or_else_the_most_frequent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_policy_limited_to_some_factors_adjusts_the_rest():
    dm = _regime_dm().with_columns(model__precision=pl.Series(["fp32"] * 5 + ["bf16"] * 5))
    out, axes, _ = _regime_factors(dm, CohortPolicy(FILTER, only=("precision",)))
    assert axes == ["lr_sched"] and out.height == 5, (
        f"a policy limited to some factors must adjust the rest, got axes {axes!r}"
    )
