"""Regression tests for an engine defect found while evaluating ordered discrete axes
(an unfrozen-layer count, say). It was registered as a strict `known_gap`
xfail on 2026-10-02 and is fixed; the mark is gone and these now guard the fix.

  A numeric axis the sampler draws CONTINUOUSLY but the stage space declared a short list (tf2/tf3
     `tfidf__max_df`: `build_distributions` makes every float key `loguniform` when it narrows) was one-hot
     encoded into k = n levels: every trial its own point, pure-error df 0, `sd_within` NaN, every power and
     noise figure NaN (`trials_per_point_needed = -1` on all axes of every tf2 -> tf3 cell, however many
     trials ran), and `resolve_tfidf_overrides` pinned the axis to one trial's value. `tfidf_stage_space` now
     reports `max_df` as a continuous `log_uniform` axis for tf2/tf3 (tf1's five-level grid is unchanged).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from src.evaluation.hpo_report import Reporter
from src.hpo.hpo_config_selection import resolve_tfidf_overrides
from src.hpo.hpo_search_space import tfidf_stage_space
from src.model.tfidf_model import _PARAM_FLOAT_BOUNDS
from src.schema.hpo_report import ReportOptions
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import AXIS_MAX_DF, CORPUS, HEAD, MODEL, make_tf1_cell

pytestmark = pytest.mark.slow  # builds a Reporter on a few hundred trials

OPTS = ReportOptions(n_boot=20, n_mc=20, seed=20261002)
TFIDF_MODELS = ("svm", "logreg_lbfgs", "logreg_saga", "cnb")


# --------------------------------------------------------------------------------------------------
# 2a. the declared stage space
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", TFIDF_MODELS)
def test_tf1_samples_max_df_from_its_declared_grid(model):
    space = tfidf_stage_space("tf1", model)
    assert space[AXIS_MAX_DF] == [0.70, 0.80, 0.90, 0.95, 1.0], (
        f"tf1 must sample max_df from its declared grid, got {space[AXIS_MAX_DF]!r}"
    )


@pytest.mark.parametrize("stage", ["tf2", "tf3"])
@pytest.mark.parametrize("model", TFIDF_MODELS)
def test_narrowing_stages_declare_max_df_as_the_continuous_axis_they_sample(stage, model):
    violations: list[str] = []
    kind, lo, hi = tfidf_stage_space(stage, model)[AXIS_MAX_DF]
    # build_distributions narrows every float key to loguniform(lo, hi)
    with checked(violations, "narrowing_stage_samples_max_df_log"):
        if not (kind == "log_uniform"):
            violations.append(f"narrowing_stage_samples_max_df_log: a narrowing stage samples max_df log-uniformly, got {kind!r}")
    # below the grid: narrowing reaches under it (observed minima 0.38 tf2, 0.21 tf3)
    with checked(violations, "narrowing_able_reach_below_tf1_grid"):
        if not (0 < lo < 0.70):
            violations.append(f"narrowing_able_reach_below_tf1_grid: narrowing must be able to reach below the tf1 grid, got lo={lo}")
    # sklearn rejects a float max_df above 1
    with checked(violations, "upper_bound_stay_at_1_0"):
        if not (hi == _PARAM_FLOAT_BOUNDS[AXIS_MAX_DF][1] == 1.0):
            violations.append(f"upper_bound_stay_at_1_0: the upper bound must stay at 1.0, got hi={hi}")

    if violations:
        raise AssertionError(
            f"Validation def narrowing_stages_declare_max_df_as_the_continuous_axis_they_sample failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize("model", TFIDF_MODELS)
def test_only_max_df_changes_kind_between_tf1_and_tf2(model):
    """Every other key keeps the one shared envelope (the F3 contract of `tfidf_stage_space`)."""
    violations: list[str] = []
    tf1, tf2 = tfidf_stage_space("tf1", model), tfidf_stage_space("tf2", model)
    with checked(violations, "tf1_tf2_sweep_same_axes_diff"):
        if not (set(tf1) == set(tf2)):
            violations.append(f"tf1_tf2_sweep_same_axes_diff: tf1 and tf2 must sweep the same axes, diff {sorted(set(tf1) ^ set(tf2))}")
    with checked(violations, "only_max_df_may_change_kind_between_tf1"):
        if not ({k for k in tf1 if tf1[k] != tf2[k]} == {AXIS_MAX_DF}):
            violations.append("only_max_df_may_change_kind_between_tf1: only max_df may change kind between tf1 and tf2")
    with checked(violations, "tf2_tf3_declare_same_space"):
        if not (tfidf_stage_space("tf2", model) == tfidf_stage_space("tf3", model)):
            violations.append("tf2_tf3_declare_same_space: tf2 and tf3 must declare the same space")

    if violations:
        raise AssertionError(
            f"Validation def only_max_df_changes_kind_between_tf1_and_tf2 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# --------------------------------------------------------------------------------------------------
# 2b. the Reporter on a tf2-shaped cell
# --------------------------------------------------------------------------------------------------


def _frames(stage: str, continuous_max_df: bool):
    """The synthetic ngram x max_df x sublinear cell, relabelled to `stage`; with `continuous_max_df` every
    trial gets its own off-grid max_df (what tf2/tf3 actually log), the other axes' replication untouched."""
    frames, _ = make_tf1_cell(n_per_point=4, sigma=0.01, response="flat", seed=3)
    params = frames.params
    if continuous_max_df:
        ids = params.filter(pl.col("param") == AXIS_MAX_DF)["run_id"].to_list()
        fresh = dict(zip(ids, (repr(float(v)) for v in np.random.default_rng(7).uniform(0.4, 1.0, len(ids)))))
        params = params.with_columns(
            pl.when(pl.col("param") == AXIS_MAX_DF)
            .then(pl.col("run_id").replace_strict(fresh, default=None, return_dtype=pl.Utf8))
            .otherwise(pl.col("value"))
            .alias("value")
        )
    runs = frames.runs.with_columns(pl.lit(stage).alias("stage"))
    return type(frames)(runs, frames.metrics, params)


def _prep(frames, stage):
    return Reporter.build(frames, stage, CORPUS, MODEL, head=HEAD, options=OPTS)._prep


def test_tf1_grid_cell_keeps_max_df_discrete_with_defined_noise():
    """Control: tf1's five-level grid is still a discrete axis, every point replicated."""
    violations: list[str] = []
    prep = _prep(_frames("tf1", continuous_max_df=False), "tf1")
    with checked(violations, "tf1_grid_cell_keep_max_df_discrete"):
        if not (AXIS_MAX_DF in prep.discrete_axes and AXIS_MAX_DF not in prep.continuous_axes):
            violations.append("tf1_grid_cell_keep_max_df_discrete: a tf1 grid cell must keep max_df discrete")
    with checked(violations, "design_leave_residual_degrees_freedom"):
        if not (prep.df_error > 0 and math.isfinite(prep.sd_within)):
            violations.append("design_leave_residual_degrees_freedom: the design must leave residual degrees of freedom and a finite noise estimate, got df "
                f"{prep.df_error}")

    if violations:
        raise AssertionError(
            f"Validation def tf1_grid_cell_keeps_max_df_discrete_with_defined_noise failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize("stage", ["tf2", "tf3"])
def test_continuously_sampled_max_df_does_not_saturate_the_design(stage):
    """Same trials, same replicated ngram x sublinear structure; only the max_df VALUES are off-grid. The
    axis is a continuous covariate, so the pure-error df and the noise floor stay defined."""
    violations: list[str] = []
    prep = _prep(_frames(stage, continuous_max_df=True), stage)
    with checked(violations, "continuously_sampled_max_df_continuous"):
        if not (AXIS_MAX_DF in prep.continuous_axes and AXIS_MAX_DF not in prep.discrete_axes):
            violations.append("continuously_sampled_max_df_continuous: a continuously sampled max_df must be a continuous axis, not one-hot levels")
    with checked(violations, "design_leave_residual_degrees_freedom"):
        if not (prep.df_error > 0 and math.isfinite(prep.sd_within)):
            violations.append("design_leave_residual_degrees_freedom: the design must leave residual degrees of freedom and a finite noise estimate, got df "
                f"{prep.df_error}")

    if violations:
        raise AssertionError(
            f"Validation def continuously_sampled_max_df_does_not_saturate_the_design failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_power_guidance_is_computable_on_a_tf2_cell():
    """The symptom: `trials_per_point_needed` NaN (-1 in the report) on every axis of every tf2 cell."""
    violations: list[str] = []
    rep = Reporter.build(_frames("tf2", continuous_max_df=True), "tf2", CORPUS, MODEL, head=HEAD, options=OPTS)
    power = rep.power_sufficiency()
    with checked(violations, "power_guidance_have_rows_for_tf2_cell"):
        if not (power.height > 0):
            violations.append("power_guidance_have_rows_for_tf2_cell: power guidance must have rows for a tf2 cell")
    with checked(violations, "every_power_guidance_row_finite"):
        if not (power["trials_per_point_needed"].is_finite().all()):
            violations.append("every_power_guidance_row_finite: every power guidance row must be finite")

    if violations:
        raise AssertionError(
            f"Validation def power_guidance_is_computable_on_a_tf2_cell failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf3_inherits_a_range_for_max_df_not_a_one_trial_pin():
    """`resolve_tfidf_overrides` copies every resolved DISCRETE winner into `discrete_overrides`; with max_df
    wrongly discrete (k = n singleton levels) that pinned tf3's max_df to a single noisy tf2 trial's value."""
    violations: list[str] = []
    res = resolve_tfidf_overrides(
        _frames("tf2", continuous_max_df=True), "tf2", CORPUS, HEAD, MODEL, options=OPTS
    )
    with checked(violations, "tf3_not_inherit_max_df_as_one_trial_pin"):
        if not (AXIS_MAX_DF not in res.discrete_overrides):
            violations.append("tf3_not_inherit_max_df_as_one_trial_pin: tf3 must not inherit max_df as a one-trial pin")
    with checked(violations, "tf3_inherit_range_or_fixed_continuous"):
        if not (AXIS_MAX_DF in res.continuous_bounds or AXIS_MAX_DF in res.fixed_continuous):
            violations.append("tf3_inherit_range_or_fixed_continuous: tf3 must inherit a range (or a fixed continuous value) for max_df")

    if violations:
        raise AssertionError(
            f"Validation def tf3_inherits_a_range_for_max_df_not_a_one_trial_pin failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
