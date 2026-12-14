"""eda/_hpo_helpers.py's coverage tables: space_coverage / joint_coverage (declared vs observed
search space, off-space values) and sample_abs_coverage.
"""

import polars as pl

from _hpo_helpers import joint_coverage, sample_abs_coverage, space_coverage
from tests.conftest import checked


# ── space_coverage ────────────────────────────────────────────────────────────────────────────


# Minimal stand-ins for hpo_search_space.STAGE_SPACES / mlflow_schema._TRIAL_PARAM_RENAME,
# built here rather than imported so this test doesn't pull in the torch-importing
# model package (the same reason space_coverage takes both as arguments).
_RENAME = {"batch_size": "model__bs", "learning_rate": "model__lr"}


_SPACES = {
    ("sh2", "subword"): {
        "batch_size": [8, 16, 32, 64],
        "learning_rate": ("log_uniform", 1e-5, 5e-4),
    }
}


def _row(df: pl.DataFrame, axis: str) -> dict:
    return df.filter(pl.col("axis") == axis).rows(named=True)[0]


def test_off_space_flags_an_undeclared_choice_value():
    violations: list[str] = []
    df = pl.DataFrame({"param_model__bs": [8.0, 16.0, 32.0, 64.0, 2048.0]})
    row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "batch_size")

    with checked(violations, "every_declared_batch_size_was_drawn"):
        if not (row["status"] == "OFF-SPACE"):
            violations.append("every_declared_batch_size_was_drawn: every declared batch_size was drawn, so `missing` is empty and the axis used to "
                "read 'ok' -- an undeclared 2048 must not pass silently")
    with checked(violations, "off_space_name_undeclared_value_render"):
        if not (row["off_space"] == "2048"):
            violations.append("off_space_name_undeclared_value_render: off_space must name the undeclared value, and render the float back without a "
                "trailing .0 (params round-trip through MLflow as strings and are auto-cast to Float64)")
    with checked(violations, "nothing_declared_absent_missing_stay"):
        if not (row["missing"] == ""):
            violations.append("nothing_declared_absent_missing_stay: nothing declared is absent, so `missing` must stay empty")

    if violations:
        raise AssertionError(
            f"Validation def off_space_flags_an_undeclared_choice_value failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_fully_covered_choice_axis_stays_ok_with_empty_off_space():
    violations: list[str] = []
    df = pl.DataFrame({"param_model__bs": [8.0, 16.0, 32.0, 64.0]})
    row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "batch_size")

    with checked(violations, "axis_exactly_matching_declared_space_not"):
        if not (row["status"] == "ok"):
            violations.append("axis_exactly_matching_declared_space_not: an axis exactly matching its declared space is not a gap")
    with checked(violations, "no_undeclared_values_were_observed"):
        if not (row["off_space"] == ""):
            violations.append("no_undeclared_values_were_observed: no undeclared values were observed")

    if violations:
        raise AssertionError(
            f"Validation def fully_covered_choice_axis_stays_ok_with_empty_off_space failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_partial_wins_over_off_space_but_both_are_reported():
    """A declared value never drawn is the more urgent verdict, but the drift must
    still be visible in the column rather than being hidden by the status."""
    violations: list[str] = []
    df = pl.DataFrame({"param_model__bs": [8.0, 16.0, 2048.0]})
    row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "batch_size")

    with checked(violations, "32_64_were_never_drawn_partial_dominate"):
        if not (row["status"] == "PARTIAL"):
            violations.append("32_64_were_never_drawn_partial_dominate: 32 and 64 were never drawn, so PARTIAL must dominate")
    with checked(violations, "off_space_populated_regardless_status"):
        if not (row["off_space"] == "2048"):
            violations.append("off_space_populated_regardless_status: off_space is populated regardless of status")
    with checked(violations, "undrawn_values_listed_as_missing"):
        if not ("32" in row["missing"] and "64" in row["missing"]):
            violations.append(f"undrawn_values_listed_as_missing: the undrawn values must be listed as missing, got {row['missing']!r}")

    if violations:
        raise AssertionError(
            f"Validation def partial_wins_over_off_space_but_both_are_reported failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_continuous_axis_flags_values_outside_the_declared_range():
    # 12 distinct values keeps it off the THIN branch (< 10 distinct), so the
    # OFF-SPACE verdict is what is actually under test here.
    violations: list[str] = []
    vals = [2e-5 * i for i in range(1, 12)] + [0.5]
    df = pl.DataFrame({"param_model__lr": vals})
    row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "learning_rate")

    with checked(violations, "0_5_sits_outside_declared_1e_05_0_0005"):
        if not (row["status"] == "OFF-SPACE"):
            violations.append("0_5_sits_outside_declared_1e_05_0_0005: 0.5 sits outside the declared 1e-05..0.0005 range")
    with checked(violations, "value_outside_declared_range_flagged"):
        if not (row["off_space"] == "0.5"):
            violations.append(f"value_outside_declared_range_flagged: a value outside the declared range must be flagged, got {row['off_space']!r}")

    if violations:
        raise AssertionError(
            f"Validation def continuous_axis_flags_values_outside_the_declared_range failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_continuous_axis_within_range_is_ok():
    violations: list[str] = []
    vals = [2e-5 * i for i in range(1, 13)]
    df = pl.DataFrame({"param_model__lr": vals})
    row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "learning_rate")

    with checked(violations, "axis_with_every_value_drawn_inside_space"):
        if not (row["status"] == "ok"):
            violations.append(f"axis_with_every_value_drawn_inside_space: an axis with every value drawn inside its space is ok, got {row['status']!r}")
    with checked(violations, "nothing_may_flagged_off_space_here"):
        if not (row["off_space"] == ""):
            violations.append(f"nothing_may_flagged_off_space_here: nothing may be flagged off-space here, got {row['off_space']!r}")

    if violations:
        raise AssertionError(
            f"Validation def continuous_axis_within_range_is_ok failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# normalize_layer_agg is no longer an optional callable parameter on
# space_coverage/joint_coverage/constrained_points - it lives in src/schema/hp_registry.py as a
# standalone function those three call internally and unconditionally on sh1 (a caller that
# forgot to pass the old callable used to silently get the WRONG reachable-point count,
# which is exactly the failure mode removing the parameter closes). There is no more naive
# (unconstrained) fallback mode to compare against, by design, so only the constrained
# behavior is asserted here now.
def test_sampler_constraint_keeps_a_collapsed_value_off_the_drift_list():
    """layer_aggregation="last" collapses to n_layers=1 internally (normalize_layer_agg,
    now applied unconditionally on sh1), which is NOT in the declared [2, 3, 4] grid.
    Reporting those trials as drift would fire on every "last" trial ever run, so the
    reachable set has to come from the constrained product, the same one joint_coverage
    counts -- not the literal declared list."""
    violations: list[str] = []
    spaces = {("sh1", "subword"): {"layer_aggregation": ["last", "avg_h"], "n_layers": [2, 3, 4]}}
    rename = {"layer_aggregation": "model__layer_agg", "n_layers": "model__n_layers"}

    df = pl.DataFrame({
        "param_model__layer_agg": ["last", "avg_h", "avg_h", "avg_h"],
        "param_model__n_layers": [1.0, 2.0, 3.0, 4.0],
    })

    constrained = space_coverage(df, "sh1", "mbert", spaces, rename, corpus="linux_bugs")
    with checked(violations, "layers_1_reachable_via_layer_aggregation"):
        if not (_row(constrained, "n_layers")["off_space"] == ""):
            violations.append("layers_1_reachable_via_layer_aggregation: n_layers=1 is reachable via the layer_aggregation='last' collapse and must not "
                "be reported as drift")
    with checked(violations, "value_sampler_constraint_collapses_not"):
        if not (_row(constrained, "n_layers")["status"] == "ok"):
            violations.append("value_sampler_constraint_collapses_not: a value the sampler constraint collapses must not count as drift")

    if violations:
        raise AssertionError(
            f"Validation def sampler_constraint_keeps_a_collapsed_value_off_the_drift_list failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unreachable_value_is_still_flagged_under_constraints():
    """The constraint widening must not swallow genuine drift: ByT5 declares
    pooling ["eos", "mean", "max"] (no trained [CLS] token), so a cls trial is
    off-space no matter which constraints are applied."""
    violations: list[str] = []
    spaces = {("sh1", "byt5"): {"pooling": ["eos", "mean", "max"]}}
    df = pl.DataFrame({"param_model__pool": ["eos", "mean", "max", "cls"]})

    row = _row(
        space_coverage(
            df, "sh1", "byt5", spaces, {"pooling": "model__pool"}, corpus="multi_lang",
        ),
        "pooling",
    )
    with checked(violations, "value_sampler_can_never_draw_off_space"):
        if not (row["status"] == "OFF-SPACE"):
            violations.append(f"value_sampler_can_never_draw_off_space: a value the sampler can never draw must be OFF-SPACE, got {row['status']!r}")
    with checked(violations, "unreachable_value_named"):
        if not (row["off_space"] == "cls"):
            violations.append(f"unreachable_value_named: the unreachable value must be named, got {row['off_space']!r}")

    if violations:
        raise AssertionError(
            f"Validation def unreachable_value_is_still_flagged_under_constraints failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_never_logged_axis_reports_empty_off_space():
    """No column at all means no observed values, so there is nothing to be off-space --
    the NEVER LOGGED verdict must not be displaced."""
    violations: list[str] = []
    df = pl.DataFrame({"param_model__lr": [2e-5, 3e-5]})
    row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "batch_size")

    with checked(violations, "axis_with_no_logged_value_never_logged"):
        if not (row["status"] == "NEVER LOGGED"):
            violations.append(f"axis_with_no_logged_value_never_logged: an axis with no logged value is NEVER LOGGED, got {row['status']!r}")
    with checked(violations, "nothing_may_flagged_off_space_here"):
        if not (row["off_space"] == ""):
            violations.append(f"nothing_may_flagged_off_space_here: nothing may be flagged off-space here, got {row['off_space']!r}")
    with checked(violations, "never_logged_axis_has_no_observations"):
        if not (row["observed_total"] == 0):
            violations.append(f"never_logged_axis_has_no_observations: a never-logged axis has no observations, got {row['observed_total']}")

    if violations:
        raise AssertionError(
            f"Validation def never_logged_axis_reports_empty_off_space failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_observed_vs_observed_total_diverge_exactly_on_drift():
    """`coverage: 100%` next to `status: OFF-SPACE` is only readable if the row also
    shows how many distinct values were actually seen."""
    violations: list[str] = []
    df = pl.DataFrame({"param_model__bs": [8.0, 16.0, 32.0, 64.0, 2048.0, 4096.0]})
    row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "batch_size")

    with checked(violations, "observed_counts_declared_values_seen"):
        if not ((row["observed"], row["observed_total"]) == (4, 6)):
            violations.append("observed_counts_declared_values_seen: observed counts declared values seen; observed_total counts all of them")
    with checked(violations, "declared_space_really_fully_covered"):
        if not (row["coverage"] == "100%"):
            violations.append("declared_space_really_fully_covered: the declared space really is fully covered")
    with checked(violations, "value_sampler_can_never_draw_off_space"):
        if not (row["status"] == "OFF-SPACE"):
            violations.append(f"value_sampler_can_never_draw_off_space: a value the sampler can never draw must be OFF-SPACE, got {row['status']!r}")

    clean = pl.DataFrame({"param_model__bs": [8.0, 16.0, 32.0, 64.0]})
    clean_row = _row(space_coverage(clean, "sh2", "mbert", _SPACES, _RENAME), "batch_size")
    with checked(violations, "with_no_drift_two_counts_agree"):
        if not (clean_row["observed"] == clean_row["observed_total"] == 4):
            violations.append("with_no_drift_two_counts_agree: with no drift the two counts must agree")

    if violations:
        raise AssertionError(
            f"Validation def observed_vs_observed_total_diverge_exactly_on_drift failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_continuous_axis_puts_bounds_in_declared_range_not_missing():
    """`missing` means missing DECLARED VALUES. A continuous axis has none, so stuffing
    'range 1e-05..0.0005' in there is a category error for anything reading the column."""
    violations: list[str] = []
    df = pl.DataFrame({"param_model__lr": [2e-5 * i for i in range(1, 13)]})
    row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "learning_rate")

    with checked(violations, "continuous_axis_has_no_declared_values"):
        if not (row["missing"] == ""):
            violations.append("continuous_axis_has_no_declared_values: a continuous axis has no declared values to be missing")
    with checked(violations, "continuous_axis_report_bounds_as"):
        if not (row["declared_range"] == "range 1e-05..0.0005"):
            violations.append("continuous_axis_report_bounds_as: a continuous axis must report its bounds as the declared range, got "
                f"{row['declared_range']!r}")

    choice_row = _row(space_coverage(df, "sh2", "mbert", _SPACES, _RENAME), "batch_size")
    with checked(violations, "choice_axis_has_no_range"):
        if not (choice_row["declared_range"] == ""):
            violations.append("choice_axis_has_no_range: a choice axis has no range")

    if violations:
        raise AssertionError(
            f"Validation def continuous_axis_puts_bounds_in_declared_range_not_missing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# --- joint_coverage -------------------------------------------------------------------

_JOINT_SPACES = {("sh1", "subword"): {"pooling": ["cls", "mean"], "n_layers": [2, 3]}}


_JOINT_RENAME = {"pooling": "model__pool", "n_layers": "model__n_layers"}


def test_trials_per_point_ignores_rows_missing_an_axis():
    """A point needs EVERY axis, so a trial null on one of them cannot land on a covered
    point -- it must not sit in the redundancy numerator either. This is the sh1 case:
    layer_aggregation/n_layers entered S1_SPACE on 2026-07-31 and half the runs predate
    them, which inflated the real ratio ~2.2x."""
    violations: list[str] = []
    df = pl.DataFrame({
        "param_model__pool": ["cls", "mean", "cls", "mean", "cls", "mean", "cls", "mean"],
        # Only the first 4 rows carry n_layers; the rest predate the axis.
        "param_model__n_layers": [2.0, 3.0, 3.0, 2.0, None, None, None, None],
    })
    out = joint_coverage(df, "sh1", "mbert", "linux_bugs", _JOINT_SPACES, _JOINT_RENAME)

    with checked(violations, "trials_stays_full_cell_height_as_context"):
        if not (out["trials"] == 8):
            violations.append("trials_stays_full_cell_height_as_context: trials stays the full cell height, as context")
    with checked(violations, "only_rows_carrying_every_axis_can_reach"):
        if not (out["trials_full"] == 4):
            violations.append("only_rows_carrying_every_axis_can_reach: only the rows carrying every axis can reach a point")
    with checked(violations, "rows_missing_axis_not_count_toward_joint"):
        if not (out["covered"] == 4 and out["possible"] == 4):
            violations.append(f"rows_missing_axis_not_count_toward_joint: rows missing an axis must not count toward joint coverage, got {out!r}")
    with checked(violations, "4_qualifying_rows_over_4_covered_points"):
        if not (out["trials_per_point"] == 1.0):
            violations.append("4_qualifying_rows_over_4_covered_points: 4 qualifying rows over 4 covered points; dividing all 8 trials would report 2.0 "
                "and claim twice the redundancy that exists")

    if violations:
        raise AssertionError(
            f"Validation def trials_per_point_ignores_rows_missing_an_axis failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_trials_per_point_falls_back_to_the_logged_subspace():
    """When no trial carries every axis, `covered` is 0 and the ratio has to fall back to
    the logged sub-space -- and to ITS row count, not the cell total."""
    violations: list[str] = []
    df = pl.DataFrame({
        "param_model__pool": ["cls", "mean", "cls", "mean", "cls"],
        "param_model__n_layers": [None, None, None, None, None],
    })
    out = joint_coverage(df, "sh1", "mbert", "linux_bugs", _JOINT_SPACES, _JOINT_RENAME)

    with checked(violations, "no_full_point_reconstructable"):
        if not (out["covered"] == 0):
            violations.append("no_full_point_reconstructable: no full point is reconstructable")
    with checked(violations, "never_logged_axis_named"):
        if not (out["never_logged_axes"] == "n_layers"):
            violations.append(f"never_logged_axis_named: the never-logged axis must be named, got {out['never_logged_axes']!r}")
    with checked(violations, "no_trial_covers_full_space_when_axis"):
        if not (out["trials_full"] == 0):
            violations.append(f"no_trial_covers_full_space_when_axis: no trial covers the full space when an axis is never logged, got {out['trials_full']}")
    with checked(violations, "trials_counted_over_logged_subspace"):
        if not (out["trials_logged"] == 5):
            violations.append(f"trials_counted_over_logged_subspace: trials must be counted over the logged subspace, got {out['trials_logged']}")
    with checked(violations, "cls_mean_both_appear"):
        if not (out["logged_covered"] == 2):
            violations.append("cls_mean_both_appear: cls and mean both appear")
    with checked(violations, "5_logged_rows_over_2_covered_logged"):
        if not (out["trials_per_point"] == 2.5):
            violations.append("5_logged_rows_over_2_covered_logged: 5 logged rows over 2 covered logged points")

    if violations:
        raise AssertionError(
            f"Validation def trials_per_point_falls_back_to_the_logged_subspace failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_joint_coverage_survives_a_completely_absent_axis_column():
    """An axis with no param column at all must degrade to zero, not raise."""
    violations: list[str] = []
    df = pl.DataFrame({"param_model__pool": ["cls", "mean"]})
    out = joint_coverage(df, "sh1", "mbert", "linux_bugs", _JOINT_SPACES, _JOINT_RENAME)

    with checked(violations, "no_trial_covers_full_space_when_axis"):
        if not (out["trials_full"] == 0):
            violations.append(f"no_trial_covers_full_space_when_axis: no trial covers the full space when an axis is never logged, got {out['trials_full']}")
    with checked(violations, "nothing_covered_when_axis_column_absent"):
        if not (out["covered"] == 0):
            violations.append(f"nothing_covered_when_axis_column_absent: nothing is covered when an axis column is absent, got {out['covered']}")
    with checked(violations, "trials_counted_over_logged_subspace"):
        if not (out["trials_logged"] == 2):
            violations.append(f"trials_counted_over_logged_subspace: trials must be counted over the logged subspace, got {out['trials_logged']}")

    if violations:
        raise AssertionError(
            f"Validation def joint_coverage_survives_a_completely_absent_axis_column failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# --- corpus-forced axes (multi_lang has no hierarchy edge) -----------------------------
#
# stage_corpus_force mirrors stage_spaces' (stage, kind) -> ... shape (see
# src.hpo.hpo_search_space.stage_corpus_force, and src.hpo.hpo_search_space.constrained_points'/space_coverage's own
# docstrings for why the forcing moved from two hardcoded axis names inside _constrain to a
# caller-supplied, data-driven table).

_CORPUS_FORCE_SPACES = {
    ("sh3", "subword"): {
        "cascade_mode": ["hard", "independent", "soft"],
        "child_weight": [0.25, 0.5, 1.0, 2.0],
        "fusion_point": ["pre", "post"],
    }
}


_CORPUS_FORCE_RENAME = {
    "cascade_mode": "model__cascade_mode",
    "child_weight": "model__cascade_weight",
    "fusion_point": "model__fusion_point",
}


_CORPUS_FORCE_TABLE = {
    ("sh3", "subword"): {
        "cascade_mode": "independent",
        "child_weight": None,
        "fusion_point": None,
    },
}


def test_multi_lang_narrows_cascade_mode_to_its_one_forced_value():
    """multi_lang has no hierarchy edge, so the sampler forces cascade_mode to
    "independent" for every trial (constrained_points' _constrain). "hard"/"soft" are
    not reachable at all for this corpus -- reporting them as "missing" (as if the next
    sweep might fill them in) is drift the exact same shape PARAM_KIND had, just in a
    different table."""
    violations: list[str] = []
    df = pl.DataFrame({"param_something_else": [1.0]})
    row = _row(
        space_coverage(df, "sh3", "mbert", _CORPUS_FORCE_SPACES, _CORPUS_FORCE_RENAME,
                        corpus="multi_lang", stage_corpus_force=_CORPUS_FORCE_TABLE),
        "cascade_mode",
    )
    with checked(violations, "only_independent_reachable_for_flat"):
        if not (row["declared"] == 1):
            violations.append("only_independent_reachable_for_flat: only 'independent' is reachable for a flat corpus")
    with checked(violations, "hard_soft_not_appear_as_awaited_values"):
        if not (row["missing"] == "independent"):
            violations.append("hard_soft_not_appear_as_awaited_values: hard/soft must not appear as awaited values")
    with checked(violations, "axis_still_applies_just_never_logged"):
        if not (row["status"] == "NEVER LOGGED"):
            violations.append("axis_still_applies_just_never_logged: the axis still applies, it just never logged")

    if violations:
        raise AssertionError(
            f"Validation def multi_lang_narrows_cascade_mode_to_its_one_forced_value failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_multi_lang_reports_child_weight_and_fusion_point_as_not_applicable():
    """child_weight and fusion_point have corpus_force=None for a flat corpus (no
    hierarchy edge to condition on) -- _HP_REGISTRY pops them from the trial's hp dict
    entirely rather than logging a placeholder. That means neither can EVER carry data
    for multi_lang; reporting them as NEVER LOGGED coverage gaps is exactly as wrong as
    reporting cascade_mode's hard/soft as missing."""
    violations: list[str] = []
    df = pl.DataFrame({"param_something_else": [1.0]})
    result = space_coverage(df, "sh3", "mbert", _CORPUS_FORCE_SPACES, _CORPUS_FORCE_RENAME,
                             corpus="multi_lang", stage_corpus_force=_CORPUS_FORCE_TABLE)

    for axis in ("child_weight", "fusion_point"):
        row = _row(result, axis)
        with checked(violations, f"row_status[{axis!r}]"):
            if not (row["status"] == "N/A"):
                violations.append(f"row_status[{axis!r}]: {axis} can never log data for a flat corpus")
        with checked(violations, f"not_applicable_axis_declares_no_values[{axis!r}]"):
            if not (row["declared"] == 0):
                violations.append(f"not_applicable_axis_declares_no_values[{axis!r}]: a not-applicable axis declares no values, got {row['declared']}")
        with checked(violations, f"not_applicable_axis_lists_nothing[{axis!r}]"):
            if not (row["missing"] == ""):
                violations.append(f"not_applicable_axis_lists_nothing[{axis!r}]: a not-applicable axis lists nothing missing, got {row['missing']!r}")

    if violations:
        raise AssertionError(
            f"Validation def multi_lang_reports_child_weight_and_fusion_point_as_not_applicable failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_hierarchical_corpus_keeps_the_full_cascade_mode_declared_set():
    """The narrowing above is corpus-specific, not a global change to cascade_mode's
    declared space -- a hierarchical corpus (has a real parent/child edge to condition
    on) still samples all three cascade_mode values, and child_weight/fusion_point stay
    real, applicable axes."""
    violations: list[str] = []
    df = pl.DataFrame({"param_something_else": [1.0]})
    result = space_coverage(df, "sh3", "mbert", _CORPUS_FORCE_SPACES, _CORPUS_FORCE_RENAME,
                             corpus="linux_bugs", stage_corpus_force=_CORPUS_FORCE_TABLE)

    cascade_row = _row(result, "cascade_mode")
    with checked(violations, "hierarchical_corpus_keeps_all_three"):
        if not (cascade_row["declared"] == 3):
            violations.append(f"hierarchical_corpus_keeps_all_three: a hierarchical corpus keeps all three cascade modes, got {cascade_row['declared']}")
    with checked(violations, "every_undrawn_cascade_mode_listed"):
        if not (cascade_row["missing"] == "hard, independent, soft"):
            violations.append(f"every_undrawn_cascade_mode_listed: every undrawn cascade mode must be listed, got {cascade_row['missing']!r}")
    with checked(violations, "cascade_mode_was_never_logged_here"):
        if not (cascade_row["status"] == "NEVER LOGGED"):
            violations.append(f"cascade_mode_was_never_logged_here: cascade_mode was never logged here, got {cascade_row['status']!r}")

    for axis, n in (("child_weight", 4), ("fusion_point", 2)):
        row = _row(result, axis)
        with checked(violations, f"row_status[{(axis, n)!r}]"):
            if not (row["status"] == "NEVER LOGGED"):
                violations.append(f"row_status[{(axis, n)!r}]: {axis} is a real axis for a hierarchical corpus")
        with checked(violations, f"axis_keep_full_declared_set[{(axis, n)!r}]"):
            if not (row["declared"] == n):
                violations.append(f"axis_keep_full_declared_set[{(axis, n)!r}]: the axis must keep its full declared set, got {row['declared']}")

    if violations:
        raise AssertionError(
            f"Validation def hierarchical_corpus_keeps_the_full_cascade_mode_declared_set failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# --- byt5's parent_signal: corpus_force lives at sh2, not sh3 --------------------------

_BYT5_CORPUS_FORCE_SPACES = {("sh2", "byt5"): {"parent_signal": ["emb_proj", "raw"]}}


_BYT5_CORPUS_FORCE_RENAME = {"parent_signal": "byt5__parent_signal"}


_BYT5_CORPUS_FORCE_TABLE = {("sh2", "byt5"): {"parent_signal": None}}


def test_multi_lang_reports_byt5_parent_signal_as_not_applicable():
    """byt5__parent_signal has corpus_force=None for a flat corpus, the same semantics
    as child_weight/fusion_point above -- but src.hpo.hpo_search_space declares its
    corpus_force at (stage="sh2", kind="byt5"), not sh3 like the shared-family axes.
    The old _constrain hardcoded `if stage == "sh3":` before even looking at corpus, so
    it never forced this axis at all; this is the regression test for that fix."""
    violations: list[str] = []
    df = pl.DataFrame({"param_something_else": [1.0]})
    row = _row(
        space_coverage(df, "sh2", "byt5", _BYT5_CORPUS_FORCE_SPACES, _BYT5_CORPUS_FORCE_RENAME,
                        corpus="multi_lang", stage_corpus_force=_BYT5_CORPUS_FORCE_TABLE),
        "parent_signal",
    )
    with checked(violations, "parent_signal_can_never_log_data_for"):
        if not (row["status"] == "N/A"):
            violations.append("parent_signal_can_never_log_data_for: parent_signal can never log data for a flat corpus")
    with checked(violations, "not_applicable_axis_declares_no_values"):
        if not (row["declared"] == 0):
            violations.append(f"not_applicable_axis_declares_no_values: a not-applicable axis declares no values, got {row['declared']}")
    with checked(violations, "not_applicable_axis_lists_nothing"):
        if not (row["missing"] == ""):
            violations.append(f"not_applicable_axis_lists_nothing: a not-applicable axis lists nothing missing, got {row['missing']!r}")

    if violations:
        raise AssertionError(
            f"Validation def multi_lang_reports_byt5_parent_signal_as_not_applicable failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_stage_corpus_force_is_not_optional_for_byt5_multi_lang():
    """Documents the failure mode the fix above closes, not the desired end state: a
    caller that forgets to pass stage_corpus_force gets no forcing at all (there is no
    hardcoded fallback left in _constrain), so parent_signal falls back to reading as a
    real, uncovered axis on a flat corpus. Every notebook that calls space_coverage now
    builds and passes STAGE_CORPUS_FORCE precisely to avoid landing here."""
    df = pl.DataFrame({"param_something_else": [1.0]})
    row = _row(
        space_coverage(df, "sh2", "byt5", _BYT5_CORPUS_FORCE_SPACES, _BYT5_CORPUS_FORCE_RENAME,
                        corpus="multi_lang"),
        "parent_signal",
    )
    assert row["status"] == "NEVER LOGGED", (
        f"an axis with no logged value is NEVER LOGGED, got {row['status']!r}"
    )


# ── sample_abs_coverage ───────────────────────────────────────────────────────────────────────
#
# sample_abs_coverage replaces an earlier per-group pin (mode within each
# (corpus, model_family) group independently) that could silently land two different
# groups on two different sample_abs values with no visual indication in the resulting
# chart. This is the case that motivated the redesign: two families whose OWN modal
# values differ, but that share one overlapping value worth comparing on.


def test_shared_value_outranks_each_familys_own_independent_mode():
    # mbert's own mode is 5000 (6 trials there vs. 2 at 2000).
    # xlmr's own mode is 2000 (5 trials there vs. 1 at 5000).
    # A naive per-group pin would land mbert on 5000 and xlmr on 2000 -- an
    # apples-to-oranges comparison with no visual indication. 2000 and 5000 both cover
    # BOTH families here, so either should rank above a value only one family has.
    violations: list[str] = []
    rows = []
    for family, sa, n in [
        ("mbert", 5000.0, 6), ("mbert", 2000.0, 2),
        ("xlmr", 2000.0, 5), ("xlmr", 5000.0, 1),
        ("byt5", 90000.0, 4),
    ]:
        rows += [{"corpus": "linux_bugs", "model_family": family, "param_sample_abs": sa}] * n

    out = sample_abs_coverage(pl.DataFrame(rows), by=["corpus", "model_family"], pin_col="param_sample_abs")

    with checked(violations, "value_covering_2_families_rank_above"):
        if not (out["param_sample_abs"][0] in (2000.0, 5000.0)):
            violations.append("value_covering_2_families_rank_above: a value covering 2 families must rank above 90000, which only byt5 has")
    with checked(violations, "value_shared_by_both_families_covers_2"):
        if not (out.filter(pl.col("param_sample_abs") == 2000.0)["groups_covered"][0] == 2):
            violations.append("value_shared_by_both_families_covers_2: a value shared by both families covers 2 groups")
    with checked(violations, "value_shared_by_both_families_covers_2_2"):
        if not (out.filter(pl.col("param_sample_abs") == 5000.0)["groups_covered"][0] == 2):
            violations.append("value_shared_by_both_families_covers_2_2: a value shared by both families covers 2 groups")
    with checked(violations, "single_family_own_value_covers_1_group"):
        if not (out.filter(pl.col("param_sample_abs") == 90000.0)["groups_covered"][0] == 1):
            violations.append("single_family_own_value_covers_1_group: a single family's own value covers 1 group")

    if violations:
        raise AssertionError(
            f"Validation def shared_value_outranks_each_familys_own_independent_mode failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ties_broken_by_trial_count():
    # Two values both cover all 2 groups; the one with more total trials should rank first.
    violations: list[str] = []
    rows = (
        [{"corpus": "c", "model_family": "mbert", "param_sample_abs": 1000.0}] * 3
        + [{"corpus": "c", "model_family": "xlmr", "param_sample_abs": 1000.0}] * 3
        + [{"corpus": "c", "model_family": "mbert", "param_sample_abs": 2000.0}] * 1
        + [{"corpus": "c", "model_family": "xlmr", "param_sample_abs": 2000.0}] * 1
    )
    out = sample_abs_coverage(pl.DataFrame(rows), by=["corpus", "model_family"], pin_col="param_sample_abs")

    with checked(violations, "6_trials_outrank_2_when_coverage_ties"):
        if not (out["param_sample_abs"][0] == 1000.0):
            violations.append("6_trials_outrank_2_when_coverage_ties: 6 trials must outrank 2 when coverage ties")
    with checked(violations, "both_tied_values_cover_2_groups"):
        if not (out["groups_covered"].to_list() == [2, 2]):
            violations.append(f"both_tied_values_cover_2_groups: both tied values cover 2 groups, got {out['groups_covered'].to_list()}")
    with checked(violations, "ties_broken_by_trial_count"):
        if not (out["n_trials"].to_list() == [6, 2]):
            violations.append(f"ties_broken_by_trial_count: ties must be broken by trial count, got {out['n_trials'].to_list()}")

    if violations:
        raise AssertionError(
            f"Validation def ties_broken_by_trial_count failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_single_value_present():
    violations: list[str] = []
    df = pl.DataFrame({
        "corpus": ["c"] * 4,
        "model_family": ["mbert", "mbert", "xlmr", "xlmr"],
        "param_sample_abs": [5000.0] * 4,
    })
    out = sample_abs_coverage(df, by=["corpus", "model_family"], pin_col="param_sample_abs")

    with checked(violations, "exactly_one_pinnable_value_remain"):
        if not (out.height == 1):
            violations.append(f"exactly_one_pinnable_value_remain: exactly one pinnable value must remain, got {out.height}")
    with checked(violations, "real_value_returned"):
        if not (out["param_sample_abs"][0] == 5000.0):
            violations.append(f"real_value_returned: the real value must be returned, got {out['param_sample_abs'][0]}")
    with checked(violations, "value_covers_both_groups"):
        if not (out["groups_covered"][0] == 2):
            violations.append(f"value_covers_both_groups: the value covers both groups, got {out['groups_covered'][0]}")
    with checked(violations, "every_trial_at_value_counted"):
        if not (out["n_trials"][0] == 4):
            violations.append(f"every_trial_at_value_counted: every trial at the value must be counted, got {out['n_trials'][0]}")

    if violations:
        raise AssertionError(
            f"Validation def single_value_present failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_null_sample_abs_rows_are_dropped_not_returned_as_a_pinnable_level():
    # A trial with LR/F1 logged but no sample_abs (e.g. it predates that param, or the
    # notebook's lr_base_data filter doesn't require it non-null) must not surface as a
    # row here -- a null isn't a pinnable "level" to filter to, and the notebook picker
    # does int(_v) on every returned value to build its dropdown label, which crashed
    # outright on a real run: "int() argument must be ... not 'NoneType'".
    violations: list[str] = []
    df = pl.DataFrame({
        "corpus": ["c", "c", "c"],
        "model_family": ["mbert", "mbert", "xlmr"],
        "param_sample_abs": [5000.0, None, None],
    })
    out = sample_abs_coverage(df, by=["corpus", "model_family"], pin_col="param_sample_abs")

    with checked(violations, "null_sample_abs_never_returned_as"):
        if not (out["param_sample_abs"].null_count() == 0):
            violations.append("null_sample_abs_never_returned_as: a null sample_abs must never be returned as pinnable")
    with checked(violations, "exactly_one_pinnable_value_remain"):
        if not (out.height == 1):
            violations.append(f"exactly_one_pinnable_value_remain: exactly one pinnable value must remain, got {out.height}")
    with checked(violations, "real_value_returned"):
        if not (out["param_sample_abs"][0] == 5000.0):
            violations.append(f"real_value_returned: the real value must be returned, got {out['param_sample_abs'][0]}")
    with checked(violations, "null_sample_abs_xlmr_rows_not_count_as"):
        if not (out["groups_covered"][0] == 1):
            violations.append("null_sample_abs_xlmr_rows_not_count_as: the null-sample_abs xlmr rows must not count as coverage")

    if violations:
        raise AssertionError(
            f"Validation def null_sample_abs_rows_are_dropped_not_returned_as_a_pinnable_level failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_missing_points_name_the_reachable_combinations_never_tried():
    """The coverage count alone does not say WHICH combinations are missing: with 3 of the 4
    reachable points visited, `missing_points` lists exactly the fourth, and a fully covered
    cell lists none."""
    violations: list[str] = []
    partial = pl.DataFrame({
        "param_model__pool": ["cls", "mean", "cls"],
        "param_model__n_layers": [2.0, 2.0, 3.0],
    })
    out = joint_coverage(partial, "sh1", "mbert", "linux_bugs", _JOINT_SPACES, _JOINT_RENAME)
    with checked(violations, "missing_point_is_the_unvisited_one"):
        if out["missing_points"] != ["n_layers=3, pooling=mean"]:
            violations.append(f"missing_point_is_the_unvisited_one: got {out['missing_points']!r}")
    with checked(violations, "count_matches_the_list"):
        if out["possible"] - out["covered"] != len(out["missing_points"]):
            violations.append(f"count_matches_the_list: {out['possible']} - {out['covered']} vs {out['missing_points']!r}")

    full = pl.DataFrame({
        "param_model__pool": ["cls", "mean", "cls", "mean"],
        "param_model__n_layers": [2.0, 2.0, 3.0, 3.0],
    })
    with checked(violations, "fully_covered_cell_lists_none"):
        got = joint_coverage(full, "sh1", "mbert", "linux_bugs", _JOINT_SPACES, _JOINT_RENAME)["missing_points"]
        if got != []:
            violations.append(f"fully_covered_cell_lists_none: got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def missing_points_name_the_reachable_combinations_never_tried failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
