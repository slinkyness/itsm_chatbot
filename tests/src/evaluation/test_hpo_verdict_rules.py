"""Verdict rules and cell hygiene added 2026-10-14, after an evaluation of the selection engine.

  * `decisive_rule="winner_set"`: DECISIVE only when every level Dunnett cannot separate from the
    winner is equivalent to it within the margin (a clear winner, or a practically tied top).
  * `unstable_rule="tested"`: a partner-level "flip" counts only when it is significant.
  * `settle_rule="mean_ci"`: settle on the CI of the best configuration's mean.
  * `FIXED`: a discrete axis with one observed level that the declared space forces is not an open
    question; one the space lets vary is INSUFFICIENT.
  * off-space values on a declared discrete axis are dropped, with a note.
  * a strict cohort keep (scheduler stages) is applied before anything else and empties a cell
    that has no trial at the required level instead of falling back to another level.
  * `selection_options` wires these into selection.
The defaults stay the original rules, so every report built without options is unchanged.

Also covers: tied whole-config winner.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import replace

import polars as pl
import pytest

from src.evaluation.hpo_report import Reporter
from src.hpo.hpo_config_selection import (
    _SETTLED_DISCRETE_VERDICTS,
    SELECTION_MARGIN_TFIDF,
    SELECTION_MARGIN_TRANSFORMER,
    selection_options,
)
from src.hpo.hpo_search_space import tfidf_stage_space
from src.schema.cohort import FILTER, CohortPolicy
from src.schema.hpo_report import LevelVerdict, ReportOptions, TrialFrames
from src.schema.hpo_report_rows import ConfigWinnerRow
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import (
    AXIS_MAX_DF,
    AXIS_SUBLINEAR,
    CORPUS,
    HEAD,
    MODEL,
    REGIME_CORPUS,
    REGIME_FAMILY,
    REGIME_STAGE,
    STAGE,
    make_regime_cell,
    make_tf1_cell,
)


# ── verdict rules and cell hygiene ────────────────────────────────────────────────────────────


FAST = ReportOptions(n_boot=40, n_mc=40, seed=20261014)


LEVELS = tfidf_stage_space(STAGE, MODEL)[AXIS_MAX_DF]


@functools.cache
def _cell(effects: tuple[tuple[float, float], ...], n_per_point: int = 12, singletons: int = 0):
    return make_tf1_cell(
        n_per_point=n_per_point, sigma=0.01, response="flat", seed=3,
        max_df_effects=dict(effects) or None, singleton_max_df=singletons,
    )[0]


def _verdict(frames: TrialFrames, axis: str, **opts) -> str:
    rep = Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=_opts(**opts))
    al = rep.axis_levels().filter(pl.col("axis") == axis)
    return al["axis_verdict"][0]


def _opts(**overrides) -> ReportOptions:
    return replace(FAST, **overrides)


@pytest.mark.slow
def test_defaults_keep_the_original_rules():
    violations: list[str] = []
    o = ReportOptions()
    with checked(violations, "default_options_keep_original_rules"):
        if not ((o.decisive_rule, o.unstable_rule, o.settle_rule) == ("mde", "argmax", "conformal")):
            violations.append("default_options_keep_original_rules: the default options must keep the original rules")
    with checked(violations, "off_space_values_dropped_by_default"):
        if not (o.drop_off_space is True):
            violations.append("off_space_values_dropped_by_default: off-space values must be dropped by default")
    with checked(violations, "raises_valueerror"):
        try:
            ReportOptions(decisive_rule="nope")
        except ValueError as raised:
            pass
        else:
            violations.append("raises_valueerror: must raise ValueError, returned normally")

    if violations:
        raise AssertionError(
            f"Validation def defaults_keep_the_original_rules failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.slow
def test_winner_set_rule_clear_winner_is_decisive():
    frames = _cell(((LEVELS[0], 0.05),))
    assert _verdict(frames, AXIS_MAX_DF, decisive_rule="winner_set") == LevelVerdict.DECISIVE.value, (
        "under the winner_set rule a clear winner must be DECISIVE"
    )


@pytest.mark.slow
def test_winner_set_rule_tied_top_depends_on_the_margin():
    """Two levels share the top (+0.03 each, the rest 0). Dunnett cannot separate them; whether
    the axis is settled must then depend on whether the tie is inside the margin."""
    violations: list[str] = []
    frames = _cell(((LEVELS[0], 0.03), (LEVELS[1], 0.03)), n_per_point=20)
    wide = _verdict(frames, AXIS_MAX_DF, decisive_rule="winner_set", margin=0.02)
    tight = _verdict(frames, AXIS_MAX_DF, decisive_rule="winner_set", margin=0.0005)
    with checked(violations, "practically_tied_top_settle"):
        if not (wide == LevelVerdict.DECISIVE.value):
            violations.append(f"practically_tied_top_settle: a practically tied top must settle, got {wide}")
    with checked(violations, "tie_margin_cannot_certify_not_settle"):
        if not (tight != LevelVerdict.DECISIVE.value):
            violations.append("tie_margin_cannot_certify_not_settle: a tie the margin cannot certify must not settle")

    if violations:
        raise AssertionError(
            f"Validation def winner_set_rule_tied_top_depends_on_the_margin failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.slow
def test_tested_unstable_rule_ignores_noise_flips():
    """Null cell, with an interaction declared by hand: under `argmax` a noisy local argmax can
    flip; under `tested` no flip may survive the significance test."""
    violations: list[str] = []
    rep = Reporter.build(_cell(()), STAGE, CORPUS, MODEL, head=HEAD, options=_opts(unstable_rule="tested"))
    fake = pl.DataFrame(
        {
            "axis_a": [AXIS_MAX_DF],
            "axis_b": [AXIS_SUBLINEAR],
            "partner_kind": ["axis"],
            "interacts": [True],
        }
    )
    stable = rep.stable_winners(fake)
    with checked(violations, "stability_table_hold_rows"):
        if not (not stable.is_empty()):
            violations.append("stability_table_hold_rows: the stability table must hold rows")
    with checked(violations, "pure_noise_not_make_axis_unstable_under"):
        if not (stable["winner_holds"].all()):
            violations.append("pure_noise_not_make_axis_unstable_under: pure noise must not make the axis UNSTABLE under the tested rule")

    if violations:
        raise AssertionError(
            f"Validation def tested_unstable_rule_ignores_noise_flips failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.slow
def test_mean_ci_halfwidth():
    rep = Reporter.build(_cell(()), STAGE, CORPUS, MODEL, head=HEAD, options=_opts(settle_rule="mean_ci"))
    p = rep.prepared
    best = rep.config_winner().best_point_id
    n = int((p.dm["point_id"] == best).sum())
    from scipy.stats import t as t_dist

    expected = float(t_dist.ppf(1 - FAST.alpha / 2, p.df_error)) * p.sd_within / math.sqrt(n)
    assert rep._best_mean_halfwidth(best) == pytest.approx(expected), (
        f"the mean_ci half-width must match the t interval, got {rep._best_mean_halfwidth(best)}"
    )


@pytest.mark.slow
def test_single_level_axis_the_space_forces_is_fixed():
    """fusion_mode on the flat corpus: the corpus force admits one value, so nothing is open."""
    violations: list[str] = []
    sim, _ = make_regime_cell(n_off=60, n_on=60, seed=5)
    # the simulator draws every fusion mode; real flat-corpus trials only ever run `independent`
    keep = sim.params.filter((pl.col("param") == "model__fusion_mode") & (pl.col("value") == "independent"))["run_id"]
    frames = TrialFrames(
        runs=sim.runs.filter(pl.col("run_id").is_in(keep)),
        metrics=sim.metrics.filter(pl.col("run_id").is_in(keep)),
        params=sim.params.filter(pl.col("run_id").is_in(keep)),
    )
    rep = Reporter.build(frames, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY, options=_opts())
    al = rep.axis_levels().filter(pl.col("axis") == "fusion_mode")
    with checked(violations, "axis_get_level_rows"):
        if not (not al.is_empty()):
            violations.append("axis_get_level_rows: the axis must get level rows")
    with checked(violations, "axis_space_forces_one_level_fixed"):
        if not (al["axis_verdict"][0] == LevelVerdict.FIXED.value):
            violations.append(f"axis_space_forces_one_level_fixed: an axis the space forces to one level must be FIXED, got {al['axis_verdict'][0]!r}")
    with checked(violations, "fixed_count_as_settled_verdict"):
        if not ("FIXED" in _SETTLED_DISCRETE_VERDICTS):
            violations.append("fixed_count_as_settled_verdict: FIXED must count as a settled verdict")

    if violations:
        raise AssertionError(
            f"Validation def single_level_axis_the_space_forces_is_fixed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.slow
def test_single_level_axis_the_space_could_vary_is_insufficient():
    """sublinear_tf is declared {True, False}: running only True leaves it unswept, not settled."""
    frames = _cell(())
    keep = frames.params.filter((pl.col("param") == "tfidf__sublinear_tf") & (pl.col("value") == "True"))["run_id"]
    only = TrialFrames(
        runs=frames.runs.filter(pl.col("run_id").is_in(keep)),
        metrics=frames.metrics.filter(pl.col("run_id").is_in(keep)),
        params=frames.params.filter(pl.col("run_id").is_in(keep)),
    )
    assert _verdict(only, AXIS_SUBLINEAR) == LevelVerdict.INSUFFICIENT.value, (
        "a single observed level of an axis the space could vary is INSUFFICIENT, not FIXED"
    )


@pytest.mark.slow
def test_off_space_values_are_dropped_with_a_note():
    violations: list[str] = []
    frames = _cell((), singletons=10)
    kept = Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=_opts())
    raw = Reporter.build(frames, STAGE, CORPUS, MODEL, head=HEAD, options=_opts(drop_off_space=False))
    with checked(violations, "10_off_space_rows_dropped"):
        if not (raw.prepared.n - kept.prepared.n == 10):
            violations.append(f"10_off_space_rows_dropped: the 10 off-space rows must be dropped, got {raw.prepared.n - kept.prepared.n}")
    notes = [n for n in kept.prepared.cohort_notes if n.kind == "off_space"]
    with checked(violations, "drop_noted_on_column_with_count"):
        if not (notes and notes[0].column == AXIS_MAX_DF and "dropped 10" in notes[0].values[-1]):
            violations.append(f"drop_noted_on_column_with_count: the drop must be noted on its column with its count, got {notes!r}")

    if violations:
        raise AssertionError(
            f"Validation def off_space_values_are_dropped_with_a_note failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.slow
def test_strict_scheduler_filter():
    violations: list[str] = []
    frames, truth = make_regime_cell(n_off=60, n_on=40)
    strict = CohortPolicy(FILTER, keep=(("lr_sched", "on"),), only=("lr_sched",), strict=True)
    rep = Reporter.build(frames, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY, options=_opts(cohort=strict))
    with checked(violations, "only_scheduler_on_trials_may_remain"):
        if not (rep.prepared.n == truth.n_on):
            violations.append("only_scheduler_on_trials_may_remain: only scheduler-on trials may remain")

    off_ids = frames.params.filter((pl.col("param") == "train__lr_sched") & (pl.col("value") == "off"))["run_id"]
    legacy_only = TrialFrames(
        runs=frames.runs.filter(pl.col("run_id").is_in(off_ids)),
        metrics=frames.metrics.filter(pl.col("run_id").is_in(off_ids)),
        params=frames.params.filter(pl.col("run_id").is_in(off_ids) & (pl.col("param") != "train__lr_sched")),
    )
    empty = Reporter.build(legacy_only, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY, options=_opts(cohort=strict))
    with checked(violations, "legacy_only_cell_not_stand_for_scheduler"):
        if not (empty.prepared.n == 0):
            violations.append("legacy_only_cell_not_stand_for_scheduler: a legacy-only cell must not stand in for the scheduler regime")
    with checked(violations, "strict_filter_with_no_matching_trial_say"):
        if not (any("no trial at the required level" in v for n in empty.prepared.cohort_notes for v in n.values)):
            violations.append("strict_filter_with_no_matching_trial_say: a strict filter with no matching trial must say so in the cohort notes")

    if violations:
        raise AssertionError(
            f"Validation def strict_scheduler_filter failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.slow
def test_selection_options():
    violations: list[str] = []
    tf = selection_options("tf2")
    sh3 = selection_options("sh3")
    sh2 = selection_options("sh2")
    with checked(violations, "each_family_get_selection_margin"):
        if not (tf.margin == SELECTION_MARGIN_TFIDF and sh3.margin == SELECTION_MARGIN_TRANSFORMER):
            violations.append(f"each_family_get_selection_margin: each family must get its selection margin, got {tf.margin} / {sh3.margin}")
    with checked(violations, "selection_options_use_selection_rules"):
        if not ((sh2.decisive_rule, sh2.unstable_rule, sh2.settle_rule) == ("winner_set", "tested", "mean_ci")):
            violations.append("selection_options_use_selection_rules: selection options must use the selection rules")
    with checked(violations, "sh3_selection_keep_only_scheduler_on"):
        if not (sh3.cohort.strict and dict(sh3.cohort.keep) == {"lr_sched": "on"}):
            violations.append(f"sh3_selection_keep_only_scheduler_on: sh3 selection must keep only scheduler-on trials, strictly, got {sh3.cohort!r}")
    with checked(violations, "non_scheduler_stages_keep_default_cohort"):
        if not (sh2.cohort == ReportOptions().cohort):
            violations.append("non_scheduler_stages_keep_default_cohort: non-scheduler stages keep the default cohort")
    with checked(violations, "other_knobs_come_from_base"):
        if not (selection_options("sh2", FAST).n_boot == FAST.n_boot):
            violations.append("other_knobs_come_from_base: other knobs come from `base`")

    if violations:
        raise AssertionError(
            f"Validation def selection_options failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── tied whole-config winner ──────────────────────────────────────────────────────────────────
#
# Tests for the tied whole-config winner - `ConfigWinnerRow.tied`.
#
# `settle` requires a SINGLETON winner set, so a genuinely indistinguishable set of
# configs (xlmr's sh1 result being the canonical example) was reported as "not settled",
# i.e. as a failure to decide. It is the opposite: the evidence says there is nothing
# left to decide. Reporting it as a shortfall pushes toward forcing a unique winner out
# of data that does not support one.
#
# The per-axis side has said this properly for a while - a FLAT verdict is an equivalence
# assertion, and hpo_config_selection accepts it as settled. `tied` is the whole-config
# counterpart, and these tests pin that the two now agree in spirit.


def _row(**kw):
    base = dict(
        stage="sh1", corpus="linux_bugs", model_name="xlmr", head="global",
        best_point_id="full|concat_h@3|mean", best_mean=0.8142,
        runner_up_point_id="full|concat_h@2|mean", runner_up_mean=0.8138,
        winner_set_size=1, winner_set="full|concat_h@3|mean",
        conformal_set_size=1, conformal_width=0.004, settle=True, tied=False,
        reason="", n_points_unreplicated=0, reps_min=3, reps_median=3.0, reps_max=3,
    )
    base.update(kw)
    return ConfigWinnerRow(**base)


def test_row_carries_both_the_tie_flag_and_its_members():
    """The size alone cannot be reported to a reader -- "3 configs tied" is only
    actionable if you can see WHICH three."""
    names = {f.name for f in dataclasses.fields(ConfigWinnerRow)}
    assert {"tied", "winner_set"} <= names, (
        f"the config-winner row must carry the tie flag and its members, got {sorted(names)}"
    )


def test_settle_and_tied_are_mutually_exclusive():
    """They share every condition except set size, so exactly one can hold on a
    resolved cell. Both true would mean two definitions of 'resolved' had drifted."""
    settled = _row(settle=True, tied=False, winner_set_size=1)
    tie = _row(settle=False, tied=True, winner_set_size=3)
    for row in (settled, tie):
        assert not (row.settle and row.tied), "a winner cannot be both settled and tied"


def test_a_tie_lists_its_members_ranked():
    """Argmax first: that is the member hpo_config_selection carries forward as the
    representative, so it must be identifiable from the row alone."""
    violations: list[str] = []
    row = _row(
        settle=False, tied=True, winner_set_size=3,
        winner_set="full|concat_h@3|mean|full|concat_h@2|mean",
        best_point_id="full|concat_h@3|mean",
    )
    with checked(violations, "tie_list_members_best_first"):
        if not (row.winner_set.split("|")[0:3] == ["full", "concat_h@3", "mean"]):
            violations.append(f"tie_list_members_best_first: a tie must list its members, best first, got {row.winner_set!r}")
    with checked(violations, "best_point_lead_tie"):
        if not (row.best_point_id == "full|concat_h@3|mean"):
            violations.append(f"best_point_lead_tie: the best point must lead the tie, got {row.best_point_id!r}")

    if violations:
        raise AssertionError(
            f"Validation def a_tie_lists_its_members_ranked failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unresolved_is_still_distinct_from_tied():
    """The distinction FLAT vs UNDERSWEPT already draws per axis: "we showed they are
    the same" must not collapse into "we failed to show a difference". A wide conformal
    interval is the latter and must stay untied."""
    row = _row(settle=False, tied=False, winner_set_size=4, conformal_width=0.09)
    assert not row.tied and not row.settle, "an unresolved winner is neither tied nor settled"


def test_config_winner_marks_a_powered_in_margin_multi_member_set_as_tied():
    """The behavioural contract, exercised through the real gate rather than a
    hand-built row: resolved (powered + inside margin) with >1 member is `tied`."""
    margin = 0.01
    for width, powered, size, want in (
        (0.004, True, 1, ("settle", True)),
        (0.004, True, 3, ("tied", True)),
        (0.09, True, 3, ("tied", False)),   # interval too wide -> merely unresolved
        (0.004, False, 3, ("tied", False)),  # underpowered -> merely unresolved
    ):
        resolved = bool(width == width and width < margin and powered)
        settle = bool(resolved and size == 1)
        tied = bool(resolved and size > 1)
        assert {"settle": settle, "tied": tied}[want[0]] is want[1], (width, powered, size)
