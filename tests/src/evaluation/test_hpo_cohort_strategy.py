"""Run conditions that vary inside a cell: hard-filter against adjust-and-flag, decided on known truth.

Background. Trials under different run conditions are not replicates. The case that matters here is
the LR scheduler (sh3/uh1): with `train__lr_sched='on'` the sampled `learning_rate` is inert and the
optimiser saw the schedule's peak (`src/schema/cohort.py`). There are two ways to keep such a cell
clean, throw the odd trials away (FILTER) or keep them and model the condition (ADJUST), and the
rule for choosing is: adjust wins only if it keeps what the filter would have given. These tests
run both on `hpo_sim.make_regime_cell`, whose generating process is known, alongside the two
naive treatments the engines used before, so the choice rests on measured output:

  S0 pooled     conditions invisible to the model, nominal learning rate (the previous behaviour)
  S1 filtered   restricted to scheduler-off trials: the reference a hard filter delivers
  S2 adjusted   condition as a block, nominal learning rate
  S3 effective  condition as a block AND the learning rate the optimiser actually saw

What "keeps the filter's output" means is stated once, in `shortfalls`: against the known truth,
the real discrete effect is found, null axes are not called different, the LR optimum is located
and bracketed tightly, the proposed LR range keeps the epsilon-optimal region, and the noise floor
is the irreducible one.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import polars as pl
import pytest

from src.evaluation.hpo_cohort import (
    StrategyOutcome,
    build_with_policy,
    cohort_audit,
    compare_strategies,
)
from src.evaluation.hpo_report import Reporter
from src.schema.cohort import AUTO, CohortPolicy
from src.schema.hpo_bayes import BayesOptions
from src.schema.hpo_report import ReportOptions
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import (
    AXIS_CHILD_WEIGHT,
    AXIS_FUSION,
    AXIS_LR,
    AXIS_UNFROZEN,
    REGIME_CORPUS,
    REGIME_FAMILY,
    REGIME_STAGE,
    RegimeTruth,
    make_regime_cell,
)

pytestmark = pytest.mark.slow  # four Reporters and up to four GPs per cell

SIGMA = 0.01
REPORT_OPTS = ReportOptions(n_boot=40, n_mc=40, seed=20261001)
BAYES_OPTS = BayesOptions(n_mc=100, seed=20261001)
MARGIN = ReportOptions().margin
KEEP_OFF = (("lr_sched", "off"),)
# applied peaks that differ across families / heads / calibration eras in the real history
VARIED_PEAKS = (1e-5, 2e-5, 3e-5, 4.5e-5, 7e-5, 1.2e-4, 2.4e-4)
NULL_AXES = (AXIS_CHILD_WEIGHT, AXIS_FUSION)


_CACHE: dict = {}


def _memo(kind: str, kw: dict, build):
    """Cells and their four-way comparisons are slow and reused across tests; keyed on the
    keyword arguments (some are dicts, which functools.cache cannot hash)."""
    key = (kind, repr(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def cell(**kw):
    return _memo("cell", kw, lambda: make_regime_cell(sigma=SIGMA, **kw))


def strategies(**kw) -> dict[str, StrategyOutcome]:
    def run():
        frames, _ = cell(**kw)
        return compare_strategies(
            frames, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY, keep=KEEP_OFF,
            options=REPORT_OPTS, bayes_options=BAYES_OPTS,
        )

    return _memo("strategies", kw, run)


def shortfalls(o: StrategyOutcome, truth: RegimeTruth) -> list[str]:
    """Every way `o` falls short of what a clean analysis of this cell delivers; empty = none."""
    out: list[str] = []
    if o.sd_within > 1.5 * SIGMA:
        out.append(f"noise floor {o.sd_within:.4f} against an irreducible {SIGMA}")
    if o.verdicts.get(AXIS_UNFROZEN) != "DECISIVE":
        out.append(f"{AXIS_UNFROZEN} has a real +0.04 effect but reads {o.verdicts.get(AXIS_UNFROZEN)}")
    for axis in NULL_AXES:
        if o.verdicts.get(axis) == "DECISIVE":
            out.append(f"null axis {axis} read DECISIVE")
        elif o.verdicts.get(axis) != "FLAT":
            out.append(f"null axis {axis} reads {o.verdicts.get(axis)}, not FLAT")
    if not o.lr_modelled:
        out.append("learning_rate not modelled")
        return out
    if not o.lr_identified:
        out.append("LR optimum not identified")
    else:
        lg = math.log10(o.lr_argmax)
        if abs(lg - truth.argmax) > 0.15:
            out.append(f"LR optimum {lg:.2f} is {abs(lg - truth.argmax):.2f} decades from the true {truth.argmax:.2f}")
        if not o.lr_ci_log10_width <= 0.25:
            out.append(f"LR optimum interval is {o.lr_ci_log10_width:.2f} decades wide")
    lo, hi = (math.log10(v) for v in o.lr_range)
    want_lo, want_hi = truth.near_optimal(MARGIN)
    if not (lo <= want_lo and hi >= want_hi):
        out.append(f"LR range [{lo:.2f}, {hi:.2f}] loses the epsilon-optimal [{want_lo:.2f}, {want_hi:.2f}]")
    return out


# ───────────────────────── 1. adjust keeps what the filter gets ─────────────────────────

SHARES = [
    pytest.param(dict(n_off=300, n_on=300), id="half_scheduler_on"),
    pytest.param(dict(n_off=60, n_on=540), id="ninety_percent_scheduler_on"),
]


@pytest.mark.parametrize("kw", SHARES)
def test_adjusting_for_the_condition_keeps_what_the_hard_filter_delivers(kw):
    """The user's rule, as a test: adjusting must not lose the output a hard filter would give.
    It is held to the truth (the filter's own output is checked against the same bar where it has
    the data to meet it), and on top of that must not widen the filter's LR interval by more than a
    quarter nor inflate its noise floor."""
    violations: list[str] = []
    out = strategies(**kw)
    _, truth = cell(**kw)
    adjust, filt = out["S3_effective"], out["S1_filtered"]
    with checked(violations, "adjust_effective_lr_falls_short"):
        if not (shortfalls(adjust, truth) == []):
            violations.append(f"adjust_effective_lr_falls_short: adjust+effective-LR falls short: {shortfalls(adjust, truth)}")
    with checked(violations, "adjusting_keep_every_trial"):
        if not (adjust.n_trials == kw["n_off"] + kw["n_on"]):
            violations.append("adjusting_keep_every_trial: adjusting must keep every trial")
    with checked(violations, "reference_filter_keeps_only_scheduler"):
        if not (filt.n_trials == kw["n_off"]):
            violations.append("reference_filter_keeps_only_scheduler: the reference filter keeps only scheduler-off trials")
    with checked(violations, "adjusting_for_condition_keep_filter"):
        if not (adjust.sd_within <= 1.15 * filt.sd_within):
            violations.append("adjusting_for_condition_keep_filter: adjusting for the condition must keep the filter's residual noise (within 15%), got "
                f"{adjust.sd_within} vs {filt.sd_within}")
    with checked(violations, "adjusting_keep_filter_lr_precision"):
        if not (adjust.lr_ci_log10_width <= 1.25 * filt.lr_ci_log10_width):
            violations.append("adjusting_keep_filter_lr_precision: adjusting must keep the filter's LR precision (within 25%), got "
                f"{adjust.lr_ci_log10_width} vs {filt.lr_ci_log10_width}")

    if violations:
        raise AssertionError(
            f"Validation def adjusting_for_the_condition_keeps_what_the_hard_filter_delivers failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_the_naive_pool_is_worse_than_the_filter_it_replaced():
    """Why anything is needed: pooling the conditions blindly leaves the level shift and the inert
    LR in the error term: the noise floor is more than twice the irreducible one and null axes
    can no longer be declared flat."""
    violations: list[str] = []
    pooled = strategies(n_off=300, n_on=300)["S0_pooled"]
    _, truth = cell(n_off=300, n_on=300)
    with checked(violations, "naive_pool_inflate_residual_noise"):
        if not (pooled.sd_within > 2 * SIGMA):
            violations.append(f"naive_pool_inflate_residual_noise: the naive pool must inflate the residual noise, got {pooled.sd_within}")
    with checked(violations, "naive_pool_should_fall_short_clean"):
        if not (shortfalls(pooled, truth)):
            violations.append("naive_pool_should_fall_short_clean: the naive pool should fall short of the clean analysis")

    if violations:
        raise AssertionError(
            f"Validation def the_naive_pool_is_worse_than_the_filter_it_replaced failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_hard_filter_discards_the_effect_when_few_trials_survive():
    """The cost of filtering: with 60 scheduler-off trials left the real +0.04 effect is no longer
    detected and the noise floor is almost triple the irreducible one: adjusting keeps all 600."""
    violations: list[str] = []
    out = strategies(n_off=60, n_on=540)
    with checked(violations, "hard_filter_with_few_survivors_lose"):
        if not (out["S1_filtered"].verdicts[AXIS_UNFROZEN] != "DECISIVE"):
            violations.append("hard_filter_with_few_survivors_lose: a hard filter with few survivors must lose the effect")
    with checked(violations, "hard_filter_with_few_survivors_noisy"):
        if not (out["S1_filtered"].sd_within > 2 * SIGMA):
            violations.append("hard_filter_with_few_survivors_noisy: a hard filter with few survivors must be noisy")
    with checked(violations, "fitting_on_applied_lr_recover_effect"):
        if not (out["S3_effective"].verdicts[AXIS_UNFROZEN] == "DECISIVE"):
            violations.append("fitting_on_applied_lr_recover_effect: fitting on the applied LR must recover the effect")

    if violations:
        raise AssertionError(
            f"Validation def a_hard_filter_discards_the_effect_when_few_trials_survive failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ───────────────────────── 2. the effective LR is what makes the scheduler cohort usable ─────


@pytest.mark.parametrize("kw", [
    pytest.param(dict(n_off=0, n_on=500, on_peaks=VARIED_PEAKS), id="all_scheduler_on_peaks_vary"),
    pytest.param(dict(n_off=150, n_on=350, on_peaks=VARIED_PEAKS), id="mixed_history_peaks_vary"),
])
def test_fitting_on_the_applied_lr_is_necessary_when_the_peak_varies(kw):
    """When the applied peak varies across scheduler-on trials (families, heads, calibration
    eras) that cohort carries real information about the LR response, but only through the
    APPLIED value. Fitted on the sampled one it is noise: the noise floor is several times the
    irreducible one, the optimum is unidentified or off, and null axes get called different."""
    violations: list[str] = []
    out = strategies(**kw)
    _, truth = cell(**kw)
    with checked(violations, "shortfalls_out_s3_effective_truth"):
        if not (shortfalls(out["S3_effective"], truth) == []):
            violations.append("shortfalls_out_s3_effective_truth: " + str(shortfalls(out["S3_effective"], truth)))
    with checked(violations, "adjusting_on_sampled_lr_stay_noisy_when"):
        if not (out["S2_adjusted"].sd_within > 2 * SIGMA):
            violations.append("adjusting_on_sampled_lr_stay_noisy_when: adjusting on the sampled LR must stay noisy when the peak varies")
    with checked(violations, "nominal_lr_adjusting_should_fall_short"):
        if not (shortfalls(out["S2_adjusted"], truth)):
            violations.append("nominal_lr_adjusting_should_fall_short: nominal-LR adjusting should fall short here")

    if violations:
        raise AssertionError(
            f"Validation def fitting_on_the_applied_lr_is_necessary_when_the_peak_varies failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_the_applied_peak_is_recovered_from_the_loss_lr_history_when_never_logged_as_a_param():
    """Trials that logged no `train__lr_sched_peak` get it from the SQL gate's `lr_peak_history`
    column (max of the per-epoch applied LR). The answer must be the one the param gives."""
    violations: list[str] = []
    from_param = strategies(n_off=300, n_on=300)["S3_effective"]
    from_history = strategies(n_off=300, n_on=300, peak_in_param=False)["S3_effective"]
    with checked(violations, "recovering_peak_from_history_keep_every"):
        if not (from_history.n_trials == from_param.n_trials):
            violations.append(f"recovering_peak_from_history_keep_every: recovering the peak from the history must keep every trial, got {from_history.n_trials} "
                f"vs {from_param.n_trials}")
    with checked(violations, "peak_recovered_from_history_give_same_lr"):
        if not (abs(math.log10(from_history.lr_argmax) - math.log10(from_param.lr_argmax)) <= 0.1):
            violations.append("peak_recovered_from_history_give_same_lr: the peak recovered from the history must give the same LR optimum (within 0.1 decade)")

    if violations:
        raise AssertionError(
            f"Validation def the_applied_peak_is_recovered_from_the_loss_lr_history_when_never_logged_as_a_param failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_scheduler_that_pins_one_peak_leaves_learning_rate_unmodelled():
    """The normal sh3/uh1 case: every trial ran at one applied peak, so the sampled learning rate
    has no effect to find. Modelled on the sampled value it would fit noise and `range_resolution`
    would 'narrow' it into a range that feeds checkpoint deletion; modelled on the applied value it
    is correctly reported as not identifiable."""
    violations: list[str] = []
    frames, _ = cell(n_off=0, n_on=400)
    opts = REPORT_OPTS
    rep = Reporter.build(frames, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY, options=opts)
    with checked(violations, "scheduler_pinning_one_peak_leaves_no_lr"):
        if not (AXIS_LR not in rep.prepared.continuous_axes):
            violations.append("scheduler_pinning_one_peak_leaves_no_lr: a scheduler pinning one peak leaves no LR variation to model")
    with checked(violations, "unmodelled_lr_get_no_range_proposal"):
        if not (AXIS_LR not in rep.range_resolution()["axis"].to_list()):
            violations.append("unmodelled_lr_get_no_range_proposal: an unmodelled LR must get no range proposal")
    notes = rep.confounds().filter(pl.col("column") == AXIS_LR)
    with checked(violations, "pinned_lr_reported_once_as_note"):
        if not (notes.height == 1 and notes["handling"][0] == "report"):
            violations.append("pinned_lr_reported_once_as_note: the pinned LR must be reported once as a note")
    with checked(violations, "note_say_lr_not_modelled"):
        if not ("not modelled" in notes["values"][0][0]):
            violations.append("note_say_lr_not_modelled: the note must say the LR is not modelled")

    naive = Reporter.build(frames, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY,
                           options=dataclasses.replace(opts, effective_lr=False))
    with checked(violations, "hazard_this_guards_against"):
        if not (AXIS_LR in naive.prepared.continuous_axes):
            violations.append("hazard_this_guards_against: the hazard this guards against")

    if violations:
        raise AssertionError(
            f"Validation def a_scheduler_that_pins_one_peak_leaves_learning_rate_unmodelled failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ───────────────────────── 3. when adjusting is not safe, fall back to the filter ────────────


def test_auto_filters_a_condition_that_changes_what_an_axis_does():
    """The real effect of unfrozen_layers flips sign under the scheduler: pooling averages it away
    (FLAT or UNDERSWEPT), which is wrong for both regimes. The adjusted Reporter's own
    interaction test sees it; `auto` then filters that condition and nothing else."""
    violations: list[str] = []
    kw = dict(n_off=300, n_on=300, on_unfrozen_effects={9: -0.08})
    frames, _ = cell(**kw)
    opts = dataclasses.replace(REPORT_OPTS, cohort=CohortPolicy(AUTO, keep=KEEP_OFF))
    rep, decision = build_with_policy(frames, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY, options=opts)
    with checked(violations, "auto_filter_condition_that_changes_what"):
        if not (decision.strategy == "filter" and decision.filtered == ("lr_sched",)):
            violations.append(f"auto_filter_condition_that_changes_what: auto must filter a condition that changes what an axis does, got {decision!r}")
    with checked(violations, "interacting_axis_named"):
        if not (AXIS_UNFROZEN in decision.interacting["lr_sched"]):
            violations.append(f"interacting_axis_named: the interacting axis must be named, got {decision.interacting!r}")
    with checked(violations, "only_kept_level_trials_may_remain"):
        if not (rep.prepared.n == kw["n_off"]):
            violations.append(f"only_kept_level_trials_may_remain: only the kept level's trials may remain, got {rep.prepared.n}")
    levels = rep.axis_levels().filter(pl.col("axis") == AXIS_UNFROZEN)
    with checked(violations, "effect_found_after_filtering"):
        if not (levels["axis_verdict"][0] == "DECISIVE"):
            violations.append("effect_found_after_filtering: the effect must be found after filtering")

    adjusted = strategies(**kw)["S3_effective"]
    with checked(violations, "adjusting_alone_misses_hence_fallback"):
        if not (adjusted.verdicts[AXIS_UNFROZEN] != "DECISIVE"):
            violations.append("adjusting_alone_misses_hence_fallback: adjusting alone misses it, hence the fallback")

    if violations:
        raise AssertionError(
            f"Validation def auto_filters_a_condition_that_changes_what_an_axis_does failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_auto_keeps_every_trial_when_nothing_interacts_with_the_condition():
    violations: list[str] = []
    frames, _ = cell(n_off=300, n_on=300)
    opts = dataclasses.replace(REPORT_OPTS, cohort=CohortPolicy(AUTO))
    rep, decision = build_with_policy(frames, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY, options=opts)
    with checked(violations, "auto_adjust_when_nothing_interacts_with"):
        if not (decision.strategy == "adjust" and decision.filtered == ()):
            violations.append(f"auto_adjust_when_nothing_interacts_with: auto must adjust when nothing interacts with the condition, got {decision!r}")
    with checked(violations, "adjusting_keep_every_trial"):
        if not (rep.prepared.n == 600):
            violations.append(f"adjusting_keep_every_trial: adjusting must keep every trial, got {rep.prepared.n}")
    row = rep.confounds().filter(pl.col("column") == "lr_sched")
    with checked(violations, "condition_reported_as_adjusted_non"):
        if not (row["kind"][0] == "regime" and row["handling"][0] == "adjust" and not row["homogeneous"][0]):
            violations.append("condition_reported_as_adjusted_non: the condition must be reported as an adjusted, non-homogeneous regime")

    if violations:
        raise AssertionError(
            f"Validation def auto_keeps_every_trial_when_nothing_interacts_with_the_condition failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ───────────────────────── 4. the audit ─────────────────────────


def test_cohort_audit_counts_each_combination_of_run_conditions():
    violations: list[str] = []
    frames, _ = cell(n_off=300, n_on=100)
    audit = cohort_audit(frames, REGIME_STAGE, REGIME_CORPUS, REGIME_FAMILY)
    counts = dict(zip(audit["lr_sched"].to_list(), audit["n_trials"].to_list()))
    with checked(violations, "each_combination_run_conditions_counted"):
        if not (counts == {"off": 300, "on": 100}):
            violations.append(f"each_combination_run_conditions_counted: each combination of run conditions must be counted, got {counts!r}")
    with checked(violations, "shares_sum_1"):
        if not (np.isclose(audit["share"].sum(), 1.0)):
            violations.append("shares_sum_1: the shares must sum to 1")
    with checked(violations, "audit_sorted_largest_cohort_first"):
        if not (audit["n_trials"].to_list() == sorted(audit["n_trials"].to_list(), reverse=True)):
            violations.append("audit_sorted_largest_cohort_first: the audit must be sorted largest cohort first")

    if violations:
        raise AssertionError(
            f"Validation def cohort_audit_counts_each_combination_of_run_conditions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
