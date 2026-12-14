"""Planned-contrast probe (src/evaluation/hpo_probe.py): verdicts on few-trial arms."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from src.evaluation.hpo_probe import (
    ADOPT,
    EQUIVALENT,
    MIXED,
    NOT_SHOWN,
    WORSE,
    ProbeSpec,
    probe,
    trial_table,
)
from src.evaluation.stats_utils import smm_quantile
from src.schema.hpo_report import TrialFrames
from tests.conftest import checked

REF = {"model__train_layers": "3", "model__lr": "5e-05"}


def _frames(trials: list[dict]) -> TrialFrames:
    """trials: dicts with 'y', optional 'cost', optional 'stage'/'head', rest = params."""
    runs, metrics, params = [], [], []
    for i, t in enumerate(trials):
        rid = f"r{i}"
        runs.append({"run_id": rid, "stage": t.get("stage", "sh3"), "head": t.get("head", "all")})
        metrics.append({"run_id": rid, "metric": "f1__global__all__m", "value": t["y"]})
        if "cost" in t:
            metrics.append({"run_id": rid, "metric": "elapsed_seconds", "value": t["cost"]})
        for k, v in t.items():
            if k not in ("y", "cost", "stage", "head"):
                params.append({"run_id": rid, "param": k, "value": str(v)})
    return TrialFrames(pl.DataFrame(runs), pl.DataFrame(metrics), pl.DataFrame(params))


def _cell(L: str, lr: str, ys: list[float], **extra) -> list[dict]:
    return [{"model__train_layers": L, "model__lr": lr, "y": y, **extra} for y in ys]


def _row(df: pl.DataFrame, arm: str) -> dict:
    return df.filter(pl.col("arm") == arm).row(0, named=True)


def test_clear_gain_beyond_margin_is_adopted():
    violations: list[str] = []
    f = _frames(_cell("3", "5e-05", [0.60, 0.61, 0.605]) + _cell("6", "5e-05", [0.65, 0.655, 0.66]))
    out = probe(f, ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}}))
    r = _row(out, "L6")
    with checked(violations, "gain_clearly_beyond_margin_adopted"):
        if not (r["verdict"] == ADOPT):
            violations.append(f"gain_clearly_beyond_margin_adopted: a gain clearly beyond the margin must be adopted, got {r['verdict']!r}")
    with checked(violations, "reported_difference_planted_0_05"):
        if not (r["diff"] == pytest.approx(0.05, abs=1e-3)):
            violations.append(f"reported_difference_planted_0_05: the reported difference must be the planted 0.05, got {r['diff']}")

    if violations:
        raise AssertionError(
            f"Validation def clear_gain_beyond_margin_is_adopted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_gain_inside_the_noise_is_not_shown():
    violations: list[str] = []
    f = _frames(_cell("3", "5e-05", [0.62, 0.65, 0.636]) + _cell("6", "5e-05", [0.648, 0.651, 0.616]))
    r = _row(probe(f, ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}})), "L6")
    with checked(violations, "gain_inside_noise_not_shown"):
        if not (r["verdict"] in (NOT_SHOWN, EQUIVALENT)):
            violations.append(f"gain_inside_noise_not_shown: a gain inside the noise must not be shown, got {r['verdict']!r}")
    with checked(violations, "gain_inside_noise_never_adopted"):
        if not (r["verdict"] != ADOPT):
            violations.append("gain_inside_noise_never_adopted: a gain inside the noise must never be adopted")

    if violations:
        raise AssertionError(
            f"Validation def gain_inside_the_noise_is_not_shown failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tight_tie_is_equivalent_so_the_cheaper_arm_can_stay():
    f = _frames(_cell("3", "5e-05", [0.636, 0.637, 0.635, 0.636]) + _cell("6", "5e-05", [0.637, 0.636, 0.638, 0.637]))
    r = _row(probe(f, ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}})), "L6")
    assert r["verdict"] == EQUIVALENT, (
        f"a tight tie must be EQUIVALENT so the cheaper arm can stay, got {r['verdict']!r}"
    )


def test_clearly_worse_arm():
    f = _frames(_cell("3", "5e-05", [0.63, 0.635, 0.64]) + _cell("2", "5e-05", [0.59, 0.585, 0.595]))
    r = _row(probe(f, ProbeSpec(reference=REF, arms={"L2": {"model__train_layers": "2"}})), "L2")
    assert r["verdict"] == WORSE, f"a clearly worse arm must be WORSE, got {r['verdict']!r}"


def test_single_trial_arm_gets_no_interval_and_keeps_the_reference():
    violations: list[str] = []
    f = _frames(_cell("3", "5e-05", [0.60, 0.61, 0.605]) + _cell("6", "5e-05", [0.70]))
    r = _row(probe(f, ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}})), "L6")
    with checked(violations, "single_trial_arm_cannot_judged_keep"):
        if not (r["verdict"] == NOT_SHOWN):
            violations.append(f"single_trial_arm_cannot_judged_keep: a single-trial arm cannot be judged and must keep the reference, got {r['verdict']!r}")
    with checked(violations, "single_trial_arm_gets_no_interval"):
        if not (r["ci_lo"] is None and r["n"] == 1):
            violations.append(f"single_trial_arm_gets_no_interval: a single-trial arm gets no interval, got ci_lo={r['ci_lo']!r}, n={r['n']}")

    if violations:
        raise AssertionError(
            f"Validation def single_trial_arm_gets_no_interval_and_keeps_the_reference failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unnamed_regime_difference_is_refused_not_pooled():
    violations: list[str] = []
    ref = _cell("3", "5e-05", [0.60, 0.61, 0.605], **{"train__n_epochs_max": "10"})
    arm = _cell("6", "5e-05", [0.65, 0.655, 0.66], **{"train__n_epochs_max": "6"})
    r = _row(probe(_frames(ref + arm), ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}})), "L6")
    with checked(violations, "unnamed_regime_difference_refused_not"):
        if not (r["verdict"] == MIXED):
            violations.append(f"unnamed_regime_difference_refused_not: an unnamed regime difference must be refused, not pooled, got {r['verdict']!r}")
    with checked(violations, "refusal_name_differing_param"):
        if not ("train__n_epochs_max" in r["note"]):
            violations.append(f"refusal_name_differing_param: the refusal must name the differing param, got {r['note']!r}")

    if violations:
        raise AssertionError(
            f"Validation def unnamed_regime_difference_is_refused_not_pooled failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_data_seed_mix_is_refused_until_pinned():
    violations: list[str] = []
    ref = _cell("3", "5e-05", [0.63, 0.64]) + _cell("3", "5e-05", [0.59, 0.60], train__data_seed="20261015")
    arm = _cell("6", "5e-05", [0.65, 0.655], train__data_seed="20261015")
    spec = ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}})
    with checked(violations, "data_seed_mix_refused_until_seed_pinned"):
        if not (_row(probe(_frames(ref + arm), spec), "L6")["verdict"] == MIXED):
            violations.append("data_seed_mix_refused_until_seed_pinned: a data-seed mix must be refused until the seed is pinned")
    pinned = ProbeSpec(reference={**REF, "train__data_seed": "20261015"}, arms=spec.arms)
    r = _row(probe(_frames(ref + arm), pinned), "L6")
    with checked(violations, "with_data_seed_pinned_arms_compared_on"):
        if not (r["verdict"] != MIXED and r["paired_split"] is True and r["ref_n"] == 2):
            violations.append(f"with_data_seed_pinned_arms_compared_on: with the data seed pinned the arms must be compared on a paired split, got {r!r}")

    if violations:
        raise AssertionError(
            f"Validation def data_seed_mix_is_refused_until_pinned failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_allow_differ_accepts_known_structural_differences():
    ref = _cell("3", "5e-05", [0.60, 0.61, 0.605], model__cascade_mode="independent")
    arm = _cell("6", "5e-05", [0.65, 0.655, 0.66])
    spec = ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}}, allow_differ=("model__cascade_mode",))
    assert _row(probe(_frames(ref + arm), spec), "L6")["verdict"] == ADOPT, (
        "allow_differ must accept the named structural difference"
    )


def test_scheduler_rows_match_on_the_applied_peak_not_the_sampled_lr():
    violations: list[str] = []
    sampled = [
        {"model__train_layers": "3", "model__lr": lr, "train__lr_sched": "on", "train__lr_sched_peak": "5e-05", "y": y}
        for lr, y in [("1.2e-05", 0.65), ("3.3e-04", 0.646), ("2.6e-05", 0.634)]
    ]
    table = trial_table(_frames(sampled), "f1__global__all__m")
    with checked(violations, "scheduler_rows_matched_on_applied_peak"):
        if not (set(table["model__lr"].to_list()) == {"5e-05"}):
            violations.append("scheduler_rows_matched_on_applied_peak: scheduler rows must be matched on the applied peak, got "
                f"{set(table['model__lr'].to_list())}")
    r = probe(_frames(sampled), ProbeSpec(reference=REF, arms={"same": {}}))
    with checked(violations, "every_reference_trial_at_that_peak_count"):
        if not (r.row(0, named=True)["ref_n"] == 3):
            violations.append(f"every_reference_trial_at_that_peak_count: every reference trial at that peak must count, got {r.row(0, named=True)['ref_n']}")

    if violations:
        raise AssertionError(
            f"Validation def scheduler_rows_match_on_the_applied_peak_not_the_sampled_lr failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_peak_arm_is_not_refused_for_the_peak_param_it_changes():
    def rows(peak, ys):
        return [
            {"model__train_layers": "3", "model__lr": peak, "train__lr_sched": "on", "train__lr_sched_peak": peak, "y": y}
            for y in ys
        ]

    f = _frames(rows("5e-05", [0.63, 0.635, 0.64]) + rows("2e-05", [0.57, 0.575, 0.58]))
    r = _row(probe(f, ProbeSpec(reference=REF, arms={"2e-5": {"model__lr": "2e-05"}})), "2e-5")
    assert r["verdict"] == WORSE, f"a clearly worse arm must be WORSE, got {r['verdict']!r}"


def test_cost_ratio_and_n_needed():
    violations: list[str] = []
    ref = [{**t, "cost": 100.0} for t in _cell("3", "5e-05", [0.62, 0.64, 0.63])]
    arm = [{**t, "cost": 130.0} for t in _cell("6", "5e-05", [0.63, 0.65, 0.64])]
    f = _frames(ref + arm)
    r = _row(probe(f, ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}})), "L6")
    with checked(violations, "cost_ratio_arm_reference_time"):
        if not (r["cost_ratio"] == pytest.approx(1.3)):
            violations.append(f"cost_ratio_arm_reference_time: the cost ratio must be arm/reference time, got {r['cost_ratio']}")
    with checked(violations, "trials_still_needed_at_least_2"):
        if not (r["n_needed"] >= 2):
            violations.append(f"trials_still_needed_at_least_2: the trials still needed must be at least 2, got {r['n_needed']}")

    if violations:
        raise AssertionError(
            f"Validation def cost_ratio_and_n_needed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_specialist_vs_shared_by_stage_and_head():
    shared = [{"stage": "sh3", "head": "all", "model__train_layers": "3", "y": y} for y in (0.82, 0.818, 0.82)]
    spec_rows = [{"stage": "uh1", "head": "type", "model__train_layers": "3", "y": y} for y in (0.797, 0.80, 0.795)]
    out = probe(
        _frames(shared + spec_rows),
        ProbeSpec(
            reference={"stage": "sh3", "head": "all", "model__train_layers": "3"},
            arms={"specialist_type": {"stage": "uh1", "head": "type"}},
        ),
    )
    assert _row(out, "specialist_type")["verdict"] == WORSE, (
        "the worse specialist must be WORSE against the shared model"
    )


def test_soft_detach_marker_is_ignored_unless_a_row_runs_a_soft_cascade():
    violations: list[str] = []
    old = _cell("3", "5e-05", [0.40, 0.41, 0.405], model__cascade_mode="independent")
    new = [{**t, "ens__soft_detach": "true"} for t in _cell("3", "3e-05", [0.44, 0.445, 0.45], model__cascade_mode="independent")]
    spec = ProbeSpec(reference=REF, arms={"3e-5": {"model__lr": "3e-05"}})
    with checked(violations, "soft_detach_marker_ignored_when_no_row"):
        if not (_row(probe(_frames(old + new), spec), "3e-5")["verdict"] == ADOPT):
            violations.append("soft_detach_marker_ignored_when_no_row: the soft-detach marker must be ignored when no row runs a soft cascade")
    soft_old = [{**t, "model__cascade_mode": "soft"} for t in old]
    soft_new = [{**t, "model__cascade_mode": "soft"} for t in new]
    with checked(violations, "soft_detach_marker_split_rows_that_run"):
        if not (_row(probe(_frames(soft_old + soft_new), spec), "3e-5")["verdict"] == MIXED):
            violations.append("soft_detach_marker_split_rows_that_run: the soft-detach marker must split rows that run a soft cascade")

    if violations:
        raise AssertionError(
            f"Validation def soft_detach_marker_is_ignored_unless_a_row_runs_a_soft_cascade failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_zero_variance_on_both_sides_is_never_adopted():
    """Two identical values per side give a zero pooled variance, so a zero-width interval: no
    evidence, so the verdict is NOT_SHOWN with a note, even when the difference clears the margin."""
    violations: list[str] = []
    f = _frames(_cell("3", "5e-05", [0.60, 0.60]) + _cell("6", "5e-05", [0.65, 0.65]))
    r = _row(probe(f, ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}})), "L6")
    with checked(violations, "not_adopted"):
        if r["verdict"] != NOT_SHOWN:
            violations.append(f"not_adopted: zero variance must give NOT_SHOWN, got {r['verdict']!r}")
    with checked(violations, "no_interval"):
        if r["ci_lo"] is not None or r["ci_hi"] is not None or "no variance" not in r["note"]:
            violations.append(f"no_interval: expected no interval and a note, got {r['ci_lo']}, {r['ci_hi']}, {r['note']!r}")
    with checked(violations, "difference_still_reported"):
        if r["diff"] != pytest.approx(0.05, abs=1e-9):
            violations.append(f"difference_still_reported: the point difference stays, got {r['diff']}")
    if violations:
        raise AssertionError(
            f"Validation def zero_variance_on_both_sides_is_never_adopted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# Two arms against one reference. The spreads differ on purpose (reference tight, L6 wide), so an
# interval that pooled the variance would differ from one that keeps each pair's own variances.
_FAMILY_REF = [0.628, 0.630, 0.632, 0.629, 0.631]
_FAMILY_ARMS = {"L6": ("6", [0.625, 0.655, 0.685]), "L2": ("2", [0.615, 0.625, 0.635])}


def _family_frames(arm_names) -> tuple[TrialFrames, ProbeSpec]:
    trials = _cell("3", "5e-05", _FAMILY_REF)
    for name in arm_names:
        layers, ys = _FAMILY_ARMS[name]
        trials += _cell(layers, "5e-05", ys)
    spec = ProbeSpec(reference=REF, arms={n: {"model__train_layers": _FAMILY_ARMS[n][0]} for n in arm_names})
    return _frames(trials), spec


def test_single_arm_interval_is_the_welch_interval():
    """With one comparison Dunnett's T3 is the two-sample interval for unequal variances."""
    frames, spec = _family_frames(("L6",))
    r = _row(probe(frames, spec), "L6")
    want = stats.ttest_ind(np.array(_FAMILY_ARMS["L6"][1]), np.array(_FAMILY_REF), equal_var=False).confidence_interval(
        confidence_level=1 - spec.alpha
    )
    got = (r["ci_lo"], r["ci_hi"])
    assert got == (pytest.approx(want.low, abs=1e-12), pytest.approx(want.high, abs=1e-12)), (
        f"a single arm must get scipy's Welch interval ({want.low}, {want.high}), got {got}"
    )


def test_family_interval_is_t3_over_all_arms_against_the_reference():
    """Each arm keeps its own pair's Welch standard error and df; the critical value is the
    studentized maximum modulus quantile for the number of arms in the spec."""
    violations: list[str] = []
    frames, spec = _family_frames(("L6", "L2"))
    out = probe(frames, spec)
    b = np.array(_FAMILY_REF)
    for name in spec.arms:
        a = np.array(_FAMILY_ARMS[name][1])
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        half = smm_quantile(len(spec.arms), df, spec.alpha) * np.sqrt(va + vb)
        diff = float(a.mean() - b.mean())
        r = _row(out, name)
        with checked(violations, f"t3_interval_{name}"):
            if not (r["ci_lo"] == pytest.approx(diff - half, abs=1e-12) and r["ci_hi"] == pytest.approx(diff + half, abs=1e-12)):
                violations.append(f"t3_interval_{name}: expected ({diff - half}, {diff + half}), got ({r['ci_lo']}, {r['ci_hi']})")
        with checked(violations, f"difference_of_means_{name}"):
            if not (r["diff"] == pytest.approx(diff, abs=1e-12)):
                violations.append(f"difference_of_means_{name}: expected {diff}, got {r['diff']}")
    if violations:
        raise AssertionError(
            f"Validation def family_interval_is_t3_over_all_arms_against_the_reference failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_noisy_arm_does_not_borrow_the_spread_of_the_others():
    """The wide arm's interval depends only on its own pair: adding a tight second arm widens it
    by the multiplicity factor alone, and it stays wider than a pooled-variance interval."""
    violations: list[str] = []
    alone = _row(probe(*_family_frames(("L6",))), "L6")
    pooled = stats.ttest_ind(np.array(_FAMILY_ARMS["L6"][1]), np.array(_FAMILY_REF), equal_var=True).confidence_interval(0.95)
    with checked(violations, "wider_than_pooled"):
        if not (alone["ci_hi"] - alone["ci_lo"] > pooled.high - pooled.low):
            violations.append(f"wider_than_pooled: the noisy arm's interval must not shrink to the pooled width {pooled.high - pooled.low}, "
                              f"got {alone['ci_hi'] - alone['ci_lo']}")
    if violations:
        raise AssertionError(
            f"Validation def a_noisy_arm_does_not_borrow_the_spread_of_the_others failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_second_arm_in_the_family_widens_each_interval():
    """The simultaneous coverage costs width: the same arm against the same reference gets a
    wider interval when a second arm shares the family (a larger multiplicity factor)."""
    violations: list[str] = []
    alone = _row(probe(*_family_frames(("L6",))), "L6")
    together = _row(probe(*_family_frames(("L6", "L2"))), "L6")
    width_alone = alone["ci_hi"] - alone["ci_lo"]
    width_together = together["ci_hi"] - together["ci_lo"]
    with checked(violations, "family_widens_interval"):
        if not (width_together > width_alone):
            violations.append(f"family_widens_interval: two-arm width {width_together} must exceed one-arm width {width_alone}")
    with checked(violations, "family_keeps_difference"):
        if not (together["diff"] == pytest.approx(alone["diff"], abs=1e-12)):
            violations.append(f"family_keeps_difference: the point difference must not depend on the family, got {together['diff']} vs {alone['diff']}")
    if violations:
        raise AssertionError(
            f"Validation def a_second_arm_in_the_family_widens_each_interval failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _rule(diff: float, lo: float, hi: float, margin: float) -> str:
    """The verdict rule restated: adopted if diff >= margin and lo > 0; worse if hi < 0;
    equivalent if the interval lies within +-margin; otherwise not shown."""
    if diff >= margin and lo > 0:
        return ADOPT
    if hi < 0:
        return WORSE
    if -margin < lo and hi < margin:
        return EQUIVALENT
    return NOT_SHOWN


def test_verdict_follows_the_rule_on_the_t3_interval():
    """Each arm's verdict is the margin rule applied to its own family interval, across arms that
    land in different verdicts (a clear gain, a clear loss, a tight tie)."""
    violations: list[str] = []
    ref = [0.630, 0.632, 0.634]
    arms = {"gain": ("6", [0.670, 0.672, 0.674]), "loss": ("2", [0.590, 0.592, 0.594]), "tie": ("4", [0.631, 0.633, 0.635])}
    trials = _cell("3", "5e-05", ref)
    for layers, ys in arms.values():
        trials += _cell(layers, "5e-05", ys)
    spec = ProbeSpec(reference=REF, arms={n: {"model__train_layers": v[0]} for n, v in arms.items()})
    out = probe(_frames(trials), spec)
    seen = set()
    for name in arms:
        r = _row(out, name)
        want = _rule(r["diff"], r["ci_lo"], r["ci_hi"], spec.margin)
        seen.add(r["verdict"])
        with checked(violations, f"verdict_rule_{name}"):
            if r["verdict"] != want:
                violations.append(f"verdict_rule_{name}: rule on [{r['ci_lo']}, {r['ci_hi']}] diff {r['diff']} gives {want}, got {r['verdict']}")
    with checked(violations, "rule_exercised_on_three_verdicts"):
        if seen != {ADOPT, WORSE, EQUIVALENT}:
            violations.append(f"rule_exercised_on_three_verdicts: the planted arms must reach ADOPT, WORSE and EQUIVALENT, got {sorted(seen)}")
    if violations:
        raise AssertionError(
            f"Validation def verdict_follows_the_rule_on_the_t3_interval failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_mixed_and_single_trial_arms_stay_out_of_the_family():
    """An arm that cannot be judged (one trial) does not enter the family: the judgeable arm's
    interval equals its interval when probed alone."""
    frames_alone, spec_alone = _family_frames(("L6",))
    alone = _row(probe(frames_alone, spec_alone), "L6")
    trials = _cell("3", "5e-05", _FAMILY_REF) + _cell("6", "5e-05", _FAMILY_ARMS["L6"][1]) + _cell("2", "5e-05", [0.70])
    spec = ProbeSpec(reference=REF, arms={"L6": {"model__train_layers": "6"}, "L2": {"model__train_layers": "2"}})
    with_single = _row(probe(_frames(trials), spec), "L6")
    got, want = (with_single["ci_lo"], with_single["ci_hi"]), (alone["ci_lo"], alone["ci_hi"])
    assert got == (pytest.approx(want[0], abs=1e-12), pytest.approx(want[1], abs=1e-12)), (
        f"a single-trial arm must not enter the family: expected {want}, got {got}"
    )
