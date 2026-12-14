"""Two-level paired bootstrap of macro-F1 (src/evaluation/model_bootstrap.py, thesis 5.6 / MQ3)."""

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.evaluation.model_bootstrap import (
    _macro_f1_weighted,
    bootstrap_macro_f1,
    compare_macro_f1,
    family_all_pairs,
    family_table8,
    noninferiority_byt5,
)
from src.evaluation.model_predictions import MisalignedPredictionsError, MissingCopiesError
from src.evaluation.model_significance import mcnemar_test
from src.evaluation.stats_utils import boot_weights, holm_correct
from tests.conftest import checked
from tests.src.evaluation.conftest import (
    BOOTSTRAP_N_CLASSES,
    bootstrap_copies,
    bootstrap_labels,
    bootstrap_predict,
)


def _queue_copy(rng, y, acc):
    """One copy's predictions on a binary queue head at roughly `acc` accuracy."""
    return {"queue": {"y_true": y, "y_pred": np.where(rng.random(y.size) < acc, y, 1 - y),
                      "row_id": np.arange(y.size)}}


def test_weighted_macro_f1_matches_sklearn_on_the_full_split_and_on_a_resample():
    violations: list[str] = []
    y = bootstrap_labels()
    pred = bootstrap_predict(y, 0.7, 1)
    onehot = np.eye(BOOTSTRAP_N_CLASSES)[y]
    full = _macro_f1_weighted(np.ones((1, len(y))), onehot, pred, BOOTSTRAP_N_CLASSES)[0]
    with checked(violations, "weighted_macro_f1_with_unit_weights"):
        if not (full == pytest.approx(f1_score(y, pred, average="macro", zero_division=0))):
            violations.append(f"weighted_macro_f1_with_unit_weights: weighted macro-F1 with unit weights must equal sklearn's, got {full}")
    w = boot_weights(np.random.default_rng(3), 1, len(y))[0]
    rows = np.repeat(np.arange(len(y)), w.astype(int))
    resampled = _macro_f1_weighted(w[None, :], onehot, pred, BOOTSTRAP_N_CLASSES)[0]
    with checked(violations, "weighted_macro_f1_on_resample_equal"):
        if not (resampled == pytest.approx(f1_score(y[rows], pred[rows], average="macro", zero_division=0))):
            violations.append(f"weighted_macro_f1_on_resample_equal: weighted macro-F1 on a resample must equal sklearn on the resampled rows, got {resampled}")

    if violations:
        raise AssertionError(
            f"Validation def weighted_macro_f1_matches_sklearn_on_the_full_split_and_on_a_resample failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_identical_models_give_an_interval_around_zero_and_are_non_inferior():
    violations: list[str] = []
    y = bootstrap_labels()
    pred = bootstrap_predict(y, 0.7, 1)
    res = bootstrap_macro_f1(y, [pred], [pred.copy()], n_boot=500, seed=0)
    with checked(violations, "identical_models_give_zero_difference"):
        if not (res["diff"] == 0.0 and res["ci_low"] == 0.0 and res["ci_high"] == 0.0):
            violations.append(f"identical_models_give_zero_difference: identical models must give a zero difference and interval, got {res!r}")
    with checked(violations, "identical_models_non_inferior"):
        if not (res["noninferior"] and res["p_noninf"] < 0.01):
            violations.append(f"identical_models_non_inferior: identical models must be non-inferior, got {res!r}")

    if violations:
        raise AssertionError(
            f"Validation def identical_models_give_an_interval_around_zero_and_are_non_inferior failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_clearly_worse_model_is_not_non_inferior():
    violations: list[str] = []
    y = bootstrap_labels()
    good, bad = bootstrap_predict(y, 0.8, 1), bootstrap_predict(y, 0.55, 2)
    res = bootstrap_macro_f1(y, [bad], [good], n_boot=1000, seed=0)
    with checked(violations, "clearly_worse_model_have_negative"):
        if not (res["diff"] < -0.1 and res["ci_high"] < 0):
            violations.append(f"clearly_worse_model_have_negative: a clearly worse model must have a negative interval, got {res!r}")
    with checked(violations, "clearly_worse_model_not_non_inferior"):
        if not (not res["noninferior"] and res["p_noninf"] > 0.5):
            violations.append(f"clearly_worse_model_not_non_inferior: a clearly worse model must not be non-inferior, got {res!r}")
    with checked(violations, "difference_significant"):
        if not (res["p_two_sided"] < 0.01):
            violations.append(f"difference_significant: the difference must be significant, got p={res['p_two_sided']}")

    if violations:
        raise AssertionError(
            f"Validation def a_clearly_worse_model_is_not_non_inferior failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_upper_one_sided_mirrors_the_lower_bound_and_marks_a_shown_miss():
    violations: list[str] = []
    y = bootstrap_labels()
    good, bad = bootstrap_predict(y, 0.8, 1), bootstrap_predict(y, 0.55, 2)
    worse = bootstrap_macro_f1(y, [bad], [good], n_boot=1000, seed=0)
    mirror = bootstrap_macro_f1(y, [good], [bad], n_boot=1000, seed=0)
    with checked(violations, "upper_bound_inside_the_two_sided_interval"):
        if not (worse["lower_one_sided"] <= worse["upper_one_sided"] <= worse["ci_high"]):
            violations.append(f"upper_bound_inside_the_two_sided_interval: need lower <= upper <= ci_high, got {worse!r}")
    with checked(violations, "upper_bound_mirrors_swapped_lower_bound"):
        # same rounds with A and B swapped negate every difference, so the bounds swap sign
        if not (worse["upper_one_sided"] == pytest.approx(-mirror["lower_one_sided"])):
            violations.append(
                f"upper_bound_mirrors_swapped_lower_bound: upper {worse['upper_one_sided']} != "
                f"-lower of the swapped pair {-mirror['lower_one_sided']}"
            )
    with checked(violations, "clearly_worse_model_shown_to_miss"):
        if not (worse["upper_one_sided"] < -worse["margin"]):
            violations.append(f"clearly_worse_model_shown_to_miss: upper bound must lie below -margin, got {worse!r}")

    if violations:
        raise AssertionError(
            f"Validation def upper_one_sided_mirrors_the_lower_bound_and_marks_a_shown_miss failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_seed_copies_widen_the_interval():
    violations: list[str] = []
    y = bootstrap_labels()
    b = [bootstrap_predict(y, 0.7, 100)]
    single = bootstrap_macro_f1(y, [bootstrap_predict(y, 0.7, 1)], b, n_boot=2000, seed=0)
    spread = bootstrap_macro_f1(
        y, [bootstrap_predict(y, acc, s) for acc, s in ((0.62, 1), (0.70, 2), (0.78, 3))], b, n_boot=2000, seed=0
    )
    with checked(violations, "seed_copies_widen_interval"):
        if not ((spread["ci_high"] - spread["ci_low"]) > (single["ci_high"] - single["ci_low"])):
            violations.append("seed_copies_widen_interval: seed copies must widen the interval")
    with checked(violations, "copy_counts_recorded"):
        if not (spread["n_copies_a"] == 3 and spread["n_copies_b"] == 1):
            violations.append(f"copy_counts_recorded: the copy counts must be recorded, got {spread['n_copies_a']} / {spread['n_copies_b']}")

    if violations:
        raise AssertionError(
            f"Validation def seed_copies_widen_the_interval failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_fixed_seed_is_deterministic():
    y = bootstrap_labels()
    a, b = [bootstrap_predict(y, 0.7, 1), bootstrap_predict(y, 0.72, 2)], [bootstrap_predict(y, 0.71, 3)]
    assert bootstrap_macro_f1(y, a, b, n_boot=700, seed=5) == bootstrap_macro_f1(y, a, b, n_boot=700, seed=5), (
        "a fixed seed must make the bootstrap deterministic"
    )


def test_length_mismatch_raises():
    y = bootstrap_labels()
    with pytest.raises(MisalignedPredictionsError):
        bootstrap_macro_f1(y, [y[:-1]], [y], n_boot=10)


def test_noninferiority_picks_the_better_subword_encoder():
    violations: list[str] = []
    y = bootstrap_labels()
    df = noninferiority_byt5(bootstrap_copies(y), "multi_lang", ["queue"], n_boot=500, seed=0)
    with checked(violations, "one_comparison_row"):
        if not (df.height == 1):
            violations.append(f"one_comparison_row: one comparison row is expected, got {df.height}")
    row = df.row(0, named=True)
    with checked(violations, "better_subword_encoder_picked"):
        if not (row["subword"] == "xlmr" and row["arch"] == "shared"):
            violations.append(f"better_subword_encoder_picked: the better subword encoder must be picked, got {row!r}")
    with checked(violations, "result_carry_holm_corrected_columns"):
        if not ({"p_holm", "noninferior_holm", "lower_one_sided"} <= set(df.columns)):
            violations.append(f"result_carry_holm_corrected_columns: the result must carry the Holm-corrected columns, got {df.columns}")

    if violations:
        raise AssertionError(
            f"Validation def noninferiority_picks_the_better_subword_encoder failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_pairwise_comparison_covers_every_design_pair_with_holm():
    violations: list[str] = []
    y = bootstrap_labels()
    df = compare_macro_f1(bootstrap_copies(y), "multi_lang", n_boot=200, seed=0)
    # 4 designs -> 6 pairs, one head
    with checked(violations, "4_designs_give_6_pairs_for_one_head"):
        if not (df.height == 6):
            violations.append(f"4_designs_give_6_pairs_for_one_head: 4 designs give 6 pairs for one head, got {df.height}")
    with checked(violations, "holm_correction_can_only_raise_values"):
        if not (df["p_holm"].min() >= df["p_two_sided"].min()):
            violations.append("holm_correction_can_only_raise_values: Holm correction can only raise p-values")

    if violations:
        raise AssertionError(
            f"Validation def pairwise_comparison_covers_every_design_pair_with_holm failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_paired_bootstrap_pairs_copy_i_of_a_with_copy_i_of_b():
    """Two copies that differ a lot from each other, each scored identically two ways: paired,
    every round compares a copy with itself, so the interval is exactly zero; unpaired, the
    spread between the copies widens it. Unequal copy counts cannot be paired."""
    violations: list[str] = []
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 3, size=300)
    good = np.where(rng.random(300) < 0.9, y_true, (y_true + 1) % 3)
    poor = np.where(rng.random(300) < 0.5, y_true, (y_true + 1) % 3)
    copies = [good, poor]
    with checked(violations, "paired_interval_is_zero"):
        res = bootstrap_macro_f1(y_true, copies, copies, n_boot=500, paired=True)
        if (res["ci_low"], res["ci_high"], res["diff"]) != (0.0, 0.0, 0.0):
            violations.append(f"paired_interval_is_zero: got {res['ci_low']}, {res['ci_high']}")
    with checked(violations, "unpaired_interval_holds_copy_spread"):
        res = bootstrap_macro_f1(y_true, copies, copies, n_boot=500)
        if res["ci_high"] - res["ci_low"] < 0.2:
            violations.append(
                "unpaired_interval_holds_copy_spread: independent draws of two very different "
                f"copies must give a wide interval, got [{res['ci_low']}, {res['ci_high']}]"
            )
    with checked(violations, "unequal_counts_rejected"):
        with pytest.raises(ValueError):
            bootstrap_macro_f1(y_true, copies, [good], n_boot=10, paired=True)
    if violations:
        raise AssertionError(
            f"Validation def paired_bootstrap failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_bootstrap_accuracy_reads_the_same_rounds_as_macro_f1():
    """accuracy=True adds the accuracy difference from the same rounds: every macro-F1 key is
    unchanged, acc_diff is the plain difference of the copies' mean accuracies, the interval is
    ordered, and compare_macro_f1 threads the flag through without moving its macro-F1 columns."""
    violations: list[str] = []
    rng = np.random.default_rng(4)
    y = rng.integers(0, 3, size=300)
    preds_a = [np.where(rng.random(300) < acc, y, (y + 1) % 3) for acc in (0.8, 0.7, 0.75)]
    preds_b = [np.where(rng.random(300) < 0.6, y, (y + 2) % 3)]
    plain = bootstrap_macro_f1(y, preds_a, preds_b, n_boot=300, seed=7)
    with_acc = bootstrap_macro_f1(y, preds_a, preds_b, n_boot=300, seed=7, accuracy=True)
    with checked(violations, "macro_f1_keys_unchanged"):
        changed = [k for k in plain if plain[k] != with_acc[k]]
        if changed:
            violations.append(f"macro_f1_keys_unchanged: accuracy=True moved {changed}")
    with checked(violations, "only_accuracy_keys_added"):
        added = sorted(set(with_acc) - set(plain))
        if not added or any(not k.startswith("acc_") for k in added):
            violations.append(f"only_accuracy_keys_added: got {added}")
    with checked(violations, "acc_diff_is_difference_of_mean_accuracies"):
        want = np.mean([np.mean(p == y) for p in preds_a]) - np.mean([np.mean(p == y) for p in preds_b])
        if with_acc["acc_diff"] != pytest.approx(want):
            violations.append(f"acc_diff_is_difference_of_mean_accuracies: {with_acc['acc_diff']} != {want}")
    with checked(violations, "interval_is_ordered"):
        if not with_acc["acc_ci_low"] <= with_acc["acc_ci_high"]:
            violations.append(
                f"interval_is_ordered: [{with_acc['acc_ci_low']}, {with_acc['acc_ci_high']}]")
    with checked(violations, "compare_macro_f1_threads_accuracy"):
        copies = {("shared", "xlmr"): [_queue_copy(rng, y % 2, 0.8) for _ in range(2)],
                  ("tfidf", "tfidf"): [_queue_copy(rng, y % 2, 0.7)]}
        base = compare_macro_f1(copies, "multi_lang", ["queue"], n_boot=200)
        extra = compare_macro_f1(copies, "multi_lang", ["queue"], n_boot=200, accuracy=True)
        if not base.equals(extra.select(base.columns)) or "acc_diff" not in extra.columns:
            violations.append("compare_macro_f1_threads_accuracy: macro-F1 columns moved or no acc_diff")
        if "acc_diff" in base.columns:
            violations.append("compare_macro_f1_threads_accuracy: the default must not add acc_diff")
    if violations:
        raise AssertionError(
            f"Validation def bootstrap_accuracy failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_declared_holm_family_fixes_the_correction_to_its_pairs():
    """A declared family compares only its pairs, oriented as declared, and Holm-corrects over
    them alone, so a design joining the store does not move its p-values; a declared design
    without copies raises; family_table8 picks the shared encoder with the higher mean macro-F1;
    family_all_pairs of every design equals the undeclared default."""
    violations: list[str] = []
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, size=300)
    copies = {
        ("tfidf", "tfidf"): [_queue_copy(rng, y, 0.85)],
        ("shared", "xlmr"): [_queue_copy(rng, y, 0.80) for _ in range(2)],
        ("shared", "mbert"): [_queue_copy(rng, y, 0.70) for _ in range(2)],
        ("independent", "xlmr"): [_queue_copy(rng, y, 0.78)],
    }
    kwargs = {"n_boot": 200, "seed": 0}
    declared = family_table8(copies, ["queue"])
    with checked(violations, "table8_pairs"):
        want = [(("shared", "xlmr"), ("independent", "xlmr")), (("shared", "xlmr"), ("tfidf", "tfidf"))]
        if declared != want:
            violations.append(f"table8_pairs: expected {want}, got {declared}")
    small = compare_macro_f1(copies, "multi_lang", ["queue"], family=declared, **kwargs)
    with checked(violations, "only_declared_pairs_oriented"):
        got = list(zip(small["design_a"].to_list(), small["design_b"].to_list()))
        if got != [("shared/xlmr", "independent/xlmr"), ("shared/xlmr", "tfidf/tfidf")]:
            violations.append(f"only_declared_pairs_oriented: got {got}")
    with checked(violations, "holm_over_declared_pairs_only"):
        if small["p_holm"].to_list() != holm_correct(small["p_two_sided"].to_list()):
            violations.append("holm_over_declared_pairs_only: Holm must run over the two pairs")
    with checked(violations, "joining_design_leaves_declared_p"):
        grown = {**copies, ("independent", "mbert"): [_queue_copy(rng, y, 0.6)]}
        again = compare_macro_f1(grown, "multi_lang", ["queue"], family=declared, **kwargs)
        if again["p_holm"].to_list() != small["p_holm"].to_list():
            violations.append("joining_design_leaves_declared_p: a new design moved the declared p")
    with checked(violations, "declared_design_missing_raises"):
        with pytest.raises(MissingCopiesError):
            compare_macro_f1(copies, "multi_lang", ["queue"],
                             family=[(("shared", "byt5"), ("tfidf", "tfidf"))], **kwargs)
    with checked(violations, "all_pairs_equals_default"):
        full = compare_macro_f1(copies, "multi_lang", ["queue"], **kwargs)
        explicit = compare_macro_f1(copies, "multi_lang", ["queue"],
                                    family=family_all_pairs(list(copies)), **kwargs)
        if full["p_holm"].to_list() != explicit["p_holm"].to_list():
            violations.append("all_pairs_equals_default: family_all_pairs must equal the default")
    if violations:
        raise AssertionError(
            f"Validation def declared_holm_family failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_bootstrap_p_is_never_zero_and_mcnemar_ties_give_one():
    """The bootstrap p counts the observed difference as one of the rounds ((k + 1) / (B + 1)),
    so it is never 0 even when no round crosses zero; McNemar's chi-square with n12 == n21
    above the exact range gives p = 1 (the continuity correction is floored at 0)."""
    violations: list[str] = []
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, size=400)
    perfect, poor = y.copy(), np.where(rng.random(400) < 0.4, y, (y + 1) % 3)
    with checked(violations, "p_floor"):
        res = bootstrap_macro_f1(y, [perfect], [poor], n_boot=99)
        if res["p_two_sided"] != pytest.approx(2 / 100):
            violations.append(f"p_floor: expected 2 * 1 / 100, got {res['p_two_sided']}")
    with checked(violations, "mcnemar_tie_is_one"):
        # 30 tickets only a is right on, 30 only b: 60 discordant, chi-square path
        y2 = np.zeros(100, dtype=int)
        a = np.r_[np.zeros(30), np.ones(30), np.zeros(40)].astype(int)
        b = np.r_[np.ones(30), np.zeros(30), np.zeros(40)].astype(int)
        res = mcnemar_test(y2, a, b)
        if res["exact"] or res["p_value"] != 1.0 or res["statistic"] != 0.0:
            violations.append(f"mcnemar_tie_is_one: got {res}")
    if violations:
        raise AssertionError(
            f"Validation def bootstrap_p_floor failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
