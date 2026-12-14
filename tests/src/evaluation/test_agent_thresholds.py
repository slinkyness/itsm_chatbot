"""agent_thresholds.py: the threshold trade-off of Figure E1 on a synthetic es_probs file (the
development/hold-out split, the accepted rule, macro precision, the knee)."""

import json
import math
from pathlib import Path

import pytest
from scipy.stats import entropy as scipy_entropy
from sklearn.metrics import precision_score

from src.evaluation import agent_thresholds as tt
from src.schema.agent_eval import KPI_HEADS
from tests.conftest import checked

# es_probs (the synthetic probabilities file) comes from tests/src/evaluation/conftest.py.


def test_load_dev_rows_file_drops_the_holdout(es_probs: Path):
    violations: list[str] = []
    all_ids = sorted(
        json.loads(line)["scenario_id"]
        for line in es_probs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    holdout_ids = set(all_ids[1::2])

    with checked(violations, "dev_is_every_second_sorted_row_from_the_first"):
        dev_ids = [r["scenario_id"] for r in tt.load_dev_rows_file(es_probs)]
        if dev_ids != all_ids[0::2]:
            violations.append(
                "dev_is_every_second_sorted_row_from_the_first: the development half must be the "
                f"sorted rows 0, 2, 4, ..., got {dev_ids[:4]}..."
            )

    with checked(violations, "no_holdout_row_returned"):
        leaked = holdout_ids & {r["scenario_id"] for r in tt.load_dev_rows_file(es_probs)}
        if leaked:
            violations.append(
                f"no_holdout_row_returned: a hold-out row must never be returned, got {sorted(leaked)}"
            )

    if violations:
        raise AssertionError(
            f"Validation def load_dev_rows_file failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_accepted_rule_and_its_edges():
    violations: list[str] = []
    probs = [0.62, 0.30, 0.08]
    entropy, margin = tt.distribution_uncertainty(probs)
    pred = {"label": "a", "confidence": max(probs), "probs": probs}

    with checked(violations, "measures_match_a_reference"):
        # Normalised Shannon entropy against scipy's, and the top-2 margin from the sorted vector.
        for case in ([0.62, 0.30, 0.08], [0.25, 0.25, 0.25, 0.25], [0.9, 0.1]):
            mine = tt.distribution_uncertainty(case)
            ordered = sorted(case, reverse=True)
            reference = (scipy_entropy(case, base=2) / math.log2(len(case)), ordered[0] - ordered[1])
            if mine != pytest.approx(reference):
                violations.append(
                    f"measures_match_a_reference: expected (entropy, margin) {reference} for {case}, got {mine}"
                )
        if tt.distribution_uncertainty([1.0]) != (0.0, 1.0):
            violations.append("measures_match_a_reference: a single class must be maximally certain")

    with checked(violations, "confidence_equal_to_t_is_accepted"):
        if not tt.is_accepted(pred, max(probs), entropy_cutoff=1.0, margin_cutoff=0.0):
            violations.append(
                "confidence_equal_to_t_is_accepted: top probability >= t must pass, got rejected"
            )

    with checked(violations, "confidence_below_t_is_rejected"):
        if tt.is_accepted(
            pred, math.nextafter(max(probs), 1.0), entropy_cutoff=1.0, margin_cutoff=0.0
        ):
            violations.append(
                "confidence_below_t_is_rejected: top probability < t must fail, got accepted"
            )

    with checked(violations, "entropy_at_the_cutoff_is_accepted"):
        if not tt.is_accepted(pred, 0.0, entropy_cutoff=entropy, margin_cutoff=0.0):
            violations.append(
                f"entropy_at_the_cutoff_is_accepted: entropy <= cut-off must pass, got rejected "
                f"at entropy {entropy}"
            )

    with checked(violations, "entropy_above_the_cutoff_is_rejected"):
        cutoff = math.nextafter(entropy, 0.0)
        if tt.is_accepted(pred, 0.0, entropy_cutoff=cutoff, margin_cutoff=0.0):
            violations.append(
                f"entropy_above_the_cutoff_is_rejected: entropy > cut-off must fail, got accepted "
                f"at entropy {entropy}, cut-off {cutoff}"
            )

    with checked(violations, "margin_at_the_cutoff_is_accepted"):
        if not tt.is_accepted(pred, 0.0, entropy_cutoff=1.0, margin_cutoff=margin):
            violations.append(
                f"margin_at_the_cutoff_is_accepted: margin >= cut-off must pass, got rejected "
                f"at margin {margin}"
            )

    with checked(violations, "margin_below_the_cutoff_is_rejected"):
        cutoff = math.nextafter(margin, 1.0)
        if tt.is_accepted(pred, 0.0, entropy_cutoff=1.0, margin_cutoff=cutoff):
            violations.append(
                f"margin_below_the_cutoff_is_rejected: margin < cut-off must fail, got accepted "
                f"at margin {margin}, cut-off {cutoff}"
            )

    with checked(violations, "no_probability_vector_is_judged_on_t_alone"):
        bare = {"label": "a", "confidence": max(probs), "probs": None}
        if not tt.is_accepted(bare, max(probs), entropy_cutoff=0.0, margin_cutoff=1.0):
            violations.append(
                "no_probability_vector_is_judged_on_t_alone: a label without probabilities must "
                "not be held back by the ambiguity check, got rejected"
            )

    if violations:
        raise AssertionError(
            f"Validation def is_accepted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_macro_precision_counts_every_class_with_zero_division():
    violations: list[str] = []
    classes = {"a", "b", "c", "d"}
    # "c" is never predicted, "d" only wrongly
    pairs = [("a", "a"), ("a", "b"), ("b", "b"), ("d", "a"), ("a", "c")]

    with checked(violations, "matches_sklearn_with_zero_division_0"):
        labels = sorted(classes)
        expected = precision_score(
            [g for _, g in pairs],
            [p for p, _ in pairs],
            labels=labels,
            average="macro",
            zero_division=0,
        )
        got = tt.macro_precision(pairs, classes)
        if got != pytest.approx(expected):
            violations.append(
                "matches_sklearn_with_zero_division_0: macro precision over every class with "
                f"zero_division=0 must equal sklearn's, got {got} vs {expected}"
            )

    with checked(violations, "an_unpredicted_class_lowers_the_mean"):
        without_c = tt.macro_precision(pairs, classes - {"c"})
        with_c = tt.macro_precision(pairs, classes)
        if with_c != pytest.approx(without_c * 3 / 4):
            violations.append(
                "an_unpredicted_class_lowers_the_mean: a class never predicted must count as "
                f"precision 0, got {with_c} with it vs {without_c} without"
            )

    with checked(violations, "nothing_accepted_gives_zero"):
        got = tt.macro_precision([], classes)
        if got != 0.0:
            violations.append(
                f"nothing_accepted_gives_zero: no accepted label must give precision 0, got {got}"
            )

    if violations:
        raise AssertionError(
            f"Validation def macro_precision failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _curve(ys_precision, ys_accuracy, xs) -> list:
    return [
        tt.TradeoffPoint(t, x, p, a)
        for t, x, p, a in zip(tt.THRESHOLD_GRID, xs, ys_precision, ys_accuracy)
    ]


def test_knee_is_the_point_furthest_from_the_chord():
    violations: list[str] = []
    n = len(tt.THRESHOLD_GRID)
    xs = [1.0 - i / (n - 1) for i in range(n)]
    on_chord = [0.5 + 0.5 * i / (n - 1) for i in range(n)]
    bulge_precision, bulge_accuracy = 4, 9
    precision = list(on_chord)
    precision[bulge_precision] += 0.2
    precision[bulge_precision + 1] += 0.1
    accuracy = list(on_chord)
    accuracy[bulge_accuracy] += 0.15

    curve = _curve(precision, accuracy, xs)

    with checked(violations, "knee_on_precision"):
        got = tt.knee(curve, "macro_precision")
        if got != tt.THRESHOLD_GRID[bulge_precision]:
            violations.append(
                "knee_on_precision: the knee must be the point furthest from the chord, got "
                f"{got}, expected {tt.THRESHOLD_GRID[bulge_precision]}"
            )

    with checked(violations, "knee_on_accuracy"):
        got = tt.knee(curve, "accuracy")
        if got != tt.THRESHOLD_GRID[bulge_accuracy]:
            violations.append(
                "knee_on_accuracy: the accuracy knee must be found the same way on accuracy, got "
                f"{got}, expected {tt.THRESHOLD_GRID[bulge_accuracy]}"
            )

    with checked(violations, "below_the_chord_counts_too"):
        dipped = list(on_chord)
        dipped[7] -= 0.3
        got = tt.knee(_curve(dipped, on_chord, xs), "macro_precision")
        if got != tt.THRESHOLD_GRID[7]:
            violations.append(
                "below_the_chord_counts_too: distance to the chord is absolute, got "
                f"{got}, expected {tt.THRESHOLD_GRID[7]}"
            )

    with checked(violations, "a_tie_goes_to_the_lower_threshold"):
        # a flat chord and binary fractions, so both distances are exactly equal
        tied = [0.5] * n
        tied[3] = tied[8] = 0.75
        got = tt.knee(_curve(tied, on_chord, xs), "macro_precision")
        if got != tt.THRESHOLD_GRID[3]:
            violations.append(
                f"a_tie_goes_to_the_lower_threshold: got {got}, expected {tt.THRESHOLD_GRID[3]}"
            )

    if violations:
        raise AssertionError(
            f"Validation def knee failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_heads_restate_the_kpi_heads():
    """threshold_tradeoff keeps its own copy (it runs in the browser, agent_eval loads pydantic)."""
    assert tt.HEADS == KPI_HEADS, f"HEADS must equal agent_eval.KPI_HEADS, got {tt.HEADS} vs {KPI_HEADS}"
