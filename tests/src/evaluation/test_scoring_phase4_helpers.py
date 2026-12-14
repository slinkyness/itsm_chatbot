"""Tests for src/evaluation/scoring.py's phase-4 helpers: the fixed validation slice,
probability-matrix widening, and the hierarchical consistency rate (F3)."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import scoring as eval_
from src.schema.mlflow_naming import test_metric_key as _test_metric_key
from tests.conftest import checked


def _fake_dataset(labels: dict, n: int):
    """A TFIDFDataset stand-in: labels + the same valid_indices contract."""

    def valid_indices(head):
        idx = np.where(labels[head] != -1)[0]
        return idx, labels[head][idx]

    return SimpleNamespace(labels=labels, valid_indices=valid_indices, texts=[""] * n)


# ── hierarchical_consistency ───────────────────────────────────────────────────


def test_hierarchical_consistency_all_valid_is_one():
    assert eval_.hierarchical_consistency([0, 1], [5, 6], {(0, 5), (1, 6)}) == 1.0, (
        "all valid (l1, l2) pairs must give consistency 1.0"
    )


def test_hierarchical_consistency_counts_invalid_pairs():
    # (1, 5) never occurs in training -> 1 of 4 rows inconsistent
    rate = eval_.hierarchical_consistency([0, 1, 0, 1], [5, 5, 5, 6], {(0, 5), (1, 6)})
    assert rate == pytest.approx(0.75), f"consistency is the share of valid pairs, got {rate}"


def test_hierarchical_consistency_rejects_empty_and_mismatched_input():
    violations: list[str] = []
    with checked(violations, "raises_valueerror"):
        try:
            eval_.hierarchical_consistency([], [], set())
        except ValueError as raised:
            if not re.search('at least one', str(raised)):
                violations.append(f"raises_valueerror: raised ValueError, but the message must match {'at least one'!r}, got {raised!r}")
        else:
            violations.append("raises_valueerror: must raise ValueError, returned normally")
    with checked(violations, "raises_valueerror_2"):
        try:
            eval_.hierarchical_consistency([0, 1], [5], set())
        except ValueError as raised:
            if not re.search('lengths differ', str(raised)):
                violations.append(f"raises_valueerror_2: raised ValueError, but the message must match {'lengths differ'!r}, got {raised!r}")
        else:
            violations.append("raises_valueerror_2: must raise ValueError, returned normally")

    if violations:
        raise AssertionError(
            f"Validation def hierarchical_consistency_rejects_empty_and_mismatched_input failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_consistency_from_predictions_pairs_heads_by_row_id_not_position():
    # l2 dropped row 11 (ABSENT label), so positions no longer line up with l1
    violations: list[str] = []
    predictions = {
        "l1": {"y_pred": np.array([0, 1, 1]), "row_id": np.array([10, 11, 12])},
        "l2": {"y_pred": np.array([5, 9]), "row_id": np.array([10, 12])},
    }
    # row 10: (0, 5) valid; row 12: (1, 9) invalid
    with checked(violations, "heads_paired_by_row_id_not_by_position"):
        if not (eval_.consistency_from_predictions(predictions, {(0, 5), (1, 6)}) == 0.5):
            violations.append("heads_paired_by_row_id_not_by_position: heads must be paired by row_id, not by position")
    with checked(violations, "without_both_levels_there_no_consistency"):
        if not (eval_.consistency_from_predictions({"l1": predictions["l1"]}, {(0, 5)}) is None):
            violations.append("without_both_levels_there_no_consistency: without both levels there is no consistency to compute")

    if violations:
        raise AssertionError(
            f"Validation def consistency_from_predictions_pairs_heads_by_row_id_not_position failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_consistency_test_metric_uses_train_pairs_and_skips_flat_corpora(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(eval_, "train_label_pairs", lambda corpus: {(0, 5)})
    predictions = {
        "l1": {"y_pred": np.array([0, 0]), "row_id": np.array([1, 2])},
        "l2": {"y_pred": np.array([5, 6]), "row_id": np.array([1, 2])},
    }
    with checked(violations, "hierarchical_corpus_report_consistency"):
        if not (eval_.consistency_test_metric("linux_bugs", predictions) == {
                _test_metric_key("consistency", "hier"): 0.5
            }):
            violations.append("hierarchical_corpus_report_consistency: a hierarchical corpus must report consistency against the train pairs")
    with checked(violations, "flat_corpus_has_no_consistency_metric"):
        if not (eval_.consistency_test_metric("multi_lang", {"queue": {}}) == {}):
            violations.append("flat_corpus_has_no_consistency_metric: a flat corpus has no consistency metric")

    if violations:
        raise AssertionError(
            f"Validation def consistency_test_metric_uses_train_pairs_and_skips_flat_corpora failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_train_label_pairs_ignores_rows_missing_either_level(monkeypatch):
    labels = {"l1": np.array([0, 0, 1, -1]), "l2": np.array([5, 5, -1, 6])}
    monkeypatch.setattr(
        "src.schema.data_models_tfidf.TFIDFDataset.load",
        lambda corpus, split: _fake_dataset(labels, 4),
    )
    assert eval_.train_label_pairs("linux_bugs") == {(0, 5)}, (
        "rows missing either level must not form a pair"
    )


# ── validation slice / probabilities ───────────────────────────────────────────


def test_validation_row_ids_is_deterministic_stratified_and_skips_absent_rows(monkeypatch):
    violations: list[str] = []
    queue = np.array([0, 1] * 50 + [-1] * 10)
    monkeypatch.setattr(
        "src.schema.data_models_tfidf.TFIDFDataset.load",
        lambda corpus, split: _fake_dataset({"queue": queue}, len(queue)),
    )
    rows = eval_.validation_row_ids("multi_lang")

    with checked(violations, "10_100_labelled_rows"):
        if not (len(rows) == 10):
            violations.append("10_100_labelled_rows: 10% of the 100 labelled rows")
    with checked(violations, "deterministic"):
        if not (np.array_equal(rows, eval_.validation_row_ids("multi_lang"))):
            violations.append("deterministic: must be deterministic")
    with checked(violations, "absent_strat_rows_never_slice"):
        if not (np.all(queue[rows] != -1)):
            violations.append("absent_strat_rows_never_slice: ABSENT strat rows are never in the slice")
    with checked(violations, "stratified_on_strat_column"):
        if not (np.bincount(queue[rows]).tolist() == [5, 5]):
            violations.append("stratified_on_strat_column: stratified on the strat column")
    with checked(violations, "sorted_absolute_indices"):
        if not (np.all(np.diff(rows) > 0)):
            violations.append("sorted_absolute_indices: sorted absolute indices")

    if violations:
        raise AssertionError(
            f"Validation def validation_row_ids_is_deterministic_stratified_and_skips_absent_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_expand_proba_places_columns_by_class_id():
    proba = np.array([[0.6, 0.4]])
    full = eval_.expand_proba(proba, classes=np.array([1, 3]), n_classes=4)
    np.testing.assert_allclose(full, [[0.0, 0.6, 0.0, 0.4]])
