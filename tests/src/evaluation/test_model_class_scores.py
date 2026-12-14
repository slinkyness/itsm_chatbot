"""model_class_scores.py on small hand-made predictions: per-class scores keep classes without test
rows, the confusion matrices split by language, and the detected-language groups split out the
tickets labelled German but detected as English."""

import numpy as np
import polars as pl
import pytest

from src.evaluation import model_class_scores as cs
from tests.conftest import checked


def test_per_class_scores_and_per_language_confusion():
    violations: list[str] = []
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    with checked(violations, "per_class_scores"):
        p, r, f, s = cs.per_class_scores(y_true, y_pred, [0, 1, 2])
        got = (p[0], r[0], f[0], s[0], s[2])
        if got != pytest.approx((1.0, 0.5, 2 / 3, 2, 0)):
            violations.append(
                "per_class_scores: class 0 must score precision 1, recall 0.5, F1 2/3 on 2 rows, "
                f"and a class without test rows support 0, got {got}"
            )

    with checked(violations, "confusion_per_language"):
        matrices = cs.per_language_confusion(y_true, y_pred, np.array([0, 0, 1, 1]), n_classes=3)
        if set(matrices) != {"en", "de"} or matrices["en"].tolist() != [[1, 1, 0], [0, 0, 0], [0, 0, 0]]:
            violations.append(
                "confusion_per_language: one full 3 x 3 matrix per language code, got "
                f"{ {k: v.tolist() for k, v in matrices.items()} }"
            )

    if violations:
        raise AssertionError(
            f"Validation def per_class_scores failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_detected_language_scores_split_out_the_mislabelled_german_tickets():
    violations: list[str] = []
    y = np.array([0, 1, 0, 1, 0, 1])
    pred = np.array([0, 1, 1, 1, 0, 0])
    detected = pl.DataFrame(
        {
            "row_id": [0, 1, 2, 3, 4, 5],
            "label_language": ["de", "de", "de", "en", "en", "es"],
            "detected_language": ["de", "en", "en", "en", "en", "es"],
        }
    )
    scores = {group: (n, f1) for group, n, f1 in cs.detected_language_scores(y, pred, np.arange(6), detected)}

    with checked(violations, "counts_per_detected_language"):
        got = (scores["en"][0], scores["de"][0], scores["es"][0])
        if got != (4, 1, 1):
            violations.append(f"counts_per_detected_language: (en, de, es) got {got}, expected (4, 1, 1)")

    with checked(violations, "mislabelled_german_split_out"):
        if scores["labelled de, detected en"][0] != 2 or scores["labelled de, detected de or other"] != (1, 1.0):
            violations.append(f"mislabelled_german_split_out: got {scores}")

    with checked(violations, "empty_group_has_no_score"):
        if scores["fr"] != (0, None):
            violations.append(f"empty_group_has_no_score: fr got {scores['fr']}, expected (0, None)")

    if violations:
        raise AssertionError(
            f"Validation def detected_language_scores failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_detected_language_scores_give_macro_precision_and_recall_on_request():
    """With MACRO_MEASURES each group carries macro-F1, precision and recall as sklearn scores the
    group's rows (zero_division=0, as scoring.base_scores); the default shape stays (group, n, F1)."""
    from sklearn.metrics import f1_score, precision_score, recall_score  # pylint: disable=import-outside-toplevel

    violations: list[str] = []
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    pred = np.array([0, 0, 2, 0, 2, 2, 1, 1])
    det = np.array(["en", "en", "en", "en", "en", "de", "de", "de"])
    detected = pl.DataFrame({"row_id": np.arange(8), "label_language": det, "detected_language": det})
    full = {g: rest for g, *rest in cs.detected_language_scores(y, pred, np.arange(8), detected,
                                                              measures=cs.MACRO_MEASURES)}
    default = cs.detected_language_scores(y, pred, np.arange(8), detected)
    m = det == "en"
    want = [int(m.sum())] + [float(s(y[m], pred[m], average="macro", zero_division=0))
                             for s in (f1_score, precision_score, recall_score)]
    with checked(violations, "three_measures"):
        if full["en"] != pytest.approx(want):
            violations.append(f"three_measures: en got {full['en']}, expected (n, F1, P, R) {want}")
    with checked(violations, "precision_differs_from_recall"):
        if want[2] == want[3]:
            violations.append("precision_differs_from_recall: the fixture must tell P from R apart")
    with checked(violations, "default_shape_kept"):
        if any(len(t) != 3 for t in default) or dict((g, f) for g, _, f in default)["en"] != pytest.approx(want[1]):
            violations.append(f"default_shape_kept: got {default}")
    with checked(violations, "empty_group_none"):
        if full["fr"] != [0, None, None, None]:
            violations.append(f"empty_group_none: fr got {full['fr']}")
    if violations:
        raise AssertionError(
            f"Validation def detected_language_scores measures failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
