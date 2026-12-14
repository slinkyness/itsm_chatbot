"""
model_class_scores.py: where a classifier errs, from its test predictions: precision, recall, F1 and
support per class (Appendix F.2), the confusion matrix per language, and macro-F1, precision and
recall per detected language (Appendix F.3). Shared by the thesis tables and the findings
notebook's staging, so both report the same definition.

The detected language of each helpdesk test ticket comes from a per-row file beside the cleaned
split (row_id, label_language, detected_language); the tickets labelled German but detected as
English are reported as their own group, since the label is what the corpus says and the
detection what the text says.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np  # pylint: disable=import-error
import polars as pl  # pylint: disable=import-error

from src.config.etl import GLOBAL_LANG_VOCAB

LANGUAGES = [
    ("en", "English"),
    ("de", "German"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("pt", "Portuguese"),
]


def per_class_scores(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(precision, recall, F1, support) per class of `labels`, a class never predicted counting
    as precision 0 (zero_division = 0). y_true / y_pred are row-aligned (n,) class ids; each
    result is a (len(labels),) array in `labels` order."""
    # pylint: disable-next=import-outside-toplevel
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return p, r, f, s


# Quantiles of the F1 per class that Appendix F.2 gives for the targets with too many classes to list.
F1_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def f1_quantiles(f1: np.ndarray) -> tuple[list[float], int]:
    """The F1 per class at F1_QUANTILES over the classes (numpy's linear interpolation), and the
    number of classes at F1 0 (never predicted correctly)."""
    return [float(q) for q in np.quantile(f1, F1_QUANTILES)], int(np.sum(f1 == 0))


def column_max_marks(cm: np.ndarray) -> np.ndarray:
    """Mask of the largest count in each column of a confusion matrix (ties all marked), so a
    table can show which correct class each predicted class mostly receives; a column without
    predictions is not marked."""
    col_max = cm.max(axis=0)
    return (cm == col_max) & (col_max > 0)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> np.ndarray:
    """Counts of (true class, predicted class), rows and columns in the order of `labels`."""
    # pylint: disable-next=import-outside-toplevel
    from sklearn.metrics import confusion_matrix

    return confusion_matrix(y_true, y_pred, labels=labels)


def per_language_confusion(
    y_true: np.ndarray, y_pred: np.ndarray, langs: np.ndarray, n_classes: int
) -> dict[str, np.ndarray]:
    """Appendix E: {language code: (n_classes, n_classes) confusion counts over all classes},
    `langs` the (n,) language ids aligned with y_true / y_pred."""
    return {
        GLOBAL_LANG_VOCAB.get(int(lang), str(lang)): confusion_counts(
            y_true[langs == lang], y_pred[langs == lang], list(range(n_classes))
        )
        for lang in np.unique(langs)
    }


def language_groups(
    row_id: np.ndarray, detected: pl.DataFrame, by: str = "detected"
) -> list[tuple[str, np.ndarray]]:
    """(group, row mask) per detected language (langdetect) in LANGUAGES order, plus the
    tickets labelled German but detected as English and the remaining German-labelled ones.
    With by="label", one group per language label of the corpus instead, in LANGUAGES order.
    `detected` has row_id, label_language, detected_language for every test row; `row_id`
    gives each prediction's test row, and every mask is aligned with it."""
    lookup = detected.sort("row_id")
    lab = lookup["label_language"].to_numpy()[row_id]
    if by == "label":
        return [(code, lab == code) for code, _ in LANGUAGES]
    det = lookup["detected_language"].to_numpy()[row_id]
    mislabelled = (lab == "de") & (det == "en")
    return [
        *((code, det == code) for code, _ in LANGUAGES),
        ("labelled de, detected en", mislabelled),
        ("labelled de, detected de or other", (lab == "de") & ~mislabelled),
    ]


MACRO_MEASURES = ("f1", "precision", "recall")


def detected_language_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    row_id: np.ndarray,
    detected: pl.DataFrame,
    measures: Sequence[str] = ("f1",),
    by: str = "detected",
) -> list[tuple]:
    """Macro scores per group of language_groups (grouped `by` "detected" or "label"), so
    Chapter 7 can see whether the mislabelled tickets are misclassified more often. Returns
    (group, n rows, one value per `measures`, each None when the group is empty); by default
    (group, n rows, macro-F1). `measures` are names of MACRO_MEASURES, scored by sklearn with
    average="macro", zero_division=0 (as scoring.base_scores)."""
    # pylint: disable-next=import-outside-toplevel
    from sklearn.metrics import f1_score, precision_score, recall_score

    scorers = {"f1": f1_score, "precision": precision_score, "recall": recall_score}

    def score(mask: np.ndarray, measure: str) -> Optional[float]:
        if not mask.any():
            return None
        scorer = scorers[measure]
        return float(scorer(y_true[mask], y_pred[mask], average="macro", zero_division=0))

    return [
        (group, int(mask.sum()), *(score(mask, m) for m in measures))
        for group, mask in language_groups(row_id, detected, by)
    ]
