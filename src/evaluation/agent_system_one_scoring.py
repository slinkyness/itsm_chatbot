"""
src/evaluation/agent_system_one_scoring.py
────────────────────────────────────────
The scoring side of the System One benchmark (src/evaluation/agent_system_one.py):
the rows of a split, the per-head and per-language figures phase four reports
(accuracy, macro-F1, macro recall, the uninformed baseline), expected
calibration error, the pairing with another classifier's predictions for
McNemar's test, and the files a run writes.

Splits: "test" is the held-out test split. "val" is the fixed validation
slice of the train split (src/evaluation/scoring.py::validation_row_ids): the
only rows a threshold, a recalibration, or a voting weight may be fitted on.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from src.config.etl import ABSENT_LABEL, GLOBAL_LANG_VOCAB
from src.evaluation.model_predictions import MisalignedPredictionsError, save_predictions_artifact
from src.evaluation.model_significance import mcnemar_test
from src.evaluation.scoring import (
    base_scores,
    compute_uninformed_baseline,
    iter_lang_slices,
    validation_row_ids,
)
from src.model.system_one_classifier import Classification, SystemOneClassifier
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.mlflow_naming import CLEANED_SPLIT, HEAD_GLOBAL, VAL_SPLIT

SPLITS = (CLEANED_SPLIT, VAL_SPLIT)
ECE_BINS = 15  # equal-width bins, as in Guo et al. (2017)
# Section 5.8 of the thesis reports a language only when it holds at least two examples.
MIN_LANGUAGE_ROWS = 2
# MLflow metric base -> the summary field that holds it.
SCORE_FIELDS = {"f1": "macro_f1", "accuracy": "accuracy", "recall": "macro_recall"}
# The columns of metrics_<split>.csv after head and language.
_METRIC_COLUMNS = ("n", "accuracy", "macro_f1", "macro_recall")


# ── Rows ──────────────────────────────────────────────────────────────────────


@dataclass
class Rows:
    """The rows of one split that a run scores. `row_ids` are each row's
    absolute index in its split's parquet: the identity two runs' predictions
    are aligned on."""

    texts: list[str]
    labels: dict[str, np.ndarray]
    lang_ids: np.ndarray
    row_ids: np.ndarray


def load_rows(corpus: str, split: str, limit: Optional[int] = None) -> Rows:
    """`split` "test": the whole test split. "val": the fixed validation slice
    of train. `limit` keeps the first rows only, for a trial run."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    row_ids: np.ndarray
    if split == "test":
        dataset = TFIDFDataset.load(corpus=corpus, split="test")
        row_ids = np.arange(len(dataset), dtype=np.int64)
    else:
        dataset = TFIDFDataset.load(corpus=corpus, split="train")
        row_ids = validation_row_ids(corpus)
    if limit is not None:
        row_ids = row_ids[:limit]
    return Rows(
        texts=[dataset.texts[i] for i in row_ids],
        labels={head: values[row_ids] for head, values in dataset.labels.items()},
        lang_ids=dataset.lang_ids[row_ids],
        row_ids=row_ids,
    )


# ── Scoring ───────────────────────────────────────────────────────────────────


def expected_calibration_error(
    confidence: np.ndarray, correct: np.ndarray, n_bins: int = ECE_BINS
) -> float:
    """Expected calibration error over equal-width confidence bins: the
    share-weighted gap between each bin's accuracy and its mean confidence."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if confidence.size == 0:
        raise ValueError("expected_calibration_error needs at least one prediction")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    error = 0.0
    for index in range(n_bins):
        members = bins == index
        if members.any():
            error += members.mean() * abs(correct[members].mean() - confidence[members].mean())
    return float(error)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """{"n", "accuracy", "macro_f1", "macro_recall"} for class-id arrays `y_true` and `y_pred`
    (scoring.base_scores)."""
    scores = base_scores(y_true, y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": scores["accuracy"],
        "macro_f1": scores["f1"],
        "macro_recall": scores["recall"],
    }


def score(
    rows: Rows, results: Sequence[Optional[Classification]], classifier: SystemOneClassifier
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Per-head figures and the per-head prediction records, over the rows
    that were answered and carry a label for the head."""
    done = {index: result for index, result in enumerate(results) if result is not None}
    answered = np.array([index in done for index in range(len(results))], dtype=bool)
    heads: dict[str, Any] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}

    for head in classifier.heads:
        keep = np.flatnonzero(answered & (rows.labels[head] != ABSENT_LABEL))
        if keep.size == 0:
            continue
        head_predictions = [done[int(i)].predictions[head] for i in keep]
        y_true = rows.labels[head][keep]
        y_pred = np.array([p.class_id for p in head_predictions], dtype=np.int64)

        record: dict[str, np.ndarray] = {
            "y_true": y_true,
            "y_pred": y_pred,
            "row_id": rows.row_ids[keep],
        }
        figures: dict[str, Any] = classification_metrics(y_true, y_pred)
        figures.update(compute_uninformed_baseline(y_true))

        if all(p.probs is not None for p in head_predictions):
            record["proba"] = np.array([p.probs for p in head_predictions], dtype=np.float32)
        if all(p.confidence is not None for p in head_predictions):
            confidence = np.array([p.confidence for p in head_predictions], dtype=float)
            figures["mean_confidence"] = float(confidence.mean())
            figures["ece"] = expected_calibration_error(confidence, y_pred == y_true)

        languages = rows.lang_ids[keep]
        if np.unique(languages).size > 1:
            figures["by_language"] = {
                GLOBAL_LANG_VOCAB.get(int(lang_id), str(int(lang_id))): classification_metrics(
                    y_true[mask], y_pred[mask]
                )
                for lang_id, mask in iter_lang_slices(languages, min_samples=MIN_LANGUAGE_ROWS)
            }

        heads[head] = figures
        predictions[head] = record

    summary: dict[str, Any] = {
        "n_rows": len(results),
        "n_answered": int(answered.sum()),
        "n_failed": int((~answered).sum()),
        "heads": heads,
    }
    if heads:
        # The mean over heads - what the fine-tuned classifiers report under the
        # "global" head. Comparable with theirs only over the same heads: this
        # classifier asks no derived head (linux_bugs' "flattened").
        summary[HEAD_GLOBAL] = {
            field: float(np.mean([figures[field] for figures in heads.values()]))
            for field in SCORE_FIELDS.values()
        }

    # Share of answered rows whose predicted (parent, child) pair exists in the
    # label hierarchy - always 1.0 when the child was asked within its parent.
    consistency: dict[str, float] = {}
    for child, parent in classifier.cascade.items():
        pairs = [
            (result.predictions[parent].class_id, result.predictions[child].class_id)
            for result in done.values()
        ]
        if pairs:
            valid = classifier.children[child]
            consistency[f"{parent}->{child}"] = float(
                np.mean([child_id in valid.get(parent_id, ()) for parent_id, child_id in pairs])
            )
    if consistency:
        summary["hierarchical_consistency"] = consistency
    return summary, predictions


def compare_with(
    predictions: Mapping[str, Mapping[str, np.ndarray]],
    other: Mapping[str, Mapping[str, np.ndarray]],
) -> list[dict[str, Any]]:
    """McNemar's test per head against another classifier's prediction record
    (a phase-four artefact). Rows are paired on row_id, over the rows both
    records hold; without row_id on the other side, the two must cover the
    same rows in the same order. Raises MisalignedPredictionsError if the
    paired rows do not carry the same true labels."""
    comparison: list[dict[str, Any]] = []
    for head in sorted(set(predictions) & set(other)):
        ours, theirs = predictions[head], other[head]
        if "row_id" in theirs:
            _, ours_at, theirs_at = np.intersect1d(
                ours["row_id"], theirs["row_id"], return_indices=True
            )
        elif len(theirs["y_true"]) == len(ours["y_true"]):
            ours_at = theirs_at = np.arange(len(ours["y_true"]))
        else:
            raise MisalignedPredictionsError(
                f"head {head!r}: the other record has no row_id and a different row count"
            )
        if len(ours_at) == 0:
            raise MisalignedPredictionsError(f"head {head!r}: the two records share no row")
        y_true = np.asarray(ours["y_true"])[ours_at]
        if not np.array_equal(y_true, np.asarray(theirs["y_true"])[theirs_at]):
            raise MisalignedPredictionsError(
                f"head {head!r}: paired rows carry different true labels — not the same split"
            )
        y_ours = np.asarray(ours["y_pred"])[ours_at]
        y_theirs = np.asarray(theirs["y_pred"])[theirs_at]
        comparison.append(
            {
                "head": head,
                "n_rows": int(len(y_true)),
                "system_one": classification_metrics(y_true, y_ours),
                "other": classification_metrics(y_true, y_theirs),
                **mcnemar_test(y_true, y_ours, y_theirs),
            }
        )
    return comparison


def global_comparison(comparison: Sequence[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """Both sides' mean over the heads compare_with paired: each head scored
    on its own paired rows. None when no head was compared. The two means
    cover the same heads and rows, which the two runs' own "global" figures
    need not."""
    if not comparison:
        return None
    return {
        "heads": [row["head"] for row in comparison],
        **{
            side: {
                field: float(np.mean([row[side][field] for row in comparison]))
                for field in SCORE_FIELDS.values()
            }
            for side in ("system_one", "other")
        },
    }


# ── Output ────────────────────────────────────────────────────────────────────


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", value).strip("_")


def run_label(provider: str, model: str, classifier: SystemOneClassifier) -> str:
    """Directory name of a run: distinct per provider, model, option order,
    question plan, and descriptions file, so runs that differ in any of them
    never overwrite each other."""
    label = f"{provider}__{_slug(model)}"
    if classifier.option_shift:
        label += f"__shift{classifier.option_shift}"
    if classifier.second_step:
        label += "__two_step"
        # Both settings act on the second request only.
        if classifier.beam_width > 1:
            label += f"__beam{classifier.beam_width}"
        if classifier.catch_all:
            label += "__catch_all"
    if classifier.descriptions is not None:
        # The hash, so an edited file under the same name is another run.
        described = classifier.descriptions
        label += f"__desc_{_slug(described.name)}_{described.sha256[:8]}"
        if classifier.description_format != "object":
            label += f"__{classifier.description_format}"
    return label


def write_outputs(
    out_dir: Path,
    split: str,
    summary: Mapping[str, Any],
    predictions: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Path]:
    """Write summary_<split>.json (`summary` as is), metrics_<split>.csv (one row per head and
    language, "all" first, from summary["heads"][head] and its "by_language") and, when
    `predictions` (head -> arrays) is not empty, predictions_<split>.npz. Returns the paths keyed
    "summary", "metrics" and "predictions"."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": out_dir / f"summary_{split}.json",
        "metrics": out_dir / f"metrics_{split}.csv",
    }
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with paths["metrics"].open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["head", "language", *_METRIC_COLUMNS])
        writer.writeheader()
        for head, figures in summary["heads"].items():
            slices = {"all": figures, **figures.get("by_language", {})}
            for language, values in slices.items():
                writer.writerow(
                    {
                        "head": head,
                        "language": language,
                        **{k: values[k] for k in _METRIC_COLUMNS},
                    }
                )

    if predictions:
        paths["predictions"] = save_predictions_artifact(
            {h: dict(v) for h, v in predictions.items()}, out_dir / f"predictions_{split}.npz"
        )
    return paths
