"""Parameter-count and on-disk-size helpers for the cost and deployment metrics
(SQ5).

Shared by promotion-time logging (L3: transformer_stage_base.py's
_attempt_eval_and_promote, hpo_stage_tfidf.py's TF4Stage) and
eda/cost_report.py's footprint cell, so the two never compute a model's
footprint differently. No torch/sklearn import at module level: same
WASM-bootstrap reasoning as src.tracking.mlflow_logging's lazy mlflow import;
this module must stay importable from an eda/*.py notebook that only wants
artefact_bytes() for an on-disk file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union


def torch_param_count(model: Any) -> int:
    """Total parameter count of a torch nn.Module (trainable and frozen)."""
    return sum(p.numel() for p in model.parameters())


def sklearn_param_count(pipeline: Any) -> int:
    """Best-effort parameter count for a fitted TF-IDF sklearn Pipeline.

    Sums coef_/intercept_ (LogisticRegression, LinearSVC, SGDClassifier) or
    feature_log_prob_/class_log_prior_ (ComplementNB) across every fitted
    estimator step. CalibratedClassifierCV wraps its base estimator in
    calibrated_classifiers_, so those inner estimators are unwrapped and
    counted too (see src.model.tfidf_model's CalibratedClassifierCV usage), and so is
    the estimator a ConvergenceTracking step wraps (`wrapped_`).

    Returns 0 (never raises) for an estimator type this can't introspect,
    this is a reporting metric, not a correctness-critical one, and a wrong
    footprint number must not fail a promotion.
    """
    steps = getattr(pipeline, "named_steps", None)
    estimators = steps.values() if steps is not None else [pipeline]
    return sum(_estimator_param_count(e) for e in estimators)


def _estimator_param_count(estimator: Any) -> int:
    total = 0
    for attr in ("coef_", "intercept_", "feature_log_prob_", "class_log_prior_"):
        arr = getattr(estimator, attr, None)
        if arr is not None and hasattr(arr, "size"):
            total += int(arr.size)
    for inner in getattr(estimator, "calibrated_classifiers_", None) or []:
        base = getattr(inner, "estimator", None) or getattr(inner, "base_estimator", None)
        if base is not None:
            total += _estimator_param_count(base)
    # tfidf_model.ConvergenceTracking (every TF-IDF pipeline's clf step) holds the fitted
    # estimator in wrapped_ and exposes no coef_ of its own.
    wrapped = getattr(estimator, "wrapped_", None)
    if wrapped is not None:
        total += _estimator_param_count(wrapped)
    return total


def artefact_bytes(path: Union[Path, str]) -> int:
    """On-disk size, in bytes, of a serialized model file."""
    return Path(path).stat().st_size


def footprint_row(entry: dict) -> dict:
    """One discovered model's footprint: its entry ({corpus, arch, family, path[, head]}) plus
    `artefact_bytes`, and `param_count` for a TF-IDF pipeline (unpickled lazily with joblib).
    Transformer param counts need the model rebuilt, so they stay None here; the latency
    bench reports them. Shared by eda/cost_report.py's footprint cell and the precompute that
    stages the same rows for its browser export."""
    row = dict(entry)
    row["artefact_bytes"] = artefact_bytes(entry["path"])
    row["param_count"] = None
    if entry["arch"] == "tfidf":
        import joblib  # pylint: disable=import-outside-toplevel

        try:
            row["param_count"] = sklearn_param_count(joblib.load(entry["path"]))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            row["param_count_error"] = repr(exc)
    return row
