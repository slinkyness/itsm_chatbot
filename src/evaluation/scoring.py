"""
src/evaluation/scoring.py: evaluation helpers shared by the TF-IDF (sklearn) and transformer
(torch) training paths: metric computation (base_scores, head_test_metrics), per-language
breakdowns, hierarchical consistency, distribution metrics, and the fixed
validation slice of the train split (validation_row_ids) that phase four also scores, so
choices such as soft-voting weights are made without touching test. HPO trials are scored
on held-out rows of their own training subsample (TF-IDF: CV folds), not on this slice.

iter_lang_slices is the one shared masking/skip-logic core used by both the
sklearn path (per_language_cv_metrics below; scoring_pr_curves.plot_pr_curve) and the
precomputed-predictions path (src/model/training_loop.py's accumulate_lang_metrics).
Unless stated otherwise, y_true / y_pred are row-aligned (n,) int class-id arrays and
lang_ids (n,) GLOBAL_LANG_VOCAB ids. PR curves and PR-AUC are scoring_pr_curves.py.
"""

import logging
from collections import defaultdict
from typing import Iterator, Optional, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.config.etl import ABSENT_LABEL, CORPUS_SPECS
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.mlflow_naming import (
    AGG_MEAN,
    AGG_STD,
    AGG_WEIGHT,
    HEAD_HIER,
    LANG_ALL,
    METRIC_BASES,
    METRIC_CONSISTENCY,
    METRIC_SUPPORT,
    MetricKey,
    test_metric_key,
)
from utils.logging_setup import model_logger as log

_default_log = logging.getLogger(__name__)

# The fixed validation slice of the TRAIN split that phase 4 (tf4/sh4/uh4) also
# scores, so soft-voting weights (src/evaluation/model_voting.py) are tuned without
# touching test (thesis §5.7). Every phase-4 model saw some of these rows while
# training (tf3 refits on all of train; sh/uh trials sample from it), so voting
# weights tuned here are an in-sample choice - model_voting.py cross-fits within the
# slice to at least keep the weight choice from overfitting the slice itself.
VALIDATION_FRAC = 0.1
VALIDATION_SEED = 0

# The (parent, child) head pair the consistency rate checks (thesis §5.3/§5.8).
CONSISTENCY_HEADS = ("l1", "l2")


# Out of scope for this file: "encode language in the model directly" is a
# train-time-signal-vs-eval-time-slicing modeling-strategy question (should
# language be a model feature, not just a post-hoc metric-slicing dimension?),
# not a refactor of this shared masking helper - it's now the single de-duplicated
# abstraction across 3 call sites (see module docstring), so it stays either way.
# Re-file as a modeling proposal separately if still wanted.
def iter_lang_slices(
    lang_ids: np.ndarray,
    min_samples: int = 1,
) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (lang_id, mask) for each unique language in lang_ids with at
    least min_samples occurrences. Callers apply any additional gating
    (minimum class count, etc.) themselves inside the loop body."""
    for lang_id in np.unique(lang_ids):
        mask = lang_ids == lang_id
        if mask.sum() >= min_samples:
            yield lang_id, mask


def base_scores(y_true, y_pred) -> dict[str, float]:
    """The METRIC_BASES of one head or slice: accuracy, and macro F1 / recall with
    zero_division=0 (a class never predicted scores 0), over sklearn's default labels (those in
    y_true or y_pred). The one spelling of this scorer set; callers rename the keys they log."""
    return {
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


# dist__ metrics are deliberately outside the strict MetricKey contract (see
# mlflow_schema.py's MetricKey / src/tracking/mlflow_logging.py's _validate_trial_metrics),
# they don't fit the {base}__{head}__{lang}__{agg} shape, so a caller that logs
# these through the transformer trial-validation path (log_transformer_trial) must
# pop them out first and log them separately, the same way TF-IDF's own dist__
# metrics (src/hpo/hpo_stage_tfidf.py) always have, by never going through that path.
def distribution_metrics(
    values: np.ndarray,
    prefix: str,
    vocab: Optional[dict[int, str]] = None,
) -> dict[str, float]:
    """{prefix}{code}: float(count) for each distinct value present in `values`.

    `vocab` maps a raw int id to its display code (e.g. GLOBAL_LANG_VOCAB for a
    language id); an id absent from `vocab`, or no `vocab` at all, falls back to
    the raw int as the code. Shared by the TF-IDF and transformer paths (see
    module docstring) so a distribution's key naming is identical regardless of
    which stage computed it: generalizes src/hpo/hpo_stage_tfidf.py's private
    _lang_distribution to any discrete-valued array, not just language ids.
    """
    arr = np.asarray(values)
    if arr.size == 0:
        return {}
    unique, counts = np.unique(arr, return_counts=True)
    return {
        f"{prefix}{vocab.get(int(v), str(int(v))) if vocab else int(v)}": float(c)
        for v, c in zip(unique, counts)
    }


# Verified: no duplicate weighted-F1 computation exists elsewhere. This is the
# single source - src/hpo/hpo_stage_tfidf.py only reads metrics["weighted_f1"] from
# this function's return dict; src/model/training_loop.py's _compute_head_metrics
# computes macro F1/accuracy/recall only, no weighted variant.
def evaluate(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_vocab: Optional[dict[int, str]] = None,
    log: logging.Logger = _default_log,
) -> dict[str, str | float]:
    """Compute accuracy/macro-F1/weighted-F1 for one (name, y_true, y_pred),
    log a classification_report, and return the metrics dict. The single
    source of weighted_f1 in this codebase, see module docstring."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    target_names = [label_vocab[i] for i in sorted(label_vocab)] if label_vocab else None
    log.info(
        "%-32s  acc=%.4f  macro-F1=%.4f  weighted-F1=%.4f",
        name,
        acc,
        macro_f1,
        weighted_f1,
    )
    log.info(
        "\n%s",
        classification_report(y_true, y_pred, target_names=target_names, zero_division=0, digits=3),
    )
    return {
        "model": name,
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }


def compute_uninformed_baseline(y_true: np.ndarray) -> dict[str, float]:
    """Chance-level floor computed from y_true's own label distribution alone,
    no model, no training data. majority_accuracy = max class proportion.
    random_macro_f1 is the closed-form expectation for a classifier that draws
    predictions i.i.d. from the same distribution as y_true: precision and
    recall both reduce to p_k for class k (independent draws from the same
    distribution), so E[F1_k] = p_k and macro-F1 = mean_k(p_k) = 1/K, where K
    is the number of distinct classes present: depends only on class count,
    not the distribution's shape."""
    _, counts = np.unique(y_true, return_counts=True)
    total = int(counts.sum())
    return {
        "majority_accuracy": float(counts.max()) / total,
        "random_macro_f1": 1.0 / len(counts),
    }


def _baseline_metrics(head: str, lang: str, y_true: np.ndarray) -> dict[str, float]:
    baseline = compute_uninformed_baseline(y_true)
    return {
        str(MetricKey("accuracy", head, lang, "bm")): baseline["majority_accuracy"],
        str(MetricKey("f1", head, lang, "br")): baseline["random_macro_f1"],
    }


def head_test_metrics(
    name: str,
    head: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lang_ids: np.ndarray,
    lang_labels: dict[int, str],
    *,
    baselines: bool = True,
    skip_unknown_lang: bool = False,
    logger: logging.Logger = _default_log,
) -> dict[str, float]:
    """One head's phase-four scores of a per-head (tf-idf) classifier, as canonical
    {base}__{head}__{lang}__{agg} keys: macro/weighted F1 and accuracy over the head's rows
    (evaluate, which also logs the classification report under `name`), macro F1 per language
    with at least 2 rows, and with `baselines` the uninformed floors over all rows and per
    language. A language id outside `lang_labels` is named lang_<id>, or left out with
    `skip_unknown_lang`. tf4 logs these under test__, raw_test_robustness as they are.
    `lang_labels` maps language id -> ISO code (GLOBAL_LANG_VOCAB)."""
    scores = evaluate(name=name, y_true=y_true, y_pred=y_pred, log=logger)
    out: dict[str, float] = {
        str(MetricKey("f1", head)): float(scores["macro_f1"]),
        str(MetricKey("f1", head, agg=AGG_WEIGHT)): float(scores["weighted_f1"]),
        str(MetricKey("accuracy", head)): float(scores["accuracy"]),
    }
    if baselines:
        out.update(_baseline_metrics(head, LANG_ALL, y_true))
    for lang_id, mask in iter_lang_slices(lang_ids, min_samples=2):
        if int(lang_id) in lang_labels:
            lang = lang_labels[int(lang_id)]
        elif skip_unknown_lang:
            continue
        else:
            lang = f"lang_{lang_id}"
        out[str(MetricKey("f1", head, lang))] = float(
            f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)
        )
        if baselines:
            out.update(_baseline_metrics(head, lang, y_true[mask]))
    return out


# ---------------------------------------------------------------------------
# Phase-4 validation slice, per-class probabilities, hierarchical consistency
# ---------------------------------------------------------------------------


def validation_row_ids(corpus: str) -> np.ndarray:
    """Sorted absolute TRAIN-split row indices of the fixed validation slice,
    stratified on the corpus's strat_col, identical for every model and stage
    (TFIDFDataset and ProcessedDataset share the cleaned parquet's row order)."""
    # pylint: disable-next=import-outside-toplevel
    from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

    ds = TFIDFDataset.load(corpus=corpus, split="train")
    idx, labels = ds.valid_indices(CORPUS_SPECS[corpus].strat_col)
    try:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=VALIDATION_FRAC, random_state=VALIDATION_SEED
        )
        _, rel_val = next(splitter.split(idx, labels))
    except ValueError:  # a strat class with a single row can't be stratified
        splitter = ShuffleSplit(n_splits=1, test_size=VALIDATION_FRAC, random_state=VALIDATION_SEED)
        _, rel_val = next(splitter.split(idx))
    return np.sort(idx[rel_val]).astype(np.int64)


def expand_proba(proba: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    """An sklearn predict_proba matrix (columns = the estimator's classes_, which
    omits any class unseen in training) widened to all n_classes columns indexed
    by class id: the layout transformer softmax outputs already have, so both can
    be averaged column-for-column."""
    full = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
    full[:, np.asarray(classes, dtype=np.int64)] = proba
    return full


def train_label_pairs(corpus: str) -> set[tuple[int, int]]:
    """Every (L1, L2) class-id pair present in the TRAIN split: 83 for linux_bugs."""
    ds = TFIDFDataset.load(corpus=corpus, split="train")
    parent, child = (ds.labels[h] for h in CONSISTENCY_HEADS)
    keep = (parent != ABSENT_LABEL) & (child != ABSENT_LABEL)
    return set(zip(parent[keep].tolist(), child[keep].tolist()))


def hierarchical_consistency(
    l1_pred: np.ndarray, l2_pred: np.ndarray, valid_pairs: set[tuple[int, int]]
) -> float:
    """Share of rows whose predicted (L1, L2) pair is one of `valid_pairs`."""
    l1_pred, l2_pred = np.asarray(l1_pred), np.asarray(l2_pred)
    if len(l1_pred) == 0:
        raise ValueError("hierarchical_consistency needs at least one prediction")
    if len(l1_pred) != len(l2_pred):
        raise ValueError(f"L1/L2 prediction lengths differ ({len(l1_pred)} vs {len(l2_pred)})")
    pairs = zip(l1_pred.tolist(), l2_pred.tolist())
    return float(np.mean([pair in valid_pairs for pair in pairs]))


def consistency_from_predictions(
    predictions: dict[str, dict[str, np.ndarray]], valid_pairs: set[tuple[int, int]]
) -> Optional[float]:
    """hierarchical_consistency over a phase-4 predictions record, pairing the L1
    and L2 heads' predictions by row_id (each head drops its own ABSENT rows, so
    positions alone don't line up). None when either head, or row_id, is missing."""
    parent, child = CONSISTENCY_HEADS
    if parent not in predictions or child not in predictions:
        return None
    p, c = predictions[parent], predictions[child]
    if "row_id" not in p or "row_id" not in c:
        return None
    _, ip, ic = np.intersect1d(p["row_id"], c["row_id"], return_indices=True)
    if len(ip) == 0:
        return None
    return hierarchical_consistency(p["y_pred"][ip], c["y_pred"][ic], valid_pairs)


def consistency_test_metric(
    corpus: str, predictions: dict[str, dict[str, np.ndarray]]
) -> dict[str, float]:
    """{test__consistency__hier__all__m: rate} for a phase-4 test predictions record
    (tf4/sh4/uh4/voting), or {} on a corpus without the L1/L2 pair."""
    if not set(CONSISTENCY_HEADS) <= set(predictions):
        return {}
    rate = consistency_from_predictions(predictions, train_label_pairs(corpus))
    return {} if rate is None else {test_metric_key(METRIC_CONSISTENCY, HEAD_HIER): rate}


# Real fix applied (see the module's git history for the old per-language-refit
# version): this used to fit `pipeline` separately for EVERY language slice (N
# CalibratedClassifierCV fits, one of the most expensive parts of a phase run).
# Now mirrors scoring_pr_curves._compute_pr_curves' cheaper pattern - fit once, slice the
# shared predictions by language via iter_lang_slices - bringing this down to a
# single fit. Note this is a genuine (small) semantics change: it now measures
# "per-language slice of one model trained on the full multi-language sample"
# rather than "a model refit specifically on that language's own data" - the
# old approach wasn't reachable from an already-fitted estimator (this function
# is only called in refit=False search contexts, so there's no shared fitted
# model to slice from the way scoring_pr_curves._compute_pr_curves can), but fitting once on the
# full sample instead of once per language is still the right cheaper tradeoff.
def cv_language_support(
    labels: np.ndarray,
    lang_ids: np.ndarray,
    cv,
    min_samples: int = 12,
    lang_vocab: Optional[dict[int, str]] = None,
) -> dict[str, int]:
    """{lang_str: total held-out row count across cv's folds}: the exact
    fold-skip and per-language gating per_language_cv_metrics applies before
    scoring, factored out because support depends only on fold membership and
    per-fold label counts, never on a fitted model's predictions. Calling
    cv.split() a second time (once here, once in per_language_cv_metrics) is
    safe and reproduces identical folds: sklearn splitters are deterministic
    generators over the same (X, y, random_state), and only y (`labels`)
    affects a StratifiedKFold's assignment, so X's actual content doesn't
    matter: passing `labels` itself as the required-but-unused X arg is fine.

    Split out so a backfill can recompute a historical support__{head}__{lang}__ho
    value from a run's recorded seed/cv_splits without retraining the model that
    originally logged (or failed to log) it.
    """
    support: dict[str, int] = defaultdict(int)
    for tr, va in cv.split(labels, labels):
        train_counts = np.bincount(labels[tr])
        if (train_counts[train_counts > 0] < cv.get_n_splits()).any():
            continue
        va_labels, va_langs = labels[va], lang_ids[va]
        for lang_id, mask in iter_lang_slices(va_langs, min_samples=min_samples):
            if np.unique(va_labels[mask]).size < 2:
                continue
            lang_str = (
                lang_vocab.get(int(lang_id), str(int(lang_id))) if lang_vocab else str(int(lang_id))
            )
            support[lang_str] += int(mask.sum())
    return dict(support)


def per_language_cv_metrics(  # pylint: disable=too-many-arguments,too-many-locals
    texts: list[str],
    labels: np.ndarray,
    lang_ids: np.ndarray,
    pipeline: Pipeline,
    cv,
    head: str = "all",
    min_samples: int = 12,
    lang_vocab: dict[int, str] | None = None,
    bases: tuple[str, ...] = METRIC_BASES,
) -> dict[str, float]:
    """Per-language scores measured over THE SAME CV folds as the head score.

    Replaces a single 75/25 StratifiedShuffleSplit refit. That holdout was a
    different estimator on a different population from the ``__m`` CV mean it was
    logged beside, under an identical key shape, so averaging the per-language
    keys and comparing them against the head's own key compared two incomparable
    things, and the language distribution differing between TF-IDF runs is
    itself one of the confounds on their results.

    `cv` is the very same splitter object the search used, so re-splitting it
    reproduces the exact folds (the splitter carries its own shuffle seed) and
    each language's number is a slice of predictions from the same fold geometry
    that produced the head's own score. That is what makes per-language and
    head-level directly comparable here, matching what
    src/model/training_loop.py's accumulate_lang_metrics already gives sh*/uh*.

    Returns ``{canonical key: value}``: per language and base, the mean across
    folds (``__m``) and its spread (``__s``), plus that language's total
    validation support (``support__{head}__{lang}__ho``, an absolute row count).
    A language is skipped in a fold where it has fewer than `min_samples` rows or
    only one class present; a language skipped in EVERY fold is absent from the
    result rather than reported as a zero.
    """
    per_lang: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    support = cv_language_support(
        labels, lang_ids, cv, min_samples=min_samples, lang_vocab=lang_vocab
    )
    for tr, va in cv.split(texts, labels):
        # Every class in the training fold needs enough rows for
        # CalibratedClassifierCV's own inner CV to fit - skip a degenerate fold
        # rather than let it raise mid-sweep.
        train_counts = np.bincount(labels[tr])
        if (train_counts[train_counts > 0] < cv.get_n_splits()).any():
            continue
        fitted = clone(pipeline).fit([texts[i] for i in tr], labels[tr])
        preds = fitted.predict([texts[i] for i in va])
        va_labels, va_langs = labels[va], lang_ids[va]

        for lang_id, mask in iter_lang_slices(va_langs, min_samples=min_samples):
            l_true = va_labels[mask]
            if np.unique(l_true).size < 2:
                continue
            lang_str = (
                lang_vocab.get(int(lang_id), str(int(lang_id))) if lang_vocab else str(int(lang_id))
            )
            scores = base_scores(l_true, preds[mask])
            for base in bases:
                per_lang[lang_str][base].append(scores[base])

    metrics: dict[str, float] = {}
    for lang_str, by_base in per_lang.items():
        for base, values in by_base.items():
            arr: np.ndarray = np.asarray(values, dtype=float)
            metrics[str(MetricKey(base, head, lang_str, AGG_MEAN))] = float(arr.mean())
            metrics[str(MetricKey(base, head, lang_str, AGG_STD))] = float(arr.std())
        metrics[str(MetricKey(METRIC_SUPPORT, head, lang_str, "ho"))] = float(support[lang_str])
        log.info(
            "  lang_%s  %s  (n=%d over %d folds)",
            lang_str,
            "  ".join(f"{b}={np.mean(v):.4f}" for b, v in sorted(by_base.items()) if v),
            support[lang_str],
            len(by_base.get("f1", [])),
        )
    return metrics
