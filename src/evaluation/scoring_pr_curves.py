"""
scoring_pr_curves.py: macro precision-recall curves, PR-AUC metrics and PR-curve figures for
the phase-four eval stages.

compute_macro_pr is the one macro-averaged PR computation. tf4 draws its curves from a fitted
pipeline (plot_pr_curve: _compute_pr_curves, then plot_and_save_pr_curves). A transformer run
(sh4/uh4) instead persists `{head}__y_true`, `{head}__row_id` and a float16 `{head}__proba`
matrix in its `predictions` artifact (model_predictions.log_predictions_artifact), which is
all the curve needs, so its computation is a pure function of those arrays plus the language
id of each test row (looked up from `row_id` against the test split).

Metrics follow the canonical schema, `test__pr_auc__{head}__{lang}__m`
(mlflow_naming.test_metric_key), the same name tf4 uses for its overall value. The transformer
figure is written to fig/ as `{corpus}_{head}_{family}_pr_curve_{hash10}.png`, the hash taken
over the scored arrays, so another model's curve never overwrites this one, and logged
under the artifact path `plots`.

log_run_pr_curves(predictions, ...) runs inside sh4/uh4's open MLflow run (best effort).
Existing runs are back-filled from their artifact by the db_migrate step
`metrics:backfill_pr_auc`, which calls the same function with a run id.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
from sklearn.metrics import auc, precision_recall_curve
from sklearn.pipeline import Pipeline

from src.config.etl import GLOBAL_LANG_VOCAB
from src.evaluation.scoring import iter_lang_slices
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.mlflow_naming import LANG_ALL, METRIC_PR_AUC, test_metric_key
from utils.logging_setup import model_logger as log
from utils.paths import FIG_DIR

PLOTS_ARTIFACT_PATH = "plots"


# Verified (sklearn 1.9.0): no built-in does this. PrecisionRecallDisplay is a
# per-class/binary plotting class, not a macro-averaged multi-class curve;
# average_precision_score(average="macro") gives a scalar, not an interpolated
# curve on a shared recall grid. Custom implementation is genuinely justified.
def compute_macro_pr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    classes: np.ndarray,
    n_points: int = 500,
) -> tuple[np.ndarray, np.ndarray, float, dict[int, float]]:
    """
    Macro-averaged precision-recall curve via one-vs-rest interpolation.

    Separating computation from plotting means it can be called for the
    overall test set and for each language slice without duplicating maths,
    and it will work identically for any future model that exposes predict_proba.
    y_true: (n,) class ids; y_score: (n, len(classes)) scores, column j for classes[j].

    Returns
    -------
    recall_grid   : shape (n_points,): common recall axis [0, 1]
    mean_precision: shape (n_points,): macro-averaged precision at each recall point
    macro_pr_auc  : scalar: area under the macro-averaged curve
    per_class_auc : {class_id: auc} for every class in `classes`
    """
    n_classes = len(classes)
    # not label_binarize: it returns ONE column for a two-class problem
    y_bin = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(int)
    recall_grid = np.linspace(0, 1, n_points)
    mean_precision = np.zeros_like(recall_grid)
    per_class_auc: dict[int, float] = {}

    for i, cls in enumerate(classes):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_score[:, i])
        per_class_auc[int(cls)] = float(auc(rec, prec))
        # interpolate onto shared recall grid (prec/rec are in decreasing-recall order)
        mean_precision += np.interp(recall_grid, rec[::-1], prec[::-1])

    mean_precision /= n_classes
    macro_pr_auc = float(auc(recall_grid, mean_precision))
    return recall_grid, mean_precision, macro_pr_auc, per_class_auc


# Custom implementation justified - see compute_macro_pr above. "Unify with
# Data_schema Configs": the actual concrete instance of this (plot_pr_curve's
# caller loading a per-corpus language vocab file just to get lang_labels) is
# fixed at its call site in src/hpo/hpo_stage_tfidf.py's TF3Stage.run() - now uses
# src.config.etl.GLOBAL_LANG_VOCAB directly instead of a per-corpus JSON load.
def _compute_pr_curves(  # pylint: disable=too-many-arguments,too-many-locals
    model: Pipeline,
    X_test: list[str],  # pylint: disable=invalid-name
    y_true: np.ndarray,
    lang_ids: np.ndarray,
    lang_labels: dict[int, str],
) -> dict:
    """Compute overall + per-language macro-PR curves. No logging, no I/O."""
    classes = np.unique(y_true)
    y_score = model.predict_proba(X_test)

    rec_grid, mean_prec, macro_pr_auc, per_class_auc = compute_macro_pr(y_true, y_score, classes)
    log.info("PR-AUC (macro, overall): %.4f", macro_pr_auc)

    lang_pr_aucs: dict[str, float] = {}
    lang_curves: list[tuple] = []  # (label_str, rec_grid, mean_prec, pr_auc)

    for lang_id, mask in iter_lang_slices(lang_ids, min_samples=1):
        lang_str = lang_labels.get(int(lang_id), str(lang_id))

        if mask.sum() < len(classes):
            log.warning(
                "Language %s: only %d test samples — skipping PR curve",
                lang_str,
                int(mask.sum()),
            )
            continue

        present_classes = np.unique(y_true[mask])
        if len(present_classes) < 2:
            log.warning("Language %s: only 1 class in test slice — skipping", lang_str)
            continue

        l_rec, l_prec, l_auc, _ = compute_macro_pr(y_true[mask], y_score[mask], present_classes)
        lang_pr_aucs[lang_str] = l_auc
        lang_curves.append((lang_str, l_rec, l_prec, l_auc))
        log.info("  PR-AUC %-6s : %.4f  (n=%d)", lang_str, l_auc, int(mask.sum()))

    return {
        "rec_grid": rec_grid,
        "mean_prec": mean_prec,
        "macro_pr_auc": macro_pr_auc,
        "per_class_pr_auc": per_class_auc,
        "lang_pr_aucs": lang_pr_aucs,
        "lang_curves": lang_curves,
    }


# Trim/split opportunity noted, not applied: could separate figure styling from
# the fig.savefig() disk-I/O side effect (return the Figure so it's testable
# without forcing a file write) - no current caller needs that though, so this
# stays a documented nice-to-have rather than a forced refactor.
def plot_and_save_pr_curves(  # pylint: disable=too-many-arguments
    rec_grid: np.ndarray,
    mean_prec: np.ndarray,
    macro_pr_auc: float,
    lang_curves: list[tuple],
    model_name: str,
    out_path: Path,
) -> None:
    """Render the overall + per-language PR curves and save to out_path: rec_grid /
    mean_prec / macro_pr_auc are compute_macro_pr's overall curve, lang_curves one
    (lang code, recall grid, mean precision, auc) tuple per language."""
    from matplotlib import pyplot as plt  # pylint: disable=import-outside-toplevel

    n_langs = len(lang_curves)
    colours = plt.get_cmap("tab20")(np.linspace(0, 1, max(n_langs, 1)))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(
        rec_grid,
        mean_prec,
        lw=3,
        color="black",
        zorder=n_langs + 1,
        label=f"Overall macro (AUC = {macro_pr_auc:.3f})",
    )
    for (lang_str, l_rec, l_prec, l_auc), colour in zip(lang_curves, colours):
        ax.plot(
            l_rec,
            l_prec,
            lw=1.2,
            alpha=0.8,
            color=colour,
            label=f"{lang_str} (AUC = {l_auc:.3f})",
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve by Language — {model_name}")
    ax.legend(loc="lower left", fontsize=7, ncol=2)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("PR curve saved to %s", out_path)


# "Unify with data_schema configs" resolved at the call site: the caller
# (TF3Stage.run()) used to build lang_labels via a per-corpus vocab JSON load;
# it now passes src.config.etl.GLOBAL_LANG_VOCAB directly. This function's own
# signature (explicit lang_labels param) doesn't need to change - it's already
# generic over any lang_labels source, which is the right level of unification.
def plot_pr_curve(  # pylint: disable=too-many-arguments
    model: Pipeline,
    model_name: str,
    X_test: list[str],  # pylint: disable=invalid-name
    y_true: np.ndarray,
    lang_ids: np.ndarray,
    lang_labels: dict[int, str],
    out_path: Path,
) -> dict:
    """
    Plot per-language and overall macro-PR curves and save the figure to out_path.

    Composes _compute_pr_curves (pure computation) / plot_and_save_pr_curves
    (matplotlib + disk); metrics are returned, and the caller logs them under the schema names: split out so the
    computation can be reused (e.g. by a transformer eval path) without
    dragging along TF-IDF-specific logging/plotting.
    """
    curves = _compute_pr_curves(model, X_test, y_true, lang_ids, lang_labels)
    plot_and_save_pr_curves(
        curves["rec_grid"],
        curves["mean_prec"],
        curves["macro_pr_auc"],
        curves["lang_curves"],
        model_name,
        out_path,
    )
    return {
        "macro_pr_auc": curves["macro_pr_auc"],
        "per_class_pr_auc": curves["per_class_pr_auc"],
        "per_lang_pr_auc": curves["lang_pr_aucs"],
    }


@dataclass
class HeadPR:
    """One head's overall and per-language macro PR curves."""

    head: str
    macro_pr_auc: float
    rec_grid: np.ndarray
    mean_prec: np.ndarray
    per_class_pr_auc: dict[int, float]
    # lang code -> (rec_grid, mean_prec, pr_auc, n_rows)
    lang_curves: dict[str, tuple[np.ndarray, np.ndarray, float, int]] = field(default_factory=dict)

    @property
    def lang_pr_aucs(self) -> dict[str, float]:
        """Language code -> PR-AUC of that language's macro curve (from lang_curves)."""
        return {lang: c[2] for lang, c in self.lang_curves.items()}


def compute_head_pr(
    head: str,
    y_true: np.ndarray,
    proba: np.ndarray,
    lang_ids: Optional[np.ndarray] = None,
    lang_labels: Optional[Mapping[int, str]] = None,
) -> HeadPR:
    """Macro PR-AUC overall and per language from a score matrix.

    `proba` is (n, K) with column j scoring class id j, as the transformer eval loops
    emit it; only the columns of classes present in `y_true` are used, so an absent class
    never contributes an undefined (zero-support) curve. A language slice is skipped
    when it has fewer rows than classes or a single class, the gate _compute_pr_curves
    applies for tf4. Without `lang_ids` only the overall curve is computed."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2 or len(proba) != len(y_true):
        raise ValueError(f"proba {proba.shape} does not match y_true {y_true.shape}")
    classes = np.unique(y_true)
    if len(classes) < 2:
        raise ValueError(f"head {head!r}: PR-AUC needs at least two classes in y_true")
    if classes.max() >= proba.shape[1]:
        raise ValueError(f"head {head!r}: class id {classes.max()} outside proba width")
    rec, prec, macro, per_class = _slice_pr(y_true, proba, classes)
    per_class = {int(classes[i]): v for i, v in per_class.items()}
    result = HeadPR(head, macro, rec, prec, per_class)

    if lang_ids is not None:
        lang_ids = np.asarray(lang_ids)
        if len(lang_ids) != len(y_true):
            raise ValueError("lang_ids must align with y_true")
        labels = lang_labels or {}
        for lang_id, mask in iter_lang_slices(lang_ids, min_samples=1):
            present = np.unique(y_true[mask])
            if mask.sum() < len(classes) or len(present) < 2:
                log.warning(
                    "PR-AUC %s/%s: %d rows, %d classes in the slice, skipped",
                    head,
                    labels.get(int(lang_id), lang_id),
                    int(mask.sum()),
                    len(present),
                )
                continue
            # remap to local columns so absent classes drop out of the slice
            l_rec, l_prec, l_auc, _ = _slice_pr(y_true[mask], proba[mask], present)
            result.lang_curves[labels.get(int(lang_id), f"lang_{int(lang_id)}")] = (
                l_rec,
                l_prec,
                l_auc,
                int(mask.sum()),
            )
    return result


def _slice_pr(y_true: np.ndarray, proba: np.ndarray, present: np.ndarray):
    """compute_macro_pr over the `present` class ids only: labels and score columns are
    both remapped to 0..len(present)-1, and per-class AUCs keyed by position."""
    local = np.asarray(np.searchsorted(present, y_true))
    return compute_macro_pr(local, proba[:, present], np.arange(len(present)))


def pr_metrics(result: HeadPR) -> dict[str, float]:
    """Canonical `test__pr_auc__{head}__{lang}__m` metrics for one head."""
    out = {test_metric_key(METRIC_PR_AUC, result.head, LANG_ALL): float(result.macro_pr_auc)}
    for lang, auc_value in result.lang_pr_aucs.items():
        out[test_metric_key(METRIC_PR_AUC, result.head, lang)] = float(auc_value)
    return out


def content_hash(y_true: np.ndarray, proba: np.ndarray, row_id: Optional[np.ndarray] = None) -> str:
    """10 hex chars over the scored arrays: identical predictions give the identical file
    name (so a re-run rewrites rather than duplicates), different predictions never collide.
    Hashed at the stored float16 precision so a reload from the artifact agrees with the
    in-process arrays."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(y_true, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(proba, dtype=np.float16).tobytes())
    if row_id is not None:
        h.update(np.ascontiguousarray(row_id, dtype=np.int64).tobytes())
    return h.hexdigest()[:10]


def figure_path(corpus: str, head: str, family: str, digest: str, fig_dir: Path = FIG_DIR) -> Path:
    """PNG path of one head's PR figure, <fig_dir>/<corpus>_<head>_<family>_pr_curve_<digest>.png;
    `digest` is the content digest head_results returns, so figures of different predictions do
    not overwrite each other."""
    return fig_dir / f"{corpus}_{head}_{family}_pr_curve_{digest}.png"


def write_figure(result: HeadPR, title: str, out_path: Path) -> Path:
    """Plot `result` (the overall macro curve and one curve per language) under `title` to
    `out_path` (plot_and_save_pr_curves), creating the directory; returns the path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_and_save_pr_curves(
        result.rec_grid,
        result.mean_prec,
        result.macro_pr_auc,
        [(lang, c[0], c[1], c[2]) for lang, c in result.lang_curves.items()],
        title,
        out_path,
    )
    return out_path


def head_results(
    predictions: Mapping[str, dict],
    corpus: str,
    lang_labels: Optional[Mapping[int, str]] = None,
) -> dict[str, tuple[HeadPR, str]]:
    """{head: (HeadPR, content digest)} for every head whose record carries proba.
    Language ids come from the test split via row_id; without row_id (older artifacts)
    only the overall curve is computed."""
    labels = GLOBAL_LANG_VOCAB if lang_labels is None else lang_labels
    test_langs: Optional[np.ndarray] = None
    out: dict[str, tuple[HeadPR, str]] = {}
    for head, rec in sorted(predictions.items()):
        if rec.get("proba") is None:
            log.warning("PR-AUC %s: no proba in the predictions, skipped", head)
            continue
        langs = None
        if rec.get("row_id") is not None:
            if test_langs is None:
                test_langs = TFIDFDataset.load(corpus=corpus, split="test").lang_ids
            langs = test_langs[np.asarray(rec["row_id"])]
        result = compute_head_pr(head, rec["y_true"], rec["proba"], langs, labels)
        out[head] = (result, content_hash(rec["y_true"], rec["proba"], rec.get("row_id")))
    return out


def log_run_pr_curves(
    predictions: Mapping[str, dict],
    corpus: str,
    family: str,
    arch: str,
    run_id: Optional[str] = None,
    client=None,
    fig_dir: Path = FIG_DIR,
) -> dict[str, float]:
    """Compute PR-AUC metrics and figures for every head and log them to MLflow:
    on the active run when `run_id` is None, otherwise on that finished run through
    `client`. Returns the metrics logged. Raises on failure, the stage wraps this
    best-effort."""
    # pylint: disable=import-outside-toplevel
    import mlflow

    metrics: dict[str, float] = {}
    figures: list[Path] = []
    for head, (result, digest) in head_results(predictions, corpus).items():
        metrics.update(pr_metrics(result))
        figures.append(
            write_figure(
                result,
                f"{head} {corpus} {family} ({arch})",
                figure_path(corpus, head, family, digest, fig_dir),
            )
        )
    if run_id is None:
        mlflow.log_metrics(metrics)
        for fig in figures:
            mlflow.log_artifact(str(fig), artifact_path=PLOTS_ARTIFACT_PATH)
    else:
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        client.log_batch(run_id, metrics=[Metric(k, v, now, 0) for k, v in metrics.items()])
        for fig in figures:
            client.log_artifact(run_id, str(fig), artifact_path=PLOTS_ARTIFACT_PATH)
    return metrics
