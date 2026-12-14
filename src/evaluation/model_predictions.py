"""
src/evaluation/model_predictions.py: the per-row test predictions every phase-four comparison
reads. Saving, loading and logging them as an MLflow artifact (log_predictions_artifact and its
loader), the row-alignment check two runs' predictions must pass before they are compared
(_assert_aligned, MisalignedPredictionsError), and fetching them from the store
(_fetch_predictions, _fetch_required, MissingCopiesError) for the eval runs _list_eval_runs finds.

McNemar (model_significance.py) and the macro-F1 bootstrap (model_bootstrap.py) compare two
classifiers on the SAME test rows: the paired-predictions precondition tf4/sh4/uh4
(src/hpo/hpo_stage_tfidf.py, src/hpo/hpo_stage_transformer.py) satisfy by logging a
`predictions` MLflow artifact at eval time.
"""

import hashlib
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import mlflow
import numpy as np

from src.evaluation.model_runs import eval_runs
from src.schema.mlflow_naming import (
    CLEANED_SPLIT,
    RAW_SPLIT,
    REPLICATE_IDX_TAG,
    VAL_SPLIT,
    predictions_logged_tag,
)

log = logging.getLogger(__name__)

Design = tuple[str, str]  # (arch, family), e.g. ("shared", "xlmr")
Copies = dict[Design, list[dict[str, dict[str, np.ndarray]]]]
# One design's test predictions by replicate index (0-based), or None for a one-copy design.
IndexedCopies = Mapping[Optional[int], Mapping[str, Mapping[str, np.ndarray]]]


class MisalignedPredictionsError(ValueError):
    """Two runs' persisted predictions are not row-aligned to the same test rows."""


# ---------------------------------------------------------------------------
# Persisting/loading per-instance predictions
# ---------------------------------------------------------------------------


def _row_hash(y_true: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(y_true).tobytes()).hexdigest()


def save_predictions_artifact(
    predictions: dict[str, dict[str, np.ndarray]], out_path: Path
) -> Path:
    """Write per-head y_true/y_pred(/row_id) to a compressed .npz at out_path.

    row_id is optional per head (a stable per-row identity: the test split's
    absolute dataset index at every current call site) so two runs' predictions
    can be verified row-aligned to the same test rows, not just label-multiset
    equal (see _assert_aligned). Older artifacts logged before row_id existed
    simply omit it: load_predictions_artifact/_assert_aligned fall back to the
    y_true-hash check when it's missing on either side.

    proba is optional per head too: the (n, K) per-class probability matrix soft
    voting (src/evaluation/model_voting.py) averages, stored as float16 to keep the
    artifact small. Absent for estimators without predict_proba and for
    artifacts logged before it existed."""
    payload = {}
    for head, d in predictions.items():
        payload[f"{head}__y_true"] = np.asarray(d["y_true"])
        payload[f"{head}__y_pred"] = np.asarray(d["y_pred"])
        if "row_id" in d:
            payload[f"{head}__row_id"] = np.asarray(d["row_id"])
        if d.get("proba") is not None:
            payload[f"{head}__proba"] = np.asarray(d["proba"], dtype=np.float16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_predictions_artifact(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read a .npz written by save_predictions_artifact back into the same
    {head: {"y_true": ndarray, "y_pred": ndarray[, "row_id"][, "proba"]}} shape,
    recovering head names from the "{head}__y_true"/"{head}__y_pred" key
    convention. "row_id"/"proba" are included only when the artifact was written
    with them (proba comes back as float32)."""
    data = np.load(path)
    heads = sorted({k.rsplit("__", 1)[0] for k in data.files})
    out: dict[str, dict[str, np.ndarray]] = {}
    for h in heads:
        head_data = {"y_true": data[f"{h}__y_true"], "y_pred": data[f"{h}__y_pred"]}
        if f"{h}__row_id" in data.files:
            head_data["row_id"] = data[f"{h}__row_id"]
        if f"{h}__proba" in data.files:
            head_data["proba"] = data[f"{h}__proba"].astype(np.float32)
        out[h] = head_data
    return out


# The predictions artifact folder of each split (mlflow_naming.CLEANED_SPLIT and siblings).
_PREDICTION_ARTIFACT_PATHS = {
    CLEANED_SPLIT: "predictions",
    VAL_SPLIT: "predictions_val",
    RAW_SPLIT: "predictions_test_raw",
}


def log_predictions_artifact(
    predictions: dict[str, dict[str, np.ndarray]],
    corpus: str,
    arch: str,
    family: str,
    split: str = CLEANED_SPLIT,
) -> None:
    """Save predictions to a temp .npz and log it on the active MLflow run under
    the split's artifact path ('predictions' / 'predictions_val'). A test-split
    artifact also tags the run predictions_logged=true so compare_all() can find
    it. Must be called inside an open mlflow run (mirrors the existing
    final_model logging in tf4/sh4/uh4's stage .run())."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{corpus}_{arch}_{family}_predictions_{split}.npz"
        save_predictions_artifact(predictions, path)
        mlflow.log_artifact(str(path), artifact_path=_PREDICTION_ARTIFACT_PATHS[split])
    mlflow.set_tag(predictions_logged_tag(split), "true")


# ---------------------------------------------------------------------------
# Cross-run / cross-architecture comparison
# ---------------------------------------------------------------------------


@dataclass
class RunInfo:
    """Identity of one phase-four eval run in a comparison: stage "tf4" | "sh4" | "uh4",
    arch (the `arch` tag, e.g. "tfidf" | "shared" | "independent" | "voting"), family
    (the model_name tag) and corpus."""

    run_id: str
    stage: str
    arch: str
    family: str
    corpus: str
    replicate_idx: Optional[int] = None  # set only on phase-four seed replicates


def _assert_aligned(
    y_true_a: np.ndarray,
    y_true_b: np.ndarray,
    context: str,
    row_id_a: Optional[np.ndarray] = None,
    row_id_b: Optional[np.ndarray] = None,
) -> None:
    """Row-alignment check. Prefers comparing row_id (each run's actual test-row
    identity) when both sides have it: two runs with the SAME label multiset in a
    DIFFERENT row order pass the old y_true-hash check undetected, which row_id
    catches. Falls back to the y_true hash (with a warning) when either side lacks
    row_id: predictions logged before row_id existed, or a stage that doesn't
    persist it yet."""
    if len(y_true_a) != len(y_true_b):
        raise MisalignedPredictionsError(
            f"{context}: row count mismatch ({len(y_true_a)} vs {len(y_true_b)}) — "
            "predictions are not from the same test split"
        )
    if row_id_a is not None and row_id_b is not None:
        if not np.array_equal(row_id_a, row_id_b):
            raise MisalignedPredictionsError(
                f"{context}: row_id arrays differ — predictions are not row-aligned "
                "to the same test rows"
            )
        return
    log.warning(
        "%s: row_id missing on at least one side — falling back to a y_true-hash "
        "alignment check, which cannot detect same-labels-different-row-order",
        context,
    )
    if _row_hash(y_true_a) != _row_hash(y_true_b):
        raise MisalignedPredictionsError(
            f"{context}: y_true arrays differ — predictions are not row-aligned "
            "to the same test split"
        )


def _fetch_predictions(
    client: mlflow.MlflowClient, run_id: str, split: str = CLEANED_SPLIT
) -> dict[str, dict[str, np.ndarray]]:
    local_dir = Path(client.download_artifacts(run_id, _PREDICTION_ARTIFACT_PATHS[split]))
    npz_files = sorted(local_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No {split} predictions artifact found for run {run_id}")
    return load_predictions_artifact(npz_files[0])


class MissingCopiesError(RuntimeError):
    """A design of the comparison set has a run whose test predictions cannot be read (e.g. a
    Colab run not yet synced home). Raised instead of comparing a silently reduced set."""


def _fetch_available(
    client: mlflow.MlflowClient, run_ids: list[str], split: str = CLEANED_SPLIT
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """{run_id: predictions} for every run whose artifact can be read; an unreadable one is left
    out with a warning. Callers that compare designs go through `_fetch_required`, which turns
    a gap into an error unless the caller allows a reduced set."""
    out = {}
    for run_id in run_ids:
        try:
            out[run_id] = _fetch_predictions(client, run_id, split)
        except (FileNotFoundError, mlflow.exceptions.MlflowException) as exc:
            log.warning("skipping run %s: %s", run_id, exc)
    return out


def _fetch_required(
    client: mlflow.MlflowClient,
    run_ids: list[str],
    what: str,
    allow_reduced: bool = False,
    split: str = CLEANED_SPLIT,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """`_fetch_available`, but a run that cannot be read raises MissingCopiesError naming `what`
    (the design) and the run ids, unless `allow_reduced` (then it is left out with a warning)."""
    found = _fetch_available(client, run_ids, split)
    missing = [r for r in run_ids if r not in found]
    if missing:
        message = f"{what}: predictions of run(s) {', '.join(missing)} cannot be read"
        if not allow_reduced:
            raise MissingCopiesError(message + " (sync the artifacts, or pass allow_reduced=True)")
        log.warning("%s; comparing a reduced set", message)
    return found


def _list_eval_runs(
    client: mlflow.MlflowClient, experiment_id: str, corpus: str, replicates: bool = False
) -> list[RunInfo]:
    """Eval runs that logged test predictions. Seed replicates (tagged replicate_of) are kept
    out of the main sweep, so each design is compared once, on its promoted model;
    `replicates=True` returns only them, for compare_replicates."""
    runs = eval_runs(
        client, experiment_id, corpus, replicates=replicates, predictions_logged=True
    )
    infos = []
    for run in runs:
        stage = run.data.tags["stage"]
        idx = run.data.tags.get(REPLICATE_IDX_TAG)
        infos.append(
            RunInfo(
                run_id=run.info.run_id,
                stage=stage,
                arch=run.data.tags.get("arch", stage),
                family=run.data.tags.get("model_name", stage),
                corpus=corpus,
                replicate_idx=int(idx) if idx is not None else None,
            )
        )
    return infos


def _report_unread(unread: Mapping[Design, list[str]], corpus: str, allow_reduced: bool) -> None:
    """Raise MissingCopiesError for the designs none of whose runs in `unread` could be read,
    unless `allow_reduced` (then a warning: those designs are left out)."""
    if not unread:
        return
    message = "; ".join(
        f"{corpus} design {'/'.join(k)}: run(s) {', '.join(r)}" for k, r in unread.items()
    )
    if not allow_reduced:
        raise MissingCopiesError(f"no readable predictions for {message}")
    log.warning("no readable predictions for %s; design left out", message)
