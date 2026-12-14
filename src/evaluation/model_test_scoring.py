"""
model_test_scoring.py: TEST-split scoring for transformer checkpoints.

Not training-specific: these functions reconstruct an already-trained
checkpoint (sh3's shared encoder or uh3's ensemble combiner) and score it on
the held-out TEST split. Checkpoint loading/cache building itself
(build_embedding_cache, load_ensemble_checkpoint) stays in
src/model/transformer_worker.py since those are also used by training-time code
paths (run_ensemble_trial, run_trial, assemble_ensemble_model), only the
TEST-split evaluation entry points live here. Family-dispatched checkpoint
reload itself (load_transformer_checkpoint) lives in src/model/training_loop.py.
"""

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.config.etl import GLOBAL_LANG_VOCAB
from src.config.model import CORPUS_ENSEMBLE_HEADS, ensemble_family_key
from src.evaluation import scoring as eval_
from src.model import transformer_worker
from src.model.model_helpers import run_ensemble_eval_loop
from src.model.training_loop import (
    HEAD_GLOBAL,
    _compute_head_metrics,
    accumulate_lang_metrics,
    evaluate,
)
from src.schema.data_models_transformers import (
    EnsembleEmbeddingDataset,
    ProcessedDataset,
    torch_collate_fn,
)
from src.schema.mlflow_naming import METRIC_BASES, MetricKey, TestMetricKey


def _split_for(rows: Optional[np.ndarray]) -> str:
    """Which split to load: TEST by default, or TRAIN when `rows` names the
    phase-4 validation slice (src/evaluation/scoring.py::validation_row_ids)."""
    return "test" if rows is None else "train"


def _to_absolute_row_ids(predictions: Dict[str, dict], rows: Optional[np.ndarray]) -> None:
    """evaluate()/run_ensemble_eval_loop report positions within the loader's
    dataset; over a Subset(rows) those are positions into `rows`, so map them back
    to absolute split indices (in place). No-op on the full test split."""
    if rows is None:
        return
    for pred in predictions.values():
        pred["row_id"] = rows[pred["row_id"]].astype(np.int64)


def evaluate_ensemble_on_test(
    family: str,
    corpus: str,
    checkpoint_path: Path,
    device: torch.device,
    return_predictions: bool = False,
    rows: Optional[np.ndarray] = None,
    cache_root: Optional[Path] = None,
    specialist_dir: Optional[Path] = None,
    processed_root: Optional[Path] = None,
) -> Union[dict, tuple[dict, dict]]:
    """Score the uh3 combiner checkpoint on the corpus TEST split's cached
    embeddings (building the cache first if it doesn't exist yet). Used by the
    uh4 evaluation stage: the ensemble analogue of evaluate_checkpoint_on_test,
    over cached embeddings rather than a shared-encoder checkpoint's raw-text
    forward pass.

    rows: score these TRAIN-split rows instead (phase 4's validation slice, for
    soft-voting weights): same model, same outputs, different rows.

    return_predictions=True also returns a second element: per-head
    {"y_true", "y_pred", "row_id", "proba"}, for model_significance.py's McNemar
    comparator and model_voting.py: row_id is each surviving prediction's absolute
    index in the scored split (stable, since the loader below is shuffle=False),
    used to verify two runs' predictions are row-aligned to the same rows rather
    than just label-multiset equal. Default False preserves the original
    metrics-only return.

    processed_root: encode the tokenised split under this root instead of PROCESSED_DATA
    (the raw-text test twin, src/evaluation/model_raw_test.py), into `cache_root`.
    Only the scored split is built then, since the other root has no train split.
    """
    heads = CORPUS_ENSEMBLE_HEADS[corpus]
    # cache_root/specialist_dir: a phase-four seed replicate's own specialists and cache
    # (None = the promoted ones under checkpoints/ and data/ensemble/)
    transformer_worker.build_embedding_cache(
        corpus,
        family,
        device,
        checkpoint_dir=specialist_dir,
        out_root=cache_root,
        processed_root=processed_root,
        splits=("train", "test") if processed_root is None else (_split_for(rows),),
    )  # no-op if the cache already exists
    family_key = ensemble_family_key(corpus, family)
    data = EnsembleEmbeddingDataset.load(
        corpus=corpus, family=family_key, split=_split_for(rows), root=cache_root
    )
    # Per-head embedding width - see run_ensemble_trial's identical comment.
    hidden_size = {h: data.embeddings[h].shape[1] for h in heads}

    head = (
        transformer_worker.load_ensemble_checkpoint(checkpoint_path, corpus, hidden_size)
        .to(device)
        .eval()
    )
    scored = data if rows is None else Subset(data, rows.tolist())
    loader = DataLoader(scored, batch_size=128, shuffle=False, collate_fn=torch_collate_fn)

    out = run_ensemble_eval_loop(head, loader, heads, device)

    metrics = _compute_head_metrics(out.preds, out.labels)
    metrics.update(
        accumulate_lang_metrics(out.preds, out.labels, out.langs, lang_vocab=GLOBAL_LANG_VOCAB)
    )
    if return_predictions:
        predictions = {
            key: {
                "y_true": np.asarray(out.labels[key], dtype=np.int64),
                "y_pred": np.asarray(y_pred, dtype=np.int64),
                "row_id": np.asarray(out.row_ids[key], dtype=np.int64),
                "proba": out.probs[key],
            }
            for key, y_pred in out.preds.items()
        }
        _to_absolute_row_ids(predictions, rows)
        return metrics, predictions
    return metrics


def evaluate_checkpoint_on_test(
    family: str,
    corpus: str,
    checkpoint_path: Path,
    device: torch.device,
    return_predictions: bool = False,
    rows: Optional[np.ndarray] = None,
    processed_root: Optional[Path] = None,
) -> Union[dict, tuple[dict, dict]]:
    """Reconstruct a phase-3 best checkpoint and score it on the corpus TEST split.

    Returns per-head test metrics as canonical {base}__<head>__<lang>__m keys
    (f1/accuracy/recall, both the "all"-scoped aggregate and, when the test split
    carries a language_encoded column, per-language breakdowns via the same
    accumulate_lang_metrics machinery training_loop.evaluate applies whenever it
    is given val_lang_ids) from training_loop.evaluate.
    Used by the sh4 shared-encoder evaluation stage. (The uh4 ensemble path scores
    on cached embeddings and is handled separately.)

    rows: score these TRAIN-split rows instead (phase 4's validation slice, for
    soft-voting weights).

    return_predictions=True also returns a second element: per-head
    {"y_true", "y_pred", "row_id", "proba"}, for model_significance.py's McNemar
    comparator (row_id lets it verify row-alignment between two runs'
    predictions, not just label-multiset equality) and model_voting.py. Default False
    preserves the original metrics-only return.

    processed_root: read the tokenised split from this root instead of PROCESSED_DATA
    (the raw-text test twin, src/evaluation/model_raw_test.py).
    """
    model = transformer_worker.load_transformer_checkpoint(checkpoint_path).to(device)
    cfg = model.cfg

    data = ProcessedDataset.load(
        corpus=corpus,
        model_key=cfg.model_name,
        split=_split_for(rows),
        max_len=cfg.max_seq_length,
        inp_key=cfg.input_key,
        root=processed_root,
    )
    idx = list(range(len(data))) if rows is None else rows.tolist()
    class_counts = {h: data.class_counts_for(h, idx) for h in cfg.num_classes}
    _, child_weight = cfg.resolved_weights
    lang_tensor = data.labels.get("language_encoded")
    lang_ids = lang_tensor.numpy()[idx] if lang_tensor is not None else None

    scored = data if rows is None else Subset(data, idx)
    loader = DataLoader(scored, batch_size=64, shuffle=False, collate_fn=torch_collate_fn)
    model.eval()
    if return_predictions:
        metrics, _, predictions = evaluate(
            model,
            loader,
            corpus,
            device,
            val_lang_ids=lang_ids,
            class_counts=class_counts,
            child_weight=child_weight,
            return_predictions=True,
        )
        _to_absolute_row_ids(predictions, rows)
        return metrics, predictions
    metrics, _ = evaluate(
        model,
        loader,
        corpus,
        device,
        val_lang_ids=lang_ids,
        class_counts=class_counts,
        child_weight=child_weight,
    )
    return metrics


def scored_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    """The canonical f1/accuracy/recall keys of an evaluate_*_on_test metrics dict, as floats
    (what sh4/uh4 and the raw-test check log and report; other keys are dropped)."""
    return {
        k: float(v)
        for k, v in metrics.items()
        if (mk := MetricKey.parse(k)) is not None and mk.base in METRIC_BASES
    }


def _eval_metric_names(metrics: Dict[str, float]) -> Dict[str, float]:
    """Prefix training_loop.evaluate's canonical f1/accuracy/recall keys into the
    eval namespace, `{base}__<head>__<lang>__<agg>` -> `test__{base}__<head>__<lang>__<agg>`,
    via TestMetricKey (src.schema.mlflow_naming) rather than hand-built f-string prefixing.

    Accepts both the language-unscoped aggregate and per-language keys (uh4's
    evaluate_ensemble_on_test emits both, via accumulate_lang_metrics), both are
    canonical MetricKey forms, just at different `lang` slots. evaluate() already
    emits canonical names, so this only scopes them to the test split. Anything
    unparseable raises rather than being coerced: the same reason
    mlflow_logging._validate_trial_metrics raises."""
    out: Dict[str, float] = {}
    for k, v in metrics.items():
        mk = MetricKey.parse(k)
        if mk is None or mk.base not in METRIC_BASES:
            raise ValueError(f"expected a canonical f1/accuracy/recall key, got {k!r}")
        out[str(TestMetricKey(mk))] = float(v)
    return out


def _baseline_metric_names(predictions: Dict[str, dict]) -> Dict[str, float]:
    """Per-head + global (mean-of-heads, mirroring the global aggregation in
    training_loop._compute_head_metrics) uninformed-baseline metrics, via
    TestMetricKey (majority-class and random-guess baselines)."""
    out: Dict[str, float] = {}
    per_head = {h: eval_.compute_uninformed_baseline(p["y_true"]) for h, p in predictions.items()}
    for head, b in per_head.items():
        out[str(TestMetricKey(MetricKey("accuracy", head, agg="bm")))] = b["majority_accuracy"]
        out[str(TestMetricKey(MetricKey("f1", head, agg="br")))] = b["random_macro_f1"]
    if per_head:
        out[str(TestMetricKey(MetricKey("accuracy", HEAD_GLOBAL, agg="bm")))] = sum(
            b["majority_accuracy"] for b in per_head.values()
        ) / len(per_head)
        out[str(TestMetricKey(MetricKey("f1", HEAD_GLOBAL, agg="br")))] = sum(
            b["random_macro_f1"] for b in per_head.values()
        ) / len(per_head)
    return out
