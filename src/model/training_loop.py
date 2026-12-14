"""
src/model/training_loop.py: unified train/eval loop (subword + ByT5), batch/label helpers,
metric computation, early stopping, the LR schedule, and checkpoint reload.

Any function here must be usable by stage-1, stage-2, and final-training
scripts for both subword (mBERT / XLM-R) and ByT5 without modification.

Used chiefly by src/model/transformer_worker.py (the per-trial fit loop) and
src/evaluation/model_test_scoring.py (test scoring); voting, the latency and compute-cost
benchmarks and the HPO stages import it too. Metric keys follow
src/schema/mlflow_naming.py's MetricKey; device/precision helpers live in
src/model/train_runtime.py.
"""

import math
from pathlib import Path
from typing import FrozenSet, Literal, Optional, Tuple, Union, overload

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config.etl import ABSENT_LABEL, CORPUS_SPECS, GLOBAL_LANG_VOCAB
from src.config.model import FAMILY_KIND
from src.evaluation.scoring import base_scores, distribution_metrics, iter_lang_slices
from src.model.byt5_model import ByT5Classifier
from src.model.subword_model import SubwordEncoder
from src.model.train_runtime import autocast_ctx
from src.schema.mlflow_naming import AGG_MEAN, LANG_ALL, METRIC_BASES, MetricKey
from src.schema.training import TransformerEncoderConfig

# ---------------------------------------------------------------------------
# Checkpoint reload - reconstruct a frozen specialist from a saved checkpoint
#
# _update_pool() (src/model/transformer_worker.py) saves {"state_dict", "metrics", "hp"}
# per retained checkpoint (sh-stage/uh1/uh3 alike); nothing previously read one of
# these files back as a standalone, loadable model. These two loaders close that gap
# - needed to reload a specialist
# trained with active_heads (see train_epoch() below) as a frozen component of an
# Option-A ensemble (src/model/subword_model.py's EnsembleSubwordEncoder /
# src/model/byt5_model.py's EnsembleByT5Classifier).
# ---------------------------------------------------------------------------


def _load_checkpoint_blob(path: Path, mmap: bool = False) -> Tuple[dict, dict, dict]:
    """torch.load a checkpoint saved by _update_pool (every sh-stage/uh1/uh3 trial-loop
    call site: sh-stage's `run_trial`, uh1's `run_specialist_trial`, uh3's
    `run_ensemble_trial`: saves {"state_dict", "metrics", "hp"} through it), returning
    (state_dict, hp, metrics). Shared by load_subword_checkpoint/load_byt5_checkpoint
    here and load_ensemble_checkpoint in transformer_worker.py, only this torch.load/
    dict-unpacking boilerplate is common; each loader still builds its own family-
    specific *Config and constructs its own model class afterward. `mmap` maps the
    tensors from the file instead of reading them into process memory (page cache the
    kernel can reclaim), for callers that copy them into a model right away."""
    blob = torch.load(path, map_location="cpu", mmap=mmap)
    return blob["state_dict"], blob["hp"], blob.get("metrics", {})


def _checkpoint_cfg_kwargs(hp: dict, corpus: str) -> dict:
    """TransformerEncoderConfig fields, read the same way for either family: byt5 and
    subword trials share one config class (src/schema/training.py, model_name is what
    distinguishes them), so every field here must be populated identically for both
    rather than letting load_subword_checkpoint/load_byt5_checkpoint each hand-pick a
    subset (that asymmetry previously left load_byt5_checkpoint silently ignoring
    hp["max_seq_length"]/hp["input"] and always reconstructing with the class
    defaults instead of what was actually trained)."""
    return {
        "corpus": corpus,
        "model_name": hp["model_name"],
        "dropout": float(hp["dropout"]),
        "cascade_mode": hp.get("cascade_mode", "independent"),
        # unfrozen_layers is the current hp-dict key; freeze_layers is its
        # pre-rename name - checkpoints saved before the rename still carry it.
        "unfreeze_encoder_layers": int(hp.get("unfrozen_layers", hp.get("freeze_layers", 0))),
        "gradient_checkpointing": bool(hp.get("gradient_checkpointing", False)),
        "max_seq_length": int(hp["max_seq_length"]),
        "input_key": hp.get("input", "full"),
        "layer_aggregation": hp.get("layer_aggregation", "last"),
        "n_layers": int(hp.get("n_layers", 1)),
        # Must match what was trained: fusion_point="post" builds a
        # PostClassifierHierarchicalHead with different module names than the
        # default "pre" HierarchicalHead, so rebuilding as "pre" would fail
        # load_state_dict below rather than silently mis-load.
        "fusion_point": hp.get("fusion_point", "pre"),
    }


def load_transformer_checkpoint(
    path: Path, low_memory: bool = False
) -> Union[SubwordEncoder, ByT5Classifier]:
    """Reconstruct a frozen specialist from a checkpoint path.
    (src/model/transformer_worker.py, src/evaluation/model_test_scoring.py, src/hpo/hpo_stage_transformer.py).
    `low_memory` memory-maps the checkpoint (_load_checkpoint_blob(mmap=True)), so the
    process holds the weights once, in the model, instead of twice while they are copied
    in (a 2.2 GB ByT5 checkpoint otherwise peaks at about twice that); the model's own
    weights are unchanged and fully in memory."""
    parts = path.parent.parts
    corpus = parts[-2]
    state_dict, hp, _ = _load_checkpoint_blob(path, mmap=low_memory)
    cfg = TransformerEncoderConfig(**_checkpoint_cfg_kwargs(hp, corpus))
    if cfg.is_byt5:
        model = ByT5Classifier(cfg)
    else:
        model = SubwordEncoder(cfg)
    model.load_state_dict(state_dict)
    del state_dict
    return model


# ---------------------------------------------------------------------------
# Batch helpers - shared by both families
# ---------------------------------------------------------------------------
#
# build_label_dict (subword) and build_byt5_label_dict were two separate
# functions, both hardcoding head names / batch column names in some form. A
# corpus's ProcessedDataset batch always carries a "label_{head}" column per
# head in CORPUS_HEAD_MAP (utils/model.py - the ETL-side truth for
# which raw columns exist; absent ones are -1/ABSENT_LABEL-filled, not
# missing, see src/etl/load_model.py's _extract_labels), so no separate
# batch-column-name mapping is needed: CorpusSpec.head_classes already lists
# exactly the heads this corpus's model builds (MultiLabelHead/
# HierarchicalHead iterate it to construct their classifiers), and the batch
# key for each is always "label_" + that head name.
def build_label_batch(
    batch: dict[str, torch.Tensor],
    corpus: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Map raw batch keys → per-head label dict expected by multilabel_loss,
    driven by CorpusSpec.head_classes: the same head set the model's own
    heads are built from, so labels and logits always agree on keys."""
    return {
        head: batch[f"label_{head}"].to(device, non_blocking=True)
        for head in CORPUS_SPECS[corpus].head_classes
        if f"label_{head}" in batch
    }


def true_parent_labels(labels: dict[str, torch.Tensor], corpus: str) -> dict[str, torch.Tensor]:
    """{parent level: Long (B,)} true labels of every cascade parent of `corpus`
    (CorpusSpec.cascade's values), taken from one batch's full label dict (build_label_batch,
    before any active_heads filter): what teacher forcing feeds HierarchicalHead in place of
    the parent's own prediction. Empty for a flat corpus.

    Raises:
        ValueError: naming the parent level when the batch lacks its labels or a row carries
            ABSENT_LABEL there, since a true parent class does not exist for that row.
    """
    parents: dict[str, torch.Tensor] = {}
    for parent in sorted(set(CORPUS_SPECS[corpus].cascade.values())):
        if parent not in labels:
            raise ValueError(f"teacher forcing needs the true {parent!r} labels; batch has none")
        if bool((labels[parent] == ABSENT_LABEL).any()):
            raise ValueError(
                f"teacher forcing is undefined for rows without a {parent!r} label "
                f"(ABSENT_LABEL={ABSENT_LABEL}) in corpus {corpus!r}"
            )
        parents[parent] = labels[parent]
    return parents


# ---------------------------------------------------------------------------
# Training epoch - unified (subword + ByT5)
# ---------------------------------------------------------------------------
#
# train_epoch/evaluate call model.forward(...) directly - both families share
# an identical forward() signature/return contract ({"logits":..., "loss":...},
# HF ModelOutput-style) via MultiLabelHead/HierarchicalHead, so no per-family
# adapter object is needed; `corpus` is passed straight through to
# build_label_batch(batch, corpus, device).
#
# class_counts/child_weight/parent_labels are trial/split-scoped - explicit
# arguments here, never stored on the model or a config object (the config.get(...)
# call this replaced was a bug: TransformerEncoderConfig/ByT5EncoderConfig are
# dataclasses, not dicts, so .get() would AttributeError; and class_counts/
# parent_labels were never config fields to begin with - class_counts comes
# from the training split, parent_labels from teacher-forcing at call time,
# neither is a static hyperparameter). This call-scoping (not storing them on the
# model/config) keeps trial-specific loss config out of a persisted checkpoint.


# Each arg is a distinct training knob (precision/scheduler/loss-shaping) - see
# the docstring below for why several can't be folded into the model/config.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def train_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    corpus: str,
    device: torch.device,
    scheduler=None,
    clip_norm: float = 1.0,
    active_heads: Optional[FrozenSet[str]] = None,
    scaler: Optional["torch.amp.GradScaler"] = None,
    batch_loss_sink: Optional[list[float]] = None,
    lr_sink: Optional[list[float]] = None,
    class_counts: Optional[dict[str, torch.Tensor]] = None,
    child_weight: Union[float, list[float]] = 1.0,
    parent_labels: Optional[dict[str, torch.Tensor]] = None,
    precision: str = "fp32",
    teacher_forcing: bool = False,
) -> float:
    """One training epoch. Returns mean train loss (per-sample mean over the epoch).

    train_loader yields ProcessedDataset batches (input_ids/attention_mask Long (B, T),
    label_{head} Long (B,)); corpus is a CORPUS_SPECS key. scheduler, when given, is
    stepped once per batch. class_counts {head: (K_head,)} are the training split's class
    counts for the inverse-frequency loss; parent_labels, a fixed {level: Long (B,)} dict
    handed unchanged to every batch's forward (no current caller passes it);
    child_weight is the per-level loss weight (see hierarchical_head_loss).

    teacher_forcing=True feeds each batch's own true parent-level labels
    (true_parent_labels, read before the active_heads filter) as parent_labels, so a
    hard-cascade child level trains on the true parent class instead of the parent's
    argmax. It raises ValueError on a batch with an absent parent label, and when a fixed
    parent_labels dict is passed as well.

    active_heads, when given, restricts which heads contribute gradient: used to
    train a single-task specialist (e.g. frozenset({"l1"})) for the Option-A
    ensemble. None (default) trains every head present in both logits and labels.

    Precision comes from TRAIN_RUNTIME (autocast_ctx); pass scaler=make_grad_scaler()
    once per trial when fp16 is in play: bf16/fp32 need none.

    batch_loss_sink, when given, gets one float appended per batch (the same
    loss.item() already read below to accumulate the epoch mean): a free way
    for the caller to build a batch-granular loss curve with no extra GPU sync.

    lr_sink, when given, gets scheduler.last_lr appended per batch: the same
    shape as batch_loss_sink, for a batch-granular LR curve alongside it. Only
    meaningful when scheduler is a WarmupCosinePlateauScheduler (or anything
    else exposing .last_lr); ignored otherwise.
    """
    if teacher_forcing and parent_labels is not None:
        raise ValueError("teacher_forcing reads each batch's true labels; pass no parent_labels")
    model.train()
    total_loss = 0.0
    total_count = 0

    for batch in train_loader:
        labels = build_label_batch(batch, corpus, device)
        if teacher_forcing:
            # From the full label dict, before the active_heads filter below.
            parent_labels = true_parent_labels(labels, corpus)
        if active_heads is not None:
            # Filter *before* the model call now that loss lives inside forward(),
            # the model only ever sees labels for the heads this trial should
            # train, so an inactive head's loss is never computed at all (not just
            # excluded after the fact).
            labels = {k: v for k, v in labels.items() if k in active_heads}
        with autocast_ctx(precision, device):
            output = model.forward(
                input_ids=batch["input_ids"].to(device, non_blocking=True),
                attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                token_type_ids=batch.get("token_type_ids"),
                labels=labels,
                parent_labels=parent_labels,
                class_counts=class_counts,
                child_weight=child_weight,
            )
            loss = output["loss"]

        optimiser.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimiser)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimiser.step()
        if scheduler is not None:
            scheduler.step()
            if lr_sink is not None:
                lr_sink.append(scheduler.last_lr)

        loss_value = loss.item()
        batch_n = batch["input_ids"].size(0)
        total_loss += loss_value * batch_n
        total_count += batch_n
        if batch_loss_sink is not None:
            batch_loss_sink.append(loss_value)

    return total_loss / max(total_count, 1)


# ---------------------------------------------------------------------------
# Full evaluation - unified (subword + ByT5)
# ---------------------------------------------------------------------------


# Not a model class method: operates generically over any model exposing the shared
# {"logits":..., "loss":...} forward() contract - including EnsembleHierarchicalHead,
# which has no natural SubwordEncoder/ByT5Classifier home to attach this to - takes
# corpus directly (see train_epoch's comment above).
# evaluate()'s two @overload stubs plus its real implementation below all
# share the same arg list - each arg is a distinct eval-time knob mirroring
# train_epoch's (see its comment above).
@overload
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    corpus: str,
    device: torch.device,
    val_lang_ids: Optional[np.ndarray] = None,
    active_heads: Optional[FrozenSet[str]] = None,
    loss_only: bool = False,
    class_counts: Optional[dict[str, torch.Tensor]] = None,
    child_weight: Union[float, list[float]] = 1.0,
    parent_labels: Optional[dict[str, torch.Tensor]] = None,
    precision: str = "fp32",
    oracle_parent: bool = False,
    *,
    return_predictions: Literal[False] = False,
) -> Tuple[dict, float]: ...


@overload
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    corpus: str,
    device: torch.device,
    val_lang_ids: Optional[np.ndarray] = None,
    active_heads: Optional[FrozenSet[str]] = None,
    loss_only: bool = False,
    class_counts: Optional[dict[str, torch.Tensor]] = None,
    child_weight: Union[float, list[float]] = 1.0,
    parent_labels: Optional[dict[str, torch.Tensor]] = None,
    precision: str = "fp32",
    oracle_parent: bool = False,
    *,
    return_predictions: Literal[True],
) -> Tuple[dict, float, dict]: ...


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    corpus: str,
    device: torch.device,
    val_lang_ids: Optional[np.ndarray] = None,
    active_heads: Optional[FrozenSet[str]] = None,
    loss_only: bool = False,
    class_counts: Optional[dict[str, torch.Tensor]] = None,
    child_weight: Union[float, list[float]] = 1.0,
    parent_labels: Optional[dict[str, torch.Tensor]] = None,
    precision: str = "fp32",
    oracle_parent: bool = False,
    *,
    return_predictions: bool = False,
) -> Union[Tuple[dict, float], Tuple[dict, float, dict]]:
    """
    Full evaluation pass; returns (metrics, val_loss), or (metrics, val_loss,
    predictions) when return_predictions=True.

    metrics contains per-head macro-F1, macro-recall, accuracy, their means, and
    per-language breakdowns when val_lang_ids is provided, keyed as
    `{base}__{head}__{lang}__{agg}` MetricKey strings, plus dist__* composition keys.
    val_lang_ids is an int (N,) array of language ids aligned with val_loader's dataset
    order (val_loader must not shuffle). loss_only=True skips
    metric accumulation entirely (the fast per-epoch validation path) and returns
    ({}, val_loss): the loss value is identical either way.

    active_heads, see train_epoch()'s docstring. When set, both the loss and the
    reported metrics are restricted to those heads; an inactive head's logits come
    from an untrained (never backpropagated) linear layer and would otherwise be
    reported as if they were a real score.

    return_predictions, when True, also returns a third element: per-head
    {"y_true", "y_pred", "row_id", "proba" (n, K softmax)} of the raw
    (non-ABSENT_LABEL) predictions accumulated below, where row_id is each
    surviving prediction's absolute position in val_loader's dataset (stable,
    since val_loader is shuffle=False at every caller). Used by
    src/evaluation/model_test_scoring.py's TEST-split scorers to persist paired predictions
    for McNemar's-test comparisons (src/evaluation/model_significance.py), whose row-alignment
    check compares row_id rather than just the label multiset: every other
    caller leaves this False and keeps the original 2-tuple contract.

    oracle_parent=True feeds each batch's true parent-level labels to the hierarchical
    child levels (true_parent_labels, as train_epoch's teacher_forcing does): the oracle
    scoring of the teacher-forcing variant. Default False scores with the model's own
    parent prediction, which is what deployment gives.
    """
    if oracle_parent and parent_labels is not None:
        raise ValueError("oracle_parent reads each batch's true labels; pass no parent_labels")
    model.eval()
    # Accumulate on GPU during the batch loop - a single .cpu() transfer happens
    # once per head after the full pass, instead of once per batch per head. The
    # previous version called logits[key].argmax(-1).cpu().tolist() inside the
    # batch loop, forcing a GPU-CPU synchronization every batch; for a validation
    # set with many small batches this synchronization cost is not free and adds
    # up across every epoch of every trial in an HPO sweep.
    all_preds_gpu: dict[str, list[torch.Tensor]] = {}
    all_labels_gpu: dict[str, list[torch.Tensor]] = {}
    all_langs_np: dict[str, list[np.ndarray]] = {}
    all_rowids_np: dict[str, list[np.ndarray]] = {}
    all_probs_gpu: dict[str, list[torch.Tensor]] = {}
    total_loss = 0.0
    total_count = 0
    sample_offset = 0

    with torch.no_grad():
        for batch in val_loader:
            labels = build_label_batch(batch, corpus, device)
            if oracle_parent:
                parent_labels = true_parent_labels(labels, corpus)
            if active_heads is not None:
                labels = {k: v for k, v in labels.items() if k in active_heads}
            with autocast_ctx(precision, device):
                output = model.forward(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    token_type_ids=batch.get("token_type_ids"),
                    labels=labels,
                    parent_labels=parent_labels,
                    class_counts=class_counts,
                    child_weight=child_weight,
                )
                logits = output["logits"]
                loss = output["loss"]

            batch_n = batch["input_ids"].size(0)
            total_loss += loss.item() * batch_n
            total_count += batch_n

            if not loss_only:
                # val_lang_ids is already a plain CPU numpy array indexed by
                # absolute sample position - slicing it costs nothing, no sync.
                batch_lang_slice = (
                    val_lang_ids[sample_offset : sample_offset + batch_n]
                    if val_lang_ids is not None
                    else None
                )
                # Absolute position in val_loader's dataset - stable since val_loader is
                # shuffle=False at every caller (train-time and test-time alike). Only
                # tracked when return_predictions actually needs it (significance.py's
                # row-alignment check), same gating as batch_lang_slice above.
                batch_rowid_slice = (
                    np.arange(sample_offset, sample_offset + batch_n)
                    if return_predictions
                    else None
                )
                for key, lbl in labels.items():
                    if key not in logits:
                        continue
                    if active_heads is not None and key not in active_heads:
                        continue
                    all_preds_gpu.setdefault(key, []).append(logits[key].argmax(-1))
                    all_labels_gpu.setdefault(key, []).append(lbl)
                    if batch_lang_slice is not None:
                        all_langs_np.setdefault(key, []).append(batch_lang_slice)
                    if batch_rowid_slice is not None:
                        all_rowids_np.setdefault(key, []).append(batch_rowid_slice)
                        # per-class probabilities for soft voting - same gating as
                        # row ids: only collected when predictions are returned
                        all_probs_gpu.setdefault(key, []).append(
                            torch.softmax(logits[key].float(), dim=-1)
                        )

            sample_offset += batch_n

    model.train()
    val_loss = total_loss / max(total_count, 1)
    if loss_only:
        return {}, val_loss

    all_preds: dict[str, list[int]] = {}
    all_labels_d: dict[str, list[int]] = {}
    all_langs: dict[str, list[int]] = {}
    all_rowids: dict[str, np.ndarray] = {}
    all_probs: dict[str, np.ndarray] = {}
    for key, preds_gpu in all_preds_gpu.items():
        preds_t = torch.cat(preds_gpu).cpu()
        labels_t = torch.cat(all_labels_gpu[key]).cpu()
        mask = labels_t != ABSENT_LABEL
        if not mask.any():
            # Match the previous per-sample-loop behavior: a head with zero valid
            # (non-ABSENT_LABEL) samples never gets a key at all, not an empty list,
            # downstream sklearn metric calls in _compute_head_metrics error/warn on
            # empty input, so omitting the key entirely is the correct prior behavior.
            continue
        all_preds[key] = preds_t[mask].tolist()
        all_labels_d[key] = labels_t[mask].tolist()
        if key in all_langs_np:
            langs_arr = np.concatenate(all_langs_np[key])
            all_langs[key] = langs_arr[mask.numpy()].astype(int).tolist()
        if key in all_rowids_np:
            rowids_arr = np.concatenate(all_rowids_np[key])
            all_rowids[key] = rowids_arr[mask.numpy()].astype(np.int64)
        if key in all_probs_gpu:
            all_probs[key] = torch.cat(all_probs_gpu[key]).cpu()[mask].numpy()

    metrics = _compute_head_metrics(all_preds, all_labels_d)
    metrics.update(
        accumulate_lang_metrics(all_preds, all_labels_d, all_langs, lang_vocab=GLOBAL_LANG_VOCAB)
    )
    # Per-trial distribution metrics - dist__lang_* (one shared val split across
    # heads, hence corpus-level not per-head) and dist__label_{head}_* (per head,
    # since each head has its own label space). Unlike accumulate_lang_metrics
    # above, these are NOT gated by min_samples: they describe the actual data
    # composition, not a threshold for whether an F1 breakdown is trustworthy.
    # Outside the strict MetricKey contract (see distribution_metrics' docstring)
    # - log_transformer_trial pops dist__ keys out before schema validation.
    if val_lang_ids is not None:
        metrics.update(distribution_metrics(val_lang_ids, "dist__lang_", GLOBAL_LANG_VOCAB))
    for head_key, head_labels in all_labels_d.items():
        metrics.update(distribution_metrics(np.array(head_labels), f"dist__label_{head_key}_"))
    if return_predictions:
        # pylint: disable=duplicate-code
        # Same y_true/y_pred packing as src.evaluation.model_test_scoring's identical block,
        # two call sites, not worth a helper for this little code.
        predictions: dict[str, dict[str, np.ndarray]] = {
            key: {
                "y_true": np.asarray(all_labels_d[key], dtype=np.int64),
                "y_pred": np.asarray(y_pred, dtype=np.int64),
                "row_id": all_rowids[key],
                "proba": all_probs[key],
            }
            for key, y_pred in all_preds.items()
        }
        return metrics, val_loss, predictions
    return metrics, val_loss


# ---------------------------------------------------------------------------
# Shared metric computation helpers
# ---------------------------------------------------------------------------


# The reserved head name for the mean-over-heads aggregate. Not a real head: no
# corpus trains a "global" output, it is the unweighted mean over whichever heads
# a trial actually scored (the retired hpo_stats engine used the same key the same way).
HEAD_GLOBAL = "global"


def _head_key(base: str, head: str) -> str:
    """One canonical head-scoped metric name, ``{base}__{head}__all__m``.

    Head-scoped metrics are never language-scoped, hence LANG_ALL unconditionally,
    log_transformer_trial's `lang` argument is "all" at every call site.
    """
    return str(MetricKey(base, head, LANG_ALL, AGG_MEAN))


# Not a model class method: pure metric math over plain prediction/label dicts, no
# model-instance dependency - reused as-is by EnsembleHierarchicalHead's eval path.
def _compute_head_metrics(
    all_preds: dict[str, list[int]],
    all_labels: dict[str, list[int]],
) -> dict[str, float]:
    """Compute f1/accuracy/recall per head, plus their mean-over-heads aggregate.

    Keys are canonical ``{base}__{head}__all__m`` names built through MetricKey;
    the mean-over-heads aggregate is scoped to the reserved ``global`` head. This
    is the producer side of the schema mlflow_logging validates, see _head_key.
    """
    metrics: dict[str, float] = {}
    for k in all_preds:
        for base, value in base_scores(all_labels[k], all_preds[k]).items():
            metrics[_head_key(base, k)] = value

    head_keys = list(all_preds.keys())
    for base in METRIC_BASES:
        global_key = _head_key(base, HEAD_GLOBAL)
        metrics[global_key] = (
            sum(metrics[_head_key(base, k)] for k in head_keys) / len(head_keys)
            if head_keys
            else 0.0
        )

    return metrics


# Not a model class method: same reasoning as _compute_head_metrics above - pure
# metric math with no model-instance dependency.
def accumulate_lang_metrics(
    all_preds: dict[str, list[int]],
    all_labels: dict[str, list[int]],
    all_langs: dict[str, list[int]],
    lang_vocab: dict[int, str],
    min_samples: int = 2,
) -> dict[str, float]:
    """
    Compute per-language F1 and accuracy from accumulated eval-loop predictions.

    Returns a flat dict ready to merge into the trial metrics dict, keyed by
    canonical ``{base}__{head}__{lang}__m`` names (f1, accuracy and recall), where
    {lang} is the ISO language code the raw `language_encoded` id maps to under
    `lang_vocab`.

    The breakdown is a byproduct of the eval loop rather than a second pass: the
    caller already carries `language_encoded` alongside the batch (see evaluate's
    val_lang_ids), so this only partitions predictions it already has. Languages
    with fewer than `min_samples` validation rows are skipped entirely, so the key
    set legitimately varies between trials.

    `lang_vocab` is required and the lookup is strict: `iter_lang_slices` yields the
    raw integer id, and a key whose lang slot cannot be validated would be rejected
    downstream by MetricKey anyway: better to fail here, naming the id.
    """
    result: dict[str, float] = {}
    for key in all_preds:
        if key not in all_langs:
            continue
        lang_arr = np.array(all_langs[key])
        preds_arr = np.array(all_preds[key])
        labs_arr = np.array(all_labels[key])
        for lang_id, mask in iter_lang_slices(lang_arr, min_samples=min_samples):
            scores = base_scores(labs_arr[mask], preds_arr[mask])
            if int(lang_id) not in lang_vocab:
                raise ValueError(
                    f"language id {int(lang_id)} is not in lang_vocab {lang_vocab} — "
                    "cannot build a canonical metric key for it"
                )
            lang_str = lang_vocab[int(lang_id)]
            for base in METRIC_BASES:
                result[str(MetricKey(base, key, lang_str, AGG_MEAN))] = scores[base]
    return result


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------


# Tightening cutoff/optimizer-tuning is an HPO-experiment question (needs trial-history
# data to answer), not a code change - not addressed here.
# Metrics-dict support: signature extended below (target_key/metrics), but the _fit()
# call site still only ever passes val_loss - see its own comment for why.
class EarlyStopper:
    """Patience-based early stopping on validation loss (or another metric, see
    target_key).

    The improvement threshold is the larger of a fixed floor (min_delta) and a
    fraction of the best loss seen so far (min_delta_rel): a fixed absolute
    min_delta alone is fine for small losses but gets swamped by ordinary
    epoch-to-epoch noise at larger loss scales (e.g. byt5's ~5-7 vs. a typical
    subword cross-entropy), letting plateaued trials run to completion instead
    of stopping early.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        min_delta_rel: float = 1e-3,
        target_key: str = "val_loss",
        min_epochs: int = 1,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.min_delta_rel = min_delta_rel
        self.target_key = target_key
        self.min_epochs = min_epochs
        self.best_loss = float("inf")
        self.wait = 0
        self._improved = False
        self._epoch = 0

    def step(self, val_loss: float, metrics: Optional[dict[str, float]] = None) -> bool:
        """Record one epoch's result and return whether training should stop
        now (patience exhausted past min_epochs). Updates self.improved."""
        self._epoch += 1
        if self.target_key == "val_loss" or metrics is None:
            value = val_loss
        else:
            value = metrics.get(self.target_key, val_loss)
        # NOTE: this comparison assumes lower-is-better throughout (like val_loss).
        # Do not wire in a higher-is-better target_key (e.g. "f1__global__all__m") without
        # first adding a direction to EarlyStopper: doing so today would stop training
        # on IMPROVING f1, not degrading f1.
        threshold = self.min_delta
        if self.best_loss < float("inf"):
            threshold = max(self.min_delta, self.min_delta_rel * abs(self.best_loss))
        if value < self.best_loss - threshold:
            self.best_loss = value
            self.wait = 0
            self._improved = True
        else:
            self.wait += 1
            self._improved = False
        # min_epochs guards against mistaking a slow-start-then-breakout curve
        # (common at higher freeze_layers - several flat/noisy epochs before a
        # steep sustained drop) for a genuine plateau; observed in practice
        # (uh1 specialist training) taking up to ~7 epochs to break out.
        if self._epoch < self.min_epochs:
            return False
        return self.wait >= self.patience

    @property
    def improved(self) -> bool:
        """Whether the most recent step() call improved on the best value seen
        so far, e.g. for gating checkpoint saves to only-on-improvement."""
        return self._improved


# ---------------------------------------------------------------------------
# LR scheduler - warmup + cosine decay + plateau safety (sh3/uh1)
# ---------------------------------------------------------------------------


class WarmupCosinePlateauScheduler:
    """Warmup + cosine-decay learning-rate schedule with a ReduceLROnPlateau-style
    safety shrink, for sh3/uh1 (see src/model/train_runtime.py's resolve_lr_schedule*).

    Two-part contract, mirroring EarlyStopper's plain-constructor style:

      step(): per-BATCH, no arguments. Plugs into train_epoch's
                              existing `scheduler=` hook (train_epoch calls this
                              unconditionally after optimiser.step()).
      step_epoch(val_loss): per-EPOCH, called from _fit() alongside
                              EarlyStopper.step(val_loss): val_loss is only
                              known once per epoch, never inside step().

    Three concerns kept strictly separate so they can never confound each other:
    _warmup_lr/_decay_lr are pure functions of the step count (warmup_steps is
    clamped below total_steps at construction, so the two occupy disjoint step
    ranges: _warmup_lr is never even consulted once warmup_steps=0); the total-
    steps-overshoot clamp (a safety net; OOM halving re-bases the plan via
    replan() instead) lives entirely
    inside _decay_lr, never touching warmup. _plateau_scale is a single
    persistent multiplier, touched only by step_epoch(), applied on top of
    whichever base value is currently active. Like
    torch.optim.lr_scheduler.ReduceLROnPlateau, a shrink is never auto-restored
    once validation loss improves again: each additional plateau is evidence
    training is still too hot even after the schedule's own decay, so shrinks
    compound with the ongoing cosine decay by design; plateau_min_lr bounds how
    far that compounding can go.
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        optimiser: torch.optim.Optimizer,
        peak_lr: float,
        floor_lr: float,
        total_steps: int,
        warmup_steps: int = 0,
        plateau_patience: int = 2,
        plateau_factor: float = 0.5,
        plateau_min_lr: float = 0.0,
        min_delta: float = 1e-4,
        min_delta_rel: float = 1e-3,
    ) -> None:
        self.optimiser = optimiser
        self.peak_lr = peak_lr
        self.floor_lr = floor_lr
        self.total_steps = 1
        self.warmup_steps = 0
        self._set_plan(total_steps, warmup_steps)
        self.plateau_patience = max(plateau_patience, 1)
        self.plateau_factor = plateau_factor
        self.plateau_min_lr = plateau_min_lr
        self.min_delta = min_delta
        self.min_delta_rel = min_delta_rel
        self._step = 0
        self._plateau_scale = 1.0
        self._plateau_best = float("inf")
        self._plateau_wait = 0
        self._last_lr = peak_lr

    def _set_plan(self, total_steps: int, warmup_steps: int) -> None:
        self.total_steps = max(total_steps, 1)
        self.warmup_steps = min(max(warmup_steps, 0), max(self.total_steps - 1, 0))

    def replan(self, total_steps: int, warmup_steps: int, step: int) -> None:
        """Re-base the schedule after steps-per-epoch changed (batch halving, whether
        from a reactive OOM or _fit's between-epoch VRAM guard).

        The caller supplies the new total/warmup and the step count equivalent to
        the progress already completed, so the cosine keeps its original shape
        over the original number of epochs instead of exhausting early. Plateau
        state is epoch-based and deliberately left untouched."""
        self._set_plan(total_steps, warmup_steps)
        self._step = max(step, 0)

    def _warmup_lr(self) -> float:
        return self.peak_lr * (self._step + 1) / self.warmup_steps

    def _decay_lr(self) -> float:
        span = max(self.total_steps - self.warmup_steps, 1)
        progress = min(max(self._step - self.warmup_steps, 0) / span, 1.0)
        return self.floor_lr + 0.5 * (self.peak_lr - self.floor_lr) * (
            1 + math.cos(math.pi * progress)
        )

    def step(self) -> None:
        """Per-batch, no args: the only place anything writes to the
        optimiser's LR. base (warmup or decay) x the current plateau scale."""
        base = self._warmup_lr() if self._step < self.warmup_steps else self._decay_lr()
        effective = max(base * self._plateau_scale, self.plateau_min_lr)
        for group in self.optimiser.param_groups:
            group["lr"] = effective
        self._last_lr = effective
        self._step += 1

    def step_epoch(self, val_loss: float) -> bool:
        """Per-epoch plateau check. Same improvement-threshold shape as
        EarlyStopper.step (a fixed floor OR'd with a relative-to-best fraction),
        deliberately reusing early-stop's own min_delta/min_delta_rel so both
        mechanisms judge 'improvement' identically: they differ only in
        patience and consequence. Returns True the epoch a shrink actually
        fires (for logging)."""
        threshold = self.min_delta
        if self._plateau_best < float("inf"):
            threshold = max(self.min_delta, self.min_delta_rel * abs(self._plateau_best))
        if val_loss < self._plateau_best - threshold:
            self._plateau_best = val_loss
            self._plateau_wait = 0
            return False
        self._plateau_wait += 1
        if self._plateau_wait >= self.plateau_patience:
            self._plateau_scale *= self.plateau_factor
            self._plateau_wait = 0
            return True
        return False

    @property
    def last_lr(self) -> float:
        """Most recent value written to the optimiser: for loss_curve logging."""
        return self._last_lr

    @property
    def plateau_scale(self) -> float:
        """Cumulative plateau shrink applied so far (1.0 = none yet): for logging
        how far a plateau has pushed the schedule below its planned curve."""
        return self._plateau_scale
