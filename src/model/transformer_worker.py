# pylint: disable=too-many-lines
"""
src/model/transformer_worker.py: trial engine for transformer HPO.

Entry points, each called per trial by src/hpo/transformer_stage_base.py (its _STAGE_WORKER_FN
table) with a TrialRequest (src/schema/trial_request.py), each returning a TrialOutcome:
  run_trial            sh1-sh3: one shared-encoder model over every head
  run_specialist_trial uh1: one single-head specialist (request.context.target_head)
  run_ensemble_trial   uh2/uh3: the combiner over cached specialist embeddings
The phase-four seed replicates (sh4/uh4 --seed-replicates) retrain outside these entry points,
through _build_family_config / _run_family_trial (transformer_stage_replicates' _train_copy), with no
pool; only the uh4 combiner replicate goes through run_ensemble_trial.

Also here: build_embedding_cache (encodes the train/test splits with the frozen specialists
into data/ensemble/), load_ensemble_checkpoint / assemble_ensemble_model (rebuild a full
ensemble for scoring and serving) and the retention pool (PoolEntry, _update_pool) that keeps
each stage's best trials under checkpoints/ for checkpoint_pool.promote_checkpoint_pool.

Family differences (subword vs ByT5) reduce to which model class gets built
(SubwordEncoder vs ByT5Classifier), both share an identical forward()
contract now (src/model/training_loop.py's train_epoch/evaluate call model.forward()
directly, no adapter needed, since both compute their loss inside forward()).

Every trial gets epoch-level OOM recovery (up to _MAX_OOM_HALVINGS batch-size
halvings). Default is lightweight halve-and-continue; ``--oom_rollback snapshot``
adds exact start-of-epoch rollback at the cost of per-epoch CPU state copies.

To run HPO, use:
  python -m src.hpo.transformer_hpo --stage sh1 --family mbert --corpus multi_lang
"""

import copy
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset

from src.config.etl import ABSENT_LABEL, CORPUS_SPECS, GLOBAL_LANG_VOCAB
from src.config.model import (
    CORPUS_ENSEMBLE_HEADS,
    CascadeMode,
    ensemble_family_key,
    resolve_head_families,
)
from src.model.byt5_model import ByT5Classifier, EnsembleByT5Classifier
from src.model.ensemble_base import EnsembleHierarchicalHead
from src.model.model_helpers import multilabel_loss, run_ensemble_eval_loop
from src.model.subword_model import (
    EnsembleSubwordEncoder,
    SubwordEncoder,
)
from src.model.train_runtime import make_grad_scaler
from src.model.training_loop import (
    HEAD_GLOBAL,
    EarlyStopper,
    WarmupCosinePlateauScheduler,
    _compute_head_metrics,
    _load_checkpoint_blob,
    accumulate_lang_metrics,
    evaluate,
    load_transformer_checkpoint,
    train_epoch,
)
from src.schema import checkpoint_layout
from src.schema.data_models_transformers import (
    EnsembleEmbeddingDataset,
    ProcessedDataset,
    torch_collate_fn,
)
from src.schema.mlflow_naming import (
    DIST_METRIC_PREFIX,
    LANG_ALL,
    MetricKey,
    OracleParentMetricKey,
    language_tag_params,
    metric_key,
)
from src.schema.training import (
    DEFAULT_VAL_FRAC,
    EnsembleHeadConfig,
    TrainRuntime,
    TransformerEncoderConfig,
)
from src.schema.trial_request import TrialContext, TrialHyperparams, TrialOutcome, TrialRequest
from src.tracking.hp_log_format import format_hp
from utils.logging_setup import model_logger as log
from utils.paths import CHECKPOINTS_DIR, ENSEMBLE_DATA

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_OOM_HALVINGS = 8

# Between-epoch preemptive guard: on WSL2/GPU-PV (the home 1660 Ti), a VRAM
# allocation near the ceiling can surface as a driver-level "device not
# ready" RuntimeError instead of a clean torch.cuda.OutOfMemoryError - the
# latter is what the OOM-halving loop above catches, the former is classified
# fatal on purpose (transformer_stage_base._FATAL_CUDA_PATTERNS) because a
# poisoned CUDA context can't be safely cleaned up in-process. So this can't
# be handled reactively; instead _fit checks reserved memory once per epoch
# boundary and preemptively empties the cache / halves batch_size before the
# next epoch's allocations get anywhere near that wall. Relative to device
# total, so it's a no-op on Colab's A100/L4 (checked, does nothing, costs one
# cheap query) - only engages on GPUs already close to full.
_VRAM_HEADROOM_FRACTION = 0.90


# ---------------------------------------------------------------------------
# Checkpoint helper
# ---------------------------------------------------------------------------


def _sh_per_head_val(metrics: Dict[str, float]) -> Dict[str, float]:
    """{head: f1} for every head this trial's metrics cover: for the
    global/aggregate key, MetricKey.parse's own head name otherwise. Shared by
    run_trial's _update_pool call and its tests so both read metrics the same way
    the removed _checkpoint_if_best used to (language-unscoped f1 keys only, via
    MetricKey.parse rather than prefix/substring tests on the raw string)."""
    per_head_val: Dict[str, float] = {}
    for key, val in metrics.items():
        mk = MetricKey.parse(key)
        if mk is None or mk.base != "f1" or mk.lang != LANG_ALL:
            continue
        per_head_val[mk.head] = val
    return per_head_val


# ---------------------------------------------------------------------------
# Checkpoint pool - sh1/sh2/sh3/uh1/uh3 retention
#
# uh1's specialists and uh3's combiner both used to keep exactly one file,
# overwritten whenever a trial beat the single running-best-so-far - every
# other trial's weights were deleted immediately. sh1/sh2/sh3 had the same
# problem via a since-removed sibling of that mechanism (_save_if_best/
# _checkpoint_if_best - see git history), which also wrote one FILE PER HEAD
# for the same trial (best_type.pt/best_priority.pt/... alongside best_mean.pt)
# despite nothing downstream ever reading any of them except best_mean.pt.
# All of the above makes a Reporter-based winner pick meaningless: by the time
# src.hpo.checkpoint_pool's promotion step could compare candidates
# statistically, only one trial's weights would still exist to compare.
#
# Retention here is a bounded pool of the best _POOL_SIZE trials instead of a
# single slot, evicted by a CHEAP, noise-aware margin rather than raw argmax
# (so a nominally-lower-but-statistically-tied trial isn't evicted for pure
# noise) - deliberately not a full Reporter/Dunnett comparison per trial,
# which is too heavy to run inside the hot training loop. The real
# statistical comparison - deciding which pool entries are now confidently
# dominated and can be deleted, and promoting the winner to the canonical
# filename build_embedding_cache/load_ensemble_checkpoint expect - is
# src.hpo.checkpoint_pool.promote_checkpoint_pool, run once per
# consuming stage's launch (uh2/uh3 for uh1's pools; once at the end of
# sh3's/uh3's own run for their own pool), not per trial. Each retained
# checkpoint is ~1.5GB (specialists/shared encoders always train on full
# data) - _POOL_SIZE bounds disk to a few pool-widths per head, not one file
# per grid cell.
#
# sh1/sh2/sh3 differ from uh1/uh3 only in how many keys PoolEntry.per_head_val
# carries: sh-stage trains one SHARED joint encoder, and a single trial's
# checkpoint can be independently competitive on one head (e.g. the hardest
# head at this stage - "queue" or "flattened" or "l2") without being anywhere
# near the global-mean winner, so retention is decided per head there - see
# _update_pool. uh1's specialists and uh3's combiner just happen to only ever
# populate one key of that same per_head_val dict (the specialist's own head,
# or the sentinel "mean"). Storage is deduplicated the same way either way:
# ONE file per trial (not one per qualifying key), since it's the same
# physical model regardless of how many keys qualify it.
# ---------------------------------------------------------------------------

_POOL_SIZE = 3
# A trial must beat the pool's current worst by more than this (raw F1) to
# evict it - a fixed, conservative stand-in for a real noise-floor estimate
# (which would need a Reporter build inside the trial loop; deliberately not
# done here, see the module docstring above). The promotion step's real
# statistical comparison is what actually matters for correctness; this only
# needs to be inclusive enough not to prematurely discard real contenders.
_POOL_EVICTION_MARGIN = 0.005


def _pool_tag(hp: Dict, axes: Sequence[str]) -> str:
    """A short, filename-safe tag for the axes distinguishing this trial from others in the
    same pool (e.g. "lr2.5e-05_uf6" for uh1's learning_rate/unfrozen_layers): for a human
    skimming checkpoint_dir; the pool's own PoolEntry.hp is the authoritative source a caller
    reads exact values back from, not this string."""
    parts = []
    for axis in axes:
        v = hp[axis]
        parts.append(f"{axis[:2]}{v:.1e}" if isinstance(v, float) else f"{axis[:2]}{v}")
    return "_".join(parts)


@dataclass(frozen=True)
class PoolEntry:
    """One retained checkpoint. `per_head_val` holds every head's score this trial was
    evaluated on: a single {head: val} entry for uh1's specialists (keyed by that head) and
    uh3's combiner (keyed by the sentinel "mean"), or one entry per head for sh-stage's
    shared joint encoder, where a single physical checkpoint can be a top contender for one
    head without being anywhere near it for another. One shape for all three retention
    pools, see _update_pool, rather than a separate single-`val` type for the uh1/uh3 case
    that a {head: val} dict of size 1 already represents exactly.

    `path` is the saved .pt blob ({"state_dict", "metrics", "hp", "timestamp"[, "data"]}),
    `hp` the stored recipe: `_recipe_hp(request)` (TrialHyperparams.as_dict() plus n_epochs and,
    with the scheduler on, lr_sched_peak) for the sh and uh1 pools, plain `hp.as_dict()` for the
    uh2/uh3 combiner pool; `metrics` its validation metrics (MetricKey strings),
    `timestamp` the UTC save time as "%Y%m%dT%H%M%SZ"."""

    path: Path
    per_head_val: Dict[str, float]
    hp: Dict
    metrics: Dict
    timestamp: str


def _pool_admits(
    pool: List[PoolEntry], head: str, val: float, pool_size: int, margin: float
) -> bool:
    """True when `val` at `head` would crack this pool's current top-`pool_size` for that
    head (or the pool isn't even at capacity yet for it): the per-head admission test
    `_update_pool` runs before saving a new trial. A module-level function, not nested inside
    `_update_pool`, so it's independently testable and doesn't close over `pool`/`pool_size`/
    `margin` implicitly."""
    rivals = sorted((e.per_head_val[head] for e in pool if head in e.per_head_val), reverse=True)
    return len(rivals) < pool_size or val > rivals[pool_size - 1] + margin


def _update_pool(
    state_dict_fn: Callable[[], Dict],
    per_head_val: Dict[str, float],
    hp: Dict,
    metrics: Dict,
    pool: List[PoolEntry],
    checkpoint_dir: Path,
    filename_prefix: str,
    tag_axes: Sequence[str],
    pool_size: int = _POOL_SIZE,
    margin: float = _POOL_EVICTION_MARGIN,
    data: Optional[Dict[str, Any]] = None,
) -> Optional[PoolEntry]:
    """Shared retention-pool update for every checkpoint pool in this module (sh-stage's
    per-head shared-encoder pool, uh1's per-head specialist pools, uh3's single-key combiner
    pool): the single save-if-competitive entry point every trial-loop call site
    (run_trial/run_specialist_trial/run_ensemble_trial) calls directly with its own
    per_head_val ({head: validation score}), filename_prefix and tag_axes (hp keys spelled
    into the file name). `state_dict_fn` is called only when the trial is admitted; `pool`
    is mutated in place (append, evictions with their files deleted). Returns the new
    PoolEntry, or None when the trial was not competitive.

    A checkpoint can be a top contender for one key (e.g. sh-stage's "queue" head, or
    uh1/uh3's one key) without being anywhere near the top contender for another, so a
    trial is saved, ONCE (the same file, never one copy per qualifying key: these are all
    snapshots of the same model), iff it beats at least one key's current top-`pool_size` by
    more than `margin`; and an already-pooled entry is evicted (and its file deleted) only
    once it has fallen out of EVERY key's top-`pool_size`, not just the one key that first
    admitted it, since the same physical checkpoint can be a live contender for more than one
    key at once.

    This is what keeps a checkpoint alive for a head worth weighting more heavily at
    evaluation time (e.g. a corpus's hardest head) even after a different trial has taken
    over as the global-mean winner: a single mean-scored pool would already have deleted
    every candidate but the mean's own winner by the time anyone wanted to make that call.
    """
    if not any(
        _pool_admits(pool, head, val, pool_size, margin) for head, val in per_head_val.items()
    ):
        return None

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # uuid4 suffix - see _update_pool's identical reasoning.
    unique = uuid.uuid4().hex[:8]
    path = (
        checkpoint_dir / f"{filename_prefix}__{timestamp}__{_pool_tag(hp, tag_axes)}__{unique}.pt"
    )
    blob: Dict[str, Any] = {
        "state_dict": state_dict_fn(),
        "metrics": metrics,
        "hp": hp,
        "timestamp": timestamp,
    }
    # Which training rows produced this checkpoint (see _data_provenance) - what
    # build_embedding_cache needs to tell the combiner which rows no specialist has seen.
    if data is not None:
        blob["data"] = data
    torch.save(blob, path)
    entry = PoolEntry(
        path=path,
        per_head_val=dict(per_head_val),
        hp=dict(hp),
        metrics=dict(metrics),
        timestamp=timestamp,
    )
    pool.append(entry)

    # An entry survives if it's still top-`pool_size` for at least one head - no margin
    # here (margin only gates a NEW entry knocking out the current worst on admission,
    # same asymmetry _update_pool's own eviction has); a full resweep after every addition
    # rather than a targeted single-head eviction, since adding one entry can simultaneously
    # bump different (possibly several) entries out of different heads' top-`pool_size`.
    survivors = {
        id(e)
        for head in {h for e in pool for h in e.per_head_val}
        for e in sorted(
            (e for e in pool if head in e.per_head_val),
            key=lambda e: e.per_head_val[head],
            reverse=True,
        )[:pool_size]
    }
    for evicted in [e for e in pool if id(e) not in survivors]:
        pool.remove(evicted)
        try:
            evicted.path.unlink(missing_ok=True)
        except OSError:
            log.warning("[ckpt] Could not remove evicted checkpoint %s", evicted.path)
    log.info(
        "[ckpt] %s pool (%d/%d) += %s -> %s",
        filename_prefix,
        len(pool),
        pool_size,
        {h: round(v, 4) for h, v in entry.per_head_val.items()},
        entry.path.name,
    )
    return entry


class _BestEpochTracker:
    """Keras-EarlyStopping-style best-weights tracking: keep the state_dict from
    whichever epoch had the best metric value, restore it once training ends.
    Used by _fit (mode "min" on validation loss) and run_ensemble_trial (mode "max" on
    global macro-F1).

    Snapshots to CPU rather than copy.deepcopy()-ing the state_dict in place:
    the state_dict's tensors still live on the model's own device, so a plain
    deepcopy clones every one of them on that same GPU, momentarily doubling
    the model's live VRAM footprint on every improving epoch. On a card already
    close to its memory ceiling that doubling was
    enough to tip a trial into a driver-level "device not ready" failure.
    _cpu_snapshot below avoids the same for the OOM-rollback path.
    """

    def __init__(self, mode: str = "min"):
        self.mode = mode
        self.best_value = float("inf") if mode == "min" else -1.0
        self.best_state_dict: Optional[Dict] = None
        # Whatever the caller wants cheaply available again after restore(), captured at
        # the SAME epoch as best_state_dict - e.g. run_ensemble_trial's raw eval-loop
        # output, so the final metrics computation doesn't have to re-run a whole extra
        # forward pass over val_loader just to recover what the best epoch already
        # produced.
        self.best_extra: Any = None

    def update(self, value: float, model: torch.nn.Module, extra: Any = None) -> None:
        """Record one epoch's `value`; on improvement, snapshot the model's weights to CPU
        and keep `extra` (any caller payload) alongside them."""
        improved = value < self.best_value if self.mode == "min" else value > self.best_value
        if improved:
            self.best_value = value
            self.best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            self.best_extra = extra

    def restore(self, model: torch.nn.Module, log_label: str, metric_name: str) -> None:
        """Load the best snapshot back onto the model's device (no-op if none was taken);
        `log_label` and `metric_name` only shape the debug log line."""
        if self.best_state_dict is not None:
            device = next(model.parameters()).device
            model.load_state_dict({k: v.to(device) for k, v in self.best_state_dict.items()})
            log.debug(
                "[%s] Restored best model from epoch with %s=%.4f",
                log_label,
                metric_name,
                self.best_value,
            )


# ---------------------------------------------------------------------------
# OOM recovery helpers (used only when --oom_rollback snapshot is set)
# ---------------------------------------------------------------------------


def _cpu_snapshot(model: torch.nn.Module, optimiser: torch.optim.Optimizer) -> Dict:
    """Return CPU copies of model + optimiser state for epoch-level OOM rollback."""
    raw = optimiser.state_dict()
    cpu_opt_state = {
        pid: {
            k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
            for k, v in pstate.items()
        }
        for pid, pstate in raw["state"].items()
    }
    return {
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optim": {"state": cpu_opt_state, "param_groups": copy.deepcopy(raw["param_groups"])},
    }


def _restore_snapshot(
    model: torch.nn.Module,
    optimiser: torch.optim.Optimizer,
    device: torch.device,
    snap: Dict,
) -> None:
    """Restore model and optimiser to a previously snapshotted state."""
    model.load_state_dict({k: v.to(device) for k, v in snap["model"].items()})
    optimiser.load_state_dict(snap["optim"])
    for state in optimiser.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
    optimiser.zero_grad(set_to_none=True)


# ---------------------------------------------------------------------------
# Shared sampling helper
# ---------------------------------------------------------------------------


def _stratified_sample(
    valid_idx: np.ndarray,
    valid_labels: np.ndarray,
    sample_n: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a stratified subsample of size sample_n (or all rows if smaller)."""
    if sample_n >= len(valid_idx):
        return valid_idx, valid_labels
    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=(len(valid_idx) - sample_n) / len(valid_idx),
        random_state=seed,
    )
    rel, _ = next(sss.split(valid_idx, valid_labels))
    return valid_idx[rel], valid_labels[rel]


# ---------------------------------------------------------------------------
# Shared trial plumbing
# ---------------------------------------------------------------------------


# val_lang_ids is returned so evaluate() (src/model/training_loop.py) can slice
# per-language F1 breakdowns off the val split - only run_trial uses it
# (run_specialist_trial passes target_head, which forces val_lang_ids=None in
# _run_family_trial; specialist stage-0 doesn't report per-language metrics).
def _split_indices(
    data: ProcessedDataset,
    strat_col: str,
    sample_n: int,
    trial_seed: int,
    data_seed: Optional[int] = None,
    val_frac: float = DEFAULT_VAL_FRAC,
) -> Tuple[np.ndarray, np.ndarray]:
    """(train_idx, val_idx) as absolute row indices of `data`: a stratified subsample of
    `sample_n` rows, then a stratified `val_frac` hold-out from it. Both draws use
    `data_seed` when given, else `trial_seed` (the legacy single-seed protocol, which with
    val_frac=0.1 reproduces every pre-2026-10-14 split exactly). Shared by `_split_datasets`
    and the combiner's unseen-row reconstruction, so the two can never disagree."""
    seed = trial_seed if data_seed is None else data_seed
    valid_idx, valid_labels = data.valid_indices(head=strat_col)
    sample_idx, sample_labels = _stratified_sample(valid_idx, valid_labels, sample_n, seed)

    sss_split = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    rel_train, rel_val = next(sss_split.split(sample_idx, sample_labels))
    return sample_idx[rel_train], sample_idx[rel_val]


def _data_provenance(request: TrialRequest) -> Dict[str, Any]:
    """The arguments `_split_indices` needs to reproduce this trial's training rows exactly,
    stored in a specialist checkpoint so `build_embedding_cache` can mark which rows any
    specialist was trained on (the combiner must not validate on those)."""
    context = request.context
    return {
        "trial_seed": int(request.trial_seed),
        "data_seed": None if context.runtime.data_seed is None else int(context.runtime.data_seed),
        "sample_n": int(context.sample_n),
        "val_frac": float(context.runtime.val_frac),
        "strat_col": context.strat_col,
    }


def _split_datasets(
    data: ProcessedDataset,
    strat_col: str,
    sample_n: int,
    trial_seed: int,
    data_seed: Optional[int] = None,
    val_frac: float = DEFAULT_VAL_FRAC,
) -> Tuple[Subset, Subset, Optional[np.ndarray]]:
    """Stratified subsample + train/val split (see `_split_indices`); returns
    (train_ds, val_ds, val_lang_ids)."""
    lang_tensor: Optional[torch.Tensor] = data.labels.get("language_encoded")
    train_idx_abs, val_idx_abs = _split_indices(
        data, strat_col, sample_n, trial_seed, data_seed, val_frac
    )

    train_ds = Subset(data, train_idx_abs.tolist())
    val_ds = Subset(data, val_idx_abs.tolist())
    val_lang_ids = lang_tensor[val_idx_abs].numpy() if lang_tensor is not None else None
    return train_ds, val_ds, val_lang_ids


def _vram_pressure(device: torch.device) -> Optional[Tuple[int, int]]:
    """(reserved, total) bytes if the card is still above _VRAM_HEADROOM_FRACTION
    after emptying the allocator cache, else None (also None off CUDA). Called
    once per epoch boundary by _fit."""
    if device.type != "cuda":
        return None
    total_mem = torch.cuda.get_device_properties(device).total_memory
    if torch.cuda.memory_reserved(device) <= _VRAM_HEADROOM_FRACTION * total_mem:
        return None
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved(device)
    if reserved <= _VRAM_HEADROOM_FRACTION * total_mem:
        return None
    torch.cuda.synchronize()
    return reserved, total_mem


# OOM fallback logic and _loader checked against the rest of the file: _fit is the
# only call site with this halve-and-retry pattern, so there's no duplication to
# extract - a standalone function would just relocate the same single use.
# loss_curve.append is not necessarly needed, if it get's logged as a step per epoch.
# would be even better if we had loss per batch to see how smooth the line is.
# Each arg is a distinct training-loop knob (precision/OOM-recovery/loss
# shaping); locals are this fit call's own epoch-loop state.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def _fit(
    model: torch.nn.Module,
    optimiser: torch.optim.Optimizer,
    train_ds: Subset,
    val_loader: DataLoader,
    batch_size: int,
    context: TrialContext,
    class_counts: Optional[Dict[str, torch.Tensor]] = None,
    child_weight: Union[float, List[float]] = 1.0,
) -> Tuple[List[Dict], int, List[Tuple[int, float]], List[Tuple[int, float]]]:
    """Epoch loop with universal OOM recovery.

    Returns (loss_curve, effective_bs, batch_loss_curve, batch_lr_curve),
    batch_loss_curve/batch_lr_curve are every batch's train loss/LR as
    (global_step, value) pairs, continuous across epochs, for a smoother curve
    than the per-epoch mean/last-value in loss_curve. batch_lr_curve is empty
    whenever `runtime.lr_sched` is off. Every trial-scoped value this loop
    needs (corpus/device/n_epochs/runtime/lr_sched_peak/target_head, and the
    derived active_heads/log_label) is read off `context` once, below,
    static for the whole call, so there is nothing for the caller
    (_run_family_trial) to unpack and re-thread through a 10-argument call.
    `runtime` is this launch's already-resolved TrainRuntime: early_stop/
    lr_sched are already this launch's final decision, not a stage default
    needing further resolution; `lr_sched_peak` is likewise already resolved
    for this specific (family[, head]): a trial's own hp["learning_rate"] is
    deliberately NOT consulted for the schedule's peak.

    On CUDA OOM the batch size is halved (up to _MAX_OOM_HALVINGS) and training
    continues. Default mode is lightweight: no proactive state copies, the epoch
    resumes from the current weights. --oom_rollback snapshot restores the exact
    start-of-epoch model+optimiser state before retrying (costs a multi-GB CPU
    copy per epoch, only worth it when epoch purity matters more than speed).
    """
    corpus = context.corpus
    device = context.device
    n_epochs = context.n_epochs
    runtime = context.runtime
    lr_sched_peak = context.lr_sched_peak
    active_heads = frozenset({context.target_head}) if context.target_head is not None else None
    log_label = (
        f"specialist:{context.target_head}" if context.target_head else f"{context.family}-trial"
    )

    def _loader(bs: int) -> DataLoader:
        return DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            collate_fn=torch_collate_fn,
            drop_last=True,
            pin_memory=True,
        )

    current_bs = batch_size
    train_loader = _loader(current_bs)
    scaler = make_grad_scaler(runtime.precision)
    snap = _cpu_snapshot(model, optimiser) if runtime.oom_rollback else None

    stopper = (
        EarlyStopper(
            patience=runtime.early_stop_patience,
            min_delta=runtime.early_stop_min_delta,
            min_delta_rel=runtime.early_stop_min_delta_rel,
            min_epochs=runtime.early_stop_min_epochs,
        )
        if runtime.early_stop
        else None
    )
    lr_scheduler = None

    def _plan(loader: DataLoader) -> Tuple[int, int]:
        total = len(loader) * n_epochs
        return total, int(round(total * runtime.lr_sched_warmup_ratio))

    def _halve_batch(bs: int, completed_epochs: int) -> Tuple[int, DataLoader]:
        """The one place batch size shrinks (reactive OOM and the between-epoch VRAM
        guard both land here). Returns the halved (batch_size, loader) for the
        caller to rebind, and re-bases the LR schedule so it still spans all
        n_epochs (halving the batch doubles steps/epoch; without this the cosine
        is exhausted in half the epochs) and discards a failed attempt's steps.
        Plateau state is epoch-based, untouched."""
        new_bs = max(1, bs // 2)
        loader = _loader(new_bs)
        if lr_scheduler is not None:
            old_total = lr_scheduler.total_steps
            total, warmup = _plan(loader)
            lr_scheduler.replan(total, warmup, completed_epochs * len(loader))
            log.info(
                "  [%s] batch_size now %d — LR schedule re-planned: total_steps %d -> %d",
                log_label,
                new_bs,
                old_total,
                total,
            )
        return new_bs, loader

    if runtime.lr_sched:
        peak = lr_sched_peak
        floor = peak * runtime.lr_sched_floor_ratio
        total_steps, warmup_steps = _plan(train_loader)
        lr_scheduler = WarmupCosinePlateauScheduler(
            optimiser,
            peak_lr=peak,
            floor_lr=floor,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            plateau_patience=runtime.lr_sched_plateau_patience,
            plateau_factor=runtime.lr_sched_plateau_factor,
            plateau_min_lr=floor * runtime.lr_sched_plateau_min_lr_ratio,
            min_delta=runtime.early_stop_min_delta,
            min_delta_rel=runtime.early_stop_min_delta_rel,
        )
    loss_curve: List[Dict] = []
    batch_losses: List[float] = []
    lr_values: List[float] = []
    tracker = _BestEpochTracker(mode="min")
    for epoch in range(n_epochs):
        n_halvings = 0
        batch_losses_before_epoch = len(batch_losses)
        while True:
            try:
                t_loss = train_epoch(
                    model,
                    train_loader,
                    optimiser,
                    corpus,
                    device,
                    scheduler=lr_scheduler,
                    active_heads=active_heads,
                    scaler=scaler,
                    batch_loss_sink=batch_losses,
                    lr_sink=lr_values,
                    class_counts=class_counts,
                    child_weight=child_weight,
                    precision=runtime.precision,
                    teacher_forcing=runtime.teacher_forcing,
                )
                break
            except torch.cuda.OutOfMemoryError:
                # Drop whatever the failed (pre-halving) attempt appended - only
                # the successful retry's batches belong in the granular curve.
                # batch_losses/lr_values always stay equal length (train_epoch
                # appends to both once per batch, in lockstep).
                del batch_losses[batch_losses_before_epoch:]
                del lr_values[batch_losses_before_epoch:]
                if n_halvings >= _MAX_OOM_HALVINGS or current_bs <= 1:
                    raise
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                new_bs = max(1, current_bs // 2)
                log.warning(
                    "[%s] OOM at batch_size=%d — halving to %d, %s epoch %d/%d",
                    log_label,
                    current_bs,
                    new_bs,
                    "rolling back and retrying" if snap is not None else "continuing",
                    epoch + 1,
                    n_epochs,
                )
                n_halvings += 1
                if snap is not None:
                    _restore_snapshot(model, optimiser, device, snap)
                current_bs, train_loader = _halve_batch(current_bs, epoch)
        if snap is not None:
            snap = _cpu_snapshot(model, optimiser)

        # No teacher forcing here, even when training uses it: the early-stopping loss is
        # read with the model's own parent prediction, so model selection matches deployment.
        _, v_loss = evaluate(
            model,
            val_loader,
            corpus,
            device,
            active_heads=active_heads,
            loss_only=True,
            class_counts=class_counts,
            child_weight=child_weight,
            precision=runtime.precision,
        )
        loss_curve.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(t_loss),
                "val_loss": float(v_loss),
                "batch_size": current_bs,
                "lr": (
                    lr_scheduler.last_lr
                    if lr_scheduler is not None
                    else float(optimiser.param_groups[0]["lr"])
                ),
            }
        )
        tracker.update(v_loss, model)
        log.debug(
            "  [%s epoch %d/%d] train=%.4f  val=%.4f%s",
            log_label,
            epoch + 1,
            n_epochs,
            t_loss,
            v_loss,
            f"  batch_size={current_bs}" if current_bs != batch_size else "",
        )
        if lr_scheduler is not None and lr_scheduler.step_epoch(v_loss):
            log.info(
                "  [%s] LR plateau at epoch %d/%d — val_loss %.4f stalled; "
                "shrinking schedule x%.3g (now effectively x%.3g of peak)",
                log_label,
                epoch + 1,
                n_epochs,
                float(v_loss),
                lr_scheduler.plateau_factor,
                lr_scheduler.plateau_scale,
            )
        if stopper is not None and stopper.step(v_loss):
            # INFO, not DEBUG: which epoch a trial stopped at, and against what
            # threshold, is the evidence that the epoch ceiling is a safety bound
            # rather than the thing actually deciding training length. At DEBUG it was
            # invisible in every production log.
            log.info(
                "  [%s] early stop at epoch %d/%d — val_loss %.4f, best %.4f, "
                "no improvement > max(%g, %g x best) for %d epoch(s); restoring best weights",
                log_label,
                epoch + 1,
                n_epochs,
                float(v_loss),
                float(stopper.best_loss),
                stopper.min_delta,
                stopper.min_delta_rel,
                stopper.patience,
            )
            break

        # No point shrinking for an epoch that will never run.
        if current_bs > 1 and epoch + 1 < n_epochs:
            pressure = _vram_pressure(device)
            if pressure is not None:
                reserved, total_mem = pressure
                log.warning(
                    "[%s] VRAM reserved %.2f/%.2f GiB (%.0f%%) after epoch %d/%d — "
                    "preemptively halving batch_size %d -> %d before the next epoch",
                    log_label,
                    reserved / 2**30,
                    total_mem / 2**30,
                    100 * reserved / total_mem,
                    epoch + 1,
                    n_epochs,
                    current_bs,
                    max(1, current_bs // 2),
                )
                current_bs, train_loader = _halve_batch(current_bs, epoch + 1)

    tracker.restore(model, log_label, "val_loss")

    # Global batch index (continuous across epochs, not reset per epoch).
    batch_loss_curve = list(enumerate(batch_losses))
    batch_lr_curve = list(enumerate(lr_values))
    return loss_curve, current_bs, batch_loss_curve, batch_lr_curve


# ---------------------------------------------------------------------------
# Trial - unified (subword mBERT/XLM-R + ByT5)
# ---------------------------------------------------------------------------


def _build_family_config(request: TrialRequest) -> Tuple[TransformerEncoderConfig, int]:
    """Build the encoder config + val_bs_cap shared by run_trial and
    run_specialist_trial, from a fully-resolved TrialRequest."""
    hp = request.hp
    cfg = TransformerEncoderConfig(
        corpus=request.context.corpus,
        model_name=hp.model_name,
        cascade_mode=hp.cascade_mode,
        dropout=hp.dropout,
        unfreeze_encoder_layers=hp.unfrozen_layers,
        pooling=hp.pooling,
        max_seq_length=hp.max_seq_length,
        input_key=hp.input,
        layer_aggregation=hp.layer_aggregation,
        n_layers=hp.n_layers,
        fusion_point=hp.fusion_point,
        seed=request.trial_seed,
        gradient_checkpointing=request.context.runtime.grad_ckpt,
    )
    # hp.child_weight is sh3's swept scalar loss scale for every child level; the config wants
    # one entry per non-root level, and that count only exists once __post_init__ has read the
    # corpus spec. Flat corpora have no edges (and keep None); a present-but-None hp (sh2/uh1
    # inheritance) stays None so resolved_weights owns the 1.0 default. This block was dropped
    # by 6173fb9 (2026-09-23) and every hierarchical sh3 trial trained with weight 1.0 until it
    # was restored (db_migrate corrects the logged value on those trials).
    if hp.child_weight is not None and cfg.is_hierarchical:
        cfg.child_weight = [float(hp.child_weight)] * (len(cfg.levels) - 1)
    val_bs_cap = 32 if cfg.is_byt5 else 64

    return cfg, val_bs_cap


def _check_teacher_forcing(cfg: TransformerEncoderConfig, target_head: Optional[str]) -> None:
    """Fail fast, before any data is loaded, when a teacher-forcing trial (TrainRuntime.
    teacher_forcing) has no true parent signal to feed: a flat corpus, a cascade other than
    "hard" (soft and independent never read parent labels), fusion_point="post" (its head
    ignores parent labels) or a single-head specialist trial."""
    problems = []
    if not cfg.is_hierarchical:
        problems.append(f"corpus {cfg.corpus!r} has no hierarchical levels")
    if cfg.cascade_mode != "hard":
        problems.append(f"cascade_mode is {cfg.cascade_mode!r}, needs 'hard'")
    if cfg.fusion_point == "post":
        problems.append("fusion_point 'post' ignores parent labels, needs 'pre'")
    if target_head is not None:
        problems.append(f"specialist trial (target_head={target_head!r})")
    if problems:
        raise ValueError(
            "teacher forcing needs a hard cascade on a hierarchical corpus: "
            + "; ".join(problems)
            + " (pin --fixed_params cascade_mode=hard fusion_point=pre)"
        )


def _oracle_parent_metrics(
    model: torch.nn.Module,
    val_loader: DataLoader,
    context: TrialContext,
    val_lang_ids: Optional[np.ndarray],
    class_counts: Dict[str, Optional[torch.Tensor]],
    child_weight: Union[float, List[float]],
) -> Dict[str, float]:
    """The trial's hold-out scored again with the TRUE parent class fed to the child levels
    (evaluate(oracle_parent=True)), keyed as OracleParentMetricKey strings
    (oracle_parent__{base}__{head}__{lang}__{agg}). Only performance keys: its val_loss and
    dist__* composition keys (identical to the standard pass's) are dropped."""
    oracle, _ = evaluate(
        model,
        val_loader,
        context.corpus,
        context.device,
        val_lang_ids=val_lang_ids,
        class_counts=class_counts,
        child_weight=child_weight,
        precision=context.runtime.precision,
        oracle_parent=True,
    )
    return {
        str(OracleParentMetricKey(mk)): value
        for key, value in oracle.items()
        for mk in [MetricKey.parse(key)]
        if mk is not None
    }


# Each arg is a distinct trial-execution knob; locals are this trial's own
# dataset/model/fit-result state.
# pylint: disable-next=too-many-locals
def _run_family_trial(
    request: TrialRequest,
    cfg: TransformerEncoderConfig,
    val_bs_cap: int,
) -> Tuple[torch.nn.Module, TrialOutcome]:
    """Data-load -> model build -> _fit -> evaluate core shared by run_trial
    (context.target_head is None, every head active) and run_specialist_trial
    (context.target_head set, single active head, see TrialContext). Returns
    (model, outcome); model is returned un-deleted so the caller can checkpoint
    it before its own `del model`, see run_trial/run_specialist_trial.
    """
    hp = request.hp
    context = request.context
    corpus = context.corpus
    target_head = context.target_head
    trial_seed = request.trial_seed
    # The trial seed fixes the head initialisation, the dropout masks and the batch order
    # (the data draw has its own seed, see _split_indices).
    torch.manual_seed(trial_seed)
    if context.runtime.teacher_forcing:
        _check_teacher_forcing(cfg, target_head)

    _t0 = time.perf_counter()
    data = ProcessedDataset.load(
        corpus=corpus,
        model_key=cfg.model_name,
        split="train",
        max_len=cfg.max_seq_length,
        inp_key=cfg.input_key,
    )
    # Params half: this run's swept axes and their values for THIS trial. It
    # used to print max_len/inp_key - the two components of the cache dir just
    # loaded ({model_key}_{max_len}_{inp_key}) - which read as a params summary
    # naming the wrong params: at sh1 max_seq_length is pinned by S1_FIXED and
    # never moves, while pooling/n_layers/layer_aggregation do.
    log.debug(
        "[trial] data_load=%.2fs  cache=%s_%d_%s \n %s",
        time.perf_counter() - _t0,
        cfg.model_name,
        cfg.max_seq_length,
        cfg.input_key,
        format_hp(hp.as_dict(), context.swept) if context.swept else "",
    )
    train_ds, val_ds, val_lang_ids = _split_datasets(
        data,
        context.strat_col,
        context.sample_n,
        trial_seed,
        data_seed=context.runtime.data_seed,
        val_frac=context.runtime.val_frac,
    )

    bs = hp.batch_size
    val_loader = DataLoader(
        val_ds,
        batch_size=min(bs * 2, val_bs_cap),
        shuffle=False,
        collate_fn=torch_collate_fn,
        pin_memory=True,
    )

    active_heads = frozenset({target_head}) if target_head is not None else None

    # class_counts restored here - full inverse-frequency class weighting
    # (multilabel_loss) needs this per-head, per-split; a specialist trial
    # (target_head set) only ever needs its own head's counts.
    count_heads = [target_head] if target_head is not None else list(cfg.num_classes)
    class_counts: Dict[str, Optional[torch.Tensor]] = {
        h: data.class_counts_for(h, train_ds.indices) for h in count_heads
    }
    # cfg.resolved_weights validates/defaults child_weight to exactly
    # len(levels)-1 entries (the same property HierarchicalHead uses for
    # parent_weight) - using it here instead of cfg.child_weight raw means a
    # misconfigured length fails fast at trial setup, not mid-forward().
    _, child_weight = cfg.resolved_weights

    device = context.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if cfg.is_byt5:
        model = ByT5Classifier(cfg).to(device)
    else:
        model = SubwordEncoder(cfg).to(device)

    optimiser = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=hp.learning_rate,
    )

    try:
        loss_curve, effective_bs, batch_loss_curve, batch_lr_curve = _fit(
            model,
            optimiser,
            train_ds,
            val_loader,
            bs,
            context,
            class_counts=class_counts,
            child_weight=child_weight,
        )
        metrics, val_loss = evaluate(
            model,
            val_loader,
            corpus,
            device,
            active_heads=active_heads,
            val_lang_ids=val_lang_ids if target_head is None else None,
            class_counts=class_counts,
            child_weight=child_weight,
            precision=context.runtime.precision,
        )
        metrics["val_loss"] = val_loss
        if context.runtime.teacher_forcing:
            # Same model, same hold-out, the true parent class fed in: logged beside the
            # standard (own-prediction) keys, never in their place.
            metrics.update(
                _oracle_parent_metrics(
                    model,
                    val_loader,
                    context,
                    val_lang_ids,
                    class_counts=class_counts,
                    child_weight=child_weight,
                )
            )
        if bs != effective_bs:
            metrics["batch_size_effective"] = float(effective_bs)
        if device.type == "cuda":
            metrics["peak_vram_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
            metrics["peak_vram_reserved_mb"] = torch.cuda.max_memory_reserved(device) / 2**20

        # dist__* - dataset-composition diagnostics evaluate() already computed
        # (src.evaluation.scoring.distribution_metrics), NOT model-performance
        # scores - split into TrialOutcome.distribution so mlflow_logging never
        # needs to special-case them around MetricKey validation. See
        # src.schema.mlflow_naming.DistributionMetricKey.
        distribution = {k: v for k, v in metrics.items() if k.startswith(DIST_METRIC_PREFIX)}
        metrics = {k: v for k, v in metrics.items() if k not in distribution}

        batch_series: Dict[str, List[Tuple[int, float]]] = {}
        if batch_loss_curve:
            batch_series["loss"] = batch_loss_curve
        if batch_lr_curve:
            batch_series["lr"] = batch_lr_curve

        outcome = TrialOutcome(
            metrics=metrics,
            loss_curve=loss_curve,
            batch_series=batch_series,
            distribution=distribution,
            # What the loaded cache says about its text, not a separate lookup.
            params=language_tag_params(data.language_tag),
        )
        return model, outcome
    finally:
        del optimiser


def _recipe_hp(request: TrialRequest) -> Dict[str, Any]:
    """The hp saved with a checkpoint: the swept hyperparameters plus the two launch-level
    values a later retrain (uh4/sh4 seed replicates) needs to reproduce it, the epoch count
    and the resolved LR-schedule peak (absent when the scheduler is off). TrialHyperparams
    ignores both on the way back in."""
    hp = request.hp.as_dict()
    hp["n_epochs"] = request.context.n_epochs
    if request.context.runtime.lr_sched:
        hp["lr_sched_peak"] = request.context.lr_sched_peak
    return hp


def run_trial(request: TrialRequest, pool: Optional[List[PoolEntry]] = None) -> TrialOutcome:
    """One HPO trial for any family (sh1-sh3): a _STAGE_WORKER_FN entry used by
    transformer_stage_base.py's shared trial-orchestration driver.

    Builds the model from request.hp, trains it on the stratified subsample (with
    validation-loss early stopping when the launch enables it) and returns its validation
    TrialOutcome. When the
    context has a checkpoint_dir and `pool` is given (the stage's shared retention pool,
    mutated in place), the weights are kept if they rank in a head's top pool."""
    cfg, val_bs_cap = _build_family_config(request)
    model = None
    try:
        model, outcome = _run_family_trial(request, cfg, val_bs_cap)
        if request.context.checkpoint_dir is not None and pool is not None:
            per_head_val = _sh_per_head_val(outcome.metrics)
            if per_head_val:
                _update_pool(
                    model.state_dict,
                    per_head_val,
                    _recipe_hp(request),
                    outcome.metrics,
                    pool,
                    request.context.checkpoint_dir,
                    "best",
                    ("learning_rate", "unfrozen_layers"),
                )
        return outcome

    finally:
        del model


# ---------------------------------------------------------------------------
# Specialist trial - unified (Option A Stage 0)
#
# Trains a single-task encoder for one hierarchical head only, via active_heads
# (src/model/training_loop.py). Conditioning is forced to "independent" - Stage 0
# must not depend on the untrained sibling head.
# ---------------------------------------------------------------------------


def run_specialist_trial(
    request: TrialRequest, pool: Optional[List[PoolEntry]] = None
) -> TrialOutcome:
    """Stage-0 (uh1) specialist training for any family, corpus, and head, see
    transformer_hpo.py's Stage-0 block.
    `request.context.target_head` selects the one active head; `pool` is that
    head's own retention pool (one list per head, caller-constructed, mutated
    in place across the trial loop, see _update_pool)."""
    target_head = request.context.target_head
    assert target_head is not None, "run_specialist_trial requires TrialContext.target_head"
    valid_heads = CORPUS_ENSEMBLE_HEADS[request.context.corpus]
    assert (
        target_head in valid_heads
    ), f"target_head must be one of {valid_heads}, got {target_head!r}"

    cfg, val_bs_cap = _build_family_config(request)
    model = None
    try:
        model, outcome = _run_family_trial(request, cfg, val_bs_cap)
        if request.context.checkpoint_dir is not None and pool is not None:
            val = outcome.metrics.get(metric_key("f1", target_head), -1.0)
            _update_pool(
                model.state_dict,
                {target_head: val},
                _recipe_hp(request),
                outcome.metrics,
                pool,
                request.context.checkpoint_dir,
                f"specialist_{target_head}",
                ("learning_rate", "unfrozen_layers"),
                data=_data_provenance(request),
            )
        return outcome

    finally:
        del model


# ---------------------------------------------------------------------------
# Embedding cache builder (UH SE1 / SE2, i.e. uh2 / uh3)
#
# Precomputes every frozen specialist's pooled embeddings for every row once,
# so the combiner sweep (SE1/SE2) reads cached tensors instead of re-running
# any encoder per trial, the same way the ETL pre-tokenization cache avoids
# re-tokenising per trial.
# ---------------------------------------------------------------------------


# Train-cache entry: BoolTensor (N,), True where at least one specialist trained on the row.
SEEN_BY_SPECIALIST_KEY = "seen_by_specialist"


def _seen_by_specialists(
    data: ProcessedDataset, provenance: Dict[str, Optional[Dict[str, Any]]]
) -> Optional[torch.Tensor]:
    """Mark every training row any specialist was trained on, by replaying each one's
    `_split_indices` from its recorded provenance. Rows in a specialist's own validation
    subset count as unseen: they steered its early stopping but never its weights. None
    when any specialist lacks provenance (a checkpoint saved before 2026-10-14): its rows
    cannot be reconstructed, so no row can be shown to be unseen by all of them."""
    if any(p is None for p in provenance.values()):
        missing = sorted(h for h, p in provenance.items() if p is None)
        log.warning(
            "[ensemble-cache] no data provenance for specialist(s) %s — the combiner cannot "
            "validate on unseen rows and will fall back to an in-sample split",
            missing,
        )
        return None
    seen: np.ndarray = np.zeros(len(data), dtype=bool)
    for p in provenance.values():
        assert p is not None
        train_idx, _ = _split_indices(
            data,
            p["strat_col"],
            p["sample_n"],
            p["trial_seed"],
            data_seed=p["data_seed"],
            val_frac=p["val_frac"],
        )
        seen[train_idx] = True
    log.info(
        "[ensemble-cache] rows unseen by every specialist: %d of %d (%.1f%%)",
        int((~seen).sum()),
        len(seen),
        100.0 * float((~seen).mean()),
    )
    return torch.from_numpy(seen)


# Encode batch size of the cache build (inference only, fp32, no_grad); logged on the uh2/uh3
# parent as cache_batch_size next to the build's peak VRAM. 64, not 128: measured on the
# 6 GB GTX 1660 Ti with one xlmr specialist resident (concat_h keeps all 13 hidden states),
# 64 encodes as fast (57 rows/s) and reserves 2.3 instead of 3.5 GiB, which leaves room for a
# second GPU user. The embeddings do not depend on it (batch 32 vs 128: identical).
EMBEDDING_CACHE_BATCH_SIZE = 64


# Locals are this cache-build pass's own per-specialist state, not incidental
# sprawl - see the docstring below.
# pylint: disable-next=too-many-locals
def build_embedding_cache(
    corpus: str,
    family: str,
    device: torch.device,
    batch_size: int = EMBEDDING_CACHE_BATCH_SIZE,
    force: bool = False,
    checkpoint_dir: Optional[Path] = None,
    out_root: Optional[Path] = None,
    processed_root: Optional[Path] = None,
    splits: Tuple[str, ...] = ("train", "test"),
) -> List[str]:
    """
    Returns the splits it encoded and wrote (empty when every requested cache already existed).
    Requires {checkpoint_dir}/specialist_{head}.pt for every head in
    CORPUS_ENSEMBLE_HEADS[corpus] (produced by run_specialist_trial).
    checkpoint_dir defaults to checkpoints/{corpus}/{head's own family} (see
    resolve_head_families: the common case is one family for every head,
    matching run_specialist_trial's default save location): overridable for
    testing (applies uniformly to every head when set).
    Writes data/ensemble/{corpus}/{ensemble_family_key(corpus, family)}/{train,test}.pt
    - the same single `family` string in the common case; the sorted
    "+"-joined distinct-family set (e.g. "byt5+mbert") for a deliberately
    mixed-family ensemble (set via src.config.model.CORPUS_ENSEMBLE_HEAD_FAMILIES).
    processed_root/splits: read the tokenised splits from another root (default
    PROCESSED_DATA) and build only these splits, e.g. the raw-text test twin under
    utils.paths.RAW_TEST_PROCESSED_DATA (src/evaluation/model_raw_test.py).
    """
    heads = CORPUS_ENSEMBLE_HEADS[corpus]
    head_families = resolve_head_families(corpus, family)
    ckpts = {
        h: (
            checkpoint_dir
            if checkpoint_dir is not None
            else checkpoint_layout.family_dir(CHECKPOINTS_DIR, corpus, head_families[h])
        )
        / checkpoint_layout.specialist_name(h)
        for h in heads
    }
    missing = [h for h, p in ckpts.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Specialist checkpoints not found for head(s) {missing} — "
            f"run run_specialist_trial() for every head in {heads} first."
        )

    # All specialists sharing one family are trained from the same inherited S2
    # config (Stage 0 specialist training), so max_seq_length/input are read once per
    # distinct family present
    # (from that family's first head) and assumed shared within that family.
    distinct_families = sorted(set(head_families.values()))
    hp_by_family = {
        fam: torch.load(
            next(ckpts[h] for h in heads if head_families[h] == fam), map_location="cpu"
        )["hp"]
        for fam in distinct_families
    }

    # Each specialist's data provenance (_data_provenance), None for a checkpoint saved before
    # it was recorded. mmap: only the small "data" entry is read, not the weights again.
    provenance = {
        h: torch.load(p, map_location="cpu", mmap=True).get("data") for h, p in ckpts.items()
    }

    out_dir = (
        (ENSEMBLE_DATA if out_root is None else out_root)
        / corpus
        / ensemble_family_key(corpus, family)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    todo: List[str] = []
    for split in splits:
        out_path = out_dir / f"{split}.pt"
        if out_path.exists() and not force:
            log.info("[ensemble-cache] %s exists — skip (force=True to overwrite)", out_path)
        else:
            todo.append(split)
    if not todo:
        return todo

    # Load/tokenize once per DISTINCT family present (not once per head),
    # each family has its own tokenization, but the same underlying rows in
    # the same order for a given corpus/split (ETL pretokenizes the same
    # source rows three ways), so labels from any one family's dataset apply
    # to every head.
    datasets: Dict[str, Dict[str, ProcessedDataset]] = {split: {} for split in todo}
    labels: Dict[str, Any] = {}
    seen: Dict[str, Optional[torch.Tensor]] = {split: None for split in todo}
    # One value per cache: every family's tokenised text must agree on the language tag.
    language_tags: Dict[str, set[bool]] = {split: set() for split in todo}
    for split in todo:
        for fam in distinct_families:
            fam_hp = hp_by_family[fam]
            data = ProcessedDataset.load(
                corpus=corpus,
                model_key="byt5" if fam == "byt5" else fam,
                split=split,
                max_len=int(fam_hp["max_seq_length"]),
                inp_key=fam_hp.get("input", "full"),
                root=processed_root,
            )
            datasets[split][fam] = data
            language_tags[split].add(data.language_tag)
            if split not in labels:
                labels[split] = data.labels
                if split == "train":
                    seen[split] = _seen_by_specialists(data, provenance)
        if len(language_tags[split]) > 1:
            raise ValueError(
                f"[ensemble-cache] {corpus}/{split}: the specialists' caches disagree on the "
                "language tag (cleaning_meta.json); re-tokenise them from one cleaned corpus"
            )

    # One specialist on the device at a time: three resident fp32 xlmr encoders plus a
    # batch-128 forward pass overrun a 6 GB card. Same forward passes, same batches, so the
    # embeddings do not depend on this order.
    # Concatenated per head as soon as it is encoded, so host RAM holds at most one head's
    # chunk list next to its concatenated copy.
    embeddings: Dict[str, Dict[str, torch.Tensor]] = {split: {} for split in todo}
    for h in heads:
        fam = head_families[h]
        specialist = load_transformer_checkpoint(ckpts[h]).to(device).eval()
        with torch.no_grad():
            for split in todo:
                loader = DataLoader(
                    datasets[split][fam],
                    batch_size=batch_size,
                    shuffle=False,
                    collate_fn=torch_collate_fn,
                )
                chunks: List[torch.Tensor] = []
                for batch in loader:
                    ids = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    if fam == "byt5":
                        chunks.append(specialist.encode(ids, mask).cpu())
                    else:
                        ttids = batch.get("token_type_ids")
                        ttids = ttids.to(device) if ttids is not None else None
                        chunks.append(specialist.encode(ids, mask, ttids).cpu())
                embeddings[split][h] = torch.cat(chunks, dim=0)
                del chunks
        del specialist
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for split in todo:
        language_tag = language_tags[split].pop() if language_tags[split] else False
        payload: Dict[str, Any] = {
            "embeddings": {h: embeddings[split][h] for h in heads},
            "labels": labels[split],
            # Carried into EnsembleEmbeddingDataset so combiner trials can log it too.
            "language_tag": language_tag,
        }
        if seen[split] is not None:
            payload[SEEN_BY_SPECIALIST_KEY] = seen[split]
        out_path = out_dir / f"{split}.pt"
        torch.save(payload, out_path)
        log.info("[ensemble-cache] wrote %s", out_path)
    return todo


# ---------------------------------------------------------------------------
# Ensemble (combiner) trial - Option A SE1 / SE2
#
# Trains only EnsembleHierarchicalHead's parameters on cached, frozen specialist
# embeddings (build_embedding_cache above) - no encoder forward pass per trial.
# ---------------------------------------------------------------------------


# Combiner validation (uh2/uh3). Constant split seed when the launch sets no --data-seed, so
# every combiner trial of a cell is scored on the same rows (paired comparisons).
_COMBINER_SPLIT_SEED = 0
# Share of the unseen rows held out for combiner validation in the blending split.
_COMBINER_UNSEEN_VAL_FRAC = 0.25
# Fallback hold-out when no unseen rows can be used; the legacy trial split's share.
_COMBINER_FALLBACK_VAL_FRAC = DEFAULT_VAL_FRAC
# Fewer unseen rows than this per part and the split degrades (blend -> unseen_val -> in_sample).
_MIN_COMBINER_ROWS = 200
COMBINER_VAL_BLEND = "blend"  # train and validate on rows no specialist saw
COMBINER_VAL_UNSEEN = "unseen_val"  # train in-sample, validate on unseen rows
COMBINER_VAL_IN_SAMPLE = "in_sample"  # both in-sample (stacking bias accepted, stated)


def _stratified_holdout(
    rows: np.ndarray, strata: np.ndarray, frac: float, seed: int
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(keep, holdout) subsets of `rows`, stratified by `strata[rows]`; None when sklearn
    cannot stratify them (a class with a single row)."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    try:
        keep, held = next(sss.split(rows, strata[rows]))
    except ValueError:
        return None
    return rows[keep], rows[held]


def _padded_class_counts(
    data: EnsembleEmbeddingDataset, head: str, rows: np.ndarray
) -> torch.Tensor:
    """`data.class_counts_for(head, rows)` zero-padded to the class count of the whole cache."""
    counts = torch.as_tensor(data.class_counts_for(head, rows.tolist()))
    all_labels = data.labels[head]
    present = all_labels[all_labels != ABSENT_LABEL]
    n_classes = int(present.max()) + 1 if present.numel() else 0
    if counts.numel() >= n_classes:
        return counts
    return torch.cat([counts, torch.zeros(n_classes - counts.numel(), dtype=counts.dtype)])


def _combiner_split(
    data: EnsembleEmbeddingDataset, strat_col: str, seed: int
) -> Tuple[np.ndarray, np.ndarray, str]:
    """(train_rows, val_rows, mode) over the train cache, never the test split.

    `blend`: rows no specialist trained on are split 75/25 into combiner training and
    validation, so neither sees an embedding a specialist has memorised (holdout stacking).
    `unseen_val`: too few unseen rows to split, so the combiner trains on the in-sample
    rows and validates on the unseen ones. `in_sample`: the cache has no seen mask
    (specialists saved before their rows were recorded) or almost no unseen rows, so a
    stratified 10% of all training rows validates; the stacking bias is accepted and the
    mode is logged (`train__combiner_val`) so a reader can tell the cases apart."""
    strata = data.labels[strat_col].numpy()
    rows = np.arange(len(data))
    seen = data.seen_by_specialist
    if seen is not None:
        seen_np = seen.numpy().astype(bool)
        unseen, in_sample = rows[~seen_np], rows[seen_np]
        if len(unseen) >= 2 * _MIN_COMBINER_ROWS:
            parts = _stratified_holdout(unseen, strata, _COMBINER_UNSEEN_VAL_FRAC, seed)
            if parts is not None and min(len(parts[0]), len(parts[1])) >= _MIN_COMBINER_ROWS:
                return parts[0], parts[1], COMBINER_VAL_BLEND
        if len(unseen) >= _MIN_COMBINER_ROWS and len(in_sample) > 0:
            return in_sample, unseen, COMBINER_VAL_UNSEEN
    parts = _stratified_holdout(rows, strata, _COMBINER_FALLBACK_VAL_FRAC, seed)
    if parts is None:  # unstratifiable strata: plain shuffled hold-out
        perm = np.random.default_rng(seed).permutation(rows)
        n_val = max(1, int(round(_COMBINER_FALLBACK_VAL_FRAC * len(rows))))
        parts = (np.sort(perm[n_val:]), np.sort(perm[:n_val]))
    log.warning(
        "[ensemble] combiner validates in-sample (%s): no usable rows unseen by every "
        "specialist — retrain the specialists with --data-seed to record their rows",
        "no seen mask in the cache" if seen is None else f"{int((~seen.numpy()).sum())} unseen",
    )
    return parts[0], parts[1], COMBINER_VAL_IN_SAMPLE


# Locals are this ensemble trial's own per-head embedding/combiner state, not
# incidental sprawl.
# pylint: disable-next=too-many-locals
def run_ensemble_trial(
    request: TrialRequest, pool: Optional[List[PoolEntry]] = None
) -> TrialOutcome:
    """
    Trains EnsembleHierarchicalHead directly on cached (build_embedding_cache)
    embeddings: deliberately does NOT construct EnsembleSubwordEncoder /
    EnsembleByT5Classifier or load the specialist checkpoints at all, and does
    NOT go through _run_family_trial/_fit (no encoder, no OOM-halving, no LR
    scheduler: this trains only a small combiner head). Those wrapper classes
    exist for inference on raw text (running both frozen encoders); SE1/SE2
    never touch raw text, so loading the specialists here would defeat the
    entire point of caching (no GPU-bound transformer pass per trial).

    request.context.checkpoint_dir/pool (both required together, e.g. from
    uh3/SE2: the combiner-optimization stage) add the combiner to pool's
    retention pool if it's top-worthy via _update_pool; see also
    load_ensemble_checkpoint.
    """
    hp = request.hp
    context = request.context
    corpus = context.corpus
    family = context.family
    device = context.device
    torch.manual_seed(request.trial_seed)

    heads = CORPUS_ENSEMBLE_HEADS[corpus]
    family_key = ensemble_family_key(corpus, family)
    # The combiner never reads the test split: validation (best epoch, pool, the uh2/uh3
    # Reporter) comes from training rows, preferably ones no specialist was trained on,
    # see _combiner_split. The test split is read once, by uh4.
    cached = EnsembleEmbeddingDataset.load(
        corpus=corpus, family=family_key, split="train", root=context.ensemble_cache_root
    )
    split_seed = (
        context.runtime.data_seed if context.runtime.data_seed is not None else _COMBINER_SPLIT_SEED
    )
    train_rows, val_rows, combiner_val = _combiner_split(
        cached, CORPUS_SPECS[corpus].strat_col, split_seed
    )
    train_data = Subset(cached, train_rows.tolist())
    val_data = Subset(cached, val_rows.tolist())
    # Per-head embedding width - a single int when every head shares one
    # family (today's only-ever case); EnsembleHierarchicalHead projects any
    # head whose width differs, so a mixed-family cache (built with different
    # specialist backbones per head) combines correctly too.
    hidden_size = {h: cached.embeddings[h].shape[1] for h in heads}

    head_cfg = _build_ensemble_head_config(hp, corpus)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    head = EnsembleHierarchicalHead(hidden_size, head_cfg).to(device)

    bs = hp.batch_size
    train_loader = DataLoader(
        train_data,
        batch_size=bs,
        shuffle=True,
        collate_fn=torch_collate_fn,
        drop_last=True,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=min(bs * 2, 128),
        shuffle=False,
        collate_fn=torch_collate_fn,
        pin_memory=True,
    )

    # Padded to each head's full class count: a rare top class can be missing from the
    # combiner's training rows, and an unpadded bincount would then be shorter than the logits.
    class_counts: Dict[str, Optional[torch.Tensor]] = {
        h: _padded_class_counts(cached, h, train_rows) for h in heads
    }

    optimiser = torch.optim.AdamW(head.parameters(), lr=hp.learning_rate)

    loss_curve: List[Dict] = []
    tracker = _BestEpochTracker(mode="max")
    for epoch in range(context.n_epochs):
        head.train()
        total_loss, total_count = 0.0, 0
        for batch in train_loader:
            labels = {h: batch[f"label_{h}"].to(device, non_blocking=True) for h in heads}
            embs = {h: batch[f"emb_{h}"].to(device, non_blocking=True) for h in heads}
            logits = head(embs)
            loss, _ = multilabel_loss(
                logits, labels, levels=CORPUS_SPECS[corpus].levels, class_counts=class_counts
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            n = batch[f"emb_{heads[0]}"].size(0)
            total_loss += loss.item() * n
            total_count += n
        loss_curve.append({"epoch": epoch + 1, "train_loss": total_loss / max(total_count, 1)})

        head.eval()
        eval_out = run_ensemble_eval_loop(head, val_loader, heads, device)
        epoch_f1 = _compute_head_metrics(eval_out.preds, eval_out.labels).get(
            metric_key("f1", HEAD_GLOBAL), -1.0
        )
        # Cache the raw eval-loop output (not the processed metrics) at the best
        # epoch, so restore() below leaves the metrics computation with everything
        # it needs - no second forward pass over val_loader just to recover what
        # this epoch already produced.
        tracker.update(epoch_f1, head, extra=eval_out)

    tracker.restore(head, "ensemble", metric_key("f1", HEAD_GLOBAL))

    best = tracker.best_extra
    all_preds, all_labels_d, all_langs = best.preds, best.labels, best.langs
    metrics = _compute_head_metrics(all_preds, all_labels_d)
    metrics.update(
        accumulate_lang_metrics(all_preds, all_labels_d, all_langs, lang_vocab=GLOBAL_LANG_VOCAB)
    )
    if device.type == "cuda":
        metrics["peak_vram_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        metrics["peak_vram_reserved_mb"] = torch.cuda.max_memory_reserved(device) / 2**20
    outcome = TrialOutcome(
        metrics=metrics,
        loss_curve=loss_curve,
        params={"train__combiner_val": combiner_val, **language_tag_params(cached.language_tag)},
    )
    if context.checkpoint_dir is not None and pool is not None:
        val = metrics.get(metric_key("f1", HEAD_GLOBAL), -1.0)
        _update_pool(
            head.state_dict,
            {"mean": val},
            hp.as_dict(),
            metrics,
            pool,
            context.checkpoint_dir,
            "best_mean",
            ("dropout", "batch_size"),
        )
    return outcome


def _build_ensemble_head_config(
    hp: Union[TrialHyperparams, Dict], corpus: str
) -> EnsembleHeadConfig:
    """EnsembleHeadConfig fields read from a trial/checkpoint hp the same way
    everywhere a combiner head gets (re)built: run_ensemble_trial takes a
    TrialHyperparams; load_ensemble_checkpoint/assemble_ensemble_model take the
    raw dict a checkpoint blob stores (_load_checkpoint_blob), so both shapes
    are accepted rather than forcing every checkpoint reader through a
    TrialHyperparams conversion it has no other use for."""
    cascade_mode: CascadeMode
    if isinstance(hp, TrialHyperparams):
        combiner_arch, combiner_hidden_dim = hp.combiner_arch, hp.combiner_hidden_dim
        dropout, cascade_mode = hp.dropout, hp.cascade_mode
    else:
        combiner_arch = hp.get("combiner_arch", "linear")
        combiner_hidden_dim = int(hp.get("combiner_hidden_dim", 256))
        dropout = float(hp["dropout"])
        cascade_mode = hp.get("cascade_mode", "independent")
    return EnsembleHeadConfig(
        corpus=corpus,
        combiner_arch=combiner_arch,
        combiner_hidden_dim=combiner_hidden_dim,
        dropout=dropout,
        cascade_mode=cascade_mode,
    )


def _load_combiner_blob(path: Path, corpus: str) -> Tuple[Dict, EnsembleHeadConfig]:
    """(state_dict, head_cfg) for the combiner checkpoint at `path`: the one place
    _load_checkpoint_blob + _build_ensemble_head_config are paired, shared by
    load_ensemble_checkpoint (combiner-only, for cached-embedding eval) and
    assemble_ensemble_model (combiner + specialists, for raw-text serving), which
    otherwise differ in what they build AROUND this same saved combiner state."""
    state_dict, hp, _ = _load_checkpoint_blob(path)
    return state_dict, _build_ensemble_head_config(hp, corpus)


def load_ensemble_checkpoint(
    path: Path, corpus: str, hidden_size: Union[int, Dict[str, int]]
) -> EnsembleHierarchicalHead:
    """Reconstruct a UH combiner (EnsembleHierarchicalHead) from a checkpoint saved
    by run_ensemble_trial's _update_pool call. hidden_size comes from the cached specialist
    embeddings (not stored in hp, since it's a property of the backbone, not the
    combiner), see evaluate_ensemble_on_test's caller. A single int when every
    head shares one embedding width (today's only-ever case); a per-head dict
    for a mixed-family cache: EnsembleHierarchicalHead projects any head whose
    width differs."""
    state_dict, head_cfg = _load_combiner_blob(path, corpus)
    head = EnsembleHierarchicalHead(hidden_size, head_cfg)
    head.load_state_dict(state_dict)
    return head


def assemble_ensemble_model(
    family: str,
    corpus: str,
    device: torch.device,
    checkpoint_dir: Optional[Path] = None,
    low_memory: bool = False,
) -> "EnsembleByT5Classifier | EnsembleSubwordEncoder":
    """Reconstruct the full end-to-end UH model (frozen specialists + trainable
    combiner) as one servable module, loading each head's specialist from its
    own family's checkpoint dir (see resolve_head_families). Used by UH4Stage
    to log a single loadable MLflow model artifact, so uh serving resolves the
    same way as sh/tf: one MLflow run, one `final_model` artifact.

    Only same-family ensembles can be served live today: a genuinely
    mixed-tokenizer ensemble (e.g. mBERT + ByT5) can be assembled here for
    introspection but not served, since FrozenEnsembleBase.forward() feeds one
    shared input_ids/attention_mask tensor to every specialist. Offline
    training/eval of mixed ensembles already works, since it reads cached embeddings.
    `low_memory` is passed to load_transformer_checkpoint for each specialist.
    """
    heads = CORPUS_ENSEMBLE_HEADS[corpus]
    head_families = resolve_head_families(corpus, family)
    specialists = {
        h: load_transformer_checkpoint(
            (
                checkpoint_dir
                if checkpoint_dir is not None
                else checkpoint_layout.family_dir(CHECKPOINTS_DIR, corpus, head_families[h])
            )
            / checkpoint_layout.specialist_name(h),
            low_memory=low_memory,
        ).eval()
        for h in heads
    }

    combiner_dir = (
        checkpoint_dir
        if checkpoint_dir is not None
        else checkpoint_layout.ensemble_dir(
            CHECKPOINTS_DIR, corpus, ensemble_family_key(corpus, family)
        )
    )
    state_dict, head_cfg = _load_combiner_blob(combiner_dir / checkpoint_layout.BEST_MEAN, corpus)

    wrapper_cls = EnsembleByT5Classifier if family == "byt5" else EnsembleSubwordEncoder
    model = wrapper_cls(specialists, head_cfg)
    model.head.load_state_dict(state_dict)
    return model.to(device).eval()


# evaluate_ensemble_on_test / evaluate_checkpoint_on_test moved to
# src/evaluation/model_test_scoring.py - TEST-split scoring isn't training-specific.
# Checkpoint loading/cache building (build_embedding_cache, load_ensemble_checkpoint)
# stayed here since training-time callers (run_ensemble_trial, run_trial,
# assemble_ensemble_model) need them too; eval_transformer reaches them via
# transformer_worker.load_transformer_checkpoint (src/model/training_loop.py's
# family-dispatching wrapper around load_byt5_checkpoint/load_subword_checkpoint).
# (_byt5_task_names removed 2026-07-24 - byt5_adapter no longer takes task_names;
# multilabel_loss reads whatever heads are present in logits/labels directly.)
