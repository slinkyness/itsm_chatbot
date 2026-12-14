"""src/schema/trial_request.py: the fully-resolved objects a transformer HPO trial
actually runs on: TrialHyperparams (this trial's own sampled draw), TrialContext
(constant across one stage-launch's (or, for uh1, one specialist's) whole
n_trials loop), TrialRequest (the two combined, plus this trial's seed), and
TrialOutcome (what a trial produces).

src/hpo/transformer_stage_base.py builds a TrialRequest per trial; the three trial entry points
of src.model.transformer_worker (run_trial, run_specialist_trial, run_ensemble_trial) take one
and return a TrialOutcome, which src/tracking/mlflow_logging.py logs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

from src.config.model import (
    ByT5PoolingStrategy,
    CascadeMode,
    FusionPoint,
    LayerAggregation,
    SubWordPoolingStrategy,
)
from src.schema.training import TrainRuntime

if TYPE_CHECKING:
    from pathlib import Path

    import torch


@dataclass(frozen=True)
class TrialHyperparams:
    """One fully-resolved, typed draw from HP_REGISTRY's space: the value object
    sample_stage_hp's dict output becomes at the one boundary (from_dict) before
    it enters a trial, so legacy key aliases are resolved once, not at each consumer.
    Field meanings match TransformerEncoderConfig (src/schema/training.py); in addition
    `learning_rate` is the sampled LR (the applied one when the LR schedule is off),
    `batch_size` the training batch size, `child_weight` the loss weight of the child level
    (hierarchical corpora), and `combiner_*` the uh2/uh3 combiner head.

    Deliberately permissive on construction (`from_dict` ignores dict keys this
    class does not declare, such as bookkeeping-only keys like "seed" that a
    trial's own MLflow param logging still reads off the ORIGINAL raw hp dict,
    not off this type, see transformer_stage_base.py's trial-construction call
    sites) rather than strict-rejecting: this type's job is "what training
    actually consumes", not "the complete stored record of a trial", which
    stays the raw dict for logging purposes.
    """

    model_name: str
    pooling: Union[SubWordPoolingStrategy, ByT5PoolingStrategy] = "mean"
    input: str = "full"
    layer_aggregation: LayerAggregation = "last"
    n_layers: int = 1
    learning_rate: float = 2e-5
    dropout: float = 0.1
    batch_size: int = 16
    max_seq_length: int = 128
    unfrozen_layers: int = 0
    cascade_mode: CascadeMode = "independent"
    child_weight: Optional[float] = None
    fusion_point: FusionPoint = "pre"
    # The sh3 composite axis (unfolds to cascade_mode + fusion_point). Display/
    # bookkeeping only - training reads the derived pair, but the per-trial log
    # header (format_hp over as_dict()) needs it or it prints "n/a".
    fusion_mode: Optional[str] = None
    gradient_checkpointing: bool = False  # byt5-only knob; harmless default elsewhere
    combiner_arch: str = "linear"  # uh2/uh3 only
    combiner_hidden_dim: int = 256  # uh2/uh3 only

    @classmethod
    def from_dict(cls, hp: Dict[str, Any]) -> "TrialHyperparams":
        """The one conversion boundary from sample_stage_hp's dict output (and from
        a torch.load'd checkpoint blob's stored hp dict) to this type.

        `hp` keys are the canonical names; older short aliases (lr, bs, dr, seq,
        freeze_layers, ckpt, comb_dim, ...) are accepted as fallbacks. Unknown keys are
        ignored. Note that two fallback defaults differ from the field defaults: a missing
        sequence length reads as 256 and a missing gradient_checkpointing as True."""
        return cls(
            model_name=hp.get("model_name", "missing"),
            pooling=hp.get("pooling", hp.get("pool", "mean")),
            input=hp.get("input", "full"),
            layer_aggregation=hp.get("layer_aggregation", hp.get("strategy", "last")),
            n_layers=int(hp.get("n_layers", hp.get("layers", 1))),
            learning_rate=float(hp.get("learning_rate", hp.get("lr", 2e-5))),
            dropout=float(hp.get("dropout", hp.get("dr", 0.1))),
            batch_size=int(hp.get("batch_size", hp.get("bs", 16))),
            max_seq_length=int(hp.get("max_seq_length", hp.get("seq_length", hp.get("seq", 256)))),
            unfrozen_layers=int(
                hp.get("unfrozen_layers", hp.get("freeze_layers", hp.get("unfrozen", 0)))
            ),
            cascade_mode=hp.get("cascade_mode", "independent"),
            child_weight=hp.get("child_weight", hp.get("child_w")),
            fusion_point=hp.get("fusion_point", hp.get("fusion", "pre")),
            fusion_mode=hp.get("fusion_mode"),
            gradient_checkpointing=bool(hp.get("gradient_checkpointing", hp.get("ckpt", True))),
            combiner_arch=hp.get("combiner_arch", hp.get("comb_arch", "linear")),
            combiner_hidden_dim=int(hp.get("combiner_hidden_dim", hp.get("comb_dim", 256))),
        )

    def as_dict(self) -> Dict[str, Any]:
        """Back to a plain dict: for checkpoint persistence (PoolEntry.hp, later
        reloaded as a raw dict by build_embedding_cache/load_ensemble_checkpoint/
        assemble_ensemble_model) and for the per-trial log line (format_hp). MLflow
        PARAM logging (mlflow_logging.log_transformer_trial) reads the ORIGINAL raw
        hp dict instead, not this: that dict also carries bookkeeping keys (e.g.
        "seed") this type deliberately does not model, see the class docstring."""
        return asdict(self)


@dataclass(frozen=True)
class TrialContext:
    """Constant across one stage-launch's (or, for uh1, one specialist's) whole
    n_trials loop. `runtime` is resolved exactly once, in transformer_hpo.py,
    before any trial runs, including `runtime.early_stop`/`runtime.lr_sched`,
    which are already the final per-launch decision (operator override or this
    stage's own default, baked in at CLI-resolution time: one process only
    ever runs one --stage, so there is no separate "stage default" to carry
    here alongside them). `lr_sched_peak` is the one runtime-derived value that
    genuinely needs re-resolving per TrialContext rather than per launch: uh1
    builds one TrialContext per specialist head, and
    runtime.lr_sched_peak_by_head can differ head to head: resolved inline
    (a plain dict .get() with a fallback to runtime.lr_sched_peak) at each of
    the two call sites in hpo_stage_transformer.py, not via a named function.

    Attributes:
        family: "mbert" | "xlmr" | "byt5".
        corpus: "multi_lang" | "linux_bugs".
        n_epochs: Maximum training epochs per trial (early stopping may end sooner).
        sample_n: Training rows subsampled per encoder trial (stratified on `strat_col`)
            before the validation split; a value at or above the number of labelled rows
            takes every row. Combiner trials ignore it and `strat_col`.
        strat_col: Head whose labels stratify the subsample (CorpusSpec.strat_col).
        device: Torch device the trial trains on.
        runtime: The launch's TrainRuntime.
        lr_sched_peak: The resolved LR-schedule peak for this context (per head on uh1);
            meaningful only with runtime.lr_sched.
        checkpoint_dir: Where retained-pool checkpoints are written; None saves none.
        swept: HP axes this stage samples, named in the per-trial log header.
        target_head: The one head a uh1 specialist trains (None elsewhere).
        ensemble_cache_root: Root of the cached specialist embeddings for combiner trials
            (None = data/ensemble/).
    """

    family: str
    corpus: str
    n_epochs: int
    sample_n: int
    strat_col: str
    device: "torch.device"
    runtime: TrainRuntime
    lr_sched_peak: float = 1e-6
    checkpoint_dir: Optional["Path"] = None
    swept: Sequence[str] = ()
    target_head: Optional[str] = None  # uh1 specialist trials only
    # uh2/uh3/uh4 combiner trials: where the cached specialist embeddings live. None = the
    # standard data/ensemble/ tree; a phase-four seed replicate passes its own root so its
    # freshly trained specialists never overwrite the cache of the promoted ones.
    ensemble_cache_root: Optional["Path"] = None


@dataclass(frozen=True)
class TrialRequest:
    """Everything one trial runs on: its hyperparameters, the launch-wide context and its
    own seed (weight init and data order; for encoder trials also the subsample and
    validation split unless runtime.data_seed is set; combiner trials split with a fixed
    seed of their own)."""

    hp: TrialHyperparams
    context: TrialContext
    trial_seed: int


@dataclass(frozen=True)
class TrialOutcome:
    """What one trial produces, logged by src/tracking/mlflow_logging.py.

    Attributes:
        metrics: Validation scores keyed by canonical MetricKey strings
            (`{base}__{head}__{lang}__{agg}`).
        loss_curve: One dict per epoch: "epoch" (1-based), "train_loss", and for encoder
            trials also "val_loss", "batch_size" and "lr" (combiner trials log train loss only).
        batch_series: Per-batch step series, "loss" and "lr" -> [(step, value), ...].
        distribution: Prediction-distribution metrics (DistributionMetricKey-shaped).
        params: Run conditions decided inside the trial, logged as params.
    """

    metrics: Dict[str, float]  # canonical MetricKey-shaped scores
    loss_curve: List[Dict]  # per-epoch, unchanged from today
    batch_series: Dict[str, List[Tuple[int, float]]] = field(default_factory=dict)  # "loss"/"lr"
    distribution: Dict[str, float] = field(default_factory=dict)  # DistributionMetricKey-shaped
    # Trial-decided run conditions, logged as params under their stored names (today only the
    # combiner's `train__combiner_val`, which depends on the cache it found, not on the launch).
    params: Dict[str, str] = field(default_factory=dict)
