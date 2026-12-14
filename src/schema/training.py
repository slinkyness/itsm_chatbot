"""src/schema/training.py: dataclasses configuring a training run.

- TF-IDF: `TFIDFRunConfig` / `TFIDFRunResult` (one sklearn search phase in and out) and the
  per-classifier defaults `SVMConfig`, `LogRegSAGAConfig`, `LogRegLBFGSConfig`,
  `ComplementNBConfig` that src/model/tfidf_model.py builds pipelines from.
- Transformers: `TrainRuntime` (device, precision and loader settings of one process) and
  `TransformerEncoderConfig` (pooling, cascade mode, fusion point; one class for subword
  mBERT/XLM-R and ByT5, told apart by `model_name`).

Shapes are derived from the corpus registry (src/config/etl.py's CORPUS_SPECS) and the
per-family constants in src/config/model.py, so a new corpus or backbone needs no edit here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Optional, Union, get_args

import numpy as np

from src.config.etl import CORPUS_SPECS
from src.config.model import (
    ACCEPTED_SEQUENCE_LENGTHS,
    CORPUS_ENSEMBLE_HEADS,
    CORPUS_INPUT_MAP,
    SUPPORTED_BACKBONES,
    ByT5PoolingStrategy,
    CascadeMode,
    FusionPoint,
    LayerAggregation,
    SubWordPoolingStrategy,
)

if TYPE_CHECKING:
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

# ── Run Configs TFIDF ─────────────────────


@dataclass
class TFIDFRunConfig:
    """One TF-IDF search phase to run (src/hpo/hpo_stage_tfidf.py builds it).

    Attributes:
        search: The unfitted sklearn search over a TFIDFModel pipeline.
        tag: Label of the phase in log lines, e.g. "multi_lang | queue | svm | Phase 1".
        phase: HPO phase number (1 wide, 2 narrow, 3 final).
        seed: Seed recorded with the result (the search's own random_state is set where
            the search is built).
    """

    search: Union[RandomizedSearchCV, GridSearchCV]
    tag: str
    phase: int
    seed: int | None


@dataclass
class TFIDFRunResult:
    """Outcome of one search phase: scores, params, and the seed used.

    `best_score`/`best_std` are the metric the search was asked to MAXIMISE
    (src.model.tfidf_model.REFIT_SCORER, macro-F1). That is a property of the search,
    not a claim that this metric matters more than the others when reporting:
    `best_scores` carries the winning candidate's value for EVERY scorer, keyed
    by canonical metric base, and callers log them all identically. `best_params` is keyed
    by pipeline param path ("tfidf__min_df", "clf__C", ...).
    """

    phase: int
    best_score: float
    best_params: dict
    best_std: float
    seed: int | None
    elapsed_s: float
    search: Union[RandomizedSearchCV, GridSearchCV]
    # Index of the winning candidate in `search.cv_results_`, so a caller can
    # pull any column for it without re-deriving the argmax.
    best_index: int = 0
    # {canonical metric base: value} for the winning candidate - "f1",
    # "accuracy", "recall", "converged".
    best_scores: dict = field(default_factory=dict)
    # Per-candidate fit wall time for the winning candidate, from
    # cv_results_["mean_fit_time"]/["std_fit_time"]. Distinct from `elapsed_s`,
    # which times the WHOLE search (n_trials x cv_splits fits) - different
    # quantities, so they must not share a metric key.
    fit_seconds: float = 0.0
    fit_seconds_std: float = 0.0


# ── TF-IDF Model Configs ─────────────────────


@dataclass
class TFIDFModelConfig:
    """Shared TfidfVectorizer defaults; each subclass adds one classifier's defaults and its
    `kind` ("svm" | "logreg" | "cnb"; TFIDFModel.name is finer: "logreg_saga" |
    "logreg_lbfgs" for the two logreg configs).

    Attributes:
        ngram_range: Word n-gram range passed to TfidfVectorizer.
        max_features: Vocabulary cap (most frequent terms kept).
        sublinear_tf: Use 1 + log(tf) term weighting.
        min_df: Minimum document frequency. The default 0.01 is a fraction of documents;
            the tf searches sample an int document count (randint(1, 20)), so tuned and
            logged values are counts.
        max_df: Maximum document frequency, as a fraction (drops near-stopwords).
    """

    ngram_range: tuple = (1, 2)
    max_features: int = 200_000
    sublinear_tf: bool = True
    min_df: float = 0.01
    max_df: float = 0.95
    # ClassVar, not a regular field: a fixed per-subclass discriminator (mirrors
    # src.model.tfidf_model.TFIDFModel.name), not something a caller should be able
    # to override per-instance the way min_df/max_features are.
    kind: ClassVar[str] = ""

    @property
    def is_iterative(self):
        """True when `kind` ends in "cnb" (ComplementNBConfig), False for svm and logreg.
        Note: this is the inverse of what the name says (ComplementNB is closed-form, the
        other two are iterative solvers); no code path reads it."""
        return self.kind.endswith("cnb")


@dataclass
class SVMConfig(TFIDFModelConfig):
    """LinearSVC defaults: `C` (inverse regularisation), `max_iter`, `tol`; the SVC has no
    predict_proba, so it is wrapped in CalibratedClassifierCV with `calib_cv` folds and
    `calib_method` ("sigmoid" | "isotonic")."""

    C: float = 1.0  # pylint: disable=invalid-name
    max_iter: int = 5_000
    tol: float = 1e-3
    calib_cv: int = 3
    calib_method: str = "sigmoid"
    kind: ClassVar[str] = "svm"


@dataclass
class LogRegSAGAConfig(TFIDFModelConfig):
    """LogisticRegression defaults for the saga solver (`C` inverse regularisation)."""

    C: float = 5.0  # pylint: disable=invalid-name
    max_iter: int = 3_000
    tol: float = 1e-3
    solver: str = "saga"
    kind: ClassVar[str] = "logreg"


@dataclass
class LogRegLBFGSConfig(TFIDFModelConfig):
    """LogisticRegression defaults for the lbfgs solver (`C` inverse regularisation)."""

    C: float = 5.0  # pylint: disable=invalid-name
    max_iter: int = 500
    tol: float = 1e-4
    solver: str = "lbfgs"
    kind: ClassVar[str] = "logreg"


@dataclass
class ComplementNBConfig(TFIDFModelConfig):
    """ComplementNB defaults: `alpha` (additive smoothing). sublinear_tf is fixed off for
    this classifier (not an init argument)."""

    alpha: float = 0.1
    sublinear_tf: bool = field(default=False, init=False)
    kind: ClassVar[str] = "cnb"


# ── Run Configs Encoder ─────────────────────


# Valid stored values for TrainRuntime's tri-state/enum fields. `PRECISIONS` excludes
# "auto" deliberately - src/hpo/transformer_hpo.py's CLI resolution turns an "auto"
# CLI value into a concrete precision (bf16/fp16/fp32) before ever constructing a
# TrainRuntime, so "auto" reaching __post_init__ would mean that resolution was skipped.
PRECISIONS: tuple[str, ...] = ("fp32", "bf16", "fp16")
OOM_ROLLBACK: tuple[str, ...] = ("halve", "snapshot")
AUTO_DETECT_OPTIONS: tuple[str, ...] = ("on", "off", "auto")
# Share of a trial's subsample held out for validation when no --val-frac is given: the
# split every trial before 2026-10-14 used (and the value a missing train__val_frac means).
DEFAULT_VAL_FRAC: float = 0.1


@dataclass(frozen=True)
class TrainRuntime:
    """Process-level training settings of one transformer launch (precision, checkpointing,
    early stopping, LR schedule, data protocol), built once per launch by src/hpo/
    transformer_hpo.py after its CLI resolution (resolve_training_envelope turns "auto"
    values into concrete ones) and passed to every trial through TrialContext.runtime.
    Validated on construction (`__post_init__`).

    Attributes:
        precision: "fp32" | "bf16" | "fp16" (never "auto": resolved before construction).
        tf32: Allow TF32 matmuls on Ampere+ GPUs (Colab A100); no effect on older GPUs.
        grad_ckpt: Gradient checkpointing (recompute activations to save VRAM).
        oom_rollback: On CUDA OOM, False halves the batch and continues; True restores a
            snapshot and retries the epoch exactly.
        early_stop: Enable EarlyStopper on validation loss; the `early_stop_*` fields are its
            patience (epochs), absolute and relative improvement floors, and minimum epochs.
        lr_sched: Enable the warmup + plateau LR schedule; the `lr_sched_*` fields are its
            peak overrides (per (family, head), then global), floor and warmup ratios and
            plateau patience/factor/floor. With it on, the applied LR is the resolved peak, not
            the trial's sampled learning rate.
        data_seed: Seed of the stratified subsample and validation split, shared by every
            trial and head of the launch; None means each encoder trial's own seed draws both
            (legacy runs). Combiner trials always split with a fixed seed of their own.
        val_frac: Share of the subsample held out for validation, in (0, 0.5).
        teacher_forcing: Train the hierarchical child levels on the true parent class (hard
            cascade) instead of the parent's own prediction, and score every trial a second
            time with the true parent fed in. Only the sh3 conditioning variant
            (--teacher-forcing) sets it.
    """

    # GPU optimisation
    precision: str = "fp32"  # fp32 | bf16 | fp16
    tf32: bool = False
    # Checkpointing
    grad_ckpt: bool = False  # gradient checkpointing (TransformerEncoderConfig field)
    oom_rollback: bool = False  # False (halve+continue) | True (snapshot at exact epoch retry)
    # Early Stopper Information
    early_stop: bool = False
    # ABSOLUTE improvement floor. Until 2026-09-04 EarlyStopper's constructor default
    # (1e-4) was the only value this could ever take, because transformer_worker never
    # passed it - the knob existed but was not wired. It matters most for byt5, whose
    # loss scale (~5-7) makes the relative floor below resolve to ~0.005-0.007, under
    # the 0.01 criterion that family is now held to.
    early_stop_patience: int = 3  # epochs of no improvement before stopping
    early_stop_min_delta: float = 1e-4
    early_stop_min_delta_rel: float = 1e-3  # relative-to-best-loss improvement floor
    early_stop_min_epochs: int = 1  # floor before early stopping can trigger at all
    # LR Scheduler Information
    lr_sched: bool = False
    # Fixed-override peaks for this first iteration (see the evidence note at
    # src/config/model.py's LR_SCHED_PEAK_EVIDENCE): a trial's own
    # hp["learning_rate"] is NOT consulted for the schedule's peak by design;
    # resolve_lr_schedule_peak's precedence is (family, head) > family > global >
    # the baked-in evidence constant. Keyed dicts, not a single scalar, since sh3
    # is family-scoped but uh1 needs per-head-and-per-model scoping.
    lr_sched_peak_by_head: dict[tuple[str, str], float] = field(default_factory=dict)
    lr_sched_peak: float = 1e-6  # global CLI override, beats the evidence table
    lr_sched_floor_ratio: float = 0.1  # floor = resolved peak * this
    lr_sched_warmup_ratio: float = 0.1  # warmup_steps = total_steps * this
    lr_sched_plateau_patience: int = 2  # epochs of val_loss stall before a shrink
    lr_sched_plateau_factor: float = 0.5  # multiplicative shrink on stall
    lr_sched_plateau_min_lr_ratio: float = 0.1  # plateau floor = resolved floor * this
    # Data protocol. `data_seed` draws the stratified subsample and the validation subset
    # (transformer_worker._split_datasets) separately from the trial's own seed, which keeps
    # driving weight init and data order. None = the legacy behaviour, where the one trial
    # seed drew both. A launch-level value is shared by every trial and every uh1 head, so
    # trials compare on the same validation subset and all specialists of a corpus train on
    # the same rows (what the combiner's unseen-row validation relies on). `val_frac` is the
    # share of the subsample held out for validation; 0.1 reproduces the legacy split.
    data_seed: Optional[int] = None
    val_frac: float = DEFAULT_VAL_FRAC
    # Conditioning variant: child levels see the true parent class during training (hard
    # cascade), and each trial is also scored with the true parent (oracle keys).
    teacher_forcing: bool = False

    def __post_init__(self) -> None:
        """Validate every field on construction, so a TrainRuntime built directly (e.g. in a
        test) is checked the same way as the launch's own, whose CLI resolution only turns
        "auto"/CUDA fallbacks into concrete values before constructing it.

        Raises:
            ValueError: naming the first field that is out of range or of the wrong type;
                early-stopping and LR-schedule bounds are checked only when enabled.
        """
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.precision!r}")
        if not isinstance(self.tf32, bool):
            raise ValueError(f"tf32 must be a boolean, got {self.tf32!r}")
        if not isinstance(self.grad_ckpt, bool):
            raise ValueError(f"grad_ckpt must be a boolean, got {self.grad_ckpt!r}")
        if not isinstance(self.oom_rollback, bool):
            raise ValueError(f"oom_rollback must be a boolean, got {self.oom_rollback!r}")
        if not isinstance(self.early_stop, bool):
            raise ValueError(f"early_stop must be a boolean, got {self.early_stop!r}")
        if self.early_stop:
            if self.early_stop_patience < 1:
                raise ValueError("early_stop_patience must be >= 1")
            if self.early_stop_min_delta < 0:
                raise ValueError("early_stop_min_delta must be >= 0")
            if self.early_stop_min_delta_rel <= 0:
                raise ValueError("early_stop_min_delta_rel must be > 0")
            if self.early_stop_min_epochs < 1:
                raise ValueError("early_stop_min_epochs must be >= 1")

        if not isinstance(self.lr_sched, bool):
            raise ValueError(f"lr_sched must be a boolean, got {self.lr_sched!r}")
        if self.lr_sched:
            if not 0 <= self.lr_sched_floor_ratio <= 1:
                raise ValueError("lr_sched_floor_ratio must be in [0, 1]")
            # 0 is valid and documented ("0 disables warmup").
            if not 0 <= self.lr_sched_warmup_ratio <= 1:
                raise ValueError("lr_sched_warmup_ratio must be in [0, 1]")
            if self.lr_sched_plateau_patience < 1:
                raise ValueError("lr_sched_plateau_patience must be >= 1")
            if not 0 < self.lr_sched_plateau_factor < 1:
                raise ValueError("lr_sched_plateau_factor must be in (0, 1)")
            if not 0 <= self.lr_sched_plateau_min_lr_ratio <= 1:
                raise ValueError("lr_sched_plateau_min_lr_ratio must be in [0, 1]")
        if not 0 < self.val_frac < 0.5:
            raise ValueError(f"val_frac must be in (0, 0.5), got {self.val_frac!r}")
        if self.data_seed is not None and self.data_seed < 0:
            raise ValueError(f"data_seed must be >= 0, got {self.data_seed!r}")
        if not isinstance(self.teacher_forcing, bool):
            raise ValueError(f"teacher_forcing must be a boolean, got {self.teacher_forcing!r}")

    def resolve_lr_sched_peak_for_head(
        self, head_family: str, target_head: str
    ) -> tuple[Optional[float], Optional[str]]:
        """(value, source) for this (family, head): None/None when lr_sched is off.
        Resolved per head, not once for the whole launch: uh1's --lr_sched_peak_for
        override tier genuinely varies within one launch (per specialist), unlike
        sh3's plain lr_sched_peak read (one family, no head axis)."""
        if not self.lr_sched:
            return None, None
        if (head_family, target_head) in self.lr_sched_peak_by_head:
            return (
                self.lr_sched_peak_by_head[(head_family, target_head)],
                "cli_override:lr_sched_peak_for",
            )
        return self.lr_sched_peak, "resolved_at_launch"


# ── Encoder Configs (subword / ByT5) ─────────────────────


@dataclass
class TransformerEncoderConfig:
    """Architecture hyperparameters of one transformer classifier, for both families (subword
    mBERT/XLM-R and ByT5). `model_name` is the only thing that tells a byt5 config from a
    subword one (see `kind`/`is_byt5`). Built per trial from a TrialRequest by
    src/model/transformer_worker._build_family_config and from a checkpoint's stored hp by
    src/model/training_loop's loader; consumed by SubwordEncoder / ByT5Classifier and their
    heads (src/model/model_helpers.py).

    Attributes:
        corpus: CORPUS_SPECS key, "multi_lang" | "linux_bugs"; fixes heads and class counts.
        model_name: "mbert" | "xlmr" | "byt5" (SUPPORTED_BACKBONES key).
        dropout: Dropout before each classification head.
        pooling: Token pooling; subword "cls" | "mean" | "max", byt5 "eos" | "mean" | "max".
        layer_aggregation: "last" | "avg_h" | "concat_h" over the last `n_layers` layers.
        cascade_mode: Parent-to-child conditioning, "independent" | "soft" | "hard"
            (hierarchical corpora only).
        fusion_point: "pre" (parent signal enters the child classifier's input) or "post"
            (independent logits blended afterwards; requires cascade_mode="independent").
        parent_weight / child_weight: One float per non-root level (len(levels) - 1), None
            for all 1.0; parent_weight scales the parent signal in the forward pass,
            child_weight scales the child's loss. Reset to None on flat corpora.
        unfreeze_encoder_layers: Number of LAST encoder blocks left trainable (0 = heads only).
        gradient_checkpointing: Recompute activations in backward to save VRAM.
        max_seq_length: Token (subword) or byte (byt5) budget; one of ACCEPTED_SEQUENCE_LENGTHS
            (the searched lengths plus the pinned-only lengths of src.config.model).
        input_key: Text column, "full" | "truncated".
        seed: Torch seed of the trial.
        levels, cascade, num_classes: Copied from CorpusSpec in `__post_init__` (not init
            arguments) so model code reads them off the config.

    Raises:
        ValueError: from `__post_init__` on an out-of-vocabulary value or a level missing
            from head_classes. A wrong-length parent_weight/child_weight is accepted here and
            raises on the first `resolved_weights` read (HierarchicalHead.__init__).
    """

    # Corpus - drives head sizes and which path is active
    corpus: str = "multi_lang"

    # Backbone - short key resolved via SUPPORTED_BACKBONES
    model_name: str = "xlmr"
    dropout: float = 0.1
    # "mean" is valid for both families; __post_init__ checks it against the family's set.
    pooling: Union[SubWordPoolingStrategy, ByT5PoolingStrategy] = "mean"

    # Which hidden layer(s) feed pooling - "last" (default) reproduces today's
    # single-layer behavior exactly. See model_helpers.aggregate_hidden_layers
    # (the avg_h/concat_h axis of Zangari et al. (2023)).
    layer_aggregation: LayerAggregation = "last"
    n_layers: int = 1

    # Parent → Child conditioning signal (hierarchical path only)
    cascade_mode: CascadeMode = "independent"
    # Where that conditioning happens: "pre" (HierarchicalHead, default,
    # today's only-ever behavior) or "post" (PostClassifierHierarchicalHead,
    # DH-BERT-style post-classifier logit blend). See model_helpers.py.
    fusion_point: FusionPoint = "pre"
    # Per-edge weight scaling how much a parent level's (possibly uncertain)
    # prediction should carry into its child's forward-pass input - an
    # architectural knob (affects predictions, not just training loss), unlike
    # child_weight (a loss-only, call-scoped parameter - see
    # model_helpers.multilabel_loss). One entry per non-root level
    # (len(levels)-1); None means "all 1.0" (unscaled, today's default
    # behavior); see resolved_weights().
    parent_weight: Optional[list[float]] = None
    child_weight: Optional[list[float]] = None

    # Freeze strategy - number of LAST encoder blocks left trainable (0 = heads only)
    unfreeze_encoder_layers: int = 0
    gradient_checkpointing: bool = False

    # Tokenisation budget, checked against ACCEPTED_SEQUENCE_LENGTHS[model_name] in __post_init__.
    max_seq_length: int = 128

    # Input column
    input_key: str = "full"

    # Random seed
    seed: int = 42

    # Populated by __post_init__ directly from CORPUS_SPECS[corpus] - model
    # code (e.g. model_helpers.HierarchicalHead) reads these straight off the
    # config instead of looking CORPUS_SPECS up itself.
    levels: list[str] = field(init=False)
    cascade: dict[str, str] = field(init=False)

    # Unified per-head class-count map - every head this corpus actually
    # predicts, flat or hierarchical alike: "priority" always, "type" when
    # present, "queue" for flat corpora, one entry per declared level for
    # hierarchical ones. Copied verbatim from CorpusSpec.head_classes
    # (src/config/etl.py) and validated below - this is the *only* per-head
    # class-count surface on this config now; the previous named fields
    # (num_type_classes/num_priority_classes/num_queue_classes/num_l1_classes/
    # num_l2_classes) were removed in favor of it, so a new corpus with
    # different head names needs no new named field anywhere in the codebase,
    # just a new CorpusSpec.head_classes entry. Not an HF convention either
    # way - HF's own configs (BertConfig/T5Config) only ever have a single
    # flat num_labels, so there's no precedent this could conflict with; this
    # is entirely our own bookkeeping.
    num_classes: dict[str, int] = field(init=False)

    @property
    def is_hierarchical(self) -> bool:
        """Derived from the corpus's declared cascade edges (self.cascade,
        populated in __post_init__ from CorpusSpec.cascade), not hardcoded to
        a specific corpus name: any future corpus registered in CORPUS_SPECS
        with a non-empty `cascade` is automatically hierarchical."""
        return bool(self.cascade)

    @property
    def resolved_weights(self) -> tuple[list[float], list[float]]:
        """(parent_weight, child_weight), each defaulted/validated to exactly
        len(levels)-1 entries (one per non-root level) for the corpus's
        declared hierarchy: ([], []) for a flat corpus. Raises if an
        explicitly-set array has the wrong length, rather than silently
        truncating/padding. Both arrays' lengths are checked in one
        vectorized numpy comparison rather than a repeated per-array loop.
        """
        n_edges = max(len(self.levels) - 1, 0)
        raw = (self.parent_weight, self.child_weight)
        names = ("parent_weight", "child_weight")

        lengths: np.ndarray = np.fromiter(
            (n_edges if w is None else len(w) for w in raw), dtype=int, count=2
        )
        set_mask = np.array([w is not None for w in raw])
        bad = np.flatnonzero(set_mask & (lengths != n_edges))
        if bad.size:
            i = int(bad[0])
            raise ValueError(
                f"{names[i]} has {lengths[i]} entries, expected {n_edges} "
                f"(len(levels)-1) for corpus {self.corpus!r}"
            )

        parent_weight = [1.0] * n_edges if self.parent_weight is None else list(self.parent_weight)
        child_weight = [1.0] * n_edges if self.child_weight is None else list(self.child_weight)
        return parent_weight, child_weight

    @property
    def backbone_hf_name(self) -> str:
        """HF hub id / local path for the backbone."""
        return SUPPORTED_BACKBONES.get(self.model_name, self.model_name)

    @property
    def kind(self) -> str:
        """ "byt5" or "subword", derived from model_name by substring match, so a byt5
        variant (e.g. "byt5-large") is recognised without a registry update."""
        return "byt5" if "byt5" in self.model_name.lower() else "subword"

    @property
    def is_byt5(self) -> bool:
        """True for the byte-level ByT5 family (ByT5Classifier), False for mBERT/XLM-R."""
        return self.kind == "byt5"

    # A sequence of independent field-validation checks - each branch is its
    # own rule, not incidental complexity; splitting would just relocate them.
    # pylint: disable-next=too-many-branches
    def __post_init__(self) -> None:
        if self.corpus not in CORPUS_SPECS:
            raise ValueError(
                f"Invalid corpus {self.corpus!r}. Must be one of: {sorted(CORPUS_SPECS)}"
            )
        if self.model_name not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Invalid model_name {self.model_name!r}. "
                f"Must be one of: {sorted(SUPPORTED_BACKBONES)}"
            )
        if self.input_key not in CORPUS_INPUT_MAP:
            raise ValueError(
                f"Invalid input_key {self.input_key!r}. "
                f"Must be one of: {sorted(CORPUS_INPUT_MAP)}"
            )
        if self.layer_aggregation not in get_args(LayerAggregation):
            raise ValueError(
                f"Invalid layer_aggregation {self.layer_aggregation!r}. "
                f"Must be one of: {get_args(LayerAggregation)}"
            )
        if not isinstance(self.n_layers, int) or self.n_layers <= 0:
            raise ValueError(f"n_layers must be a positive int, got {self.n_layers!r}")
        if self.fusion_point not in get_args(FusionPoint):
            raise ValueError(
                f"Invalid fusion_point {self.fusion_point!r}. Must be one of: {get_args(FusionPoint)}"
            )
        if self.cascade_mode not in get_args(CascadeMode):
            raise ValueError(
                f"Invalid cascade_mode {self.cascade_mode!r}. Must be one of: {get_args(CascadeMode)}"
            )
        if self.fusion_point == "post" and self.cascade_mode != "independent":
            raise ValueError(
                f"fusion_point='post' (post-classifier fusion) requires cascade_mode='independent' "
                f"(no pre-classifier signal) — got cascade_mode={self.cascade_mode!r}"
            )

        spec = CORPUS_SPECS[self.corpus]
        self.levels = list(spec.levels)
        self.cascade = dict(spec.cascade)
        self.num_classes = dict(spec.head_classes)

        if self.max_seq_length not in ACCEPTED_SEQUENCE_LENGTHS[self.model_name]:
            if self.is_byt5 and self.max_seq_length == 128:
                self.max_seq_length = 256
            else:
                raise ValueError(
                    f"Invalid max_seq_length {self.max_seq_length} for model {self.model_name!r}. "
                    f"Must be one of: {ACCEPTED_SEQUENCE_LENGTHS[self.model_name]}"
                )
        if self.is_byt5:
            if self.pooling not in get_args(ByT5PoolingStrategy):
                raise ValueError(
                    f"Invalid pooling strategy {self.pooling!r}. "
                    f"Must be one of: {get_args(ByT5PoolingStrategy)}"
                )
        else:
            if self.pooling not in get_args(SubWordPoolingStrategy):
                raise ValueError(
                    f"Invalid pooling strategy {self.pooling!r}. "
                    f"Must be one of: {get_args(SubWordPoolingStrategy)}"
                )
        if not self.is_hierarchical:
            self.parent_weight = None
            self.child_weight = None
        # Every level this corpus declares must have a matching head_classes
        # entry, and every head_classes value must be a positive int - fail
        # fast at construction, not with an obscure KeyError/shape mismatch
        # deep inside a forward() call.
        missing = [lvl for lvl in self.levels if lvl not in self.num_classes]
        if missing:
            raise ValueError(
                f"corpus {self.corpus!r} declares levels {self.levels!r} but "
                f"CorpusSpec.head_classes is missing entries for {missing!r}"
            )
        for head, n in self.num_classes.items():
            if not isinstance(n, int) or n <= 0:
                raise ValueError(
                    f"num_classes[{head!r}] must be a positive int for corpus "
                    f"{self.corpus!r}, got {n!r}"
                )


@dataclass
class EnsembleHeadConfig:
    """
    Config for the UH / Option-A combiner head (the ML-BERT-style ensemble of
    Zangari et al. (2023); the "gated" combiner_arch is this project's own addition,
    see EnsembleHierarchicalHead's docstring).

    The only trainable part once the frozen single-task specialists (one per head in
    CORPUS_ENSEMBLE_HEADS[corpus]) are fixed. Backbone-agnostic: hidden_size is passed
    in at construction time by whichever wrapper (EnsembleSubwordEncoder or
    EnsembleByT5Classifier) builds the head, since it depends on which backbone the
    specialists use.

    cascade_mode governs how the child head reads its input inside the combiner (LCpL's
    "level-k prediction optionally fed to level k+1" clause). The fused entry point: all
    specialist embeddings concatenated: is unconditional in every mode; only the child
    head's input changes:

        independent  child reads fused only (parallel to every other head)
        hard         child reads cat([fused, onehot(argmax(parent_logits.detach))])
        soft         child reads cat([fused, softmax(parent_logits)]): gradient flows

    Flat corpora (empty CorpusSpec.cascade) have no child head, so only
    ``independent`` is valid there.
    """

    corpus: str = "linux_bugs"
    combiner_arch: str = "linear"  # "linear" | "mlp"
    combiner_hidden_dim: int = 256  # only used when combiner_arch == "mlp"
    dropout: float = 0.1
    cascade_mode: CascadeMode = "independent"
    # Fused embedding width when specialists' hidden sizes differ (e.g. a
    # literal cross-architecture ensemble of mBERT + ByT5 specialists). None
    # (default) means "infer from the specialists at construction time"
    # (FrozenEnsembleBase.__init__ uses max(hidden_sizes)) - same-hidden-size
    # ensembles need never set this.
    common_dim: Optional[int] = None

    # Populated by __post_init__ from the corpus vocab tables
    heads: tuple[str, ...] = field(init=False)  # combiner output heads == specialists
    head_sizes: dict[str, int] = field(init=False)  # head -> num_classes
    cascade: dict[str, str] = field(init=False)  # child_head -> parent_head ({} = flat)

    @property
    def is_hierarchical(self) -> bool:
        """Same derivation as TransformerEncoderConfig.is_hierarchical (self.cascade,
        populated in __post_init__ from CorpusSpec.cascade): added so a caller
        holding either config can check hierarchy the same way instead of only one
        of the two sibling configs offering it."""
        return bool(self.cascade)

    def __post_init__(self) -> None:
        if self.corpus not in CORPUS_SPECS:
            raise ValueError(
                f"Invalid corpus {self.corpus!r}. Must be one of: {sorted(CORPUS_SPECS)}"
            )
        if self.combiner_arch not in ("linear", "mlp", "gated"):
            raise ValueError(
                f"Invalid combiner_arch {self.combiner_arch!r}. "
                "Must be 'linear', 'mlp', or 'gated'."
            )
        spec = CORPUS_SPECS[self.corpus]
        self.heads = CORPUS_ENSEMBLE_HEADS[self.corpus]
        self.head_sizes = {h: spec.head_classes[h] for h in self.heads}
        self.cascade = spec.cascade
        if self.cascade_mode != "independent" and not self.cascade:
            raise ValueError(
                f"cascade_mode={self.cascade_mode!r} requires a hierarchical corpus with a "
                f"cascade edge; corpus {self.corpus!r} is flat (only 'independent' allowed)."
            )
