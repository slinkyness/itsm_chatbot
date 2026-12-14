"""src/schema/mlflow_naming.py: the canonical MLflow naming/vocabulary contract: stage
codes, tag keys, the `{base}__{head}__{lang}__{agg}` metric-name shape (`MetricKey`),
trial param renaming, and value coercion for reading MLflow's string-typed params back
out.

Writers (src/tracking/mlflow_logging.py, the HPO stages, phase-four scoring) and readers
(src/tracking/trial_frames.py, the Reporter, db_migrate, the notebooks) take their keys from
here, so a stored name is defined once; a few places still spell a key literally (e.g.
"f1__global__all__m" in training_loop and a notebook). Pure vocabulary: no logging logic and no
torch/mlflow imports, so log-only tooling and the WASM notebooks can import it. (The module is
not named `mlflow.py` because that would shadow the real package.)
"""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Iterable, Mapping, Optional

from src.config.etl import GLOBAL_LANG_TO_ID

# ---------------------------------------------------------------------------
# Stage vocabulary - the single source of truth for `tags.stage` values.
# ---------------------------------------------------------------------------
#
# A stage code is <arch><phase>: an architecture prefix + an HPO phase number.
# Phase semantics are UNIFORM across architectures:
#     1 = wide sweep    2 = narrowing    3 = final    (4 = evaluation, added in
#     the evaluation cluster)
# The architecture prefix encodes HOW a prediction is derived - the `arch` tag:
#     tfidf        per-head independent classical pipelines        → tf1 tf2 tf3
#     shared       one transformer encoder feeds all heads         → sh1 sh2 sh3
#     independent  per-head frozen specialists + trainable combiner → uh1 uh2 uh3
#                  (Option A, the ML-BERT-style specialist ensemble)
ARCHITECTURES: tuple[str, ...] = ("tfidf", "shared", "independent")
ARCH_PREFIX: dict[str, str] = {"tfidf": "tf", "shared": "sh", "independent": "uh"}
PHASES: tuple[str, ...] = (
    "1",
    "2",
    "3",
    "4",
)  # 4 = evaluation (test-set scoring of phase-3 winners)

STAGES_TFIDF: tuple[str, ...] = tuple(f"tf{p}" for p in PHASES)
STAGES_SHARED: tuple[str, ...] = tuple(f"sh{p}" for p in PHASES)
STAGES_INDEPENDENT: tuple[str, ...] = tuple(f"uh{p}" for p in PHASES)
STAGES: tuple[str, ...] = STAGES_TFIDF + STAGES_SHARED + STAGES_INDEPENDENT

_ARCH_BY_PREFIX: dict[str, str] = {v: k for k, v in ARCH_PREFIX.items()}

# HPOStage family groups (src/schema/hpo_stage.py): FAMILY_TFIDF is also the model_family tag and
# model_name of the tf* runs; every sh*/uh* stage registers under FAMILY_TRANSFORMER.
FAMILY_TFIDF = "tfidf"
FAMILY_TRANSFORMER = "transformer"


def stage_prefixes(model_family: str) -> tuple[str, ...]:
    """Stage-code prefixes a model family can run under: tfidf only `tf`; every
    transformer family both `sh` (shared encoder) and `uh` (independent specialists)."""
    if model_family == "tfidf":
        return (ARCH_PREFIX["tfidf"],)
    return (ARCH_PREFIX["shared"], ARCH_PREFIX["independent"])


def arch_of_stage(stage: str) -> str:
    """Architecture (`arch` tag value) a stage code belongs to, e.g. 'sh2' → 'shared'."""
    return _ARCH_BY_PREFIX[stage[:2]]


def corpus_run_name(
    corpus: str, model_name: str, stage: str, head: Optional[str] = None, ts: Optional[str] = None
) -> str:
    """A parent run's name, ``hpo__{corpus}__[{head}_]{model_name}__{stage}_{ts}``, `ts` the UTC
    start to the second (now when None). db_migrate's `run_name_conforms` checks this shape."""
    ts = ts or datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    name_model = f"{head}_{model_name}" if head else model_name
    return f"hpo__{corpus}__{name_model}__{stage}_{ts}"


def trial_run_name(idx: int, failed: bool = False) -> str:
    """A trial child's name, ``trial__{idx:03d}``, with ``_FAILED`` for a failure record."""
    return f"trial__{idx:03d}" + ("_FAILED" if failed else "")


# The shared TF-IDF arm (src/hpo/tfidf_arms.py): one vectorizer config shared by
# every target, one classifier family per target. It keeps the tf3/tf4 stage codes, so its arch
# is NOT derivable from the stage (like a voting run's arch="voting"): db_migrate must not
# recompute it. Its runs live in their own experiment, outside mlflow_logging.EXPERIMENT_BY_FAMILY,
# so every reader that scopes by that map (results tables/figures, significance, voting, the
# benchmarks, the HPO reports) never sees them.
ARCH_TFIDF_SHARED = "tfidf_shared"
TFIDF_SHARED_EXPERIMENT = "ticket_cls_tfidf_shared"
# The character n-gram TF-IDF arm (src/hpo/tfidf_arms.py): each target's tf4 pipeline
# with a char_wb vectorizer. Same standing as the shared arm: tf3/tf4 stage codes, an arch the
# stage does not derive, its own experiment outside EXPERIMENT_BY_FAMILY.
ARCH_TFIDF_CHAR = "tfidf_char"
TFIDF_CHAR_EXPERIMENT = "ticket_cls_tfidf_char"
TFIDF_ARCHS: tuple[str, ...] = (ARCHITECTURES[0], ARCH_TFIDF_SHARED, ARCH_TFIDF_CHAR)


def is_tfidf(arch: str) -> bool:
    """True for an arch whose model is a set of per-target sklearn TF-IDF pipelines."""
    return arch in TFIDF_ARCHS


# `lineage` (shared|independent) is derivable from arch and kept only for the
# two transformer architectures; tfidf has no lineage. Live code now emits the
# `arch` tag (below); db_migrate backfills arch and drops the retired lineage tag.
LINEAGE_BY_STAGE: dict[str, str] = {s: "shared" for s in STAGES_SHARED} | {
    s: "independent" for s in STAGES_INDEPENDENT
}

# old (pre-unification) stage tag → new code, disambiguated by architecture.
# Old s1/s2/s3 meant tfidf phases OR transformer-shared phases depending on the
# run's model_family; s0/se1/se2 were always the transformer independent line.
STAGE_RENAME_TFIDF: dict[str, str] = {"s1": "tf1", "s2": "tf2", "s3": "tf3"}
STAGE_RENAME_SHARED: dict[str, str] = {"s1": "sh1", "s2": "sh2", "s3": "sh3"}
STAGE_RENAME_INDEPENDENT: dict[str, str] = {"s0": "uh1", "se1": "uh2", "se2": "uh3"}

# Pre-unification stage codes still present on historical runs (until db_migrate
# rewrites them). de-duplicated, order-preserving. db_migrate matches BOTH these
# and STAGES so it can find legacy parents and stay idempotent on migrated ones.
OLD_STAGES: tuple[str, ...] = tuple(
    dict.fromkeys([*STAGE_RENAME_TFIDF, *STAGE_RENAME_SHARED, *STAGE_RENAME_INDEPENDENT])
)

# Canonical tag keys, so callers stop hardcoding strings.
TAG_ARCH = "arch"  # "tfidf" | "shared" | "independent"
TAG_LINEAGE = "lineage"  # "shared" | "independent" (retired tag; db_migrate drops it)
# "+"-joined sorted backbone families of an ensemble's frozen members,
# e.g. "mbert" today, "byt5+mbert" for a future cross-family ensemble.
TAG_ENSEMBLE_MEMBERS = "ensemble_members"
# "false" on a trial whose solver hit its iteration cap on at least one CV fold.
# Set only when false: absence means "converged OR not measured", and the
# companion `converged__*` metric is what distinguishes those two.
TAG_CONVERGED = "converged"

# Step-indexed per-epoch loss metrics logged by log_trial (loss__<series>,
# step=epoch). Canonical: deliberately unmatched by every db_migrate
# rename/drop pattern so migrations pass them through untouched.
METRIC_LOSS_PREFIX = "loss__"

# Batch-level train loss series, logged as f"{METRIC_LOSS_PREFIX}{METRIC_BATCH_LOSS_KEY}"
# (loss__batch_train_loss) with step = a global batch index continuous across
# epochs. Same untouched-by-migrations reasoning as METRIC_LOSS_PREFIX above.
METRIC_BATCH_LOSS_KEY = "batch_train_loss"

# Sentinel key used to smuggle the batch-loss series through the `metrics`
# dict that already flows unchanged through run_trial/run_specialist_trial/
# _execute_trial/log_trial - avoids threading a new argument through every one
# of those call sites. Never a real metric: log_trial pops it back out before
# renaming/logging metrics, so it never reaches mlflow.log_metrics or
# db_migrate. loss_curve (one dict per epoch, asserted on by callers/tests)
# stays untouched - this does NOT live there.
LOSS_CURVE_BATCH_KEY = "batch_loss_curve"

# Batch-level LR series (sh3/uh1's WarmupCosinePlateauScheduler only - empty
# whenever the LR schedule is off), same shape/reasoning as
# METRIC_BATCH_LOSS_KEY/LOSS_CURVE_BATCH_KEY above: logged as
# f"{METRIC_LOSS_PREFIX}{METRIC_BATCH_LR_KEY}" (loss__batch_lr) with step = the
# same global batch index, smuggled through `metrics` under
# LOSS_CURVE_BATCH_LR_KEY and popped back out by log_trial before schema
# validation.
METRIC_BATCH_LR_KEY = "batch_lr"
LOSS_CURVE_BATCH_LR_KEY = "batch_lr_curve"

# Metric keys that carry no head/lang and must pass through every rename/drop
# pattern verbatim (already in final form). Single source of truth for both the
# live logger (mlflow_logging._rename_trial_metrics) and db_migrate, which
# previously each kept their own identical copy.
METRICS_UNTOUCHED: frozenset[str] = frozenset(
    {
        "val_loss",
        "elapsed_seconds",
        "batch_size_effective",
        "peak_vram_mb",
        "peak_vram_reserved_mb",
        "param_count",
        "artefact_bytes",
    }
)

# Offline inference latency, logged by `python -m src.tracking.latency_bench` (unless
# `--no-mlflow` is given) onto each design's promoted tf4/sh4/uh4 run: per-call p50/p95 milliseconds and
# examples/second at batch size 1 and 32, per device. Built by
# latency_bench.metric_name, e.g. latency_p50_ms_bs1_cpu, throughput_eps_bs32_cuda.
LATENCY_METRIC_KEYS: frozenset[str] = frozenset(
    f"{prefix}{field}_bs{batch_size}_{device}"
    for prefix, field in (("latency_", "p50_ms"), ("latency_", "p95_ms"), ("", "throughput_eps"))
    for batch_size in (1, 32)
    for device in ("cpu", "cuda")
)
METRICS_UNTOUCHED = METRICS_UNTOUCHED | LATENCY_METRIC_KEYS

# Run-level counters and training-mechanism metrics that are NOT `{base}__{head}__{lang}__{agg}`
# names and are written straight to MLflow (never through mlflow_logging._validate_trial_metrics,
# so deliberately NOT in METRICS_UNTOUCHED, which would loosen that gate). Live outputs, listed
# here so audits and classify_metric_key do not mistake them for legacy or unknown keys:
#   n_p1_candidates / n_p2_candidates / n_cross_pass -- tf2/tf3/tf4 sweep bookkeeping
#       (hpo_stage_tfidf.py). n_p2_candidates was once listed as legacy in db_migrate, which
#       would have soft-deleted every tf3 parent and stranded their children.
#   inherited_config_n_flagged -- how many inherited sweep-config axes a stage run flagged
#       (hpo_config_selection.py, logged on stage parents).
#   train__n_epochs_run / train__early_stopped -- derived from the loss curve in log_trial
#       (and backfilled by db_migrate for older trials).
#   clipped_params -- NOT a live writer: db_migrate's own output (the legacy `clipped_params`
#       tag turned into a 1.0 metric on tf2 sweep parents, see _derive_dist_metrics). It is
#       deliberately preserved across re-runs (_LEGACY_PARENT_METRICS note), so it is accepted
#       here rather than deleted; the same information now lives in the run__clip_* params.
#   cache_peak_vram_mb / cache_peak_vram_reserved_mb / cache_batch_size -- device peak and
#       encode batch size of the uh2/uh3 specialist embedding-cache build, logged on the stage
#       parent only when that launch built a cache (hpo_stage_transformer._run_ensemble_trials).
CACHE_PEAK_VRAM_METRIC = "cache_peak_vram_mb"
CACHE_PEAK_VRAM_RESERVED_METRIC = "cache_peak_vram_reserved_mb"
CACHE_BATCH_SIZE_METRIC = "cache_batch_size"
# Run-level metrics the HPO Reporter's noise floor also reads as noise-only covariates.
EPOCHS_RUN_METRIC = "train__n_epochs_run"
EARLY_STOPPED_METRIC = "train__early_stopped"
METRICS_RUN_LEVEL: frozenset[str] = frozenset(
    {
        "n_p1_candidates",
        "n_p2_candidates",
        "n_cross_pass",
        "inherited_config_n_flagged",
        EPOCHS_RUN_METRIC,
        EARLY_STOPPED_METRIC,
        "clipped_params",
        CACHE_PEAK_VRAM_METRIC,
        CACHE_PEAK_VRAM_RESERVED_METRIC,
        CACHE_BATCH_SIZE_METRIC,
    }
)

# Runtime (non-hyperparameter) params written under their stored names by
# mlflow_logging.log_trial: early stopping, the LR schedule (sh3/uh1 since 2026-09-20), the
# epoch ceiling. `learning_rate` of a scheduler-on trial is INERT: the applied peak is
# train__lr_sched_peak. trial__seed and
# trial__error come from _TRIAL_PARAM_RENAME ("seed", "failure_reason"). One home for the
# vocabulary the audit checks `train__*` / `trial__*` keys against.
# Phase-four seed replicates (sh4/uh4 --seed-replicates): each retrained copy of the selected
# configuration is its own sh4/uh4 run carrying these tags. The main results tables and the
# McNemar sweep skip runs with REPLICATE_OF_TAG (they would otherwise replace the promoted
# model's numbers, newest-run-wins); the significance module summarises them separately.
REPLICATE_OF_TAG = "replicate_of"  # what was replicated: the source run id, else the checkpoint
REPLICATE_IDX_TAG = "replicate_idx"  # 0..N-1, so replicate k of two designs can be paired
# "true" on a uh4 replicate finished from specialists an interrupted launch had already trained
# (--resume-replicate): its scores are those of the full copy, but it logs no cost metrics.
REPLICATE_RESUMED_TAG = "replicate_resumed"
# uh4 replicates whose combiner reads and predicts a subset of the corpus's ensemble heads
# (--combiner-heads): an ablation outside EXPERIMENT_BY_FAMILY, so no reader of the family
# experiments meets a run that scores fewer heads. The heads are the run tag COMBINER_HEADS_TAG
# ("l1+l2"), which also keeps the replicate indices of two subsets apart.
COMBINER_HEADS_EXPERIMENT = "ticket_cls_combiner_heads"
COMBINER_HEADS_TAG = "ensemble_heads"
# sh3 conditioning variant (--teacher-forcing): the hierarchical child levels train on the true
# parent class (hard cascade) and every trial is scored twice on its own hold-out, with the
# model's own parent prediction under the standard keys and with the true parent under
# oracle_parent__* keys (OracleParentMetricKey). It keeps the sh3 stage code, so its arch is NOT
# derivable from the stage; its runs live in their own experiment outside EXPERIMENT_BY_FAMILY,
# so no reader of the family experiments (selection, results tables/figures, findings, phase
# four) meets a run trained this way. Parent and child runs carry both variant tags.
TEACHER_FORCING_EXPERIMENT = "ticket_cls_teacher_forcing"
ARCH_SHARED_TEACHER_FORCED = "shared_teacher_forced"
CONDITIONING_VARIANT_TAG = "conditioning_variant"
ORACLE_SCORING_TAG = "oracle_scoring"
# Also the variant's checkpoint directory name (checkpoint_layout.variant_family_dir).
TEACHER_FORCING_VARIANT = "teacher_forcing"
TEACHER_FORCING_TAGS: dict[str, str] = {
    TAG_ARCH: ARCH_SHARED_TEACHER_FORCED,
    CONDITIONING_VARIANT_TAG: TEACHER_FORCING_VARIANT,
    ORACLE_SCORING_TAG: "true_parent",
}
# Phase-four run tags. "true" once the run's per-row predictions artifact is logged (the
# significance readers' filter); the promoted sh4/uh4 run per corpus, the promoted tf4 run per
# head; the run whose checkpoint the phase-four run scored.
PREDICTIONS_LOGGED_TAG = "predictions_logged"
BEST_FOR_CORPUS_TAG = "best_for_corpus"
BEST_FOR_HEAD_TAG = "best_for_head"
SOURCE_RUN_ID_TAG = "source_run_id"
# What a non-trial run is for: "serving_promotion" (a checkpoint promoted for serving),
# "early_stopping_probs" (src/evaluation/agent_dev_probs.py).
PURPOSE_TAG = "purpose"
# The MLflow run id of the classifier a non-trial run used (the model service's model): set on the
# early_stopping_probs runs, so a reader can take one classifier's probabilities by name.
CLASSIFIER_RUN_TAG = "classifier__run_id"


def predictions_logged_tag(split: str) -> str:
    """The "true" tag a run carries once its `split` predictions artifact is logged:
    predictions_logged for test, `{split}_predictions_logged` otherwise (val, test_raw)."""
    return PREDICTIONS_LOGGED_TAG if split == "test" else f"{split}_{PREDICTIONS_LOGGED_TAG}"


# Whether the text a trial trained on kept the leading <xx> language tag. Read by each dataset
# from the cleaning_meta.json next to its own files (TFIDFDataset, ProcessedDataset,
# EnsembleEmbeddingDataset) and logged on every trial; absent before 2026-10-18 (db_migrate
# backfills "false" with provenance).
PARAM_LANGUAGE_TAG = "data__language_tag"


def language_tag_params(language_tag: bool) -> dict[str, str]:
    """The stored form of a dataset's language-tag setting, ready to merge into trial params."""
    return {PARAM_LANGUAGE_TAG: "true" if language_tag else "false"}


TRAIN_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "train__early_stop",
        "train__es_patience",
        "train__es_min_delta",
        "train__es_min_delta_rel",
        "train__es_min_epochs",
        "train__es_target",
        "train__lr_sched",
        "train__lr_sched_peak",
        "train__lr_sched_peak_source",
        "train__lr_sched_floor",
        "train__lr_sched_warmup_ratio",
        "train__lr_sched_plateau_patience",
        "train__lr_sched_plateau_factor",
        "train__n_epochs_max",
        # data protocol (2026-10-14): the seed that drew the subsample + validation subset
        # when it differs from trial__seed, and the validation share (src/schema/cohort.py)
        "train__data_seed",
        "train__val_frac",
        "train__combiner_val",
        "trial__seed",
        "trial__error",
    }
)

# Logged params that are not hyperparameters: the trial's RNG seed and failure reason, and
# runtime switches (precision, tf32, checkpointing) that change elapsed time but not model
# quality. Every param-effect / correlation / coverage view excludes them; the set is the
# stored names, without the `param_` column prefix a wide frame adds. `trial_seed` /
# `trial_error` are the pre-rename spellings still stored verbatim on older runs (see
# _LOAD_CONFIG_DROP below; present in the 2026-10 precomputed EDA snapshots).
NON_HP_PARAMS: frozenset[str] = frozenset(
    {
        "trial__seed",
        "trial__error",
        "trial_seed",
        "trial_error",
        "model__precision",
        "model__tf32",
        "model__checkpoint",
    }
)

# ---------------------------------------------------------------------------
# Canonical metric-key construction - `{base}__{head}__{lang}__{agg}`
# ---------------------------------------------------------------------------
#
# This shape used to be hand-built as an f-string at ~15 call sites across
# src/hpo/hpo_stage_tfidf.py, src/hpo/hpo_stage_transformer.py, src/tracking/mlflow_logging.py
# and src/tracking/mlflow_db.py, which is the structural reason the tf-idf and
# transformer vocabularies drifted apart: nothing forced a new key to agree with
# the existing ones, or to be registered with the readers. metric_key() is now
# the one builder for producers and readers alike (resolve_target/heads_in below,
# src/tracking/trial_frames.py, the eda/ notebooks).

# Metric bases: WHAT is being measured. Scores carry the head/lang scoping the
# key shape implies; diagnostics reuse the same shape so one parser handles both.
METRIC_BASES: tuple[str, ...] = ("f1", "accuracy", "recall")
METRIC_CONVERGED = "converged"  # fraction of a candidate's CV fits that converged
METRIC_FIT_SECONDS = "fit_seconds"  # per-candidate fit wall time
METRIC_SUPPORT = "support"  # row counts (per-language validation-split sizes)
METRIC_PR_AUC = "pr_auc"  # macro PR-AUC (tf4/sh4/uh4 eval stages)
# share of test rows whose predicted (L1, L2) pair occurs in the training split
# (thesis §5.3/§5.8) - logged at eval stages under the HEAD_HIER head slot
METRIC_CONSISTENCY = "consistency"
HEAD_HIER = "hier"
METRIC_DIAGNOSTIC_BASES: tuple[str, ...] = (
    METRIC_CONVERGED,
    METRIC_FIT_SECONDS,
    METRIC_SUPPORT,
    METRIC_PR_AUC,
    METRIC_CONSISTENCY,
)
ALL_METRIC_BASES: tuple[str, ...] = METRIC_BASES + METRIC_DIAGNOSTIC_BASES

# Aggregation suffixes: HOW the number was produced.
AGG_MEAN, AGG_STD, AGG_WEIGHT = "m", "s", "w"
METRIC_AGGS: tuple[str, ...] = (
    AGG_MEAN,  # m   mean over the folds behind it (or a single eval's value)
    AGG_STD,  # s   standard deviation across those folds
    AGG_WEIGHT,  # w   support-weighted variant of the base, not macro
    "bm",  # bm  baseline: majority-class accuracy (uninformed floor)
    "br",  # br  baseline: random-guess macro-F1 (uninformed floor)
    "ho",  # ho  holdout: absolute number of specific language labels in validation split.
)

# Scope sentinel for the `lang` slot when a metric is not language-scoped.
LANG_ALL = "all"

ALL_LANG = list(GLOBAL_LANG_TO_ID) + [LANG_ALL]


@dataclass(frozen=True)
class MetricKey:
    """One canonical ``{base}__{head}__{lang}__{agg}`` metric name.

    The single source of truth for this format, and deliberately STRICT: an
    unknown base or agg raises at construction rather than yielding a key that
    reads fine, writes fine, and is then silently dropped by db_migrate's rename
    pass: whose when/then chain ends in ``.otherwise(None)`` plus a not-null
    filter, so an unregistered suffix loses its rows on the next migration.

    Being a validated value object is also what removes the need for the
    "rewrite a nearly-right key into the right key" helpers that used to
    accumulate around this format: a caller cannot construct a wrong name in the
    first place, so there is nothing to retrofit afterwards.
    """

    _KEY_SEGMENTS = 4
    # The base vocabulary this key type validates against - KpiMetricKey swaps it.
    _BASES = tuple(ALL_METRIC_BASES)

    base: str
    head: str
    lang: str = LANG_ALL
    agg: str = AGG_MEAN

    def __post_init__(self) -> None:
        if self.base not in self._BASES:
            raise ValueError(f"unknown metric base {self.base!r}; expected one of {self._BASES}")
        if self.lang not in ALL_LANG:
            raise ValueError(f"unknown metric lang {self.lang!r}; expected one of {ALL_LANG}")
        if self.agg not in METRIC_AGGS:
            raise ValueError(f"unknown metric agg {self.agg!r}; expected one of {METRIC_AGGS}")
        for slot, value in (("head", self.head), ("lang", self.lang)):
            if not value or "__" in value:
                raise ValueError(f"{slot} {value!r} must be non-empty and contain no '__'")

    def __str__(self) -> str:
        return f"{self.base}__{self.head}__{self.lang}__{self.agg}"

    def with_agg(self, agg: str) -> "MetricKey":
        """Sibling key at a different aggregation: the std of a mean, say.

        Replaces the ``key[:-1] + "s"`` string surgery consumers used to do,
        which silently resolved to a wrong-but-existing key for any agg that was
        not exactly one character long.
        """
        return replace(self, agg=agg)

    @classmethod
    def parse(cls, key: str) -> "MetricKey | None":
        """Parse a stored key, or None when it is not in canonical form."""
        parts = key.split("__")
        if len(parts) != cls._KEY_SEGMENTS:
            return None
        try:
            return cls(*parts)
        except ValueError:
            return None


def metric_key(base: str, head: str, lang: str = LANG_ALL, agg: str = AGG_MEAN) -> str:
    """``str(MetricKey(...))``: the string form, for call sites that only need a
    name. `lang` is an ISO code from src.config.etl.GLOBAL_LANG_VOCAB or
    ``LANG_ALL``, never a raw ``language_encoded`` integer (which is how one
    language ended up spelled two ways, "1" and "de", on a single tf-idf run)."""
    return str(MetricKey(base, head, lang, agg))


HEAD_GLOBAL = "global"


def resolve_target(
    names: Iterable[str], head: Optional[str] = None, metric: str = "f1"
) -> Optional[str]:
    """The target metric name among `names` (a wide frame's columns, or the long
    `metrics.metric` value set). `head=None` -> the transformer global mean
    (`{metric}__global__all__m`); an explicit head -> `{metric}__{head}__all__m`. None
    when absent: notably tfidf's global case (tfidf logs no `global` head), which callers
    turn into a per-head instruction rather than a silent wrong number. The legacy
    spellings (f1__global_all__m, f1_mean, f1_macro) have zero rows since db_migrate
    normalised them, so no fallback is kept."""
    key = metric_key(metric, HEAD_GLOBAL if head is None else head)
    return key if key in set(names) else None


def heads_in(names: Iterable[str], metric: str = "f1") -> list[str]:
    """Per-head names (excluding the synthetic `global`) that have a
    `{metric}__{head}__all__m` entry among `names`, sorted. Reads the heads actually
    logged rather than a guessed list (priority/type/queue/l1/l2 vary by corpus)."""
    prefix, suffix = f"{metric}__", f"__{LANG_ALL}__{AGG_MEAN}"
    heads = {
        n[len(prefix) : -len(suffix)]
        for n in names
        if n.startswith(prefix) and n.endswith(suffix) and len(n) > len(prefix) + len(suffix)
    }
    heads.discard(HEAD_GLOBAL)
    return sorted(heads)


def scoped_metrics(
    values: Mapping[str, float],
    head: str,
    lang: str = LANG_ALL,
    agg: str = AGG_MEAN,
) -> dict[str, float]:
    """``{base: value}`` -> ``{canonical key: value}`` for one (head, lang, agg).

    The bulk constructor behind the per-head metric dicts in the tf-idf stages,
    so a call site states its scope once instead of repeating it per metric.
    """
    return {str(MetricKey(base, head, lang, agg)): float(v) for base, v in values.items()}


# ---------------------------------------------------------------------------
# test__* - final eval-on-test-split scores (sh4/uh4/tf4), layered as a literal
# "test" prefix in front of an otherwise-canonical MetricKey. Previously built
# as hand-written f-strings at every sh4/uh4/tf4 call site (MetricKey.parse's
# strict 4-segment split rejects the resulting 5-segment name outright, so
# these never went through any validated type until now).
# ---------------------------------------------------------------------------

TEST_METRIC_PREFIX = "test__"


@dataclass(frozen=True)
class TestMetricKey:
    """``test__{base}__{head}__{lang}__{agg}``: composes MetricKey rather than
    duplicating its validation."""

    inner: MetricKey

    def __str__(self) -> str:
        return f"{TEST_METRIC_PREFIX}{self.inner}"

    @classmethod
    def parse(cls, key: str) -> "TestMetricKey | None":
        """Parse a stored key, or None when it is not in canonical test__ form."""
        if not key.startswith(TEST_METRIC_PREFIX):
            return None
        inner = MetricKey.parse(key[len(TEST_METRIC_PREFIX) :])
        return cls(inner) if inner is not None else None


def test_metric_key(base: str, head: str, lang: str = LANG_ALL, agg: str = AGG_MEAN) -> str:
    """``str(TestMetricKey(...))``: the string form, for sh4/uh4/tf4 call sites that
    only need a name."""
    return str(TestMetricKey(MetricKey(base, head, lang, agg)))


# ---------------------------------------------------------------------------
# test_raw__* - the raw-text robustness check (src/evaluation/model_raw_test.py):
# a promoted phase-four model scored on the uncleaned twin of the test split
# (data/cleaned/<corpus>/test_raw.parquet: same rows, labels and order, text not
# cleaned). Its own prefix so these scores never read as, or overwrite, the
# cleaned-test test__* scores; logged only in RAW_TEST_EXPERIMENT, never on a
# tf4/sh4/uh4 run, and never read by selection.
# ---------------------------------------------------------------------------

RAW_TEST_METRIC_PREFIX = "test_raw__"
# The splits an eval run logs predictions for (src/evaluation/model_predictions.py): "test"
# (the held-out evaluation McNemar and the result tables read), "val" (the fixed validation
# slice of train, src/evaluation/scoring.py::validation_row_ids, that soft-voting weights are
# tuned on) and "test_raw" (the same test rows with uncleaned text, logged only by
# src/evaluation/model_raw_test.py in its own experiment). The test and test_raw names are also
# TFIDFDataset.load's parquet stems.
CLEANED_SPLIT, VAL_SPLIT, RAW_SPLIT = "test", "val", "test_raw"
RAW_TEST_EXPERIMENT = "raw_test_robustness"

# Experiments outside the HPO families (db_migrate._NON_HPO_EXPERIMENTS lists them): the
# assistant's KPI runs and the classifier probabilities its thresholds were read from, and the
# compute-cost benchmark (one run per measured cell, session and note).
AGENT_EVAL_EXPERIMENT = "agent_eval"
COMPUTE_COST_EXPERIMENT = "compute_cost"
# The external-classifier benchmark (one run per corpus), and the equal-context ablation: ByT5
# trained and scored at 1,024 bytes, outside every reader keyed on EXPERIMENT_BY_FAMILY.
SYSTEM_ONE_EXPERIMENT = "system_one"
BYT5_CONTEXT_EXPERIMENT = "ticket_cls_byt5_ctx1024"
# That arm's sh4 checkpoints scored on the uncleaned test twin (raw_test_robustness --experiment):
# kept out of RAW_TEST_EXPERIMENT, whose readers group by (corpus, arch, family) and would merge
# them into the 256-byte ByT5 cell.
BYT5_CONTEXT_RAW_TEST_EXPERIMENT = "raw_test_robustness_byt5_ctx1024"


@dataclass(frozen=True)
class RawTestMetricKey:
    """``test_raw__{base}__{head}__{lang}__{agg}``: TestMetricKey's shape under the
    raw-text prefix."""

    inner: MetricKey

    def __str__(self) -> str:
        return f"{RAW_TEST_METRIC_PREFIX}{self.inner}"

    @classmethod
    def parse(cls, key: str) -> "RawTestMetricKey | None":
        """Parse a stored key, or None when it is not in canonical test_raw__ form."""
        if not key.startswith(RAW_TEST_METRIC_PREFIX):
            return None
        inner = MetricKey.parse(key[len(RAW_TEST_METRIC_PREFIX) :])
        return cls(inner) if inner is not None else None


# ---------------------------------------------------------------------------
# oracle_parent__* - the teacher-forcing variant's second scoring of each sh3 trial
# (TEACHER_FORCING_EXPERIMENT): the same hold-out with the TRUE first-level class fed to the
# hierarchical child levels instead of the model's own prediction. Its own prefix so the
# standard keys keep meaning "what deployment gives"; logged only in that experiment.
# ---------------------------------------------------------------------------

ORACLE_PARENT_METRIC_PREFIX = "oracle_parent__"


@dataclass(frozen=True)
class OracleParentMetricKey:
    """``oracle_parent__{base}__{head}__{lang}__{agg}``: TestMetricKey's shape under the
    oracle-parent prefix."""

    inner: MetricKey

    def __str__(self) -> str:
        return f"{ORACLE_PARENT_METRIC_PREFIX}{self.inner}"

    @classmethod
    def parse(cls, key: str) -> "OracleParentMetricKey | None":
        """Parse a stored key, or None when it is not in canonical oracle_parent__ form."""
        if not key.startswith(ORACLE_PARENT_METRIC_PREFIX):
            return None
        inner = MetricKey.parse(key[len(ORACLE_PARENT_METRIC_PREFIX) :])
        return cls(inner) if inner is not None else None


# ---------------------------------------------------------------------------
# dist__* - dataset-composition diagnostics, NOT model-performance metrics.
# Runs logged before these existed were filled in once by a retroactive backfill
# (provenance-tagged, see db_migrate's backfill helpers); every live trial now
# computes and logs its own (see mlflow_logging.log_transformer_trial).
# ---------------------------------------------------------------------------

DIST_METRIC_PREFIX = "dist__"
# Named per-head dataset-composition counts (db_migrate's backfilled parent-level
# rows - see _backfill_tfidf_sample_abs).
DIST_DIMENSIONS: frozenset[str] = frozenset({"train", "classes", "sample"})
# dist__{lang} - a language-distribution count, backfilled at parent-run scope.
ALL_DIST_DIMENSIONS: frozenset[str] = DIST_DIMENSIONS | frozenset(GLOBAL_LANG_TO_ID)
# dist__lang_{code} / dist__label_{head}_{class} - live PER-TRIAL val-split
# composition, computed every trial by training_loop.evaluate() via
# src.evaluation.scoring.distribution_metrics(values, prefix, vocab): prefix is
# caller-supplied and the remainder is whatever np.unique(values) returns for
# that split (a language code or a raw/vocab-mapped class-label id), so unlike
# the parent-level dimensions above this namespace is open-ended by
# construction - there is no fixed vocabulary to validate the remainder
# against, only the dist__ prefix itself.


@dataclass(frozen=True)
class DistributionMetricKey:
    """``dist__{dimension}``: dataset composition, NOT a model-performance metric.
    Deliberately loose (any non-empty `dimension`, not a closed vocabulary):
    besides the named parent-level dimensions in ALL_DIST_DIMENSIONS, live
    per-trial distribution metrics carry an open-ended remainder (a language
    code, or a class-label id under a caller-chosen sub-prefix like
    ``lang_``/``label_{head}_``) that only the ``dist__`` prefix itself
    identifies, see the module comment above `DIST_METRIC_PREFIX`."""

    dimension: str

    def __post_init__(self) -> None:
        if not self.dimension:
            raise ValueError("dimension must be non-empty")

    def __str__(self) -> str:
        return f"{DIST_METRIC_PREFIX}{self.dimension}"

    @classmethod
    def parse(cls, key: str) -> "DistributionMetricKey | None":
        """Parse a stored key, or None when it is not in canonical dist__ form."""
        if not key.startswith(DIST_METRIC_PREFIX):
            return None
        try:
            return cls(key[len(DIST_METRIC_PREFIX) :])
        except ValueError:
            return None


# ---------------------------------------------------------------------------
# kpi_* - agent-prototype evaluation-harness metrics (task completion/
# efficiency/precision), NOT model-performance metrics in the ALL_METRIC_BASES
# sense: these score the LangGraph orchestrator's end-to-end behavior (does a
# conversation reach a dispatched ticket, in how many turns, was the
# dispatched ticket's head-level classification correct), not a classifier
# head's val-split scores (src/evaluation/agent_kpi.py).
#
# Deliberately its own vocabulary (KPI_METRIC_BASES), not folded into
# ALL_METRIC_BASES: mixing agent-harness bases into MetricKey's own
# METRIC_BASES/METRIC_DIAGNOSTIC_BASES would let a kpi_* name construct as an
# ordinary MetricKey and be silently counted as a model-performance metric by
# classify_metric_key's EVALUATION/DIAGNOSTIC branches.
#
# Same 4-segment `{base}__{head}__{lang}__{agg}` shape as MetricKey (not a
# TestMetricKey/DistributionMetricKey-style prefix layered on top), e.g.
# `kpi_completion__all__{lang}__m`, a
# plain 4-segment name. `head` here is "all" for a scenario-wide KPI, or a
# specific classification head (type/priority/queue) for KPI 3's per-head
# precision/accuracy. `queue`, `instruction_variant`, and `input_strategy`
# breakdowns (also required by the KPI evaluation) are NOT folded into this name
# - MLflow's flat metric namespace is the wrong shape for a 4-way cross-tab
# (10 queues x 3 variants x 2 strategies x 5 languages), so those stay in the
# harness's own per-scenario/summary CSV output
# (src/evaluation/agent_kpi.py), with instruction_variant/input_strategy
# logged as MLflow run params/tags instead - one MLflow run per
# (strategy, variant) combination.
KPI_METRIC_BASES: tuple[str, ...] = (
    "kpi_completion",  # KPI 1 - share of scenarios reaching `dispatched` within the turn cap
    "kpi_turns_median",  # KPI 2 - turns-to-completion, median over completed scenarios
    "kpi_turns_iqr",  # KPI 2 - turns-to-completion, IQR over completed scenarios
    "kpi_precision_macro",  # KPI 3 - macro-precision of the dispatched ticket's head vs. gold
    "kpi_accuracy",  # KPI 3 - accuracy of the dispatched ticket's head vs. gold
)


class KpiMetricKey(MetricKey):
    """``{base}__{head}__{lang}__{agg}`` for agent-evaluation-harness metrics,
    the same format as MetricKey, validated against KPI_METRIC_BASES instead.
    MetricKey.parse still rejects a kpi_* name (its own _BASES excludes them), so
    a KPI metric is never counted as model performance by classify_metric_key."""

    _BASES = KPI_METRIC_BASES


def kpi_metric_key(base: str, head: str, lang: str = LANG_ALL, agg: str = AGG_MEAN) -> str:
    """``str(KpiMetricKey(...))``: the string form, for
    src/evaluation/agent_kpi.py call sites that only need a name."""
    return str(KpiMetricKey(base, head, lang, agg))


# ---------------------------------------------------------------------------
# Metric-namespace classification - "what kind of metric is this" when reading
# trials back out of the database, across every namespace above (canonical
# MetricKey, test__, dist__, loss__, kpi_*).
# ---------------------------------------------------------------------------


class MetricCategory(Enum):
    """The namespace a stored metric key belongs to (see `classify_metric_key`)."""

    EVALUATION = "evaluation"  # MetricKey, base in METRIC_BASES - val-split trial scores
    TEST_EVALUATION = "test_evaluation"  # TestMetricKey - final promoted-model test-split scores
    RAW_TEST_EVALUATION = (
        "raw_test_evaluation"  # RawTestMetricKey - same models, uncleaned test text
    )
    # OracleParentMetricKey - teacher-forcing variant scored with the true parent class
    ORACLE_PARENT_EVALUATION = "oracle_parent_evaluation"
    DIAGNOSTIC = "diagnostic"  # MetricKey, base in METRIC_DIAGNOSTIC_BASES
    DISTRIBUTION = "distribution"  # DistributionMetricKey - dataset composition, not performance
    LOGGING_SERIES = "logging_series"  # loss__* - step-indexed training diagnostics
    KPI_EVALUATION = (
        "kpi_evaluation"  # KpiMetricKey - agent-harness task completion/efficiency/precision
    )
    RUN_LEVEL = "run_level"  # METRICS_RUN_LEVEL - sweep counters / training-mechanism metrics


def classify_metric_key(key: str) -> Optional[MetricCategory]:
    """The single place "what kind of metric is this" gets decided when reading trials
    back out of the database. Tries each namespace's own parser in turn; None if `key`
    is unrecognized by all of them. Params are NOT covered here, see
    classify_param_key below: params and metrics are separate MLflow tables with no
    naming overlap to disambiguate between."""
    if key.startswith(METRIC_LOSS_PREFIX):
        return MetricCategory.LOGGING_SERIES
    if key in METRICS_RUN_LEVEL:
        return MetricCategory.RUN_LEVEL
    if TestMetricKey.parse(key) is not None:
        return MetricCategory.TEST_EVALUATION
    if RawTestMetricKey.parse(key) is not None:
        return MetricCategory.RAW_TEST_EVALUATION
    if OracleParentMetricKey.parse(key) is not None:
        return MetricCategory.ORACLE_PARENT_EVALUATION
    if DistributionMetricKey.parse(key) is not None:
        return MetricCategory.DISTRIBUTION
    if KpiMetricKey.parse(key) is not None:
        return MetricCategory.KPI_EVALUATION
    parsed = MetricKey.parse(key)
    if parsed is not None:
        if parsed.base in METRIC_DIAGNOSTIC_BASES:
            return MetricCategory.DIAGNOSTIC
        return MetricCategory.EVALUATION
    return None


# ---------------------------------------------------------------------------
# Trial param renaming/dropping
# ---------------------------------------------------------------------------

# Trial HP-key → canonical MLflow param name. The in-use map: only HP keys the
# live logger currently emits. Legacy aliases (old keys no longer emitted) live
# in db_migrate._LEGACY_PARAM_RENAME. Shared here (not in mlflow_logging) so both
# the live logger and db_migrate import one source without a circular dependency.
_TRIAL_PARAM_RENAME: dict[str, str] = {
    "seed": "trial__seed",
    "unfrozen_layers": "model__train_layers",
    "input": "model__input",
    "dropout": "model__dropout",
    "learning_rate": "model__lr",
    "batch_size": "model__bs",
    "pooling": "model__pool",
    "cascade_mode": "model__cascade_mode",
    "child_weight": "model__cascade_weight",
    "max_seq_length": "model__seq_len",
    "gradient_checkpointing": "model__checkpoint",
    "failure_reason": "trial__error",
    # UH combiner axes (uh2/uh3) - without a canonical __-namespaced name these
    # get silently dropped by _rename_trial_params' "only emit __ params" filter,
    # which would break uh3's inheritance of uh2's winning combiner_arch/
    # combiner_hidden_dim.
    "combiner_arch": "ens__combiner_arch",
    "combiner_hidden_dim": "ens__combiner_hidden_dim",
    "layer_aggregation": "model__layer_agg",
    "n_layers": "model__n_layers",
    "fusion_point": "model__fusion_point",
    "fusion_mode": "model__fusion_mode",
}

# HP keys dropped when logging a trial's params (bookkeeping, not hyperparameters).
# model_name is promoted to a tag by log_transformer_trial (tags["model_name"] =
# hp["model_name"]) rather than renamed into a param, so it belongs here too,
# otherwise _rename_trial_params logs a spurious "metric naming unknown model_name"
# warning on every mbert/xlmr/byt5 trial.
_TRIAL_PARAM_DROP: frozenset[str] = frozenset({"trial_idx", "run_ts", "rank", "model_name"})
# Keys dropped when reading a stored config back for a warm start. Spelled in
# CANONICAL hp-key form - a reader applies this set after mapping
# the stored param name back through _TRIAL_PARAM_RENAME's reverse (so it's
# "seed", the hp key, not the stored "trial__seed"). Params with no reverse
# entry (model__precision/model__tf32) keep their stored spelling.
#   trial_idx / run_ts - per-trial bookkeeping, not hyperparameters
#   trial_seed - pre-rename spelling still stored verbatim
#     on older runs (no reverse entry, so it arrives raw). Both spellings are
#     needed: `seed` catches current runs via trial__seed's reverse, this one
#     catches history. Verified still present on live sh2 winners.
#   sample_abs - a parent-run param
#   failure_reason - only ever set on FAILED trials
#   model__precision / model__tf32 - per-run runtime facts that log_trial
#     re-stamps from get_train_runtime() on every trial; inheriting the prior
#     stage's values would be stale noise
_LOAD_CONFIG_DROP: frozenset[str] = frozenset(
    {
        "seed",
        "trial_seed",
        "trial_idx",
        "run_ts",
        "sample_abs",
        "failure_reason",
        "model__precision",
        "model__tf32",
    }
)

# ---------------------------------------------------------------------------
# Parent-run sweep-override params - `run__{kind}_{param}`
# ---------------------------------------------------------------------------
#
# What the CLI *told this launch to do*, as one queryable param per key. These
# used to be comma-joined strings stuffed into tags ("fixed_params",
# "clipped_params", "drop_params", "search_params"), which could not be filtered
# on and had to be re-parsed by eye to answer "was this parent a targeted
# sweep, and on what axis". db_migrate._convert_override_tags_to_params converts
# the historical tags into this shape and drops them.
#
# These do NOT replace logging the exact hyperparameters on the trial CHILD: a
# rerun is reconstructed from the child's own params plus `sample_abs` off the
# parent, and that stays true.
RUN_PARAM_PREFIX = "run__"
RUN_FIXED_PREFIX = f"{RUN_PARAM_PREFIX}fixed_"  # --fixed_params k=v
RUN_CLIP_PREFIX = f"{RUN_PARAM_PREFIX}clip_"  # --clip_ranges k=lo,hi
RUN_DROP_PREFIX = f"{RUN_PARAM_PREFIX}drop_"  # --drop_params k
# The bounds ACTUALLY APPLIED for a key, after --proposed_bounds and
# --clip_ranges are merged. Deliberately the resolved values rather than the
# artifact path: a path is not a reproducible record (the file can move, be
# regenerated, or be edited after the run). The `proposed_bounds_file` tag stays
# alongside as provenance - it answers "which artifact steered this", while this
# answers "what was applied", and only the second can reproduce the run.
RUN_BOUND_PREFIX = f"{RUN_PARAM_PREFIX}bound_"

# MLflow stores every param as a string, so a Python None round-trips as the
# literal "None" (e.g. child_weight, which sample_stage_hp/SH2_HARDCODED_OVERRIDES
# set to None for a corpus with no hierarchy edge). Readers must map it back.
_NULL_PARAM_STR = "None"


def run_override_params(
    fixed: dict | None = None,
    clipped: dict | None = None,
    dropped: list | None = None,
    bounds: dict | None = None,
) -> dict[str, str]:
    """Flatten a launch's sweep overrides into `run__*` parent params.

    All four are keyed by hp/param name. `fixed` maps name -> pinned value (rendered with
    str()); `clipped`/`bounds` values are `(lo, hi)` pairs and render as "lo,hi";
    `dropped` is a list of param names and renders as "true" per name. Empty or
    None inputs contribute nothing, so a plain unsteered sweep logs no `run__*`
    params at all rather than a row of empty strings.
    """

    def _range(v: object) -> str:
        if isinstance(v, (tuple, list)) and len(v) == 2:
            return f"{v[0]},{v[1]}"
        return str(v)

    out: dict[str, str] = {}
    for k, v in (fixed or {}).items():
        out[f"{RUN_FIXED_PREFIX}{k}"] = str(v)
    for k, v in (clipped or {}).items():
        out[f"{RUN_CLIP_PREFIX}{k}"] = _range(v)
    for k in dropped or []:
        out[f"{RUN_DROP_PREFIX}{k}"] = "true"
    for k, v in (bounds or {}).items():
        out[f"{RUN_BOUND_PREFIX}{k}"] = _range(v)
    return out


# ---------------------------------------------------------------------------
# Param-namespace classification - mirrors classify_metric_key above, for the
# separate params table. db_migrate's provenance-marker backfills
# ("{key}__source" rows, see db_migrate._with_provenance) land in the same
# params table as real hyperparameters and run__* sweep-override bookkeeping,
# with nothing previously distinguishing the three when a run is pulled back
# out. This is the registry that lets a reader tell them apart.
# ---------------------------------------------------------------------------

PROVENANCE_SUFFIX = "__source"


class ParamCategory(Enum):
    """The namespace a stored param key belongs to (see `classify_param_key`)."""

    HYPERPARAMETER = "hyperparameter"  # a real, swept-or-fixed trial hyperparameter
    PROVENANCE_MARKER = (
        "provenance_marker"  # "{key}__source" - describes another param, not a value
    )
    SWEEP_OVERRIDE = "sweep_override"  # RUN_*_PREFIX / run__* - parent-run override bookkeeping


def classify_param_key(key: str) -> ParamCategory:
    """Separates the three param shapes db_migrate's backfills and the live logger
    produce. Does NOT itself validate that a HYPERPARAMETER-classified key is a KNOWN
    hyperparameter name: that is _TRIAL_PARAM_RENAME/HP_REGISTRY's job; this only
    answers "which of the three namespaces is this row in", which is what "loading a
    run" needs before treating a param row as this trial's actual config."""
    if key.startswith(RUN_PARAM_PREFIX):
        return ParamCategory.SWEEP_OVERRIDE
    if key.endswith(PROVENANCE_SUFFIX):
        return ParamCategory.PROVENANCE_MARKER
    return ParamCategory.HYPERPARAMETER


# Step names of the TF-IDF sklearn Pipeline (`Pipeline(steps=[("tfidf", …), ("clf", …)])`
# in src/model/tfidf_model.py). A logged param is a settable estimator param ONLY if it
# is addressed to one of these steps; every other "x__y" key in the params table
# (model__pool/model__input, trial__seed, run__*, "{key}__source" markers, …) is
# bookkeeping that Pipeline.set_params would reject.
TFIDF_PIPELINE_STEPS: tuple[str, ...] = ("tfidf", "clf")


def is_tfidf_pipeline_param(key: str) -> bool:
    """True iff `key` is a `step__param` path into the TF-IDF Pipeline.

    An allowlist rather than a denylist on purpose: backfills keep adding
    namespaces to the params table, and each one used to leak into the tf2/tf3
    search space until it was added to a denylist."""
    return (
        key.startswith(tuple(f"{s}__" for s in TFIDF_PIPELINE_STEPS))
        and classify_param_key(key) is ParamCategory.HYPERPARAMETER
    )


# MODEL_SHORT (long TF-IDF model-family name -> short alias) is legacy-only,
# no live model class produces the long spellings anymore - and lives as
# _LEGACY_MODEL_SHORT in src/tracking/db_migrate.py, the only remaining consumer.


def coerce_scalar(val: str) -> object:
    """bool -> int -> float -> raw string, in that order. Shared numeric-coercion
    tail for both this module's MLflow-param restore and
    src.hpo.hpo_search_space's CLI-param parsing."""
    if val.lower() in ("true", "false"):
        return val.lower() == "true"
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _coerce_mlflow_param(val: str) -> object:
    """Restore Python type from an MLflow string param value."""
    if val.startswith("(") and val.endswith(")"):
        try:
            return tuple(int(x.strip()) for x in val[1:-1].split(","))
        except (ValueError, AttributeError):
            pass
    return coerce_scalar(val)
