"""utils/model.py: per-family model config: head-name-to-label-column mapping
(CORPUS_HEAD_MAP), supported transformer backbones/sequence lengths, pooling-strategy /
cascade-mode / fusion-point literal types, and ensemble head groupings (CORPUS_ENSEMBLE_HEADS).
"""

from contextlib import contextmanager
from typing import Dict, Iterator, Literal, Sequence, Tuple

from src.config.etl import CORPUS_SPECS
from utils.paths import LOCAL_MODELS as _local_models

CORPUS_HEAD_MAP: Dict[str, str] = {
    "type": "type_encoded",
    "priority": "priority_encoded",
    "queue": "label_encoded",
    "l1": "label_l1_encoded",
    "l2": "label_l2_encoded",
    # linux_bugs only - same "label_encoded" column as multi_lang's flat "queue"
    # head, but a different corpus/meaning (the pre-split L1[CONCAT]L2 label,
    # not a flat queue label). Coexists fine ONLY because each corpus looks up
    # its own CorpusSpec.head_classes keys, never both "queue" and "flattened"
    # at once - use heads_for_corpus() below to get that per-corpus set. A
    # caller that iterates CORPUS_HEAD_MAP.keys() directly breaks the invariant
    # and trains the same column twice under two head names (src/hpo/tfidf_hpo.py
    # did exactly this, and db_migrate later had to collapse the duplicated heads).
    "flattened": "label_encoded",
}


def heads_for_corpus(corpus: str) -> list[str]:
    """The head names `corpus` actually declares, from CorpusSpec.head_names.

    The single accessor for "which heads does this corpus have": CORPUS_HEAD_MAP
    is a corpus-AGNOSTIC head-name -> column map in which "queue" and "flattened"
    deliberately alias the same `label_encoded` column, so its key set is never
    the right answer for one corpus: on multi_lang it would add a "flattened"
    head the corpus does not have (an exact duplicate of "queue"), and on
    linux_bugs a "queue" head that does not exist (the 83-class flattened
    column under the wrong name).

    Raises KeyError for an unknown corpus rather than falling back: a typo'd
    corpus should fail loudly, not silently train nothing.
    """
    return list(CORPUS_SPECS[corpus].head_names)


def all_head_names() -> list[str]:
    """Union of every corpus's declared heads, order-stable.

    For argparse `choices=` only, where the corpus is not yet known at
    parse time: the per-corpus check is heads_for_corpus() above, applied
    after the corpus is resolved.
    """
    seen: Dict[str, None] = {}
    for spec in CORPUS_SPECS.values():
        for head in spec.head_names:
            seen.setdefault(head, None)
    return list(seen)


# Text-length input variants produced uniformly by ETL for every corpus.
CORPUS_INPUT_MAP: list[str] = ["full", "truncated"]

SUPPORTED_BACKBONES = {
    "mbert": "google-bert/bert-base-multilingual-cased",
    "xlmr": "FacebookAI/xlm-roberta-base",
    "byt5": "google/byt5-base",
}

# Model family -> sampler/training-loop kind. mbert/xlmr share one encoder
# family ("subword" - same search space, same SubwordEncoder training loop);
# byt5 is its own kind. A reference table, not a function, so a caller with
# an unrecognized family gets a real KeyError instead of a silent "subword"
# fallback.
SUBWORD_KIND = "subword"
FAMILY_KIND: Dict[str, str] = {"mbert": SUBWORD_KIND, "xlmr": SUBWORD_KIND, "byt5": "byt5"}
# The subword encoder families, in FAMILY_KIND's order.
SUBWORD_FAMILIES: Tuple[str, ...] = tuple(f for f, kind in FAMILY_KIND.items() if kind == SUBWORD_KIND)

TUPLE_PARAMS: frozenset[str] = frozenset({"tfidf__ngram_range"})

# CORPUS_HEAD_SIZES removed - corpus validity and per-head class counts now
# come directly from CORPUS_SPECS[corpus] / CorpusSpec.head_classes (a single
# generic {head_name: num_classes} map), not a separately-derived dict keyed
# by named num_*_classes strings. See src/schema/corpus.py's CorpusSpec, which
# came out of generalising the hierarchy to N levels.

# ── UH / Option-A ensemble vocabulary ──────────────────────────────────────
# Which frozen single-task specialists (one per head) the UH architecture trains
# per corpus, and - equivalently - which heads its trainable combiner predicts.
# Both corpora use exactly three specialists so UH is cross-arch comparable to
# sh* / tf* (which report the same head sets), following the ML-BERT-style
# specialist ensemble of Zangari et al. (2023).
# Intentional duplication, confirmed: SH1's own head sets are hardcoded separately
# in src/model/transformer_worker.py (_byt5_task_names) and src/evaluation/model_test_scoring.py
# (evaluate_checkpoint_on_test),
# same head sets but a DIFFERENT element order (ByT5 task ordering vs. this dict's
# order), so those can't just import this constant directly without also verifying
# nothing downstream depends on the specific ordering. Left as independently
# maintained, deliberately duplicated vocabulary rather than risk an order-dependent
# behavior change.
CORPUS_ENSEMBLE_HEADS: Dict[str, Tuple[str, ...]] = {
    "multi_lang": ("type", "priority", "queue"),
    "linux_bugs": ("l1", "l2", "priority", "flattened"),
}


@contextmanager
def restricted_ensemble_heads(corpus: str, heads: Sequence[str]) -> Iterator[Tuple[str, ...]]:
    """Within the block, CORPUS_ENSEMBLE_HEADS[corpus] is the subset `heads` (registry order
    kept), so the combiner reads and predicts those heads only; the full tuple is restored on
    exit. For an ablation launch (uh4 --combiner-heads), never for a served model. Raises
    ValueError for a head the corpus's ensemble does not have, or an empty subset."""
    full = CORPUS_ENSEMBLE_HEADS[corpus]
    unknown = sorted(set(heads) - set(full))
    kept = tuple(h for h in full if h in heads)
    if unknown or not kept:
        raise ValueError(f"heads {list(heads)!r} are not a subset of {corpus}'s ensemble heads {full!r}")
    CORPUS_ENSEMBLE_HEADS[corpus] = kept
    try:
        yield kept
    finally:
        CORPUS_ENSEMBLE_HEADS[corpus] = full

# Optional per-corpus, per-head family override for a literal cross-architecture
# ensemble (relaxing FrozenEnsembleBase's same-family restriction, after the
# ML-LM ensemble of Zangari et al. (2023)),
# e.g. {"linux_bugs": {"l1": "mbert", "l2": "byt5", ...}}. Unlike
# CORPUS_ENSEMBLE_HEADS above (a required, data-driven registry), this is
# opt-in: no corpus is pre-populated, so every corpus defaults to "use the
# single `family` argument for every head" (today's only-ever behavior) via
# resolve_head_families below. Set an entry here only when deliberately
# running a specific mixed-family experiment.
CORPUS_ENSEMBLE_HEAD_FAMILIES: Dict[str, Dict[str, str]] = {}


def resolve_head_families(corpus: str, family: str) -> Dict[str, str]:
    """Per-head family for every head in CORPUS_ENSEMBLE_HEADS[corpus]: the
    CORPUS_ENSEMBLE_HEAD_FAMILIES override when set for this corpus, else
    `family` broadcast to every head (today's only-ever behavior, and the
    common case for same-family ensembles)."""
    override = CORPUS_ENSEMBLE_HEAD_FAMILIES.get(corpus)
    if override:
        return dict(override)
    return {h: family for h in CORPUS_ENSEMBLE_HEADS[corpus]}


def ensemble_family_key(corpus: str, family: str) -> str:
    """The directory-name key build_embedding_cache/EnsembleEmbeddingDataset.load
    use for this corpus's cached specialist embeddings: `family` unchanged in
    the common single-family case, or the sorted "+"-joined distinct-family
    set (e.g. "byt5+mbert") when CORPUS_ENSEMBLE_HEAD_FAMILIES overrides
    per-head families for this corpus: matches the seam
    src/hpo/hpo_stage_transformer.py's _run_ensemble_trials already anticipated
    ("a future cross-family ensemble passes the sorted '+'-join")."""
    return "+".join(sorted(set(resolve_head_families(corpus, family).values())))


# Cascade edges (child_head -> parent_head) now live on CorpusSpec.cascade
# (utils/etl.py) - only linux_bugs is non-empty ({"l2": "l1", "flattened":
# "l1"} - l2 and flattened are parallel children of l1); multi_lang is flat.
# Folded in since it's genuinely per-corpus data, not model-arch config.

CascadeMode = Literal["independent", "soft", "hard"]  # shared across both encoder families
# Where the hierarchical head's parent->child conditioning happens: "pre"
# (HierarchicalHead, the only-ever behavior until now - parent signal fused
# into the child's classifier *input*) vs. "post" (PostClassifierHierarchicalHead
# - each level's logits computed independently, then blended afterward,
# matching DH-BERT/Zangari et al. 2023).
FusionPoint = Literal["pre", "post"]
# The single sh3 conditioning axis actually swept, as of 2026-09-04. FusionPoint
# and CascadeMode above are what the model config CONSUMES; FusionMode is what
# the sampler DRAWS, and hpo_search_space._unfold_fusion_mode maps one to the
# other. The two are not independent - TransformerEncoderConfig.__post_init__
# rejects fusion_point="post" with a non-independent cascade_mode - so drawing
# them separately spent half of sh3's budget on one cell and left the pair
# rank-deficient for any additive model over both. Drawing the three reachable
# levels directly fixes both. Note "hard" is absent by design (see
# EXCLUDED_FROM_EVALUATION in src/hpo/hpo_search_space.py) - CascadeMode still
# declares it and both implementations still support it; it is excluded from the
# SWEEP, not removed from the codebase. The narrowing was a budget decision; the
# search-space scope (what the evaluation answers and what it does not) follows from it.
FusionMode = Literal["independent", "soft", "post"]
SubWordPoolingStrategy = Literal["cls", "mean", "max"]
ByT5PoolingStrategy = Literal["eos", "mean", "max"]  # "eos" mirrors T5ForSequenceClassification

# Which hidden layer(s) feed pooling - orthogonal to pooling basis (cls/mean/
# max/eos) above. "last" (default) reproduces today's single-layer behavior
# exactly; "avg_h"/"concat_h" average/concatenate the last n_layers layers,
# see model_helpers.aggregate_hidden_layers.
LayerAggregation = Literal["last", "avg_h", "concat_h"]
# PascalCase deliberately pairs this with the LayerAggregation type above (its
# legal-values list), matching DropoutRange's identical pairing below.
NLayersAggregation = [2, 3, 4]  # pylint: disable=invalid-name
# sh2's dropout sweep, shared identically by both subword and byt5 (see
# hp_registry.HP_REGISTRY's "dropout" row) - 0.1..0.5 in steps of 0.05.
DropoutRange = [x / 20 for x in range(2, 11)]
SUBWORD_FULL_UNFREEZE = 12
BYT5_FULL_UNFREEZE = 18
# fmt: off
SEQUENCE_LENGTHS = {
    "byt5": [128, 256, 512],
    "mbert": [64, 128, 256],
    "xlmr": [64, 128, 256],
}
# fmt: on
# Lengths a launch may pin (--fixed_params max_seq_length=..., load_model --seq-len) but no
# stage searches and no default cache build writes: SEQUENCE_LENGTHS above stays the search
# space (hp_registry) and the default cache set. ByT5 at 1024 bytes reads about as many
# subwords as the subword encoders read at 256 tokens (the equal-context comparison).
PINNED_ONLY_SEQUENCE_LENGTHS = {"byt5": [1024]}
ACCEPTED_SEQUENCE_LENGTHS = {
    family: sorted({*lengths, *PINNED_ONLY_SEQUENCE_LENGTHS.get(family, [])})
    for family, lengths in SEQUENCE_LENGTHS.items()
}


def ensure_local_model(model_name: str) -> str:
    """
    Return a local filesystem path to the HuggingFace model, downloading
    and saving it with save_pretrained the first time.

    Subsequent calls return the cached path immediately: no network traffic,
    no re-download during explorative search phases.

    Args:
        model_name: short key ("mbert" / "xlmr" / "byt5") or a full HF hub string.

    Returns:
        str path that AutoConfig / AutoModel / AutoTokenizer accept in place
        of the HF hub identifier.
    """

    hf_name = SUPPORTED_BACKBONES.get(model_name, model_name)
    short_key = model_name if model_name in SUPPORTED_BACKBONES else hf_name.replace("/", "_")
    # transformers is imported here, not at module scope: this module's constants
    # (SUPPORTED_BACKBONES, SEQUENCE_LENGTHS, the pooling/cascade literal types) are
    # read by src/schema/training.py -> src/model/tfidf_model.py ->
    # src/hpo/hpo_search_space.py -> src/evaluation/hpo_report.py and the eda/ notebooks,
    # so a module-level transformers import drags the whole HF stack into that
    # torch-free statistics/notebook layer. Only these two download helpers
    # need it, and both are called once per machine.
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    local_dir = _local_models / short_key

    if (local_dir / "config.json").exists():
        return str(local_dir)  # already cached - fast path

    local_dir.mkdir(parents=True, exist_ok=True)

    # Download and save tokenizer + model weights to disk
    tok = AutoTokenizer.from_pretrained(hf_name)
    tok.save_pretrained(str(local_dir))

    # byt5 is a T5 (encoder-decoder) checkpoint but only the encoder is ever
    # used (see src/model/byt5_model.py) - load/save via T5EncoderModel so the
    # decoder + lm_head weights are never downloaded or written to disk.
    from transformers import (  # pylint: disable=import-outside-toplevel
        AutoModel,
        T5EncoderModel,
    )

    model_cls = T5EncoderModel if model_name == "byt5" else AutoModel
    mdl = model_cls.from_pretrained(hf_name, use_safetensors=True)
    mdl.save_pretrained(str(local_dir), safe_serialization=True)

    return str(local_dir)


def ensure_local_tokenizer(model_name: str) -> str:
    """
    Tokenizer-only sibling of ensure_local_model: returns a local path whose
    tokenizer files exist, downloading just the tokenizer the first time.

    Pre-tokenisation (src/etl/load_model.py) needs no model weights: downloading
    them (2.3 GB for byt5 alone) dominated cache regeneration on fresh machines.
    Uses the same directory as ensure_local_model, which later adds the weights.
    """
    # Lazy for the same reason as ensure_local_model above.
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    hf_name = SUPPORTED_BACKBONES.get(model_name, model_name)
    short_key = model_name if model_name in SUPPORTED_BACKBONES else hf_name.replace("/", "_")
    local_dir = _local_models / short_key

    # tokenizer_config.json is written by both this and ensure_local_model
    if (local_dir / "tokenizer_config.json").exists():
        return str(local_dir)

    local_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(hf_name)
    tok.save_pretrained(str(local_dir))
    return str(local_dir)


ALL_CORPORA: list[str] = list(CORPUS_SPECS.keys())
STRAT_COL: Dict[str, str] = {k: v.strat_col for k, v in CORPUS_SPECS.items()}

# Per-family peak LR for the sh3/uh1 WarmupCosinePlateauScheduler (src/model/training_loop.py),
# recalibrated 2026-09-29 against real sh2/sh3 Postgres data (an LR-scheduler evidence
# analysis over the logged trials). Previously hand-picked guesses; now:
#   mbert: sh2 log-binned LR-vs-f1 (sample_abs=2000) shows f1 peaks ~0.44 across 1e-5-3.2e-5,
#     degrades by 4.8e-5-7e-5 (f1 0.37), collapses beyond 1e-4 (f1 0.10-0.17). 4e-5 sits at the
#     top edge of the validated band, up from the prior 3e-5.
#   xlmr: sh2 (sample_abs=2000) shows f1 rising monotonically with LR the whole tested range
#     (best 0.268 at 4.3e-5-5e-5, 0% early-stop throughout) - no cliff found up to 5e-5.
#     Independently corroborated by the 14 real sh3 trials that already ran with
#     train__lr_sched='on': their actually-APPLIED peak (read from the loss__lr metric, not the
#     trial's own model__lr param, which is inert for a scheduler-on trial and must not be
#     read here) is exactly 5e-5, and 10/14 completed without early stopping across f1 0.46-0.65.
#     Unchanged from the prior value; this is now a validated-in-production constant, not a
#     guess.
#   byt5: sh2 (sample_abs=6000, byt5's own default tier) shows early-stop rates of 97-100% and
#     low f1 (~0.17-0.20) across the ENTIRE tested range (1e-5-5e-4), with only a mild downward
#     trend - verified this is not a stopping-threshold artifact (byt5's logged
#     train__es_patience is 2, matching mbert/xlmr, not the ES_DEFAULTS "1" fallback; the
#     min_delta=0.0001 subgroup, directly comparable to mbert/xlmr's own threshold, still shows
#     an 80% early-stop rate and a LOWER avg f1 (0.136) than the stricter subgroup (0.205)). The
#     best-performing cluster is still at the low end (~1e-5), so the constant moves down from
#     1.5e-5 to 1e-5 as the best available estimate, a hedged fit
#     to a weak trend, not a confident cliff-derived peak; new lower-LR (below 1e-5) sh2 probes
#     for byt5 would materially improve confidence.
LR_SCHED_PEAK_EVIDENCE: dict[str, float] = {"mbert": 4e-5, "xlmr": 5e-5, "byt5": 1e-5}

# Per-head override for LR_SCHED_PEAK_EVIDENCE above, keyed (family, head) exactly like
# TrainRuntime.lr_sched_peak_by_head / --lr_sched_peak_for (src/schema/training.py:170-174:
# (family, head) > family > global CLI override > this evidence table). Derived from sh2's own
# per-head f1 metrics (f1__{head}__all__m, logged every sh2 trial even though sh2 trains one
# shared encoder for every head) rather than uh1's much smaller per-head run counts (n~5-20 per
# LR point vs. sh2's n in the hundreds per LR bin) - uh1's own tiny-n runs were checked and agree
# directionally, but the sh2 table is what these numbers are fit to.
#
# "queue"/"type" (multi_lang-only) and "priority" (multi_lang AND linux_bugs - CORPUS_HEAD_MAP
# aliases both corpora's priority column to the same head name, so this override applies
# uniformly to it) show a real, consistent, corpus-conditional cliff at ~7e-5 across ALL THREE
# families: f1 flat-to-mildly-declining from 1e-5 up to ~7e-5, then collapsing hard beyond it
# (mbert "type": 0.68 -> 0.36 crossing that boundary). "l1"/"l2"/"flattened" (linux_bugs-only)
# show the OPPOSITE trend within the tested range - f1 RISING with LR (mbert "l1": 0.176 ->
# 0.204 -> 0.219 across 1e-5-7e-5) - so they are deliberately left OUT of this table rather than
# capped: no wide-range (>7e-5) sh2 trial ever landed on a linux_bugs head, so whether they would
# also cliff at some higher LR is genuinely untested, not proven safe. Leaving them out means
# resolve_lr_sched_peak_for_head falls through to the family-level LR_SCHED_PEAK_EVIDENCE for
# those heads, same as before this table existed.
#
# A head's cap here never exceeds its own family's LR_SCHED_PEAK_EVIDENCE entry - e.g. byt5's
# family peak (1e-5) is already below this table's ~7e-5 knee, so byt5 heads are omitted rather
# than listed at a value that would never bind.
LR_SCHED_PEAK_EVIDENCE_BY_HEAD: dict[tuple[str, str], float] = {
    ("mbert", "priority"): 7e-5,
    ("mbert", "queue"): 7e-5,
    ("mbert", "type"): 7e-5,
    ("xlmr", "priority"): 7e-5,
    ("xlmr", "queue"): 7e-5,
    ("xlmr", "type"): 7e-5,
}

# Per-family schedule-SHAPE defaults for the sh3/uh1 scheduler, alongside the peak-LR evidence
# above, recalibrated in the same pass. Only consulted when the operator did not pass an
# explicit --lr_sched_floor_ratio/--lr_sched_plateau_patience override (see
# transformer_hpo.py's _resolve_es_and_lr, same "auto only fills what's not explicitly set"
# convention as every other knob it resolves).
#   mbert/xlmr: sh2 shows no floor-side instability at the registry's own LR floor (1e-5) at any
#     sample size tested, and their sh3 usage (xlmr) has run stably at the scheduler's own
#     defaults - kept at the prior global defaults (floor_ratio=0.1, plateau_patience derived
#     from early_stop_patience - 1, i.e. ~2) rather than invented family-specific numbers with no
#     supporting evidence.
#   byt5: already fragile at every LR tested (see LR_SCHED_PEAK_EVIDENCE above) - a tighter
#     floor (decay further below peak) and a shorter plateau patience (shrink fires sooner) are
#     precautionary, not derived from a direct on/off ablation (none exists in the data: byt5
#     has zero sh3/uh1 runs with train__lr_sched='on' to check against).
LR_SCHED_FLOOR_RATIO_EVIDENCE: dict[str, float] = {"byt5": 0.05}
LR_SCHED_PLATEAU_PATIENCE_EVIDENCE: dict[str, int] = {"byt5": 1}
