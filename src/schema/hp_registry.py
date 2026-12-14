"""src/schema/hp_registry.py: the transformer HPO search-space registry (data only).

HP_REGISTRY is the single source of truth for every hp key any transformer HPO stage can
produce: which (stage, kind) combinations sample it and from what distribution, what it is
forced to when they do not, what a corpus with no hierarchy edge does to it, any same-hp-dict
dependency, and its canonical stored MLflow param name (taken from mlflow_naming's
_TRIAL_PARAM_RENAME, see HPKeySchema.stored_name). It also holds the fold/unfold of the one
composite axis, fusion_mode, and the stage tables PRIOR_STAGE, LR_SCHED_STAGES, ES_STAGES.

There is no separate per-stage space table and no per-stage override table: the sampling
layer, src/hpo/hpo_search_space.py (stage_space, sample_stage_hp, resolve_effective_space,
CLI-override parsing), reads everything off this registry one key at a time, and remains the
import path the rest of the code uses for those functions. Kept apart from it so naming
facts and sampling execution change for different reasons.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import polars as pl

from src.config.etl import CORPUS_SPECS
from src.config.model import (
    BYT5_FULL_UNFREEZE,
    CORPUS_INPUT_MAP,
    SEQUENCE_LENGTHS,
    SUBWORD_FULL_UNFREEZE,
    ByT5PoolingStrategy,
    CascadeMode,
    DropoutRange,
    FusionMode,
    LayerAggregation,
    NLayersAggregation,
    SubWordPoolingStrategy,
)
from src.schema.mlflow_naming import _TRIAL_PARAM_RENAME

# byt5-base has 18 encoder blocks - freeze_layers=18 ≙ legacy freeze_encoder=False.

# Values genuinely shared between the subword and ByT5 rows below (not just
# structurally parallel) - factored out once so the two families' rows can't
# silently drift apart on a value that's actually the same knob.

_S2_LR_RANGE: Tuple[str, float, float] = ("log_uniform", 1e-5, 5e-4)
_L2_WEIGHT_GRID: List[float] = [0.25, 0.5, 1.0, 2.0]

# sh3 and uh1 both freeze/unfreeze the shared encoder over the same grid,
# factored out once so uh1's specialist training can't drift from sh3's own
# family-kind freeze grids (see HP_REGISTRY["unfrozen_layers"] below).
_STEP = 3
_SUBWORD_UNFROZEN_GRID: List[int] = list(range(0, SUBWORD_FULL_UNFREEZE + _STEP, _STEP))
_BYT5_UNFROZEN_GRID: List[int] = list(range(0, BYT5_FULL_UNFREEZE + _STEP, _STEP))

# uh1 (specialist training) - unfrozen_layers reuses _SUBWORD_UNFROZEN_GRID/
# _BYT5_UNFROZEN_GRID directly (see HP_REGISTRY["unfrozen_layers"] below) so
# the two can't drift apart the way a hand-copied, family-blind grid
# previously did. learning_rate reuses _S2_LR_RANGE (below) rather than its
# own hand-picked grid - see HP_REGISTRY["learning_rate"]'s comment.

# uh2 (combiner-architecture sweep). "gated" is not from the
# reference paper - see EnsembleHierarchicalHead's docstring
# (src/model/ensemble_base.py).
# Dropped from the search grid: the mechanism is per-source sigmoid gating,
# a recurrent-network-style gate rather than a transformer-native component,
# and no trial has ever sampled it. EnsembleHierarchicalHead still implements combiner_arch
# == "gated" and tests/src/model/test_ensemble_base.py still exercises it directly
# - only the HPO search space excludes it now.
_UH2_ARCH_GRID: List[str] = ["linear", "mlp"]
_UH2_HIDDEN_DIM_GRID: List[int] = [128, 256, 512]
_UH_DROPOUT_GRID: List[float] = [0.1, 0.2, 0.3]  # uh2 and uh3 both sweep this fresh
# uh3 (combiner-optimisation sweep).
_UH3_LR_RANGE: Tuple[str, float, float] = ("log_uniform", 1e-5, 1e-2)
_UH3_BATCH_SIZE_GRID: List[int] = [32, 64, 128]


@dataclass(frozen=True)
class HPKeySchema:
    """One row per hp key: everything sample_stage_hp needs to know about
    that key, for every stage and family, lives here and nowhere else.

    - space: (stage, kind) -> sample spec, either a continuous range
      ("uniform" | "log_uniform", lo, hi) or a list of levels to choose from;
      `kind` is "subword" | "byt5". Presence of an entry means the key
      is open/swept at that (stage, kind); its absence means closed. This is
      the single fact "which stage unlocks this axis" is asked from: nothing
      else declares it, so nothing else can drift from what's actually
      sampled.
    - fallback: kind -> value, used only if the key is still absent after
      seeding from base_config and sampling the open axes.
    - corpus_force: (stage, kind) -> value, applied only for a corpus with no
      hierarchy edge (CorpusSpec.is_hierarchical is False), AND excludes the
      key from this stage's sampled space in the first place (no reason to
      draw, then discard, a value already decided by corpus alone). A value
      of None means the key has no meaning without a hierarchy edge at all
      (child_weight, fusion_point): it's popped from the returned hp
      entirely rather than set to a placeholder, so it's never logged to
      MLflow for that corpus. A non-None value (only cascade_mode uses this)
      is a real forced value, same as any other override.
    - stored_name: the canonical MLflow param name this key is logged under,
      populated below from mlflow_naming._TRIAL_PARAM_RENAME (defaults to the
      key itself when that map has no entry), so a caller building the stored
      shape of a trial (required_child_params) reads it straight off the row
      instead of doing a second `_TRIAL_PARAM_RENAME.get(k, k)` lookup against
      the same keyspace. _TRIAL_PARAM_RENAME itself stays the source of truth
      in src/schema/mlflow_naming.py: it also renames a few non-hp trial params (e.g.
      "seed") this registry has no row for at all.
    - log_alias: the short name a per-trial console log line prints this key
      under (e.g. "learning_rate" -> "lr"): None means "print under the key
      itself". src.tracking.hp_log_format.format_hp reads it from here, so the
      log names share this registry's keyspace.
    - log_order: this key's rank in a formatted log line (lower prints
      first); None means "no declared rank: print after every ranked key,
      alphabetically among the other unranked ones".
    """

    space: Dict[Tuple[str, str], object] = field(default_factory=dict)
    fallback: Dict[str, object] = field(default_factory=dict)
    corpus_force: Dict[str, object] = field(default_factory=dict)
    stored_name: str = ""
    log_alias: Optional[str] = None
    log_order: Optional[int] = None


# cascade_mode is forced "independent" at every stage/kind for a flat corpus,
# never "soft"/"hard", whether or not a given stage happens to sample it.
# child_weight/fusion_point are forced to None (= omitted, see the class
# docstring above) at every stage/kind too: neither has any effect without a
# hierarchy edge - there's no parent to condition on, and no second head to
# fuse - so they're excluded from the sampled space and left out of the
# trial's hp/MLflow params entirely, rather than logged as a meaningless
# constant.

# ─────────────────────────────────────────────────────────────────────────────
# Axes supported by the code but deliberately outside the evaluation
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _ExcludedFromEvaluation:
    """One axis (or one level of one axis) the codebase still supports but that
    this project's sweeps deliberately do not explore.

    This is NOT the same thing as corpus_force, and the distinction is load-bearing
    for the thesis:

    - corpus_force says "this key cannot affect the result on this corpus": a
      STRUCTURAL fact about the data (no hierarchy edge, so no parent to condition
      on). Nothing was given up.
    - This register says "this axis could affect the result, we can run it, and we
      chose not to spend budget on it." Something WAS given up, and any claim about
      it must be a scope statement ("not evaluated"), never a result ("worse").

    Recorded here rather than implemented as a silent deletion from a space list so
    that (a) log_swept_params can state it at every stage launch, (b) the parent run
    records it, and (c) `reenable` tells a reader how to put it back.
    """

    scope: str  # which stages/kinds the exclusion applies to
    reason: str  # why - a budget/narrowing decision, never a measured outcome
    doc: str  # which scope decision this belongs to, in a few words
    reenable: str  # the incantation that turns it back on


EXCLUDED_FROM_EVALUATION: Dict[str, _ExcludedFromEvaluation] = {
    "cascade_mode=hard": _ExcludedFromEvaluation(
        scope="sh3 (via fusion_mode), uh2 — both kinds, hierarchical corpora",
        reason=(
            "search-space narrowing: a 20-trial stage budget is spent on three "
            "conditioning levels (independent/soft/post) instead of four. One-hot "
            "parent propagation was NOT measured against soft and NOT found worse"
        ),
        doc="search-space scope: excluded from evaluation, not measured",
        reenable="--fixed_params cascade_mode=hard  (both head implementations are live)",
    ),
    "head_families=cross_backbone": _ExcludedFromEvaluation(
        scope="uh2, uh3 — the frozen-specialist combiner stages",
        reason=(
            "search-space narrowing: only the three HOMOGENEOUS backbone triples "
            "(byt5/byt5/byt5, mbert/mbert/mbert, xlmr/xlmr/xlmr) are compared, so a "
            "result is attributable to the backbone rather than to a mixture. Mixed "
            "ensembles remain buildable and were not measured"
        ),
        doc="search-space scope: excluded from evaluation, not measured",
        reenable="set src.config.model.CORPUS_ENSEMBLE_HEAD_FAMILIES[corpus]",
    ),
}

# Which stages each register key is worth stating at, and whether the exclusion
# needs a hierarchy edge to mean anything. Declared here rather than derived, so a
# new exclusion cannot forget to say how far it reaches.
_EXCLUSION_REACH: Dict[str, Tuple[frozenset[str], bool]] = {
    # key -> (stages, needs_hierarchy)
    "cascade_mode=hard": (frozenset({"sh3", "uh2"}), True),
    "head_families=cross_backbone": (frozenset({"uh2", "uh3"}), False),
}

# The cascade_mode values actually drawn, i.e. CascadeMode minus everything this
# register excludes. Derived, not hand-listed, so removing the exclusion above is
# the only edit needed to put "hard" back into uh2's space.
_SWEPT_CASCADE_MODES: List[str] = [
    m for m in typing.get_args(CascadeMode) if f"cascade_mode={m}" not in EXCLUDED_FROM_EVALUATION
]


def excluded_for(stage: str, corpus: Optional[str] = None) -> List[str]:
    """Register keys whose exclusion is worth stating at (stage, corpus), sorted.

    Two things suppress a row, and both are about not overstating the decision:

    - A stage that never had the axis open cannot be said to be excluding it.
    - A corpus with no hierarchy edge already forces cascade_mode to "independent"
      for STRUCTURAL reasons, so "hard" was never on the table there. Reporting the
      narrowing on a flat corpus would claim we gave up something the corpus had
      already ruled out. `corpus=None` skips this check, for callers with no
      corpus in scope.
    """
    out = []
    for key, (stages, needs_hierarchy) in _EXCLUSION_REACH.items():
        if stage not in stages:
            continue
        if needs_hierarchy and corpus is not None and not CORPUS_SPECS[corpus].is_hierarchical:
            continue
        out.append(key)
    return sorted(out)


_HP_REGISTRY_RAW: Dict[str, HPKeySchema] = {
    "pooling": HPKeySchema(
        # "cls" excluded for byt5 - no trained [CLS] token; "eos" uses the
        # read-out position of T5ForSequenceClassification (the EOS token), on
        # the encoder's state where that class reads the decoder's.
        space={
            ("sh1", "subword"): list(typing.get_args(SubWordPoolingStrategy)),
            ("sh1", "byt5"): list(typing.get_args(ByT5PoolingStrategy)),
        },
        fallback={"subword": "cls", "byt5": "eos"},
        log_order=1,
    ),
    "input": HPKeySchema(
        space={("sh1", "subword"): CORPUS_INPUT_MAP, ("sh1", "byt5"): CORPUS_INPUT_MAP},
        fallback={"subword": "full", "byt5": "full"},
        log_order=2,
    ),
    "layer_aggregation": HPKeySchema(
        space={
            ("sh1", "subword"): list(typing.get_args(LayerAggregation)),
            ("sh1", "byt5"): list(typing.get_args(LayerAggregation)),
        },
        fallback={"subword": "last", "byt5": "last"},
        log_alias="strategy",
        log_order=4,
    ),
    "n_layers": HPKeySchema(
        space={("sh1", "subword"): NLayersAggregation, ("sh1", "byt5"): NLayersAggregation},
        fallback={"subword": 1, "byt5": 1},
        log_alias="strategy@layers",
        log_order=3,
    ),
    "learning_rate": HPKeySchema(
        # uh2 fixes learning_rate=1e-3 unconditionally (swept later at uh3),
        # expressed as a degenerate one-choice open axis rather than a
        # separate stage-scoped hardcode mechanism.
        #
        # sh3 and uh1 both reopen learning_rate continuously (reusing sh2's own
        # range as the cold-start registry default) rather than inheriting a
        # single frozen scalar from sh2 or sweeping a small hand-picked grid,
        # src/hpo/hpo_config_selection.py's resolve_stage_config seeds the real
        # per-launch bounds from Reporter.range_resolution() on sh2's evidence
        # (per head at uh1, since uh1 trains independent per-head specialists;
        # globally at sh3, which trains one shared encoder). uh1 used to sweep
        # a fixed 3-point grid here instead - that was a stand-in for both "sh2's
        # own range couldn't be narrowed with confidence" and "the optimal LR
        # plausibly differs per head", not a considered decision to keep LR
        # discrete; both are better served by the continuous, per-head-resolved
        # range now that resolve_stage_config exists.
        space={
            ("sh2", "subword"): _S2_LR_RANGE,
            ("sh2", "byt5"): _S2_LR_RANGE,
            ("sh3", "subword"): _S2_LR_RANGE,
            ("sh3", "byt5"): _S2_LR_RANGE,
            ("uh1", "subword"): _S2_LR_RANGE,
            ("uh1", "byt5"): _S2_LR_RANGE,
            ("uh2", "subword"): [1e-3],
            ("uh2", "byt5"): [1e-3],
            ("uh3", "subword"): _UH3_LR_RANGE,
            ("uh3", "byt5"): _UH3_LR_RANGE,
        },
        fallback={"subword": 2e-5, "byt5": 2e-5},
        log_alias="lr",
        log_order=5,
    ),
    "dropout": HPKeySchema(
        space={
            ("sh2", "subword"): DropoutRange,
            ("sh2", "byt5"): DropoutRange,
            ("uh2", "subword"): _UH_DROPOUT_GRID,
            ("uh2", "byt5"): _UH_DROPOUT_GRID,
            ("uh3", "subword"): _UH_DROPOUT_GRID,
            ("uh3", "byt5"): _UH_DROPOUT_GRID,
        },
        fallback={"subword": 0.1, "byt5": 0.1},
        log_alias="dr",
        log_order=6,
    ),
    "batch_size": HPKeySchema(
        # uh2 fixes batch_size=64 unconditionally - same degenerate
        # one-choice-list pattern as learning_rate above.
        space={
            ("sh2", "subword"): [8, 16, 32, 64],
            ("sh2", "byt5"): [8, 16, 32, 64],
            ("uh2", "subword"): [64],
            ("uh2", "byt5"): [64],
            ("uh3", "subword"): _UH3_BATCH_SIZE_GRID,
            ("uh3", "byt5"): _UH3_BATCH_SIZE_GRID,
        },
        fallback={"subword": 16, "byt5": 8},
        log_alias="bs",
        log_order=7,
    ),
    "max_seq_length": HPKeySchema(
        # mbert/xlmr (both "subword") share one list in SEQUENCE_LENGTHS,
        # either key gives the same values.
        space={
            ("sh2", "subword"): SEQUENCE_LENGTHS["mbert"],
            ("sh2", "byt5"): SEQUENCE_LENGTHS["byt5"],
        },
        fallback={"subword": 128, "byt5": 256},
        log_alias="seq",
        log_order=8,
    ),
    "unfrozen_layers": HPKeySchema(
        # uh1 reuses the exact same grids as sh3 (see _SUBWORD_UNFROZEN_GRID/
        # _BYT5_UNFROZEN_GRID above) - same freeze axis, different stage.
        space={
            ("sh3", "subword"): _SUBWORD_UNFROZEN_GRID,
            ("sh3", "byt5"): _BYT5_UNFROZEN_GRID,
            ("uh1", "subword"): _SUBWORD_UNFROZEN_GRID,
            ("uh1", "byt5"): _BYT5_UNFROZEN_GRID,
        },
        fallback={"subword": 0, "byt5": 0},
        log_alias="unfrozen",
        log_order=9,
    ),
    "cascade_mode": HPKeySchema(
        # The parent->child conditioning axis for both families (subword
        # previously used l2_conditioning; unified in the shared-config work,
        # both keys already logged to the same MLflow param, so that was a
        # code-only rename with no DB migration). Now governs *two* cascade
        # edges for linux_bugs (l2<-l1 and flattened<-l1, not just l2<-l1,
        # see src/config/etl.py's linux_bugs CorpusSpec),
        # broadcast uniformly since it's a single sampled value, canonical
        # MLflow param renamed model__l2_cond -> model__cascade_mode
        # accordingly (src/tracking/mlflow_schema.py). byt5 reopens it at sh2
        # (unlike subword, whose sh2 is optimisation-axes-only). uh2 reopens
        # it again for the combiner sweep; uh3 has no space entry - it
        # inherits uh2's winning value via base_config, same as
        # combiner_arch/combiner_hidden_dim below. corpus_force (flat corpus
        # -> "independent") applies uniformly, so uh2 gets that rule for
        # free - it's the same equivalence CorpusSpec.cascade truthiness had
        # to be checked separately for before.
        # sh3 no longer samples this directly - the "fusion_mode" row below is the
        # single drawn axis, and unfold_fusion_mode derives cascade_mode from it.
        # The row stays (fallback + corpus_force still apply everywhere), and uh2
        # still samples it for the combiner, minus "hard": one-hot parent
        # propagation is EXCLUDED_FROM_EVALUATION, not removed (see that register).
        space={
            ("uh2", "subword"): _SWEPT_CASCADE_MODES,
            ("uh2", "byt5"): _SWEPT_CASCADE_MODES,
        },
        fallback={"subword": "independent", "byt5": "independent"},
        corpus_force={"subword": "independent", "byt5": "independent"},
        log_alias="child_cond",
        log_order=10,
    ),
    "child_weight": HPKeySchema(
        space={("sh3", "subword"): _L2_WEIGHT_GRID, ("sh3", "byt5"): _L2_WEIGHT_GRID},
        fallback={"subword": 1.0, "byt5": 1.0},
        corpus_force={"subword": None, "byt5": None},
        log_alias="child_w",
        log_order=11,
    ),
    "fusion_point": HPKeySchema(
        # Post-classifier fusion axis: where the hierarchical head's
        # parent->child conditioning happens: "pre" (fused into the child's
        # classifier input) vs. "post" (each level's logits computed
        # independently, then blended - DH-BERT/Zangari et al. 2023).
        #
        # No `space` since 2026-09-04: DERIVED from fusion_mode by
        # unfold_fusion_mode, never drawn. It is still logged (it is what
        # TransformerEncoderConfig consumes), still falls back to "pre" at stages
        # that do not open fusion_mode, and is still omitted entirely on a flat
        # corpus.
        space={},
        fallback={"subword": "pre", "byt5": "pre"},
        corpus_force={"subword": None, "byt5": None},
        log_alias="fusion",
        log_order=12,
    ),
    "fusion_mode": HPKeySchema(
        # THE sh3 conditioning axis - one uniform draw over the three reachable
        # parent->child conditioning mechanisms, unfolded into the
        # (fusion_point, cascade_mode) pair the model config actually consumes:
        #
        #   independent -> pre  + independent   (no conditioning)
        #   soft        -> pre  + soft          (softmax into the child's input)
        #   post        -> post + independent   (DH-BERT logit blend)
        #
        # Replaces drawing fusion_point x cascade_mode independently and then
        # collapsing the invalid half: that spent 50% of sh3's budget on
        # post+independent alone and left the two axes rank-deficient for any
        # additive model. The invalid combinations are now unrepresentable rather
        # than corrected after the fact.
        #
        # corpus_force is "independent" (a REAL forced value), not None: on a
        # corpus with no hierarchy edge "no conditioning" is the true, architecture-
        # determining answer and worth logging - exactly the reason cascade_mode is
        # deliberately absent from _C_PARAMS_HIERARCHICAL (hpo_param_contract.py). The
        # unfold omits fusion_point there, mirroring that key's own corpus_force=None.
        space={
            ("sh3", "subword"): list(typing.get_args(FusionMode)),
            ("sh3", "byt5"): list(typing.get_args(FusionMode)),
        },
        fallback={"subword": "independent", "byt5": "independent"},
        corpus_force={"subword": "independent", "byt5": "independent"},
    ),
    # model_name has no space/fallback of its own - always assigned directly
    # (hp["model_name"] = family, see sample_stage_hp). Registered as an
    # empty row purely so KNOWN_HP_KEYS recognizes it and --fixed_params
    # doesn't false-positive on a legitimate key.
    "model_name": HPKeySchema(log_alias="model", log_order=0),
    "combiner_arch": HPKeySchema(
        # uh3 has no space entry - inherits uh2's winning value via
        # base_config (same pattern as cascade_mode above).
        space={("uh2", "subword"): _UH2_ARCH_GRID, ("uh2", "byt5"): _UH2_ARCH_GRID},
        fallback={"subword": "linear", "byt5": "linear"},
    ),
    "combiner_hidden_dim": HPKeySchema(
        space={("uh2", "subword"): _UH2_HIDDEN_DIM_GRID, ("uh2", "byt5"): _UH2_HIDDEN_DIM_GRID},
        fallback={"subword": 256, "byt5": 256},
    ),
}

# stored_name populated in one post-construction pass rather than typed by hand
# into each row above: it's mechanically the same lookup for all 16 keys
# (_TRIAL_PARAM_RENAME.get(key, key)), and doing it here means a typo can't
# silently give one row the wrong stored name the way retyping it 16 times could.
HP_REGISTRY: Dict[str, HPKeySchema] = {
    key: replace(entry, stored_name=_TRIAL_PARAM_RENAME.get(key, key))
    for key, entry in _HP_REGISTRY_RAW.items()
}

# The one place the composite sh3 axis is mapped to the pair the model config
# consumes. Its inverse (stored pair -> level) is fold_fusion_mode_expr, below,
# src/evaluation/hpo_report.py's _derive_fusion_mode and
# src/tracking/db_migrate.py's _backfill_fusion_mode both apply it; src/hpo/hpo_search_space.py's
# constrained_points applies this forward map so the reachable grid matches what
# the sampler can emit.
_FUSION_MODE_UNFOLD: Dict[str, Dict[str, str]] = {
    "independent": {"fusion_point": "pre", "cascade_mode": "independent"},
    "soft": {"fusion_point": "pre", "cascade_mode": "soft"},
    "post": {"fusion_point": "post", "cascade_mode": "independent"},
}


def unfold_fusion_mode(mode: str, *, hierarchical: bool = True) -> Dict[str, str]:
    """{"fusion_point": ..., "cascade_mode": ...} for one fusion_mode level.

    Replaces the old post-hoc `if fusion_point == "post": cascade_mode = "independent"`
    correction. The difference is not cosmetic: that rule fixed up an already-drawn
    invalid combination, whereas no fusion_mode level unfolds to one, so
    TransformerEncoderConfig.__post_init__'s check becomes unreachable rather than
    merely unused.

    `hierarchical=False` omits fusion_point, mirroring its own corpus_force=None,
    without a hierarchy edge there is no second head to fuse, so the key is left out
    of the trial's hp (and therefore out of MLflow) rather than logged as a
    meaningless constant. cascade_mode is still emitted there, because
    "independent" is a real architectural statement on a flat corpus, not a
    placeholder: the same asymmetry _C_PARAMS_HIERARCHICAL encodes.

    An unknown level raises rather than defaulting: it can only come from a
    --fixed_params typo or a registry/Literal drift, both of which are better loud.
    """
    try:
        pair = _FUSION_MODE_UNFOLD[mode]
    except KeyError:
        raise ValueError(
            f"Unknown fusion_mode {mode!r}. Must be one of {sorted(_FUSION_MODE_UNFOLD)}"
        ) from None
    if hierarchical:
        return dict(pair)
    return {"cascade_mode": pair["cascade_mode"]}


def fold_fusion_mode_expr(fusion_point: pl.Expr, cascade_mode: pl.Expr) -> pl.Expr:
    """The exact inverse of unfold_fusion_mode, as a polars expression:

        fusion_point == "post"  -> "post"
        otherwise                -> cascade_mode

    This is the one fold rule: previously hand-copied in src/evaluation/hpo_report.py's
    _derive_fusion_mode and src/tracking/db_migrate.py's _backfill_fusion_mode, with no
    cross-reference between the two copies (both independently referenced
    unfold_fusion_mode in their own docstrings instead). Both callers now build this one
    expression here and apply it to whichever columns their own frame shape already
    resolved.

    A historical `pre` + `hard` trial folds to a FOURTH level, "hard": deliberate, not
    erased: "hard" is excluded from what is DRAWN from now on (see
    EXCLUDED_FROM_EVALUATION above), not from what was recorded, so a caller that
    silently dropped or coerced it would misstate history.

    Deliberately does NOT own column-name resolution (stored vs. canonical spellings,
    or a null literal when a column is absent): that differs enough between "read a
    wide pivoted frame that may carry either spelling" (hpo_report.py) and "pivot a
    long params frame, then filter to non-null cascade_mode" (db_migrate.py) that
    unifying it too would force one caller's frame shape onto the other. Only the
    branching rule itself is shared.
    """
    return pl.when(fusion_point == "post").then(pl.lit("post")).otherwise(cascade_mode)


def is_continuous(kind: str) -> bool:
    """Whether a sample-spec kind (`spec[0]` of a `(kind, lo, hi)` tuple) is continuous;
    a list spec is "choice"."""
    return kind in ("uniform", "log_uniform")


def is_log_scale(kind: str) -> bool:
    """Whether a continuous axis of this kind is modelled and plotted on a log10 scale."""
    return kind == "log_uniform"


def canon_level(v: object) -> str:
    """One canonical string per value, so a declared int matches its stored string
    (`3`, `3.0` and `"3"` all become `"3"`)."""
    if v is None:
        return "None"
    try:
        f = float(v)  # type: ignore[arg-type]
        return str(int(f)) if f == int(f) else f"{f:g}"
    except (TypeError, ValueError):
        return str(v)


def normalize_layer_agg(hp: dict) -> dict:
    """`layer_aggregation="last"` reads one layer, so n_layers is collapsed to 1 (in place).
    `hp` is a sampled hp dict (hp key -> value); the same dict is returned.
    sample_stage_hp applies it after every override; constrained_points applies it to
    count the grid the sampler can actually emit."""
    if hp.get("layer_aggregation") == "last":
        hp["n_layers"] = 1
    return hp


# Keys that are never drawn but are written into hp by unfold_fusion_mode. They vary
# trial-to-trial (so probe_swept_keys sees them move) without being axes in their
# own right - log_swept_params reports them as derived rather than double-counting
# them alongside the fusion_mode draw they come from.
DERIVED_FROM_FUSION_MODE: frozenset[str] = frozenset({"fusion_point", "cascade_mode"})


KNOWN_HP_KEYS: frozenset[str] = frozenset(HP_REGISTRY)

# Which stage's winning config a stage inherits from - sh1 (first stage) and
# uh2 (base_config is always {} by design: uh2 is a fresh structural sweep,
# not an inheriting stage) have no entry. sh4/uh4 are eval-only and never
# call sample_stage_hp. Single source of truth for both sample_stage_hp's
# own "Fixed from"/"Not inherited" logging and transformer_hpo.py's
# base_config loading dispatch - STAGES' flat tf/sh/uh ordering means
# "the stage right before this one" is only coincidentally correct for
# sh2/sh3 and wrong for uh1 (would resolve to sh4), so this has to be an
# explicit table, not derived from STAGES.index(stage) - 1.
PRIOR_STAGE: Dict[str, str] = {
    "sh2": "sh1",
    "sh3": "sh2",
    "uh1": "sh2",
    "uh3": "uh2",
    "tf2": "tf1",
    "tf3": "tf2",
}

# Which transformer stages turn the LR scheduler on (the learning_rate row
# above notes sh3/uh1 both reopen it continuously and its peak is resolved
# separately, not sampled) - single source of truth for both
# transformer_hpo.py's CLI resolution (which stage default the "auto" tri-
# state resolves to) and hpo_stage_transformer.py's per-stage call sites,
# which used to hardcode `stage == "sh3"` independently at five separate
# places, disconnected from each other and from this fact.
LR_SCHED_STAGES: frozenset[str] = frozenset({"sh3", "uh1"})

# Exclusive upper bound of every drawn seed (pass, trial and replicate seeds; numpy's
# integers(0, SEED_BOUND) and random.randrange(SEED_BOUND)).
SEED_BOUND = 2**31

# TF-IDF stage budgets, applied by the tfidf_hpo CLI when a flag is omitted. All three search
# stages score StratifiedKFold(5) folds; n_trials was cut per stage when tf1/tf3 moved from one
# fold to five, bounding the wall-clock increase to ~1-2.5x (tf1 30x5, tf2 20x5, tf3 20x5 fits).
# The TF-IDF arms search on tf3's folds (TFIDF_CV_SPLITS["tf3"]).
TFIDF_N_TRIALS: Dict[str, int] = {"tf1": 30, "tf2": 20, "tf3": 20}
TFIDF_CV_SPLITS: Dict[str, int] = {"tf1": 5, "tf2": 5, "tf3": 5}
TFIDF_TOP_K: Dict[str, int] = {"tf2": 20, "tf3": 20}
TFIDF_SAMPLE_FRAC: Dict[str, float] = {"tf1": 0.20, "tf2": 0.50}

ES_STAGES: frozenset[str] = frozenset({"sh1", "sh2", "sh3", "uh1"})
ES_DEFAULTS: dict[str, dict[str, float | int]] = {
    "subword": {"patience": 3, "min_delta": 1e-4, "min_delta_rel": 1e-3, "min_epochs": 1},
    "byt5": {"patience": 1, "min_delta": 0.01, "min_delta_rel": 1e-3, "min_epochs": 1},
}
