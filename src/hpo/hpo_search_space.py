"""
Sampling machinery for all transformer HPO stages (subword mBERT/XLM-R and
ByT5), the CLI param-override parsing helpers used by transformer_hpo.py, and
the TF-IDF search-space accessor.

The search-space REGISTRY itself (HP_REGISTRY / HPKeySchema, which (stage,
kind) combinations sample each key, fallback defaults, corpus-forcing, stored
MLflow name, and the fusion_mode fold/unfold) lives in src/schema/hp_registry.py:
a schema/naming concern, not a sampling-execution one. This module builds on it:
stage_space, stage_corpus_force, tfidf_stage_space, sample_stage_hp,
constrained_points, resolve_effective_space and the CLI-override parsing below.
The param contract derived from these spaces (required params, param kinds, the
swept-key probe) is src/hpo/hpo_param_contract.py.
"""

from __future__ import annotations

import argparse
import itertools
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.config.etl import CORPUS_SPECS
from src.model import tfidf_model

# fold_fusion_mode_expr is re-exported: src/evaluation/hpo_report.py imports it from here.
from src.schema.hp_registry import (
    HP_REGISTRY,
    KNOWN_HP_KEYS,
    PRIOR_STAGE,
    canon_level,
    fold_fusion_mode_expr,  # pylint: disable=unused-import
    normalize_layer_agg,
    unfold_fusion_mode,
)
from src.schema.mlflow_naming import (
    STAGES,
    STAGES_INDEPENDENT,
    STAGES_SHARED,
    coerce_scalar,
)
from src.schema.training import TFIDFModelConfig
from utils.logging_setup import model_logger as log

# torch is deliberately NOT imported at module scope: src/tracking/trial_frames.py reaches
# this module through hpo_param_contract.required_child_params, and a module-level torch
# import would put the entire GPU stack behind an otherwise-lightweight statistics module
# (uncollectable tests on any machine with a broken CUDA install). sklearn (via tfidf_model,
# for the TF-IDF param tables) is accepted: it is cheap next to torch, and deferring it cost
# more clarity than it bought.


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------


def sample_param(spec: Any, rng: random.Random) -> Any:
    """Draw one value from a spec: list → choice; (kind, lo, hi) → float."""
    if isinstance(spec, list):
        return rng.choice(spec)
    kind, lo, hi = spec
    if kind == "log_uniform":
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return rng.uniform(lo, hi)


def _layer_agg_n_layers_choices(
    layer_agg_space: List[Any], n_layers_space: List[Any]
) -> List[Tuple[Any, Any]]:
    """Flat (layer_aggregation, n_layers) outcomes for a joint draw: "last"
    (n_layers is meaningless there, collapsed to 1 downstream) appears once,
    every other aggregation appears once per n_layers value. Drawing
    uniformly from this flattened list, instead of drawing each axis
    independently, is what gives "last" a 1-in-(1 + len(others) *
    len(n_layers_space)) chance rather than 1/len(layer_agg_space)."""
    others = [a for a in layer_agg_space if a != "last"]
    return [("last", 1)] + [(a, n) for a in others for n in n_layers_space]


def _verify_hp_registery(keys: Iterable[str]) -> List[str]:
    """Keys not recognized by HP_REGISTRY at all: the one
    "does this key exist" check --fixed_params, --sweep_params, and
    --clip_ranges all need before layering their own, stage-specific reason
    on top (typo'd hp key, not swept anywhere, not continuous this stage).
    Sorted so repeated runs produce identical warning order."""
    return sorted(set(keys) - KNOWN_HP_KEYS)


def stage_space(stage: str, kind: str) -> Dict[str, Any]:
    """Every hp key open (sampled) at (stage, kind) -> its sample spec."""
    return {k: e.space[(stage, kind)] for k, e in HP_REGISTRY.items() if (stage, kind) in e.space}


def stage_corpus_force(stage: str, kind: str) -> Dict[str, Any]:
    """Every hp key open at (stage, kind) that's forced to one value (or popped, if
    None, see HPKeySchema's docstring) on a flat corpus -> that forced value.

    Same shape/lookup pattern as stage_space, so EDA tooling that already threads
    STAGE_SPACES through as a plain (stage, kind) -> dict table (constrained_points below,
    the eda/ coverage helpers) can thread this the same way, instead of hand-duplicating
    which axes are corpus-forced and at which stage. That hand-duplication is exactly how
    a since-removed corpus_force axis that lived at a non-obvious stage (unlike
    cascade_mode/child_weight/fusion_point's sh3) went unnoticed in the EDA coverage
    functions for as long as it did.
    """
    return {
        k: e.corpus_force[kind]
        for k, e in HP_REGISTRY.items()
        if (stage, kind) in e.space and kind in e.corpus_force
    }


# ---------------------------------------------------------------------------
# TF-IDF search space accessor - the tf1/tf2/tf3 sibling of stage_space/
# stage_corpus_force above. There is no per-stage TF-IDF space table the way
# HP_REGISTRY is one for the transformer families: tf1/tf2/tf3 all sample the
# same key set (src.model.tfidf_model.TFIDFModel.param_distributions never adds or
# drops a key across phases - only build_distributions' IQR narrowing and
# param_grid_narrow's ±step grid change WHERE within it a phase actually
# samples). tfidf_stage_space
# derives the (kind, lo, hi) envelope from the model's OWN param_distributions
# object at call time (never hand-mirrored), so it cannot drift from
# tfidf_model.py the way a hardcoded copy could.
# ---------------------------------------------------------------------------

# One shared instance per model short name - reused by tfidf_stage_space below
# and by hpo_param_contract's _TFIDF_REQUIRED_PARAMS, instead of two separate
# make_models_filtered() calls constructing the pipeline objects twice.
_TFIDF_MODELS: Dict[str, "tfidf_model.TFIDFModel"] = {
    m.name: m for m in tfidf_model.TFIDFModel.make_models_filtered(TFIDFModelConfig())
}


@dataclass(frozen=True)
class _TFIDFContinuousParam:
    """One continuous TF-IDF param key's sampling kind plus its Phase-3
    narrowing clamp: merged from two separately-keyed dicts (`_TFIDF_CONTINUOUS_KIND`/
    `_TFIDF_NARROW_CLAMP`) that had to be kept in sync by hand across the exact same
    5 keys, the same shape of drift risk as the parallel-dict bugs elsewhere in this
    codebase. One dict keyed once makes that drift structurally impossible instead of
    merely documented.

    kind: the sampling kind (tfidf_stage_space's (kind, lo, hi) tuple shape).
    tfidf__max_features is the one deliberate divergence from what
    param_distributions itself declares (a 60-element list): per F5
    (the param_kind fix) it is 60 log-spaced integers, a discretized
    log-uniform axis, not a genuine categorical choice: treating it as 60 levels
    destroys axis_effects' error df. Its (lo, hi) come from the declared list's own
    min/max, not a hardcoded copy of the logspace call in
    tfidf_model.py's _base_tfidf_distributions.

    clamp: the narrowing-clamp range each key's Phase-3 grid (TFIDFModel.
    param_grid_narrow / _base_tfidf_grid_narrow) clips its ±step neighbours to,
    regardless of the (data-derived) best value they're centred on. Per F3 these are
    NOT always a subset of param_distributions' own declared range: logreg's clf__C
    clamp floor (1e-5) sits below its declared loguniform(1e-4, 1e3) floor, so a real
    tf3 sample can legitimately fall outside the declared bound alone. tfidf_stage_space
    below unions this with the declared range so a consumer's support check does
    not silently clip a real value. These are the clamp
    literals baked into tfidf_model.py's SVMModel/LogRegModel/ComplementNBModel.
    param_grid_narrow and _base_tfidf_grid_narrow: read the source there before
    touching this table, it is not derivable from param_distributions at runtime the
    way the declared side is (the clamp centres on a best_params value this module
    never sees).
    """

    kind: str
    clamp: Tuple[float, float]


_TFIDF_CONTINUOUS_PARAMS: Dict[str, _TFIDFContinuousParam] = {
    "clf__estimator__C": _TFIDFContinuousParam("log_uniform", (1e-3, 1e2)),  # svm
    "clf__C": _TFIDFContinuousParam("log_uniform", (1e-5, 1e2)),  # logreg_saga / logreg_lbfgs
    "clf__alpha": _TFIDFContinuousParam("log_uniform", (1e-4, 1e1)),  # cnb
    "tfidf__min_df": _TFIDFContinuousParam("uniform", (1, 20)),  # scipy randint(1, 20)
    "tfidf__max_features": _TFIDFContinuousParam("log_uniform", (1_000, 500_000)),  # F5
}

# Keys the model declares as a short list - tf1 samples exactly those levels - but that tf2/tf3
# sample CONTINUOUSLY: `tfidf_model.build_distributions` turns every float-valued key into
# `loguniform(lo, hi)` when it narrows a prior phase, so `tfidf__max_df` (declared
# [0.70, 0.80, 0.90, 0.95, 1.0]) is drawn from a continuous range from tf2 on (3,255 distinct
# values in 4,180 tf2 rows, none on the declared grid; 3,880 in 3,880 tf3 rows). Declaring it a
# list there made `Reporter` one-hot encode k = n levels: every trial its own point, pure-error df 0,
# `sd_within` NaN, and every power/noise figure in the cell NaN (`trials_per_point_needed = -1` on
# every axis, however many trials ran) - and `resolve_tfidf_overrides` pinned the axis to one
# trial's value. Kind matches the sampler (`loguniform`). The upper bound IS the model's own hard
# bound (`_PARAM_FLOAT_BOUNDS`: sklearn rejects a float max_df above 1), read from there so a WIDEN
# proposal can never leave the valid range; the lower bound is a floor chosen here because the
# narrowing imposes none (it only keeps lo >= 1e-6): below every value observed so far (tf2 min 0.38,
# tf3 min 0.21) with headroom, and a max_df under 0.1 would discard every term present in more than
# 10% of documents, which is degenerate for TF-IDF. Scoped to the narrowing stages so tf1's
# five-level grid (and its pinned winner) is untouched.
_TFIDF_MAX_DF_FLOOR = 0.1
_MAX_DF_CEILING = tfidf_model._PARAM_FLOAT_BOUNDS["tfidf__max_df"][
    1
]  # pylint: disable=protected-access
if _MAX_DF_CEILING is None:  # pragma: no cover - the model declares sklearn's hard upper bound
    raise RuntimeError(
        "tfidf_model._PARAM_FLOAT_BOUNDS must declare an upper bound for tfidf__max_df"
    )
_TFIDF_NARROWED_TO_CONTINUOUS: Dict[str, _TFIDFContinuousParam] = {
    "tfidf__max_df": _TFIDFContinuousParam("log_uniform", (_TFIDF_MAX_DF_FLOOR, _MAX_DF_CEILING)),
}
_TFIDF_NARROWING_STAGES: frozenset[str] = frozenset({"tf2", "tf3"})

# tf4 is eval-only (scores tf3's saved winners, never samples - mirrors sh4/uh4
# never calling sample_stage_hp) and has no search space of its own.
_TFIDF_SAMPLED_STAGES: frozenset[str] = frozenset({"tf1", "tf2", "tf3"})


def tfidf_stage_space(stage: str, model_name: str) -> Dict[str, Any]:
    """Every TF-IDF param key for `model_name` -> its sample spec, in the same
    `(kind, lo, hi)`-tuple / list shape `stage_space` already returns (the shape the retired
    hpo_stats engine's `_space_for` expected).

    Read directly off `TFIDFModel.param_distributions` at call time (never hand-mirrored),
    so this stays in lockstep with tfidf_model.py automatically. The same envelope is
    returned for tf1/tf2/tf3: the key set never varies across those phases (see the section
    banner above), and per F3 the continuous bounds must already be the union of the
    declared range and the narrowing-clamp range those phases can additionally reach: a
    per-stage split would only be able to narrow the bounds it reports, i.e. reproduce
    exactly the bug this accessor exists to avoid. The one deliberate exception is the KIND
    of a key whose sampling kind changes between phases (`_TFIDF_NARROWED_TO_CONTINUOUS`:
    `tfidf__max_df` is a five-level grid in tf1 and a continuous range from tf2 on); it is
    reported as sampled, because classifying a continuous draw as a short list of levels
    destroys the Reporter's error df.

    Returns `{}` for tf4 (eval-only, never sampled) or an unrecognized model_name.
    """
    if stage not in _TFIDF_SAMPLED_STAGES:
        return {}
    model = _TFIDF_MODELS.get(model_name)
    if model is None:
        return {}

    space: Dict[str, Any] = {}
    for key, spec in model.param_distributions.items():
        continuous = _TFIDF_CONTINUOUS_PARAMS.get(key)
        if continuous is None and stage in _TFIDF_NARROWING_STAGES:
            continuous = _TFIDF_NARROWED_TO_CONTINUOUS.get(key)
        if continuous is None:
            space[key] = list(spec)
            continue
        if hasattr(spec, "args"):  # scipy frozen distribution (loguniform/randint)
            lo, hi = spec.args
        else:  # plain list - tfidf__max_features, and tfidf__max_df from tf2 on
            lo, hi = min(spec), max(spec)
        clamp_lo, clamp_hi = continuous.clamp
        space[key] = (continuous.kind, float(min(lo, clamp_lo)), float(max(hi, clamp_hi)))
    return space


# ---------------------------------------------------------------------------
# Open hp keys per (stage, kind), cumulative over the PRIOR_STAGE chain, and the
# per-stage fallback eligibility sample_stage_hp applies. src/hpo/hpo_param_contract.py's
# required_child_params and log_swept_params read both.
# ---------------------------------------------------------------------------


def _cumulative_open_hp_keys(stage: str, kind: str) -> frozenset[str]:
    """Every hp key open at `stage` for `kind`, plus every key open at every
    stage it warm-starts from (recursing through PRIOR_STAGE). sh1/uh2 have
    no PRIOR_STAGE entry and are the recursion's base case."""
    keys = set(stage_space(stage, kind))
    prior = PRIOR_STAGE.get(stage)
    if prior is not None:
        keys |= _cumulative_open_hp_keys(prior, kind)
    return frozenset(keys)


# (stage, kind) -> canonical hp keys the trial should carry, before renaming
# to stored `__`-namespaced param names and before hierarchical filtering.
# Computed once at import time over every transformer stage/kind - cheap
# (small dicts, no I/O) and keeps this in lockstep with HP_REGISTRY instead
# of hand-duplicating it.
_TRANSFORMER_OPEN_HP_BY_STAGE_KIND: dict[tuple[str, str], frozenset[str]] = {
    (stage, kind): _cumulative_open_hp_keys(stage, kind)
    for stage in STAGES_SHARED + STAGES_INDEPENDENT
    for kind in ("subword", "byt5")
}

# combiner_arch/combiner_hidden_dim are the one confirmed case where a
# HP_REGISTRY fallback value is meaningless outside the stages that
# actually declare it - no combiner module is instantiated before uh2 (their
# own `space` entry above is uh2-only). Every OTHER fallback key (dropout,
# batch_size, layer_aggregation, cascade_mode, ...) describes something
# every transformer trial genuinely trains with regardless of stage,
# transformer_worker.py's _build_family_config indexes several of them
# (hp["dropout"], hp["max_seq_length"]) unconditionally at every stage
# including sh1, which has no PRIOR_STAGE to inherit them from - so their
# universal fallback eligibility in sample_stage_hp/log_swept_params below is
# intentional and untouched; only these two keys are stage-restricted.
# Eligible (stage, kind) pairs are DERIVED from _TRANSFORMER_OPEN_HP_BY_STAGE_KIND
# (built from HP_REGISTRY's own `space`, immediately above), not a second
# hand-maintained fact - if the registry's combiner_arch/combiner_hidden_dim
# space ever changes, this stays correct with no edit needed here.
_COMBINER_AXIS_KEYS = frozenset({"combiner_arch", "combiner_hidden_dim"})
_COMBINER_AXIS_ELIGIBLE_STAGE_KINDS: frozenset[tuple[str, str]] = frozenset(
    stage_kind
    for stage_kind, keys in _TRANSFORMER_OPEN_HP_BY_STAGE_KIND.items()
    if keys & _COMBINER_AXIS_KEYS
)


# fusion_mode (and therefore fusion_point) describes where conditioning happens
# inside the SHARED-ENCODER head - HierarchicalHead vs. PostClassifierHierarchicalHead.
# The uh* stages build EnsembleHierarchicalHead instead, which has no fusion-point
# concept at all: it always concatenates into the combiner's child input, and takes
# its conditioning straight from cascade_mode (which uh2 samples in its own right).
# Falling fusion_mode back to "independent" there would log a param that describes
# nothing, and worse, would let the unfold overwrite uh2's own cascade_mode draw,
# recording fusion_mode="independent" next to cascade_mode="soft" is not merely
# useless, it is contradictory. So the key is confined to sh*.
_FUSION_MODE_KEYS = frozenset({"fusion_mode", "fusion_point"})
_FUSION_MODE_ELIGIBLE_STAGES: frozenset[str] = frozenset({"sh1", "sh2", "sh3", "sh4"})


def _fallback_eligible(key: str, stage: str, kind: str) -> bool:
    """Whether sample_stage_hp's fell_back / log_swept_params' "at registry
    default" line may use HP_REGISTRY[key].fallback[kind] at (stage, kind).
    True for every key except _COMBINER_AXIS_KEYS outside the stages that
    actually declare/inherit them, see _COMBINER_AXIS_ELIGIBLE_STAGE_KINDS,
    and _FUSION_MODE_KEYS outside the shared-encoder stages."""
    if key in _FUSION_MODE_KEYS and stage not in _FUSION_MODE_ELIGIBLE_STAGES:
        return False
    return key not in _COMBINER_AXIS_KEYS or (stage, kind) in _COMBINER_AXIS_ELIGIBLE_STAGE_KINDS


def _parse_sweep_params(args: argparse.Namespace) -> Dict[str, Any]:
    params: List[str] = args.sweep_params or []
    if not params:
        return {}

    family = args.family
    kind = args.kind
    stage_idx = STAGES.index(args.stage)

    for key in _verify_hp_registery(params):
        log.warning(
            "[%s] --sweep_params: %r is not a known hp key for %r — ignored",
            args.stage,
            key,
            args.family,
        )
        params.remove(key)

    space_overrides: Dict[str, Any] = {}
    for key in params:
        entry_space = getattr(HP_REGISTRY[key], "space", {})
        # A key can now be native to several stages for the same kind (e.g.
        # learning_rate: sh2, uh1, uh2, uh3) - picking "the first (stage,
        # kind) match" from the dict would silently grab an unrelated
        # stage's space instead of recognizing this stage's own. Resolve
        # relative to args.stage instead: exact match first (this stage
        # already samples it itself), else the nearest EARLIER stage that
        # does (the largest STAGES index strictly before this one).
        earlier_stages = [s for s, k in entry_space if k == kind and STAGES.index(s) < stage_idx]
        if (args.stage, kind) in entry_space:
            native_stage = args.stage
        elif earlier_stages:
            native_stage = max(earlier_stages, key=STAGES.index)
        else:
            native_stage = None

        if native_stage == args.stage:
            log.warning(
                "[%s] --sweep_params: %r is already swept by this stage's own "
                "search space — no need to reopen it; use --clip_ranges to "
                "narrow its bounds instead",
                args.stage,
                key,
            )
        elif native_stage is None:
            log.warning(
                "[%s] --sweep_params: %r is a known hp key but not natively sampled "
                "at any earlier stage for %r and not in this stage's own search "
                "space — ignored",
                args.stage,
                key,
                family,
            )
        else:
            space_overrides[key] = entry_space[(native_stage, kind)]

    return space_overrides


def _parse_fixed_params(args: argparse.Namespace, base_config: Dict[str, Any]) -> Dict[str, Any]:
    """--fixed_params (typed via _parse_cli_params, warns on an unknown key
    not already explained by inheriting it from base_config) plus
    --drop_params (pins each key to base_config[key] if present, warns if
    not)."""
    fixed = _parse_cli_dict_params(args.fixed_params or [])
    for key in sorted(set(_verify_hp_registery(fixed)) - set(base_config)):
        log.warning(
            "[%s] --fixed_params: %r is not a known hp key for %r — it will be "
            "carried in the trial config but read by nothing",
            args.stage,
            key,
            args.family,
        )
    for key in args.drop_params or []:
        if key in base_config:
            fixed.setdefault(key, base_config[key])
        else:
            log.warning(
                "[%s] --drop_params: %r not in prior-stage config — ignored", args.stage, key
            )
    return fixed


def _parse_clip_ranges_for_stage(args: argparse.Namespace, stage: str, kind: str) -> Dict[str, Any]:
    """--clip_ranges narrowed against this (stage, kind)'s own declared space."""
    return parse_clip_ranges(args.clip_ranges or [], stage_space(stage, kind))


def resolve_effective_space(
    args: argparse.Namespace,
    range_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The declared-plus-computed sampling space for (args.stage, args.kind, args.corpus),
    factored out of sample_stage_hp so log_swept_params (called once per stage-launch, before
    the trial loop) can report the same "what's actually open here" answer it uses per trial,
    without an independent recomputation that could drift from it. Takes `args` (not
    pre-parsed pieces), matching sample_stage_hp's own convention and keeping
    _parse_sweep_params/_parse_clip_ranges_for_stage private to this module. `kind` is read off
    `args.kind` (resolved once by transformer_hpo.py's resolve_training_envelope, right after
    CLI parsing) rather than taken as a separate parameter here: a caller building its own
    `args` for a different family (e.g. hpo_stage_transformer.py's per-head `head_args`, for a
    mixed-family ensemble) must set `head_args.kind` to match `head_args.family` itself, not
    just copy the original `args.kind` across, or this would silently resolve the wrong space.
    `range_overrides` (from src/hpo/hpo_config_selection.py's resolve_stage_config: a computed
    WIDEN/CLIP/HOLD bound for a reopened continuous axis) seeds in before the corpus_force
    filter, same as the registry default it stands in for; CLI --sweep_params/--clip_ranges are
    applied last, so an explicit human override still wins over a computed one."""
    stage = args.stage
    corpus = args.corpus
    kind = args.kind
    hierarchical = CORPUS_SPECS[corpus].is_hierarchical
    space_overrides = _parse_sweep_params(args)
    space_overrides.update(_parse_clip_ranges_for_stage(args, stage, kind))
    effective_space = {
        k: v
        for k, v in {**stage_space(stage, kind), **(range_overrides or {})}.items()
        if hierarchical or kind not in HP_REGISTRY[k].corpus_force
    }
    effective_space.update(space_overrides)
    return effective_space


# One seed rule evaluated per hp key across every stage/family/corpus combination
# - the branches are the registry's own (stage, kind)/corpus_force axes, not
# incidental complexity. Splitting would fragment one atomic sampling pass.
# pylint: disable-next=too-many-branches
def sample_stage_hp(
    args: argparse.Namespace,
    rng: random.Random,
    base_config: Optional[Dict[str, Any]] = None,
    range_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Draw one hp dict for (args.stage, args.family) from HP_REGISTRY.

    One seed rule for every stage: hp starts as {**base_config} (empty at
    sh1, the statistically-resolved prior winner from sh2/sh3/... onward,
    see src/hpo/hpo_config_selection.py's resolve_stage_config). Every key open
    at (stage, kind): the registry's own space, plus any `range_overrides`
    resolve_stage_config computed for an axis it decided to reopen here
    rather than freeze: is freshly sampled on top of that seed, EXCEPT a key
    a flat corpus has forced via corpus_force: those are excluded from the
    space before sampling, since corpus alone already decides their value (or
    absence); and EXCEPT layer_aggregation/n_layers, which, when both are
    open and neither is about to be pinned by --fixed_params/--drop_params,
    are drawn together as one flat (layer_aggregation, n_layers) outcome
    (_layer_agg_n_layers_choices) rather than as two independent axes, so
    "last" (which ignores n_layers) gets a 1-in-N chance over the flattened
    outcome space instead of a 1-in-len(layer_agg_space) chance that silently
    discards whatever n_layers rolled alongside it. Every other key falls
    back to its per-kind default if still
    absent, then a corpus force (a real value for a corpus with no hierarchy
    edge, or outright omission if the key has no meaning without one)
    applies. Then sh2's VRAM batch-size clamp (a device fixup: it only ever
    corrects, never explores, an already-drawn value) and the fusion_mode unfold
    (a derivation, not a fixup: it writes the fusion_point/cascade_mode pair the
    model config consumes from the single level that was drawn, and never
    overwrites a key the stage opened as an axis in its own right).
    --fixed_params/--drop_params apply last of all as
    the ultimate per-trial override, EXCEPT the layer_aggregation/n_layers
    collapse, which must run after that: collapsing on the sampled value
    before a --fixed_params layer_aggregation=concat_h override would leave a
    stale n_layers=1 from the pre-override "last" draw (the exact corruption
    a pinned concat_h sweep exists to avoid).

    Which keys are "fixed by design" vs. "at registry default" doesn't vary
    trial-to-trial, so that distinction is logged once per stage-launch by
    log_swept_params (given the same base_config and an independently
    computed resolve_effective_space(args, range_overrides): the exact
    function this call below uses) rather than repeated here every trial.
    """
    stage = args.stage
    family = args.family
    corpus = args.corpus

    kind = args.kind
    base_config = base_config or {}
    hierarchical = CORPUS_SPECS[corpus].is_hierarchical

    effective_space = resolve_effective_space(args, range_overrides)

    # --fixed_params/--drop_params are re-applied verbatim near the end of this
    # function (see below), but the layer_aggregation/n_layers joint draw needs
    # to know NOW whether either axis is about to be pinned - a pin overrides
    # whatever this function draws, so drawing them jointly here would still be
    # correct, but pairing a real n_layers draw against a layer_aggregation that
    # is about to be discarded (or vice versa) would waste a degree of freedom
    # for no reason. Parsed once and reused for the actual override below.
    fixed_overrides = _parse_fixed_params(args, base_config)

    hp: Dict[str, Any] = {**base_config}
    joint_layer_agg_open = (
        "layer_aggregation" in effective_space
        and "n_layers" in effective_space
        and "layer_aggregation" not in fixed_overrides
        and "n_layers" not in fixed_overrides
    )
    if joint_layer_agg_open:
        choices = _layer_agg_n_layers_choices(
            effective_space["layer_aggregation"], effective_space["n_layers"]
        )
        hp["layer_aggregation"], hp["n_layers"] = rng.choice(choices)
    for k, v in effective_space.items():
        if joint_layer_agg_open and k in ("layer_aggregation", "n_layers"):
            continue
        hp[k] = sample_param(v, rng)

    # Keys still absent after base_config + sampling - every trial falls back
    # to their registry default. log_swept_params logs this same set once per
    # stage-launch (recomputed independently there via resolve_effective_space,
    # not read back from here).
    fell_back = {
        key
        for key, entry in HP_REGISTRY.items()
        if key not in hp and kind in entry.fallback and _fallback_eligible(key, stage, kind)
    }
    for key in fell_back:
        hp[key] = HP_REGISTRY[key].fallback[kind]
    hp["model_name"] = family

    if not hierarchical:
        for key, entry in HP_REGISTRY.items():
            if kind in entry.corpus_force:
                value = entry.corpus_force[kind]
                if value is None:
                    hp.pop(key, None)
                else:
                    hp[key] = value

    # The static VRAM batch-size pre-clamp that used to live here (sh1-sh3,
    # min(sampled, effective_bs_cap(kind, max_seq_length, device))) is gone as of
    # 2026-09-13: it forced every seq_len=256 subword trial on the 6GB home card to
    # batch_size=8 with zero variance regardless of what the rest of that trial's
    # config could actually sustain, while learning_rate kept sampling independently
    # of whatever batch_size a trial ended up with - confounding "seq_len=256
    # underperforms" with "batch_size=8 forced, LR tuned for a much larger batch."
    # hp["batch_size"] is now left exactly as sampled; src/model/transformer_worker.py's
    # `_fit` already reactively halves batch_size on torch.cuda.OutOfMemoryError (up
    # to _MAX_OOM_HALVINGS times) and logs the post-halving value via
    # metrics["batch_size_effective"], so memory-fitness is discovered per-trial at
    # its real ceiling instead of guessed statically per (kind, seq_len) upfront.
    # The cap itself (effective_bs_cap) and its _vram_scale helper were removed with it.

    # ...and the fusion_mode unfold, which stands where the old
    # fusion_point=="post" -> cascade_mode="independent" collapse used to. Same
    # position in the ordering (after corpus_force, before --fixed_params) so an
    # explicit cascade_mode/fusion_point pin still wins, but a derivation rather
    # than a correction: no fusion_mode level unfolds to a combination
    # TransformerEncoderConfig.__post_init__ would reject. Runs after corpus_force
    # so the flat-corpus forced "independent" is unfolded too - that is the path
    # that keeps cascade_mode present, and fusion_point absent, on multi_lang.
    if "fusion_mode" in hp:
        # Unfold from the value that will actually be logged. --fixed_params is applied last
        # (hp.update(fixed_overrides) below), so a pinned fusion_mode replaces the drawn one
        # there - and the pair has to follow it, or the trial TRAINS the drawn conditioning
        # (the model config reads fusion_point/cascade_mode, never fusion_mode) while MLflow
        # says it ran the pinned level. Unpinned, this is exactly the old behaviour.
        # A flat corpus is excluded on purpose: its fusion_mode was forced to "independent"
        # above because "no conditioning" is what such a corpus architecturally IS, and a pin
        # cannot change that - so there the corpus force alone decides the pair, as before.
        mode = hp["fusion_mode"]
        if hierarchical:
            mode = fixed_overrides.get("fusion_mode", mode)
        derived = unfold_fusion_mode(mode, hierarchical=hierarchical)
        # A stage that opens a derived key as an axis in its own right owns its
        # draw - the unfold fills in, it does not overrule. Belt-and-braces beside
        # _fallback_eligible's stage confinement: today no stage both samples
        # cascade_mode and carries fusion_mode, and this keeps that true by
        # construction rather than by the two tables agreeing.
        for _k, _v in derived.items():
            if _k not in effective_space:
                hp[_k] = _v

    # --fixed_params/--drop_params: the ultimate per-trial override, applied
    # after every other rule (including corpus_force and the VRAM/fusion_point
    # corrections above) so an explicit override always wins. Parsed earlier
    # (see fixed_overrides above) so the layer_aggregation/n_layers joint draw
    # could see it coming; reused here rather than re-parsed (which would also
    # double the unknown-key warning).
    hp.update(fixed_overrides)

    # Must run AFTER fixed_overrides - see the docstring's ordering note.
    return normalize_layer_agg(hp)


def constrained_points(
    space: Dict[str, Any],
    stage: str,
    corpus: str,
    corpus_force: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], set[Tuple[str, ...]]]:
    """(sorted discrete axes, canon points) the sampler can actually emit at this stage.

    The full product of the discrete (list-spec) axes, pushed through the same rules
    sample_stage_hp applies after drawing: the sh1 layer_aggregation/n_layers collapse,
    the flat-corpus forcing, and the fusion_mode unfold (normally a no-op on the point
    tuple, since sh3 declares fusion_mode as its one conditioning axis; it matters when
    --sweep_params re-opens fusion_point or cascade_mode by hand). Points are tuples of
    canon_level strings, so a stored "3" matches a declared 3.

    Constrained (unreachable) points are excluded from coverage, because a design
    constraint such as fusion_mode's derived pair makes them impossible to sample.
    """
    discrete = {k: v for k, v in space.items() if isinstance(v, list)}
    if not discrete:
        return [], set()
    axes = sorted(discrete)

    def _constrain(hp: Dict[str, Any]) -> Dict[str, Any]:
        if stage == "sh1":
            normalize_layer_agg(hp)
        if corpus == "multi_lang" and corpus_force:
            for axis, forced in corpus_force.items():
                if axis in hp:
                    hp[axis] = forced
        if "fusion_mode" in hp:
            for k, v in unfold_fusion_mode(
                hp["fusion_mode"], hierarchical=CORPUS_SPECS[corpus].is_hierarchical
            ).items():
                if k in hp:
                    hp[k] = v
        elif hp.get("fusion_point") == "post":
            hp["cascade_mode"] = "independent"
        return hp

    points = {
        tuple(canon_level(hp[a]) for a in axes)
        for hp in (
            _constrain(dict(zip(axes, combo)))
            for combo in itertools.product(*(discrete[a] for a in axes))
        )
    }
    return axes, points


def _coerce_param(val: str) -> Any:
    # Accepts "none"/"null" case-insensitively - lets `--fixed_params
    # child_weight=None` (or `=none`) mean the real None the sampler uses,
    # not the string "None".
    if val.lower() in ("none", "null"):
        return None
    return coerce_scalar(val)


def _parse_cli_dict_params(pairs: Sequence[str]) -> Dict[str, Any]:
    """Parse ['KEY=VALUE', ...] into a typed dict. Bool/int/float are auto-coerced."""
    result: Dict[str, Any] = {}
    for pair in pairs:
        k, s, v = pair.partition("=")
        assert s, f"malformed --lr_sched_peak_for token (want KEY=VALUE): {pair!r}"
        result[k.strip()] = _coerce_param(v.strip())
    return result


def parse_clip_ranges(pairs: List[str], base_space: Dict[str, Any]) -> Dict[str, Any]:
    """Parse ['KEY=LO,HI', ...] into space-spec overrides for continuous params.

    Discrete list params are silently skipped: clipping bounds don't apply to them.
    The original sample kind (log_uniform / uniform) is preserved from base_space.
    """
    overrides: Dict[str, Any] = {}
    keys = [pair.split("=", 1)[0].strip() for pair in pairs]
    unknown = set(_verify_hp_registery(keys))
    for key in _verify_hp_registery([pair.split("=", 1)[0].strip() for pair in pairs]):
        log.warning("--clip_ranges: %r is not a known hp key — skipping", key)
        keys.remove(key)
    for pair in pairs:
        key, bounds = pair.split("=", 1)
        key = key.strip()
        if key in unknown:
            continue
        if key not in base_space or not isinstance(base_space[key], tuple):
            log.warning("--clip_ranges: %r is not a continuous param in this stage — skipping", key)
            continue
        lo_s, hi_s = bounds.split(",", 1)
        kind = base_space[key][0]
        overrides[key] = (kind, float(lo_s), float(hi_s))
    return overrides
