"""
The param contract built on the HPO search space: which params a trial or a parent run must
carry (`required_child_params`, `required_parent_params`, `tfidf_dropped_axis_defaults`),
which sample kind every stored param has (`param_kind_table`, `param_kind`), and which keys a
stage launch actually sweeps (`probe_swept_keys`, `log_swept_params`).

src/tracking/trial_frames.py, src/tracking/db_migrate_transforms.py and the missing-params
audits read the required-param tables from here; the transformer stages call the swept-key
probe once per stage launch. The space itself (stage_space, tfidf_stage_space, the sampler and
the CLI-override parsing) lives in src/hpo/hpo_search_space.py, which this module reads and
never the other way round.

torch is not imported here (src/tracking/trial_frames.py reaches this module through
required_child_params, see tests/src/test_no_heavy_imports.py); sklearn arrives through the
TF-IDF model tables of hpo_search_space and is accepted.
"""

from __future__ import annotations

import argparse
import functools
import logging
import random
from typing import Any, Callable, Dict, List, Optional

import polars as pl

from src.config.etl import CORPUS_SPECS
from src.config.model import FAMILY_KIND
from src.hpo.hpo_search_space import (
    _TFIDF_MODELS,
    _TFIDF_SAMPLED_STAGES,
    _TRANSFORMER_OPEN_HP_BY_STAGE_KIND,
    _fallback_eligible,
    resolve_effective_space,
    tfidf_stage_space,
)
from src.schema.hp_registry import (
    DERIVED_FROM_FUSION_MODE,
    EXCLUDED_FROM_EVALUATION,
    HP_REGISTRY,
    SEED_BOUND,
    excluded_for,
)
from utils.logging_setup import model_logger as log

# ---------------------------------------------------------------------------
# Required params, per (stage, model_family[, model_name]): schema knowledge built directly
# on hpo_search_space's stage_space/PRIOR_STAGE tables plus TFIDFModel.param_distributions.
# Public functions (required_child_params/required_parent_params) are the contract
# src/tracking/trial_frames.py uses to build a plain required_params table; db_migrate's
# transforms import the same functions.
#
# A trial's required set is the union of every hp key open at its own stage
# AND every prior stage it warm-starts from (PRIOR_STAGE chain) - a sh2 trial
# should still carry sh1's pooling/input/etc, not just sh2's newly-swept
# learning_rate/dropout/batch_size/max_seq_length, since sample_stage_hp seeds
# sh2's config from sh1's winner and logs the merged dict wholesale.
# Hierarchical-only keys (_C_PARAMS_HIERARCHICAL) are excluded on a flat
# (non-hierarchical) corpus, same rule _rename_child_params applies when
# writing.
# ---------------------------------------------------------------------------

# Params that are structurally inapplicable on a non-hierarchical corpus
# (today, only multi_lang - CorpusSpec.is_hierarchical False) and must be
# dropped there rather than carry a stored value that never had any
# architectural effect (corpus_force=None for both in HP_REGISTRY). model__cascade_mode
# is deliberately NOT in this list: a flat corpus forces it to the real value
# "independent" (corpus_force="independent", not None) rather than omitting
# it, so it's genuinely meaningful history, not inert.
_C_PARAMS_HIERARCHICAL = ["model__cascade_weight", "model__fusion_point"]

# model_name -> the stored param keys TFIDFModel.param_distributions declares
# for it (base tfidf__* keys shared by every model, plus that one model's own
# classifier key - clf__estimator__C for svm, clf__C for the two logreg
# variants, clf__alpha for cnb). Same key set at every tf-stage (tf2/tf3 just
# narrow the ranges, per tfidf_model.py's _base_tfidf_grid_narrow /
# param_grid_narrow - they never add or drop a key), so no per-stage table is
# needed the way the transformer side needs one.
_TFIDF_REQUIRED_PARAMS: dict[str, frozenset[str]] = {
    name: frozenset(m.param_distributions) for name, m in _TFIDF_MODELS.items()
}


# Scalar vectorizer axes a sweep can drop (--drop_params): the pipeline then runs at its
# own default for them, which is what a dropped-axis trial's record must carry (see
# tfidf_dropped_axis_defaults). ngram_range is left out: its stored spelling is a tuple
# repr no logger of a sampled value has to match here.
_TFIDF_DROPPABLE_AXES = (
    "tfidf__max_df",
    "tfidf__max_features",
    "tfidf__sublinear_tf",
    "tfidf__min_df",
)


def tfidf_dropped_axis_defaults() -> dict[str, dict[str, str]]:
    """{model_name: {axis: stored-form default}} for every droppable vectorizer axis,
    read from each model's built pipeline (so ComplementNB's pinned sublinear_tf=False
    is honoured). Shared by the live logger (hpo_stage_tfidf) and db_migrate's backfill
    so the two cannot disagree about what "the default" was."""
    return {name: m.pipeline_defaults(_TFIDF_DROPPABLE_AXES) for name, m in _TFIDF_MODELS.items()}


# Parent-run (not trial) required params - split by architecture: every
# transformer parent logs only sample_abs (src/hpo/hpo_stage_transformer.py's
# _make_parent_run); tfidf parents log the fuller set via tfidf_hpo.py's own
# per-stage params. lang_filter stays excluded - it is legitimately optional,
# nulled to "all" rather than required by _rename_parent_params itself.
#
# n_trials is the search's iteration count and cv_splits its CV fold count
# (db_migrate._P_PARAMS_RENAMING maps the older n_iter/n_splits spellings).
#
# val_prc is not a parent param: it never affected fold size (the splitter
# is StratifiedKFold, whose folds are 1/cv_splits), and
# db_migrate._drop_tfidf_val_prc deletes it from history.
#
# sample_abs is REQUIRED for tfidf: sample_prc plus dist__* do not fully
# capture what was sampled, since a fraction has an unstated denominator, and
# every consumer that reads the absolute count off TrialFrames.runs.sample_abs
# (the EDA sample_abs coverage view among them) would otherwise see null for a
# tfidf run and drop it from any sample-size-controlled comparison.
#
# tf3 trains on the full split, not a sample - TF3Stage.run()'s kwargs never
# include sample_frac/sample_abs at all (tfidf_hpo.py's tf3 dispatch branch
# has no such arg), so requiring it there would flag every tf3 parent as
# "missing" something it was structurally never supposed to log.
_P_REQUIRED_PARAMS_TRANSFORMER = frozenset({"sample_abs"})
# sh4/uh4 are evaluation stages (hpo_stage_transformer: "evaluation, no sampling"):
# they retrain/score a selected configuration, so there is no subsample to record, and
# requiring sample_abs there would flag every finished sh4 parent as "missing" a value it
# was never meant to log.
_P_NO_SAMPLE_STAGES = frozenset({"sh4", "uh4"})
# uh2/uh3 parents carry model_family "{family}-ensemble" (hpo_stage_transformer's
# _run_ensemble_trials): the combiner trains on cached specialist embeddings, not on a
# raw-text sample, so _make_parent_run deliberately logs no sample_abs for them.
_ENSEMBLE_FAMILY_SUFFIX = "-ensemble"
_P_REQUIRED_PARAMS_TFIDF = frozenset({"n_trials", "cv_splits", "seed", "sample_prc", "sample_abs"})
_P_REQUIRED_PARAMS_TFIDF_TF3 = frozenset({"n_trials", "cv_splits", "seed"})


def required_child_params(
    stage: str, model_family: str, model_name: str, is_hierarchical: bool
) -> frozenset[str]:
    """The stored-form param keys a trial at (stage, model_family, model_name)
    should carry, given whether its corpus has a hierarchy edge."""
    if model_family == "tfidf":
        return _TFIDF_REQUIRED_PARAMS.get(model_name, frozenset())
    kind = FAMILY_KIND.get(model_family)
    if kind is None:
        return frozenset()
    canonical = _TRANSFORMER_OPEN_HP_BY_STAGE_KIND.get((stage, kind), frozenset())
    # fusion_point/cascade_mode are not OPEN anywhere on the sh* path - they
    # are unfold_fusion_mode's output - but every trial that carries fusion_mode
    # writes them, so they are still required. Without this the conformance audit
    # would not notice a trial that lost one, purely because the axis is not
    # sampled. (The flat-corpus subtraction below still removes
    # model__fusion_point there, which is correct: the unfold omits it.)
    if "fusion_mode" in canonical:
        canonical = canonical | DERIVED_FROM_FUSION_MODE
    stored = frozenset(HP_REGISTRY[k].stored_name for k in canonical)
    if is_hierarchical:
        return stored
    return stored - frozenset(_C_PARAMS_HIERARCHICAL)


def required_parent_params(model_family: str, stage: str) -> frozenset[str]:
    """Param keys a parent run of (model_family, stage) must carry to count as complete
    (the missing-params audits check these): none for the transformer no-sample stages,
    `<family>-ensemble` parents and the unsampled tfidf stages (tf4); the transformer set
    otherwise; for tfidf the sampled-stage set, which tf3 narrows by dropping the sample keys
    because it trains on the full split."""
    if model_family != "tfidf":
        if stage in _P_NO_SAMPLE_STAGES or model_family.endswith(_ENSEMBLE_FAMILY_SUFFIX):
            return frozenset()
        return _P_REQUIRED_PARAMS_TRANSFORMER
    # tf4 scores tf3's saved winners on test (see _TFIDF_SAMPLED_STAGES): no search, no
    # folds, no refit seed and no sample, so its eval parent owes none of these.
    if stage not in _TFIDF_SAMPLED_STAGES:
        return frozenset()
    return _P_REQUIRED_PARAMS_TFIDF_TF3 if stage == "tf3" else _P_REQUIRED_PARAMS_TFIDF


# ---------------------------------------------------------------------------
# Sample kind per stored param
# ---------------------------------------------------------------------------


def _spec_kind(spec: Any) -> str:
    """ "log_uniform"/"uniform" for a `(kind, lo, hi)` spec, "choice" for anything else."""
    if isinstance(spec, tuple) and len(spec) == 3 and isinstance(spec[0], str):
        return spec[0]
    return "choice"


@functools.lru_cache(maxsize=1)
def param_kind_table() -> Dict[str, str]:
    """Stored param name -> sample kind, read off HP_REGISTRY and every TF-IDF model's
    stage space. A key that is continuous at ANY sampled stage is reported continuous
    (e.g. tfidf__max_df: a five-level grid at tf1, log-uniform from tf2 on), since this
    table answers stage-agnostic questions (which columns to plot on a numeric axis);
    a caller that knows its stage passes that stage's own space to param_kind instead."""
    table: Dict[str, str] = {}

    def _note(name: str, spec: Any) -> None:
        if table.get(name, "choice") == "choice":
            table[name] = _spec_kind(spec)

    for entry in HP_REGISTRY.values():
        for spec in entry.space.values():
            _note(entry.stored_name, spec)
    for stage in sorted(_TFIDF_SAMPLED_STAGES):
        for model_name in _TFIDF_MODELS:
            for key, spec in tfidf_stage_space(stage, model_name).items():
                _note(key, spec)
    return table


def param_kind(
    param_name: str, series: Optional[pl.Series] = None, space: Optional[Dict[str, str]] = None
) -> str:
    """'log_uniform' | 'uniform' | 'choice' for a param name (`param_` prefix optional).

    Order: an injected `space` (name -> kind), then param_kind_table(), then a guess from
    the loaded values (strings are choices; a numeric column with >= 8 distinct values is
    treated as uniform) for a column no registry declares.
    """
    name = param_name[len("param_") :] if param_name.startswith("param_") else param_name
    if space is not None and name in space:
        return space[name]
    known = param_kind_table().get(name)
    if known is not None:
        return known
    if series is None:
        return "choice"
    if series.dtype in (pl.Utf8, pl.Categorical, pl.String):
        return "choice"
    return "uniform" if series.drop_nulls().n_unique() >= 8 else "choice"


# ---------------------------------------------------------------------------
# Swept keys per stage launch
# ---------------------------------------------------------------------------


def probe_swept_keys(
    sample_hp: Callable[[random.Random], Dict[str, Any]],
    seed: Optional[int] = None,
    n_draws: int = 32,
) -> List[str]:
    """Keys whose value actually differs between trials of this run.

    A key is "swept" if two trials can disagree on it, which is NOT the same
    as "present in the effective search space". Everything below overwrites a
    sampled draw *after* the fact, deterministically, and so silently un-sweeps
    an axis the space still lists: --fixed_params/--drop_params (the caller's
    hp.update(fixed_overrides)), the flat-corpus forcing/omission in
    sample_stage_hp, and normalize_layer_agg collapsing n_layers.

    The converse also happens, and callers must not read it as a second axis:
    unfold_fusion_mode WRITES fusion_point/cascade_mode from the drawn
    fusion_mode, so both move across draws and both show up here. They are
    reported as derived by log_swept_params (see DERIVED_FROM_FUSION_MODE)
    rather than counted as axes of their own. A single-point
    --clip_ranges narrowing does the same without any
    override at all.

    Rather than re-derive that list here: a second copy of the sampler's rules,
    free to drift from it: this draws n_draws throwaway configs through the
    very callable the trial loop will use and reports what moved. Callers log
    the result once per stage run.

    Its RNG is a private Random(seed): reproducible, and it never touches the
    run's own trial seeding. n_draws=32 makes a false "not swept" require 2**-31
    (the narrowest discrete grid in any stage space has two values; continuous
    log_uniform axes always move).
    """
    seen: Dict[str, set] = {}
    probe_rng = random.Random(seed)
    # Probing is inspection, not a run: sample_hp is sample_stage_hp itself
    # (or a thin wrapper around it), so any line the sampler logs per draw would
    # print n_draws times before the stage has trained anything. Floor
    # the level above WARNING rather than setting
    # it (a caller already running at ERROR+ must stay there); level 0 =
    # NOTSET, i.e. inherited from the parent. The real trial loop's own
    # per-trial calls to sample_stage_hp (outside this function) are
    # untouched - they keep logging normally.
    prev_level = log.level
    probe_floor = logging.ERROR
    log.setLevel(max(prev_level, probe_floor) if prev_level else probe_floor)
    try:
        for _ in range(n_draws):
            hp = sample_hp(random.Random(probe_rng.randrange(SEED_BOUND)))
            for key, val in hp.items():
                # repr, not the value: hp carries None and floats, and a set of
                # raw values would trip over unhashables and NaN != NaN.
                seen.setdefault(key, set()).add(repr(val))
    finally:
        log.setLevel(prev_level)
    return sorted(key for key, vals in seen.items() if len(vals) > 1)


def log_swept_params(
    stage: str,
    corpus: str,
    sample_hp: Callable[[random.Random], Dict[str, Any]],
    seed: Optional[int] = None,
    *,
    args: Optional[argparse.Namespace] = None,
    range_overrides: Optional[Dict[str, Any]] = None,
    base_config: Optional[Dict[str, Any]] = None,
    lr_sched: bool = False,
    lr_sched_peak: Optional[float] = None,
) -> List[str]:
    """The "Swept this stage" line, measured rather than declared (see
    probe_swept_keys). When `args`/`base_config` are both given (a package deal
    - the caller already has both in scope right where it builds its
    `_sample_hp` closure), also logs two more lines distinguishing why every
    OTHER real HP key isn't varying here: "Fixed" (inherited via `base_config`,
    just not open at this stage: the same `set(base_config) -
    set(effective_space)` sample_stage_hp itself computes) vs. "At registry
    default" (absent from both, never swept anywhere upstream at all, the
    same condition sample_stage_hp's own `fell_back` set uses to backfill
    `hp`). `effective_space`/`kind` are resolved HERE, internally, from
    `args`/`range_overrides`: the exact `resolve_effective_space(args,
    range_overrides)`/`args.kind` every caller already has in scope right
    before this call, so callers do not precompute and hand in their own copy.
    Which keys land in which bucket doesn't depend on the trial's RNG draw, so
    logging it once per stage-launch says the same thing n_trials times faster.

    Returns the swept key list so the caller can reuse it for the
    per-trial/best-summary lines (format_hp).

    Probing does not touch the GPU.

    `lr_sched`/`lr_sched_peak` surface whether the LR-schedule mechanism
    actually pins this stage's learning rate, and to what peak. `hp["learning_rate"]` (the value
    `sample_stage_hp` draws, and the only LR this function otherwise reports on)
    is NOT what a trial trains with once the schedule is on: the schedule's
    peak is a fixed per-(family[, head]) value already resolved once by the
    caller (see TrialContext.lr_sched_peak), not the trial's own sampled
    learning_rate. Without this, the "Swept this stage" line for sh3/uh1 could
    show learning_rate varying trial to trial while every trial actually
    trained at the same schedule-pinned peak: true but misleading. `lr_sched`/
    `lr_sched_peak` mirror exactly what the caller already resolved for the
    real per-trial `_fit`/`log_transformer_trial` call downstream, so this
    can't drift from what a trial actually does.
    """
    probed = probe_swept_keys(sample_hp, seed)
    # fusion_point/cascade_mode move across draws at any stage carrying
    # fusion_mode, but they are unfold_fusion_mode's OUTPUT, not axes - reporting
    # them as swept would claim sh3 explores three conditioning axes when it
    # explores one. Split them out rather than dropping them: a reader still needs
    # to see that they vary, just not that they were searched.
    derived = sorted(DERIVED_FROM_FUSION_MODE & set(probed)) if "fusion_mode" in probed else []
    swept = [k for k in probed if k not in derived]
    # cascade_mode/child_weight only affect a corpus with an actual hierarchy
    # edge (HierarchicalHead is never built otherwise, and
    # transformer_worker._build_family_config forces child_weight=None for
    # flat corpora) - flag them here so the log doesn't overstate how many of
    # the listed params actually shape a flat-corpus trial.
    inert = (
        sorted({"cascade_mode", "child_weight"} & set(swept))
        if not CORPUS_SPECS[corpus].levels
        else []
    )
    log.info(
        "[%s] Swept this stage: %s%s%s",
        stage,
        swept,
        f"  (derived from fusion_mode, not searched: {derived})" if derived else "",
        f"  (no effect on flat corpus {corpus!r}: {inert})" if inert else "",
    )
    if lr_sched:
        log.info(
            "[%s] LR schedule ON, peak=%.2e",
            stage,
            lr_sched_peak,
        )
    # The fourth bucket, and the only one that is a DECISION rather than a
    # structural fact: axes this codebase supports and this evaluation chose not
    # to explore. Stated every launch so a narrowing can never become invisible
    # simply by having happened a while ago - see EXCLUDED_FROM_EVALUATION.
    for key in excluded_for(stage, corpus):
        entry = EXCLUDED_FROM_EVALUATION[key]
        log.info(
            "[%s] Excluded from evaluation: %s; %s. Scope: %s. Re-enable: %s (%s)",
            stage,
            key,
            entry.reason,
            entry.scope,
            entry.reenable,
            entry.doc,
        )
    if base_config is not None and args is not None:
        effective_space = resolve_effective_space(args, range_overrides)
        kind = args.kind
        fixed = sorted(set(base_config) - set(effective_space))
        if fixed:
            log.info(
                "[%s] Fixed (not swept here by design): %s",
                stage,
                {k: base_config[k] for k in fixed},
            )
        # corpus_force runs after the fallback in sample_stage_hp, so on a flat
        # corpus a key it pops never reaches the trial with its registry default,
        # and a key it forces reaches the trial with the forced value instead.
        # Reporting the raw fallback for either names a value no trial in this
        # launch will ever see.
        hierarchical = CORPUS_SPECS[corpus].is_hierarchical
        at_default: Dict[str, Any] = {}
        for key, hp_entry in HP_REGISTRY.items():
            if key in base_config or key in effective_space:
                continue
            if not _fallback_eligible(key, stage, kind):
                continue
            if not hierarchical and kind in hp_entry.corpus_force:
                if hp_entry.corpus_force[kind] is None:
                    continue  # popped outright - absent, not "at a default"
                at_default[key] = hp_entry.corpus_force[kind]
            elif kind in hp_entry.fallback:
                at_default[key] = hp_entry.fallback[kind]
        if at_default:
            log.info(
                "[%s] At registry default (never swept upstream): %s",
                stage,
                dict(sorted(at_default.items())),
            )
    return swept
