"""src/hpo/hpo_config_selection.py: statistically-grounded config selection for HPO
stage-transitions.

Replaces `src/tracking/mlflow_logging.py`'s `load_best_stage_config` (a raw single-trial argmax:
`ORDER BY f1 DESC LIMIT 1`, no significance test) and the TF-IDF side's cross-pass
`prior_phase_candidates`/`build_distributions` IQR-of-top-K bounds narrowing (a different
heuristic, same underlying problem) for the seven stages that inherit or hand off a config:
tf2, tf3, sh2, sh3, uh1, uh2, uh3. Both mechanisms are read via `src.evaluation.hpo_report.Reporter`,
Tukey/Dunnett/conformal-vetted discrete winners (`config_winner`/`axis_levels`) and
WIDEN/CLIP/HOLD/FREEZE-resolved continuous ranges (`range_resolution`), instead of one lucky
trial's raw params or a hand-tuned `mean - k*std` narrowing constant.

Pools by default (`Reporter.build`, unpartitioned, unpinned): its own regression already
weights every trial by how much it actually reduces variance, the same way OLS/ANCOVA weights
unequal group sizes: a handful of expensive, low-noise trials and hundreds of cheap, noisier
ones are both already accounted for correctly. Only falls back to `Reporter.build_partitioned`
(a `base_key` confound), `Reporter(...).view(sample_abs=...)` (a `sample_abs` confound) or
`Reporter.in_region(...)` (a swept continuous covariate such as C or min_df: the near-optimal
region, `_resolve_region_fallback`) PER AXIS, when `Reporter.interactions()` finds a REAL
interaction that makes pooling wrong for that axis specifically, not merely less certain. See
`PoolingResolution`.

This module is the one place `Reporter`'s heavier deps (`crepes`, `sklearn.ensemble`,
statsmodels) get imported from the live training-launch path: kept out
of `src/tracking/mlflow_logging.py` (imported by every trial-logging call, including ones that never
need config selection) on purpose.

The periodic pruning and promotion of a stage's checkpoint pool, which reuses this module's
cell resolution, is `src/hpo/checkpoint_pool.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import numpy as np
import polars as pl

from src.config.etl import CORPUS_SPECS
from src.config.model import FAMILY_KIND
from src.evaluation.hpo_report import Reporter
from src.evaluation.hpo_report_build import _cont_spec
from src.evaluation.hpo_report_design import _MIN_REPS
from src.hpo.hpo_search_space import (
    _parse_cli_dict_params,
    stage_space,
    tfidf_stage_space,
)
from src.schema.cohort import FILTER, CohortPolicy
from src.schema.hp_registry import LR_SCHED_STAGES, PRIOR_STAGE, canon_level, is_log_scale
from src.schema.hpo_report import (
    InheritedStageConfig,
    PoolingResolution,
    ReportOptions,
    TfidfInheritedBounds,
    TrialFrames,
    skipped_stage_config,
)
from src.tracking.mlflow_db import get_pg_connection
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from src.tracking.trial_frames import load_trial_pair_raw
from utils.logging_setup import model_logger as log

_LAYER_AGG = "layer_aggregation"
_N_LAYERS = "n_layers"
_LAYER_SPEC = "layer_spec"

# Q5's verdicts a discrete winner must clear to count as genuinely settled, matching the same
# bar Reporter.report()'s own [Q5 levels] section reads as "the winner holds" (LevelVerdict,
# src/schema/hpo_report.py). Stored as plain strings, not the enum, since axis_levels()/
# range_resolution() already emit their verdict/action fields as enum .value strings.
_SETTLED_DISCRETE_VERDICTS = frozenset({"DECISIVE", "FLAT", "FIXED"})

# Equivalence margin (F1) for selection: the smallest difference worth acting on. 0.01 was the
# engine default for every family, but transformer replicate noise is 0.007-0.08 F1, so FLAT
# needed 11-950 trials per level and practically never fired (the 2026-10-14 evaluation of the
# selection engine). Differences the probes acted on were
# 0.045-0.065 and the oracle regret of a noisy argmax pick was ~0.002, so 0.02 separates what
# matters from what does not; TF-IDF replicate noise (0.003-0.008) supports the original 0.01.
SELECTION_MARGIN_TRANSFORMER = 0.02
SELECTION_MARGIN_TFIDF = 0.01
# Scheduler stages (sh3/uh1): selection reads only the trials that ran under the LR scheduler.
# Pooled with the legacy constant-LR trials (ADJUST), the learning-rate answer described the
# legacy regime (sh3 xlmr multi_lang: 153 legacy vs 36 scheduler trials).
_SCHEDULER_ONLY = CohortPolicy(FILTER, keep=(("lr_sched", "on"),), only=("lr_sched",), strict=True)


def selection_options(stage: str, base: Optional[ReportOptions] = None) -> ReportOptions:
    """The ReportOptions every selection-side Reporter build uses for `stage` (the stage whose
    trials are read): the family margin, a DECISIVE that requires the carried level to beat
    every alternative, an UNSTABLE that requires a tested flip, a settle rule on the CI of a
    mean, and the scheduler-only cohort for LR-scheduler stages. `base` carries any other
    knobs (n_boot, seed, ...) and is overridden only in these fields."""
    base = base or ReportOptions()
    return replace(
        base,
        margin=SELECTION_MARGIN_TFIDF if stage.startswith("tf") else SELECTION_MARGIN_TRANSFORMER,
        decisive_rule="winner_set",
        unstable_rule="tested",
        settle_rule="mean_ci",
        cohort=_SCHEDULER_ONLY if stage in LR_SCHED_STAGES else base.cohort,
    )


_RESOLVED_RANGE_ACTIONS = frozenset({"WIDEN", "CLIP", "HOLD", "FREEZE"})


# ─────────────────────────────────────────────────────────────────────────────
# small primitives
# ─────────────────────────────────────────────────────────────────────────────


def _recover_level(space_values: list, level: str) -> Any:
    """`axis_levels()`'s `level` column is a `canon_level()`-string built from the RAW STORED value
    (always text, MLflow stores every param as a string), recover the ORIGINAL typed value by
    matching against this axis's own declared choices, canonicalized the same way. Two real gaps,
    both confirmed against live data, not hypothetical:

    1. `canon_level(True) == "1"` (a native Python bool takes the numeric branch: `float(True)==1.0`)
       but `canon_level("True") == "True"` (the stored string takes the string branch: `float("True")`
       raises), never equal, so a boolean axis (`sublinear_tf`) could never round-trip; matching
       against `canon_level(str(v))` too closes that without depending on `canon_level`'s own branching.
    2. A discrete axis whose CURRENT declared grid doesn't cover a value some historical trial
       actually logged: the registry narrowed after those trials ran (`dropout`/`tfidf__max_df`
       both observed as near-continuous historical values against today's small grids). Silently
       returning the raw string here would hand a caller (`sample_stage_hp`'s `base_config`, or
       `resolve_distributions`) a string where training code expects a real float/bool. Falls back
       to coercing `level` itself to a plausible native type instead.
    """
    for v in space_values:
        if canon_level(v) == level or canon_level(str(v)) == level:
            return v
    if level in ("True", "False"):
        return level == "True"
    for coerce in (int, float):
        try:
            return coerce(level)
        except (TypeError, ValueError):
            continue
    return level


def _unfold_layer_spec(space: dict, level: str) -> dict[str, Any]:
    """ "concat_h@3" -> {"layer_aggregation": "concat_h", "n_layers": 3}; "last@1" the same way
    - the fold `src/evaluation/hpo_report_build.py`'s `_prepare` applies (`src/evaluation/hpo_report_build.py`), in
    reverse."""
    agg_str, n_str = level.rsplit("@", 1)
    agg = _recover_level(list(space.get(_LAYER_AGG, [])), agg_str)
    return {_LAYER_AGG: agg, _N_LAYERS: int(n_str)}


def _axis_kind(space: dict, axis: str) -> str:
    """ "log_uniform"/"uniform" for a continuous axis, read off its own declared spec: used to
    pick geometric vs. arithmetic midpoint for a FREEZE collapse, and to build a
    range_overrides/proposed_bounds tuple in the shape `sample_stage_hp`/`resolve_distributions`
    already expect."""
    spec = _cont_spec(space.get(axis))
    return spec[0] if spec else "uniform"


def _keeps_prior_range(resolved: _ResolvedCell, axis: str, row: dict, action: str) -> bool:
    """True, with `axis` recorded unresolved, when a non-FREEZE `range_resolution()` row proposes
    an empty range (lo >= hi). An empty range cannot be sampled (scipy's loguniform raises on it)
    and would kill every launch of the cell, so the caller keeps the prior phase's range instead.
    A HOLD row lands here routinely (the prior stage sampled the axis at one value), which is
    exactly what HOLD asks for, so it logs at INFO; any other action proposing an empty range is
    unexpected and logs a WARNING."""
    if action == "FREEZE" or row["proposed_lo"] < row["proposed_hi"]:
        return False
    resolved.unresolved_axes[axis] = (
        f"degenerate proposed range [{row['proposed_lo']}, {row['proposed_hi']}] "
        f"(range_action={action!r}); prior range kept"
    )
    if action == "HOLD":
        log.info("[unresolved] %s: %s.", axis, resolved.unresolved_axes[axis])
    else:
        log.warning("[unresolved] %s: %s.", axis, resolved.unresolved_axes[axis])
    return True


def _midpoint(kind: str, lo: float, hi: float) -> float:
    """A FREEZE verdict means the axis has no detectable effect across the range that WAS
    explored (src/evaluation/hpo_report_ranges.py's `_range_action`), so any point in [lo, hi] is equally
    defensible; the modeling-scale midpoint (geometric mean for a log-scale axis, arithmetic
    otherwise) is a reasonable one, not a claim of precision the data doesn't support."""
    return math.sqrt(lo * hi) if is_log_scale(kind) else (lo + hi) / 2.0


def _observed_sample_abs(rep: Reporter) -> list[float]:
    """Distinct `sample_abs` values this cell's trials actually span, read via the public
    `confounds()` audit rather than reaching into Reporter's private `_prep`: capped at 8 by
    `confounds()` itself, which every real sample_abs ladder in this codebase (2-3 sizes) is
    well under."""
    conf = rep.confounds()
    if conf.is_empty():
        return []
    row = conf.filter(pl.col("column") == "sample_abs")
    if row.is_empty():
        return []
    return sorted(float(v) for v in row["values"][0])


def _winner_summary(axis_levels: pl.DataFrame) -> str:
    if axis_levels.is_empty():
        return "(no data)"
    winners = axis_levels.filter(pl.col("is_winner"))
    return ", ".join(f"{r['axis']}={r['level']}" for r in winners.iter_rows(named=True))


def _load_frames(exp_name: str, prior_stage: str, corpus: str, source: Any = None) -> TrialFrames:
    """`source` is anything load_trial_pair_raw accepts (a connection factory or a
    TrialTables mirror); None means the live DB."""
    return load_trial_pair_raw(
        source if source is not None else get_pg_connection,
        exp_name,
        {"stage": prior_stage, "corpus": corpus},
    )


# ─────────────────────────────────────────────────────────────────────────────
# public result shapes - PoolingResolution/InheritedStageConfig/skipped_stage_config/
# TfidfInheritedBounds now live in src/schema/hpo_report.py (imported above), not here: they are
# resolved-config records a caller can want without importing this (Reporter-importing) module.
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# shared core - build the Reporter, resolve pooling safety, resolve discrete winners
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _ResolvedCell:
    """_resolve_cell's result for one (stage, corpus, model_name[, head]) cell: the Reporter
    it read, the per-axis winners (`discrete_values`), the continuous axes whose ranges come
    from `continuous_view`, axes left unresolved with the reason, and `empty` when the cell
    yields no usable discrete or continuous axis. Read by resolve_stage_config (into an
    InheritedStageConfig), resolve_tfidf_overrides and checkpoint_pool.promote_checkpoint_pool."""

    rep: Reporter
    pooling: PoolingResolution
    discrete_values: dict[str, Any]  # axis (or layer_spec's two unfolded keys) -> typed value
    continuous_axes: list[
        str
    ]  # cached off rep.range_resolution() - real bootstrap work, don't recompute
    continuous_view: Reporter  # what range_resolution() should actually read bounds from
    unresolved_axes: dict[str, str]  # axis -> why
    empty: bool
    # Report-only, never gating (like the runtime confounds below): how many configs the
    # winner could not be separated from, and how many heads prefer a different config than
    # the pooled winner. Both are findings a caller should see, not reasons to refuse a
    # resolution - see _log_config_winner_tie / _log_head_disagreement.
    tied_set_size: int = 1
    n_head_disagree: int = 0


def _resolve_partition_fallback(
    frames: TrialFrames,
    prior_stage: str,
    corpus: str,
    model_name: str,
    head: Optional[str],
    options: Optional[ReportOptions],
) -> tuple[Reporter, str]:
    """Every base_key partition gets evaluated and logged, not just the pick: a `base_key`
    confound means genuinely different inherited configs, which can't be blended the way
    sample_abs sizes can; the partition with the most reachable-point coverage
    (`Reporter.coverage().n_visited`, the cleanest public proxy for "most evidence" without
    reaching into Reporter internals) is chosen."""
    parts = Reporter.build_partitioned(
        frames, prior_stage, corpus, model_name, head=head, options=options
    )
    if len(parts) <= 1:
        bk, rp = next(iter(parts.items()))
        return rp, bk
    ranked = sorted(parts.items(), key=lambda kv: kv[1].coverage().n_visited, reverse=True)
    for bk, rp in ranked:
        log.info(
            "[pooling] base_key=%r: n_visited=%d, winners: %s",
            bk,
            rp.coverage().n_visited,
            _winner_summary(rp.axis_levels()),
        )
    chosen_bk, chosen_rp = ranked[0]
    log.info("[pooling] chosen partition (most coverage): base_key=%r", chosen_bk)
    return chosen_rp, chosen_bk


def _log_sample_abs_breakdown(rep: Reporter) -> list[float]:
    """Every observed sample_abs size's own winner gets evaluated and logged, once per cell,
    divergence across sizes is itself the finding, not noise to hide: regardless of whether any
    axis's interaction test actually flags sample_abs. Previously this only ran as a side effect
    of _resolve_sample_abs_fallback() being called for some other axis that tripped the
    interaction test, so a cell where no axis showed a detected interaction printed no breakdown
    at all, even though the sizes could still have disagreed under the hood."""
    sizes = _observed_sample_abs(rep)
    if len(sizes) <= 1:
        return sizes
    for sz in sizes:
        log.info(
            "[pooling] sample_abs=%g: winners: %s",
            sz,
            _winner_summary(rep.view(sample_abs=sz).axis_levels()),
        )
    return sizes


def _resolve_sample_abs_fallback(rep: Reporter) -> tuple[Reporter, float]:
    """Resolve from the largest observed sample_abs, since a trial run at a larger sample_abs is
    intrinsically less noisy and this codebase already uses smaller sizes deliberately as a
    cheaper, lower-fidelity proxy (sh1's sample_n=6000 vs. the default 2000), not as an
    interchangeable replicate. The per-size breakdown itself is logged once per cell by
    _log_sample_abs_breakdown(), not here, so this can be called per-axis without duplicating it."""
    sizes = _observed_sample_abs(rep)
    if len(sizes) <= 1:
        return rep, (sizes[0] if sizes else float("nan"))
    largest = max(sizes)
    log.info("[pooling] resolving from the largest available size, sample_abs=%g.", largest)
    return rep.view(sample_abs=largest), largest


# Inside the near-optimal region a covariate with at most this many distinct values is checked
# value by value (tf `min_df` after tf1 narrowed it to 1-3); a longer one in quantile bins.
_REGION_MAX_DISTINCT = 4
_REGION_N_BINS = 3


def _region_bins(view: Reporter, covariate: str) -> list[tuple[float, float]]:
    """The sub-windows (modelling scale) the in-region winner check reads `covariate` in: each
    distinct value when there are few, otherwise `_REGION_N_BINS` quantile bins."""
    x = view.prepared.dm[f"cov__{covariate}"].to_numpy()
    values = np.unique(x)
    if len(values) <= _REGION_MAX_DISTINCT:
        return [(float(v), float(v)) for v in values]
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, _REGION_N_BINS + 1)))
    return [(float(edges[i]), float(edges[i + 1])) for i in range(len(edges) - 1)]


def _resolve_region_fallback(
    rep: Reporter, axis: str, covariates: list[str]
) -> tuple[Reporter | None, str, str | None]:
    """Condition a discrete axis that interacts with continuous covariate(s) on their
    near-optimal region, the counterpart of the sample_abs slice for a covariate a stage sweeps.

    Two steps. (1) Restrict the cell to the trials whose interacting covariates lie in the hull
    of the top quarter of trials (`Reporter.near_optimal_region`), where the next stage's good
    configurations sit; the axis verdict and winner are read there. (2) Check that the winner
    holds across that region: in every sub-window of every interacting covariate (each value of
    a short integer axis such as `min_df`, otherwise quantile bins), the carried level must
    trail that sub-window's own winner by less than the selection margin, judged on levels with
    at least `_MIN_REPS` trials. An interaction too small to change the preferred level by the
    margin anywhere in the region is not worth acting on, which is what the margin means; at
    TF-IDF's replicate noise (sd .001-.008) the interaction test flags far smaller effects than
    that. A larger in-region loss leaves the axis unresolved.

    Returns (view or None, label for `fallback_used`, reason the axis stays unresolved or None).
    """
    bounds: dict[str, tuple[float, float]] = {}
    for cov in covariates:
        region = rep.near_optimal_region(cov)
        if region is None:
            return (
                None,
                "pooled (no near-optimal region)",
                (
                    f"interacts with continuous covariate {cov!r}, which has too few draws to "
                    "define a near-optimal region; using the pooled estimate anyway"
                ),
            )
        bounds[cov] = region
    label = "region:" + ",".join(
        f"{c}=[{rep.descale(c, lo):.3g},{rep.descale(c, hi):.3g}]" for c, (lo, hi) in bounds.items()
    )
    view = rep.in_region(bounds)
    levels = view.axis_levels().filter(pl.col("axis") == axis) if view.prepared.n else None
    winner = levels.filter(pl.col("is_winner")) if levels is not None else None
    if winner is None or winner.is_empty():
        return (
            None,
            label,
            (
                f"interacts with continuous covariate(s) {covariates}; no winner inside their "
                f"near-optimal region ({label[len('region:'):]}); using the pooled estimate anyway"
            ),
        )
    carried = winner["level"][0]
    margin = rep.options.margin
    worst, where = 0.0, ""
    for cov in covariates:
        for lo, hi in _region_bins(view, cov):
            sub = view.in_region({cov: (lo, hi)})
            if sub.prepared.n == 0:
                continue
            sl = sub.axis_levels().filter(
                (pl.col("axis") == axis) & (pl.col("n_reps") >= _MIN_REPS)
            )
            own = sl.filter(pl.col("level") == carried)
            if own.is_empty() or sl.height < 2:
                continue
            loss = float(sl["ls_mean"].max()) - float(own["ls_mean"][0])
            if loss > worst:
                best = sl.sort("ls_mean", descending=True)["level"][0]
                span = (
                    f"{rep.descale(cov, lo):.3g}"
                    if lo == hi
                    else f"[{rep.descale(cov, lo):.3g},{rep.descale(cov, hi):.3g}]"
                )
                worst, where = loss, f"{cov}={span}: {best!r} leads by {loss:.3f}"
    if worst >= margin:
        return (
            None,
            label,
            (
                f"interacts with continuous covariate(s) {covariates} and the winner {carried!r} "
                f"does not hold inside their near-optimal region ({label[len('region:'):]}): at "
                f"{where} (margin {margin:g}); using the pooled estimate anyway"
            ),
        )
    return view, f"{label} (largest in-region loss {worst:.3f})", None


def _log_config_winner_tie(rep: Reporter) -> int:
    """Report a whole-config tie as a finding, and return the tied set size (1 = no tie).

    `Reporter.config_winner()` marks `tied` when the winner set is adequately powered and
    inside the margin but has more than one member: the evidence says those configs are
    practically indistinguishable. Previously that arrived here only as
    `winner_set_size > 1` inside a "not settled" reason string, which reads as "we failed
    to decide" when it actually means "there is nothing left to decide". The per-axis side
    has said this properly for a while (a FLAT verdict is in _SETTLED_DISCRETE_VERDICTS);
    this is its whole-config counterpart.

    Reporting only: the carried config stays the argmax. Picking a different member (the
    cheapest, say) would need a cost model this module does not have, and would silently
    carry forward something the ranking did not choose.
    """
    cw = rep.config_winner()
    if not cw.tied:
        return max(cw.winner_set_size, 1)
    members = cw.winner_set.split("|")
    log.info(
        "[tied] config winner set of %d — practically indistinguishable; "
        "carrying the argmax %r as representative: %s",
        cw.winner_set_size,
        members[0],
        " ~ ".join(members),
    )
    return cw.winner_set_size


def _log_head_disagreement(
    frames: TrialFrames,
    prior_stage: str,
    corpus: str,
    model_name: str,
    options: Optional[ReportOptions],
) -> int:
    """Report which heads the pooled winner does NOT win, hardest head first. Returns the
    number of disagreeing heads.

    The pooled winner is a single config for a single shared encoder, so it is an average
    over heads of very different difficulty. Nothing stops an easy head from outvoting a
    hard one, and until now nothing said so either.

    Difficulty is read off `CorpusSpec.head_classes`: the corpus's own
    {head: num_classes} map, rather than a hardcoded list of "hard" head names, which
    would be wrong: on multi_lang the hard head is `queue` (10 classes) and the easy one is
    `priority` (3), the opposite of linux_bugs' ordering where `flattened` (83) and `l2`
    (73) dominate `priority` (5). Class count is a proxy, not a measurement, so the count
    is printed alongside each head and the ordering is left to speak for itself.

    Reporting only, deliberately: selection stays pooled because Reporter's regression
    already weights each trial by how much it actually reduces variance. Switching to a
    max-min-over-heads objective would change what "winner" means at every stage edge and
    needs its own significance treatment, not a quiet substitution here.
    """
    try:
        agree = Reporter.head_config_agreement(
            frames, prior_stage, corpus, model_name, options=options
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # Never let a reporting extra break a resolution that would otherwise succeed.
        log.info("[head-disagreement] skipped: %s: %s", type(exc).__name__, exc)
        return 0
    if agree.is_empty():
        return 0
    sizes = CORPUS_SPECS[corpus].head_classes
    rows = sorted(agree.iter_rows(named=True), key=lambda r: sizes.get(r["head"], 0), reverse=True)
    n_disagree = sum(1 for r in rows if not r["agree"])
    log.info(
        "[head-disagreement] %d/%d heads prefer a different config than the pooled winner "
        "%r (hardest head first, by CorpusSpec.head_classes):",
        n_disagree,
        len(rows),
        rows[0]["global_best_point_id"],
    )
    for r in rows:
        n_cls = sizes.get(r["head"], 0)
        if r["agree"]:
            log.info("[head-disagreement]   %s (%d classes): agrees", r["head"], n_cls)
        else:
            log.info(
                "[head-disagreement]   %s (%d classes): prefers %r by %+.4f F1",
                r["head"],
                n_cls,
                r["head_best_point_id"],
                r["delta"],
            )
    return n_disagree


def _resolve_cell(
    frames: TrialFrames,
    prior_stage: str,
    corpus: str,
    model_name: str,
    prior_space: dict,
    head: Optional[str],
    options: Optional[ReportOptions],
) -> _ResolvedCell:
    # An explicit `options` (tests, notebooks) is honoured as given; the selection default is
    # selection_options(), shared with promote_checkpoint_pool.
    options = options if options is not None else selection_options(prior_stage)
    rep = Reporter.build(frames, prior_stage, corpus, model_name, head=head, options=options)
    discrete_axes = sorted(rep.axis_levels()["axis"].unique().to_list())
    continuous_axes = sorted(rep.range_resolution()["axis"].unique().to_list())
    if not discrete_axes and not continuous_axes:
        log.info("[pooling] no trial data for this cell.")
        return _ResolvedCell(
            rep=rep,
            pooling=PoolingResolution(),
            discrete_values={},
            continuous_axes=[],
            continuous_view=rep,
            unresolved_axes={},
            empty=True,
        )

    _log_sample_abs_breakdown(rep)

    inter = rep.interactions()
    tested_against = (
        sorted(inter.filter(pl.col("partner_kind") != "axis")["axis_b"].unique().to_list())
        if not inter.is_empty()
        else []
    )

    flagged: dict[str, list[str]] = {}
    fallback_used: dict[str, str] = {}
    per_axis_view: dict[str, Reporter] = {}
    unresolved_axes: dict[str, str] = {}

    for axis in discrete_axes:
        hits = (
            inter.filter(
                (pl.col("axis_a") == axis)
                & pl.col("interacts")
                & pl.col("partner_kind").is_in(["base", "covariate"])
            )
            if not inter.is_empty()
            else inter
        )
        if hits.is_empty():
            fallback_used[axis] = "pooled"
            continue
        rows = list(hits.iter_rows(named=True))
        flagged[axis] = [r["axis_b"] for r in rows]
        base_hit = next((r for r in rows if r["partner_kind"] == "base"), None)
        sample_abs_hit = next(
            (r for r in rows if r["partner_kind"] == "covariate" and r["axis_b"] == "sample_abs"),
            None,
        )
        other_covs = [
            r["axis_b"]
            for r in rows
            if r["partner_kind"] == "covariate" and r["axis_b"] != "sample_abs"
        ]
        if base_hit is not None:
            view, bk = _resolve_partition_fallback(
                frames, prior_stage, corpus, model_name, head, options
            )
            per_axis_view[axis] = view
            fallback_used[axis] = f"partitioned:{bk}"
        elif sample_abs_hit is not None:
            view, sa = _resolve_sample_abs_fallback(rep)
            per_axis_view[axis] = view
            fallback_used[axis] = f"sliced:sample_abs={sa:g}"
        if base_hit is None and other_covs:
            # a swept covariate (C, min_df, learning_rate, ...): condition on its near-optimal
            # region, inside the sample_abs slice when there is one
            region_view, label, reason = _resolve_region_fallback(
                per_axis_view.get(axis, rep), axis, other_covs
            )
            prefix = f"{fallback_used[axis]}+" if axis in fallback_used else ""
            fallback_used[axis] = prefix + label
            if region_view is not None:
                per_axis_view[axis] = region_view
                log.info("[pooling] %s <- %s: conditioned on %s.", axis, other_covs, label)
            else:
                assert reason is not None
                unresolved_axes[axis] = reason
                log.warning("[caution] %s %s.", axis, reason)

    discrete_values: dict[str, Any] = {}
    for axis in discrete_axes:
        view = per_axis_view.get(axis, rep)
        al = view.axis_levels().filter(pl.col("axis") == axis)
        if al.is_empty():
            unresolved_axes[axis] = "no axis_levels() data in the resolved view"
            log.info("[unresolved] %s: %s.", axis, unresolved_axes[axis])
            continue
        win = al.filter(pl.col("is_winner"))
        if win.is_empty():
            unresolved_axes[axis] = "axis_levels() returned no is_winner row"
            log.info("[unresolved] %s: %s.", axis, unresolved_axes[axis])
            continue
        row = win.row(0, named=True)
        if axis == _LAYER_SPEC:
            discrete_values.update(_unfold_layer_spec(prior_space, row["level"]))
        else:
            discrete_values[axis] = _recover_level(list(prior_space.get(axis, [])), row["level"])
        # This is the single biggest source of settled=False in practice - DECISIVE/FLAT is a
        # real bar (significant AND adequately powered, or equivalence asserted inside the
        # margin), and UNDERSWEPT/INSUFFICIENT/UNSTABLE are common, honest outcomes for a sweep
        # that hasn't accumulated enough trials/replicates yet, not a bug. Logged explicitly
        # (unlike previously) since it fired silently even on cells with no caution/confound at
        # all - a caller reading only [caution]/[confound] lines had no way to tell why those
        # cells were still unsettled.
        if row["axis_verdict"] not in _SETTLED_DISCRETE_VERDICTS:
            unresolved_axes[axis] = (
                f"axis_verdict={row['axis_verdict']} (winner={row['level']!r}) — "
                "needs DECISIVE or FLAT to settle"
            )
            log.info("[unresolved] %s: %s.", axis, unresolved_axes[axis])

    # Continuous axes: range_resolution() has no adjustment mechanism (it reads raw F1 off
    # whichever trials are in view, unlike axis_levels()'s covariate/block-adjusted y_adj), so,
    # unlike discrete axes above - it always prefers the safer view when one is available rather
    # than gating on a per-axis interaction test this module doesn't run for continuous axes.
    continuous_view = rep
    partition_choice = next(
        (v for v in fallback_used.values() if v.startswith("partitioned:")), None
    )
    if partition_choice is not None:
        bk = partition_choice.split(":", 1)[1]
        parts = Reporter.build_partitioned(
            frames, prior_stage, corpus, model_name, head=head, options=options
        )
        continuous_view = parts.get(bk, rep)
    else:
        sizes = _observed_sample_abs(rep)
        if len(sizes) > 1:
            largest = max(sizes)
            continuous_view = rep.view(sample_abs=largest)
            log.info(
                "[range] sample_abs varies (%s) — resolving continuous axes at the largest, "
                "sample_abs=%g.",
                sizes,
                largest,
            )

    conf = rep.confounds()
    hot_runtime = (
        conf.filter((pl.col("kind") == "runtime") & (~pl.col("homogeneous")))
        if not conf.is_empty()
        else conf
    )
    for r in hot_runtime.iter_rows(named=True):
        log.info(
            "[confound] %s varies (%d values) and is not adjusted for by this resolution — "
            "reported, not corrected.",
            r["column"],
            r["n_distinct"],
        )
    # Deliberately NOT folded into unresolved_axes/settled: run conditions (precision, tf32, LR
    # scheduler, early stopping - src/schema/cohort.py) are adjusted for by the Reporter as
    # blocks (kind="regime", handling "adjust") and a `kind="runtime"` row now only reports the
    # learning rate a scheduler made inert. Neither gates settledness. This project also
    # deliberately routes different families/stages to different GPU hardware (1660 Ti vs
    # Colab), so precision/tf32 vary essentially always by design - gating settledness on them
    # would make settled=True nearly unreachable for reasons that have nothing to do with
    # whether the actual hyperparameter evidence is any good. Confirmed against a real run:
    # this was previously the dominant reason settled=False fired on every single resolution
    # regardless of how clean the underlying axis/range evidence was.

    tied_set_size = _log_config_winner_tie(rep)
    # Only for the pooled/global resolution: a per-head cell (uh1) has one head by
    # construction, so there is nothing for it to disagree with.
    n_head_disagree = (
        _log_head_disagreement(frames, prior_stage, corpus, model_name, options)
        if head is None
        else 0
    )

    return _ResolvedCell(
        rep=rep,
        pooling=PoolingResolution(
            tested_against=tested_against, flagged=flagged, fallback_used=fallback_used
        ),
        discrete_values=discrete_values,
        continuous_axes=continuous_axes,
        continuous_view=continuous_view,
        unresolved_axes=unresolved_axes,
        empty=False,
        tied_set_size=tied_set_size,
        n_head_disagree=n_head_disagree,
    )


def _provenance(
    prior_stage: str, resolved: _ResolvedCell, settled: bool
) -> tuple[dict, dict, dict]:
    reason = (
        "no trial data for this cell"
        if resolved.empty
        else (
            "pooled cleanly, no interaction flagged"
            if not resolved.pooling.flagged
            else f"fallback needed for: {sorted(resolved.pooling.flagged)}"
        )
    )
    tags = {
        "inherited_config_settled": str(settled).lower(),
        # Tags, not metrics: both are facts about how this config was chosen, and a
        # reader filtering runs by "was the winner actually unique" or "did the heads
        # agree" wants them queryable next to inherited_config_settled.
        "winner_tied_set_size": str(resolved.tied_set_size),
        "inherited_config_head_disagreement": str(resolved.n_head_disagree),
    }
    params = {
        "inherited_config_prior_stage": prior_stage,
        "inherited_config_reason": reason,
        "inherited_config_pooling": resolved.pooling.render(),
    }
    metrics = {"inherited_config_n_flagged": float(len(resolved.pooling.flagged))}
    return tags, params, metrics


# ─────────────────────────────────────────────────────────────────────────────
# public entry points
# ─────────────────────────────────────────────────────────────────────────────


def resolve_stage_config(
    corpus: str,
    family: str,
    prior_stage: str,
    next_stage: str,
    *,
    head: Optional[str] = None,
    options: Optional[ReportOptions] = None,
    source: Any = None,
) -> InheritedStageConfig:
    """Statistically-resolved `base_config`/`range_overrides` for `next_stage`, read from
    `prior_stage`'s trial history: replaces `src/tracking/mlflow_logging.py`'s `load_best_stage_config`
    at every PRIOR_STAGE edge (sh2<-sh1, sh3<-sh2, uh1<-sh2 per head, uh3<-uh2). An unsettled
    result is not an error: it still carries a best-effort `base_config`/`range_overrides`, just
    with `settled=False` and `unresolved_axes`/`tags`/`params` explaining why, matching this
    project's proceed-but-flag-loudly convention rather than blocking the pipeline. Every finding
    is also logged directly at the point it's discovered (see `_resolve_cell`).

    Callers go through `resolve_sweep_config` instead of calling this directly: it applies the
    fully-fixed fast path (skip this entirely when --fixed_params already covers every axis
    `prior_stage` would resolve) before ever reaching here.

    `source` reads the prior stage's trials from somewhere other than the live DB (a
    TrialTables mirror, for a notebook exported to the browser); the training pipeline
    leaves it None."""
    kind = FAMILY_KIND[family]
    exp_name = EXPERIMENT_BY_FAMILY[family]
    prior_space = stage_space(prior_stage, kind)
    next_space = stage_space(next_stage, kind)

    frames = _load_frames(exp_name, prior_stage, corpus, source)
    resolved = _resolve_cell(frames, prior_stage, corpus, family, prior_space, head, options)

    base_config: dict[str, Any] = dict(resolved.discrete_values)
    range_overrides: dict[str, Any] = {}

    if not resolved.empty:
        for axis in resolved.continuous_axes:
            rr = resolved.continuous_view.range_resolution().filter(pl.col("axis") == axis)
            if rr.is_empty():
                resolved.unresolved_axes[axis] = "no range_resolution() row in the resolved view"
                log.info("[unresolved] %s: %s.", axis, resolved.unresolved_axes[axis])
                continue
            row = rr.row(0, named=True)
            action = row["range_action"]
            axis_kind = _axis_kind(prior_space, axis)
            reopened = axis in next_space and _cont_spec(next_space[axis]) is not None
            if action == "FREEZE" or not reopened:
                base_config[axis] = _midpoint(axis_kind, row["proposed_lo"], row["proposed_hi"])
            elif _keeps_prior_range(resolved, axis, row, action):
                continue
            else:
                range_overrides[axis] = (axis_kind, row["proposed_lo"], row["proposed_hi"])
            if action not in _RESOLVED_RANGE_ACTIONS or row.get("reason"):
                resolved.unresolved_axes[axis] = f"range_action={action!r}" + (
                    f" ({row['reason']})" if row.get("reason") else ""
                )
                log.info("[unresolved] %s: %s.", axis, resolved.unresolved_axes[axis])

    settled = not resolved.empty and not resolved.unresolved_axes
    tags, params, metrics = _provenance(prior_stage, resolved, settled)
    head_suffix = "/" + head if head else ""
    log.info(
        "[resolve_stage_config] %s->%s %s/%s%s: settled=%s base_config=%s range_overrides=%s",
        prior_stage,
        next_stage,
        corpus,
        family,
        head_suffix,
        settled,
        base_config,
        range_overrides,
    )

    return InheritedStageConfig(
        base_config=base_config,
        range_overrides=range_overrides,
        settled=settled,
        pooling=resolved.pooling,
        tags=tags,
        params=params,
        metrics=metrics,
        unresolved_axes=resolved.unresolved_axes,
    )


def resolve_sweep_config(
    corpus: str,
    family: str,
    stage: str,
    kind: str,
    *,
    fixed_params_raw: Sequence[str],
    lr_sched: bool,
    lr_sched_peak: float,
    head: Optional[str] = None,
) -> InheritedStageConfig:
    """The single sweep-resolution entry point every stage dispatch (transformer_hpo.py's
    main(), UH1Stage's per-head loop, the uh3 combiner resolution) calls instead of pairing its
    own fully-fixed-skip guard with a separate resolve_stage_config call. Absorbs:

    1. No prior stage at all (sh1/sh4/uh2/uh4, PRIOR_STAGE.get(stage) is None): nothing to
       resolve, return immediately.
    2. `stage in LR_SCHED_STAGES` (sh3/uh1) forces learning_rate into --fixed_params at the
       already-resolved lr_sched_peak: the LR scheduler drives from TrialContext.lr_sched_peak,
       never from a swept hp["learning_rate"], so leaving it open here would have
       sample_stage_hp draw an unused value and hpo_param_contract.log_swept_params report it as
       swept when it isn't.
    3. The fully-fixed fast path: when --fixed_params (plus the LR_SCHED_STAGES force above)
       already pins every axis `stage`'s prior stage would resolve, skip resolve_stage_config's
       Reporter build (and the Postgres round trip behind it) entirely: its output would just
       be discarded by hpo_search_space.sample_stage_hp's own --fixed_params re-application
       anyway.
    4. Otherwise, resolve_stage_config's real Reporter resolution.

    The base_config returned here is the prior-stage statistical SEED only: --fixed_params/
    --clip_ranges are layered on top later, per trial, by sample_stage_hp/resolve_effective_space,
    not duplicated here."""
    prior_stage = PRIOR_STAGE.get(stage)
    if prior_stage is None:
        return skipped_stage_config(settled=True)

    prior_space = stage_space(prior_stage, kind)
    fixed_params = _parse_cli_dict_params(fixed_params_raw or [])
    if stage in LR_SCHED_STAGES and "learning_rate" in prior_space and lr_sched:
        fixed_params["learning_rate"] = lr_sched_peak

    if frozenset(fixed_params).issuperset(prior_space.keys()):
        log.info(
            "[resolve_sweep_config] %s->%s %s/%s%s: skipped — --fixed_params covers "
            "every axis %s would resolve",
            prior_stage,
            stage,
            corpus,
            family,
            "/" + head if head else "",
            prior_stage,
        )
        return skipped_stage_config()

    return resolve_stage_config(corpus, family, prior_stage, stage, head=head)


def resolve_tfidf_overrides(
    frames: TrialFrames,
    prior_stage: str,
    corpus: str,
    head: str,
    model_name: str,
    *,
    options: Optional[ReportOptions] = None,
) -> TfidfInheritedBounds:
    """Statistically-resolved bounds/overrides for `src.model.tfidf_model.resolve_distributions`,
    read from `prior_stage`'s trial history for one (corpus, head, model_name) cell: replaces
    the cross-pass `score - STABILITY_K*std` candidate ranking feeding `build_distributions`'s
    IQR narrowing (`src/hpo/tfidf_hpo.py:prior_phase_candidates`) for BOUNDS PROPOSAL only; the
    separate cross-pass agreement check in `load_cross_pass_scores` (TF3's `best_for_head`
    tagging) is a different artifact and untouched by this function.

    `frames` is caller-supplied, not fetched here: TF2Stage/TF3Stage call this once per
    (head, model) cell (up to ~24 times for tf2's 6 heads x 4 models), so the Postgres round
    trip needs to happen once per (stage, corpus) and be shared, not repeated per cell."""
    prior_space = tfidf_stage_space(prior_stage, model_name)
    resolved = _resolve_cell(frames, prior_stage, corpus, model_name, prior_space, head, options)

    discrete_overrides: dict[str, list] = {}
    for axis, value in resolved.discrete_values.items():
        discrete_overrides[axis] = [value]

    continuous_bounds: dict[str, tuple[float, float]] = {}
    fixed_continuous: dict[str, float] = {}
    if not resolved.empty:
        for axis in resolved.continuous_axes:
            rr = resolved.continuous_view.range_resolution().filter(pl.col("axis") == axis)
            if rr.is_empty():
                resolved.unresolved_axes[axis] = "no range_resolution() row in the resolved view"
                log.info("[unresolved] %s: %s.", axis, resolved.unresolved_axes[axis])
                continue
            row = rr.row(0, named=True)
            action = row["range_action"]
            axis_kind = _axis_kind(prior_space, axis)
            if _keeps_prior_range(resolved, axis, row, action):
                continue
            if action == "FREEZE":
                fixed_continuous[axis] = _midpoint(
                    axis_kind, row["proposed_lo"], row["proposed_hi"]
                )
            else:
                continuous_bounds[axis] = (row["proposed_lo"], row["proposed_hi"])
            if action not in _RESOLVED_RANGE_ACTIONS or row.get("reason"):
                resolved.unresolved_axes[axis] = f"range_action={action!r}" + (
                    f" ({row['reason']})" if row.get("reason") else ""
                )
                log.info("[unresolved] %s: %s.", axis, resolved.unresolved_axes[axis])

    settled = not resolved.empty and not resolved.unresolved_axes
    tags, params, metrics = _provenance(prior_stage, resolved, settled)
    log.info(
        "[resolve_tfidf_overrides] %s %s/%s/%s: settled=%s discrete_overrides=%s "
        "continuous_bounds=%s fixed_continuous=%s",
        prior_stage,
        corpus,
        head,
        model_name,
        settled,
        discrete_overrides,
        continuous_bounds,
        fixed_continuous,
    )

    return TfidfInheritedBounds(
        continuous_bounds=continuous_bounds,
        fixed_continuous=fixed_continuous,
        discrete_overrides=discrete_overrides,
        settled=settled,
        pooling=resolved.pooling,
        tags=tags,
        params=params,
        metrics=metrics,
        unresolved_axes=resolved.unresolved_axes,
    )
