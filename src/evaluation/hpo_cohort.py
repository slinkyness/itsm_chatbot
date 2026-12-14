"""What may be compared with what: the evaluation side of the cohort gate.

`src.tracking.trial_frames.load_trial_pair_raw` decides which trials come out of Postgres at all (children
of deleted parents and `trial__NNN_FAILED` runs never do; see `src/schema/cohort.py`). This module
handles what that cannot: run conditions that VARY inside a cell: LR scheduler on/off, early
stopping, precision, where the trials are all legitimate but are not replicates of one another.

Two answers exist and neither is right everywhere:

  ADJUST  keep every trial and let the condition enter the model as a block (plus its own
          covariate curves where it changes a response shape). Loses nothing, but is only valid
          if the conditions shift LEVELS, not what the swept axes DO.
  FILTER  keep one level of the condition. Always a clean comparison; throws away trials that
          cost GPU hours and can empty a cell.

`build_with_policy` resolves `CohortPolicy(strategy="auto")` by building the adjusted Reporter and
asking it, with its own tests, whether any axis or covariate behaves differently across a
condition's levels; it filters only the conditions where one does. `compare_strategies` runs the
alternatives side by side on the same frames so that the choice is evidenced (see
`tests/src/evaluation/test_hpo_cohort_strategy.py`, which pins when ADJUST keeps what FILTER gets).

`cohort_audit` is the read-only counterpart: how many trials sit under each combination of run
conditions, before any modelling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import polars as pl

from src.evaluation.hpo_report import Reporter
from src.schema.cohort import (
    ADJUST,
    AUTO,
    FILTER,
    LR_AXIS,
    LR_SCHED_FLOOR_RATIO,
    REGIME_MISSING_LEVEL,
    REGIME_PARAMS,
    UNKNOWN_LEVEL,
    CohortPolicy,
)
from src.schema.hpo_bayes import BayesOptions
from src.schema.hpo_report import ReportOptions, TrialFrames

# ───────────────────────────── audit ─────────────────────────────


def cohort_audit(
    frames: TrialFrames,
    stage: str | None = None,
    corpus: str | None = None,
    model_name: str | None = None,
) -> pl.DataFrame:
    """One row per combination of run conditions present in scope, with its trial count and share,
    most populous first. Columns are the short factor names of `REGIME_PARAMS` that exist in the
    data (a missing value shows as its `REGIME_MISSING_LEVEL` meaning, e.g. "legacy" for
    `train__lr_sched`, else "∅"), then
    `n_trials` and `share`. Empty frame when nothing is in scope."""
    runs = frames.runs
    if runs.is_empty():
        return pl.DataFrame(schema={"n_trials": pl.UInt32, "share": pl.Float64})
    scope = runs
    for col, want in (("stage", stage), ("corpus", corpus), ("model_name", model_name)):
        if want is not None and col in scope.columns:
            scope = scope.filter(pl.col(col) == want)
    if scope.is_empty():
        return pl.DataFrame(schema={"n_trials": pl.UInt32, "share": pl.Float64})

    logged = (
        set(frames.params["param"].unique().to_list()) if not frames.params.is_empty() else set()
    )
    present = [p for p in REGIME_PARAMS if p in logged]
    wide = scope.select("run_id")
    if present:
        pivot = frames.params.filter(pl.col("param").is_in(present)).pivot(
            values="value", index="run_id", on="param", aggregate_function="first"
        )
        wide = wide.join(pivot, on="run_id", how="left")
    exprs = []
    for stored in present:
        fill = REGIME_MISSING_LEVEL.get(stored, UNKNOWN_LEVEL)
        exprs.append(pl.col(stored).fill_null(fill).alias(REGIME_PARAMS[stored]))
    keys = [REGIME_PARAMS[p] for p in present]
    wide = wide.with_columns(exprs) if exprs else wide
    if not keys:
        return pl.DataFrame(
            {"n_trials": [wide.height], "share": [1.0]},
            schema={"n_trials": pl.UInt32, "share": pl.Float64},
        )
    return (
        wide.group_by(keys)
        .len()
        .rename({"len": "n_trials"})
        .with_columns((pl.col("n_trials") / pl.col("n_trials").sum()).alias("share"))
        .sort(["n_trials", *keys], descending=[True, *[False] * len(keys)])
    )


def strip_regimes(frames: TrialFrames) -> TrialFrames:
    """The same trials with every run-condition param removed, so a Reporter built on them cannot
    tell the conditions apart: the naive pool (strategy S0 of the comparison)."""
    return TrialFrames(
        runs=frames.runs,
        metrics=frames.metrics,
        params=frames.params.filter(~pl.col("param").is_in(list(REGIME_PARAMS))),
    )


# ───────────────────────────── policy resolution ─────────────────────────────


@dataclass(frozen=True)
class CohortDecision:
    """What `build_with_policy` did. `strategy` is the one actually used (`adjust` or `filter`),
    `filtered` the factors restricted to one level, `interacting` factor -> why it was filtered
    (the axes/covariates whose behaviour differed across its levels)."""

    strategy: str
    filtered: tuple[str, ...] = ()
    interacting: dict[str, list[str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.interacting is None:
            object.__setattr__(self, "interacting", {})


def _interacting_regimes(rep: Reporter) -> dict[str, list[str]]:
    """Regime factor -> the axes/covariates that behave differently across its levels, from the
    adjusted Reporter's own tests: a significant (Holm, effect-size gated) axis x factor
    interaction from `interactions()`, or a per-level covariate curve `_select_heterogeneity`
    found necessary."""
    prep = rep.prepared
    regimes = set(prep.regime_axes)
    out: dict[str, list[str]] = {}
    if not regimes:
        return out
    inter = rep.interactions()
    if not inter.is_empty():
        for r in inter.filter(
            pl.col("interacts")
            & (pl.col("partner_kind") == "base")
            & pl.col("axis_b").is_in(list(regimes))
        ).iter_rows(named=True):
            out.setdefault(r["axis_b"], []).append(r["axis_a"])
    for factor_col, cov_col in prep.het_pairs:
        name = factor_col.removeprefix("blk__")
        if name in regimes:
            out.setdefault(name, []).append(cov_col.removeprefix("cov__"))
    return out


def build_with_policy(
    frames: TrialFrames,
    stage: str,
    corpus: str,
    model_name: str,
    *,
    head: str | None = None,
    metric: str = "f1",
    options: ReportOptions | None = None,
) -> tuple[Reporter, CohortDecision]:
    """`Reporter.build` honouring `options.cohort`, with `strategy="auto"` resolved: adjust, then
    filter exactly the run conditions that the adjusted model shows to interact with an axis or a
    covariate. The returned `CohortDecision` says what was done and why."""
    options = options or ReportOptions()
    policy = options.cohort
    if policy.strategy != AUTO:
        rep = Reporter.build(
            frames, stage, corpus, model_name, head=head, metric=metric, options=options
        )
        filtered = tuple(
            n.column
            for n in rep.prepared.cohort_notes
            if n.kind == "regime" and n.handling.value == FILTER
        )
        return rep, CohortDecision(policy.strategy, filtered)

    adjusted_opts = replace(options, cohort=CohortPolicy(ADJUST))
    rep = Reporter.build(
        frames, stage, corpus, model_name, head=head, metric=metric, options=adjusted_opts
    )
    interacting = _interacting_regimes(rep)
    if not interacting:
        return rep, CohortDecision(ADJUST)
    filtered_opts = replace(
        options,
        cohort=CohortPolicy(FILTER, keep=policy.keep, only=tuple(sorted(interacting))),
    )
    rep = Reporter.build(
        frames, stage, corpus, model_name, head=head, metric=metric, options=filtered_opts
    )
    return rep, CohortDecision(FILTER, tuple(sorted(interacting)), interacting)


# ───────────────────────────── strategy comparison ─────────────────────────────

# What S1 may restrict: the run conditions, never the derived `lr_applied` factor.
_RUN_CONDITIONS = tuple(sorted({*REGIME_PARAMS.values(), LR_SCHED_FLOOR_RATIO}))


@dataclass(frozen=True)
class StrategyOutcome:
    """What one strategy delivers for a cell: the quantities a downstream decision actually
    consumes, so strategies can be compared on output rather than on internals.

    `verdicts`/`winners`: discrete axis -> `axis_verdict` / winning level. `lr_*` describe the
    learning-rate axis (NaN / False when it is not modelled or its optimum is not identified):
    the GP argmax in raw units with its 95 % interval, and the Reporter's proposed range."""

    name: str
    n_trials: int
    sd_within: float
    verdicts: dict[str, str]
    winners: dict[str, str]
    lr_modelled: bool
    lr_identified: bool = False
    lr_argmax: float = math.nan
    lr_ci: tuple[float, float] = (math.nan, math.nan)
    lr_range: tuple[float, float] = (math.nan, math.nan)

    @property
    def lr_ci_log10_width(self) -> float:
        """Width of lr_ci in decades (log10 hi - log10 lo); NaN when a bound is not positive."""
        lo, hi = self.lr_ci
        return math.log10(hi) - math.log10(lo) if lo > 0 and hi > 0 else math.nan


def outcome_of(
    name: str, rep: Reporter, bayes_options: BayesOptions | None = None, *, axis: str = LR_AXIS
) -> StrategyOutcome:
    """Summarise a built Reporter as a `StrategyOutcome` (the GP part is skipped, cheaply, when
    `axis` is not a modelled continuous axis of the cell)."""
    # imported here: pulls scikit-learn's GP stack, which Reporter-only callers never need
    from src.evaluation.hpo_bayes import BayesEvaluator  # pylint: disable=import-outside-toplevel

    prep = rep.prepared
    # an empty cell (e.g. a strict keep level no trial has) has no levels to summarise
    levels = rep.axis_levels() if prep.n else pl.DataFrame()
    verdicts = (
        {r["axis"]: r["axis_verdict"] for r in levels.unique(subset=["axis"]).iter_rows(named=True)}
        if not levels.is_empty()
        else {}
    )
    winners = (
        {r["axis"]: r["level"] for r in levels.filter(pl.col("is_winner")).iter_rows(named=True)}
        if not levels.is_empty()
        else {}
    )
    modelled = prep.n > 0 and axis in prep.continuous_axes
    kwargs: dict = {}
    if modelled:
        gp = BayesEvaluator.build(
            None,
            rep.stage,
            rep.corpus,
            rep.model_name,
            head=rep.head,
            options=bayes_options,
            reporter=rep,
        ).gp_optimum(axis)
        rr = rep.range_resolution().filter(pl.col("axis") == axis)
        # gp_optimum always returns an estimate now; this summary keeps its NaN-unless-located
        # contract, since a strategy comparison should only compare optima that are placed.
        located = gp.identified
        kwargs = dict(
            lr_identified=located,
            lr_argmax=gp.posterior_mean_argmax if located else math.nan,
            lr_ci=(gp.ci_lo, gp.ci_hi) if located else (math.nan, math.nan),
            lr_range=(
                (float(rr["proposed_lo"][0]), float(rr["proposed_hi"][0]))
                if not rr.is_empty()
                else (math.nan, math.nan)
            ),
        )
    return StrategyOutcome(
        name=name,
        n_trials=prep.n,
        sd_within=prep.sd_within,
        verdicts=verdicts,
        winners=winners,
        lr_modelled=modelled,
        **kwargs,
    )


def compare_strategies(
    frames: TrialFrames,
    stage: str,
    corpus: str,
    model_name: str,
    *,
    head: str | None = None,
    keep: tuple[tuple[str, str], ...] = (),
    options: ReportOptions | None = None,
    bayes_options: BayesOptions | None = None,
) -> dict[str, StrategyOutcome]:
    """The same cell under four ways of treating its run conditions:

      S0_pooled    conditions invisible to the model, nominal learning rate: what the engines did
      S1_filtered  restricted to one level of every varying condition (`keep`, else the most frequent)
      S2_adjusted  conditions as blocks, nominal learning rate
      S3_effective conditions as blocks, learning rate = the LR the optimiser saw

    S1 is the reference a hard filter delivers; the question is how close S3 gets to it while
    keeping the trials S1 discards. The `keep` levels are applied strictly (`CohortPolicy.strict`):
    before the learning-rate decision, so S1 decides whether learning_rate is a curve on the
    trials it actually keeps, and without falling back to another level when the kept one is
    absent. Conditions not named in `keep` are restricted to their most frequent level. Only run
    conditions are filtered: the distinct applied learning rates of a scheduler cell
    (`lr_applied`) are the learning-rate setting itself, so S1 keeps them all, as a block."""
    base = options or ReportOptions()
    variants = {
        "S0_pooled": (
            strip_regimes(frames),
            replace(base, effective_lr=False, cohort=CohortPolicy(ADJUST)),
        ),
        "S1_filtered": (
            frames,
            replace(
                base,
                cohort=CohortPolicy(FILTER, keep=keep, only=_RUN_CONDITIONS, strict=bool(keep)),
            ),
        ),
        "S2_adjusted": (frames, replace(base, effective_lr=False, cohort=CohortPolicy(ADJUST))),
        "S3_effective": (frames, replace(base, cohort=CohortPolicy(ADJUST))),
    }
    out: dict[str, StrategyOutcome] = {}
    for name, (fr, opts) in variants.items():
        rep = Reporter.build(fr, stage, corpus, model_name, head=head, options=opts)
        out[name] = outcome_of(name, rep, bayes_options)
    return out
