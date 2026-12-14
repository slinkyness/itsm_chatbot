"""src/evaluation/hpo_report_build.py: the one-pass design build behind `Reporter.build`.

`_prepare` turns one cell's `TrialFrames` into a `_Prepared` design: the stage's declared space
and reachable grid, the target, the params pivot (declared axes, inherited base-config axes,
run conditions), the complete-case and off-space filters, the covariates on the modelling
scale, the regime blocks, the noise-floor-only covariates, the head-set audit, the
heterogeneity selection and the noise floor. The small resolvers it needs (family, space,
target, continuous spec, heads) sit beside it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import polars as pl

from src.config.model import FAMILY_KIND
from src.evaluation.hpo_report_noise import _fit_noise, _select_heterogeneity
from src.evaluation.hpo_report_prepare import (
    _FUSION_MODE,
    _LAYER_AGG,
    _LAYER_SPEC,
    _N_LAYERS,
    _SHOWN_LEVELS,
    _apply_effective_lr,
    _CohortNote,
    _derive_fusion_mode,
    _empty_prep,
    _fold_layer_spec,
    _fold_layer_spec_column,
    _Prepared,
    _regime_factors,
    _strict_prefilter,
)
from src.hpo.hpo_search_space import (
    constrained_points,
    stage_corpus_force,
    stage_space,
    tfidf_stage_space,
)
from src.schema.cohort import (
    LR_AXIS,
    LR_SCHED_FLOOR_PARAM,
    LR_SCHED_PEAK_PARAM,
    REGIME_PARAMS,
    UNKNOWN_LEVEL,
    CohortPolicy,
)
from src.schema.display_names import ALPHA
from src.schema.hp_registry import canon_level, is_log_scale
from src.schema.hpo_report import LR_PEAK_HISTORY_COLUMN, ConfoundAction, TrialFrames
from src.schema.mlflow_naming import (
    _TRIAL_PARAM_RENAME,
    EARLY_STOPPED_METRIC,
    EPOCHS_RUN_METRIC,
    heads_in,
    metric_key,
    resolve_target,
)

# The transformer families whose model_name equals their model_family; anything else at
# model_family="tfidf" is a solver (svm/logreg_saga/logreg_lbfgs/cnb).
_TRANSFORMER_FAMILIES = frozenset(FAMILY_KIND)
# Distinct applied-LR values needed before learning_rate is modelled as a continuous axis in an
# LR-scheduler stage (see src/schema/cohort.py); fewer is a block contrast, not a curve.
_LR_MIN_DISTINCT = 4
# Run-condition confounds checked for homogeneity but never used as factors (matches
# the retired hpo_stats engine's _CONFOUND_COLS). sample_abs is handled separately (covariate/pin).
_RUNTIME_CONFOUNDS = ("model__precision", "model__tf32")
# Real HP stored-names carried forward from prior stages, minus per-trial bookkeeping that is
# not a base-config axis. Any of these present but NOT in this stage's declared axes is an
# inherited base-config axis (a frozen prior-stage winner value).
_BASE_DENYLIST_STORED = frozenset({"trial__seed", "trial__error"})
_ALL_HP_STORED = frozenset(_TRIAL_PARAM_RENAME.values()) - _BASE_DENYLIST_STORED
_STORED_TO_CANON = {v: k for k, v in _TRIAL_PARAM_RENAME.items()}


def _family_of(model_name: str, runs: pl.DataFrame) -> str:
    """Resolve the model_family for a model_name: read off `runs` when present (the
    authoritative tag), else inferred: a transformer family is its own name, everything else
    is a tfidf solver."""
    if "model_family" in runs.columns and not runs.is_empty():
        fam = runs["model_family"].drop_nulls()
        if fam.len() > 0:
            return str(fam[0])
    return model_name if model_name in _TRANSFORMER_FAMILIES else "tfidf"


def _resolve_space(stage: str, family: str, model_name: str) -> tuple[dict, dict, dict]:
    """(space, corpus_force, rename) for this cell. tfidf reads its own continuous-bounds
    accessor and needs no param rename (its axes are raw sklearn keys); the transformer
    families read the (stage, kind) registry and rename canonical hp keys to their stored
    MLflow names. `rename` is resolved HERE, never asked of the caller: passing the wrong one
    silently empties the design (the dominant historical bug in the retired hpo_stats engine).

    `family` is `_family_of`'s raw `model_family` tag value, which at uh2/uh3 is
    `f"{real_family}-ensemble"` (`src/hpo/hpo_stage_transformer.py`'s
    `TransformerHPOStage._run_ensemble_trials`): a display/bookkeeping suffix distinguishing those trials from
    sh1-3's within the same per-family MLflow experiment, never a real family name (`FAMILY_KIND`,
    `utils/model.py:74`, has no "-ensemble" keys at all). Stripped before the kind check
    so a byt5 combiner cell resolves "byt5", not the wrong "subword" fallback."""
    if family == "tfidf":
        return tfidf_stage_space(stage, model_name), {}, {}
    real_family = family.removesuffix("-ensemble")
    kind = "byt5" if real_family == "byt5" else "subword"
    return stage_space(stage, kind), stage_corpus_force(stage, kind), dict(_TRIAL_PARAM_RENAME)


def _resolve_target(metric_names: set[str], head: str | None, metric: str = "f1") -> str | None:
    """The target metric column name, resolved against the long `metrics.metric` value set.
    `head=None` → the transformer global mean (`{metric}__global__all__m`); an explicit head →
    `{metric}__{head}__all__m`. Returns None when unresolvable: notably the tfidf global case
    (tfidf logs no `global` head), which the caller turns into a clear per-head instruction
    rather than a silent wrong number. The legacy spellings (f1__global_all__m, f1_mean,
    f1_macro) have zero rows since db_migrate normalised them, so no fallback is kept."""
    return resolve_target(metric_names, head, metric)


def _cont_spec(spec: Any) -> tuple[str, float, float] | None:
    """Normalize a continuous sample spec to (kind, lo, hi). tfidf already stores
    `(kind, lo, hi)`; a transformer spec is a scipy frozen distribution (`.args == (lo, hi)`)
    or an object exposing `.low`/`.high`. Returns None if it can't be read as continuous."""
    if isinstance(spec, tuple) and len(spec) == 3 and isinstance(spec[0], str):
        return str(spec[0]), float(spec[1]), float(spec[2])
    args = getattr(spec, "args", None)
    if args and len(args) == 2:
        return "uniform", float(args[0]), float(args[1])
    lo, hi = getattr(spec, "low", None), getattr(spec, "high", None)
    if lo is not None and hi is not None:
        return "uniform", float(lo), float(hi)
    return None


def _heads_from_metrics(metrics: pl.DataFrame, metric: str = "f1") -> list[str]:
    """Per-head names (excluding the synthetic `global`) present in a long `metrics` frame,
    reads the `{metric}__{head}__all__m` names actually logged rather than a guessed list."""
    if metrics.is_empty():
        return []
    return heads_in(metrics["metric"].unique().to_list(), metric)


def _prepare(
    frames: TrialFrames,
    scoped_runs: pl.DataFrame,
    stage: str,
    corpus: str,
    family: str,
    model_name: str,
    target: str,
    *,
    combine_layer_spec: bool = True,
    adjust_noise_for_epochs: bool = True,
    model_heterogeneity: bool = True,
    het_alpha: float = ALPHA,
    cohort: CohortPolicy = CohortPolicy(),
    effective_lr: bool = True,
    is_global_target: bool = False,
    metric: str = "f1",
    drop_off_space: bool = True,
) -> _Prepared:
    space, force, rename = _resolve_space(stage, family, model_name)
    discrete_axes = sorted(k for k, v in space.items() if isinstance(v, list))
    cont_specs: dict[str, tuple[str, float, float]] = {}
    for k, v in space.items():
        if isinstance(v, list):
            continue
        norm = _cont_spec(v)
        if norm is not None:
            cont_specs[k] = norm
    continuous_axes = sorted(cont_specs)

    reachable_axes, reachable_points = constrained_points(
        space, stage, corpus, corpus_force=force
    )

    empty = _empty_prep(
        family,
        target,
        discrete_axes,
        continuous_axes,
        cont_specs,
        reachable_axes,
        reachable_points,
    )
    if scoped_runs.is_empty() or (not discrete_axes and not continuous_axes):
        return empty

    # target y (long metrics → one value per run_id)
    y_long = (
        frames.metrics.filter(pl.col("metric") == target)
        .select("run_id", pl.col("value").alias("y"))
        .drop_nulls("y")
    )
    if y_long.is_empty():
        return empty

    # params pivot: this stage's axis params (→ ax__/cov__) PLUS the inherited base-config
    # axes carried from prior stages (→ blk__) PLUS the run-condition confounds (kept for the
    # equal-grounds audit). The base axes are every real HP stored-name NOT declared by this
    # stage - a frozen prior-stage winner value (docs addendum 2026-08-26).
    stored_to_canon = {rename.get(a, a): a for a in (discrete_axes + continuous_axes)}
    base_stored = sorted(_ALL_HP_STORED - set(stored_to_canon))
    pivot_names = list(
        dict.fromkeys(
            [
                *stored_to_canon,
                *base_stored,
                *_RUNTIME_CONFOUNDS,
                # run conditions + what the LR scheduler actually applied (src/schema/cohort.py)
                *REGIME_PARAMS,
                LR_SCHED_PEAK_PARAM,
                LR_SCHED_FLOOR_PARAM,
            ]
        )
    )
    pw = frames.params.filter(pl.col("param").is_in(pivot_names)).pivot(
        values="value", index="run_id", on="param", aggregate_function="first"
    )
    if pw.is_empty():
        return empty
    pw = pw.rename({s: c for s, c in stored_to_canon.items() if s in pw.columns})
    # Before the complete-case filter below, not after: fusion_mode is a declared
    # sh3 axis but did not exist as a stored param until 2026-09-04, so without
    # this every pre-cutover sh3 trial would be dropped as null on a declared axis
    # and the stage would report as having no data at all.
    if _FUSION_MODE in discrete_axes:
        pw = _derive_fusion_mode(pw)

    run_cols = ["run_id"] + [
        c for c in ("sample_abs", LR_PEAK_HISTORY_COLUMN) if c in scoped_runs.columns
    ]
    dm = (
        scoped_runs.select(run_cols)
        .join(y_long, on="run_id", how="inner")
        .join(pw, on="run_id", how="inner")
    )
    # Learning rate under the LR scheduler (sh3/uh1 by default): with the scheduler on, the
    # sampled `learning_rate` is inert and the optimiser saw the schedule's peak - so the
    # value this axis is fitted on must be the applied peak, not the sampled one
    # (src/schema/cohort.py). Decided per run from `train__lr_sched`, not per stage: the
    # stage default is overridable (`--lr_sched on|off`), the logged param is what happened.
    # `lr_stage` is True only when some trial really ran under the scheduler, so a cell
    # without one (sh2, legacy sh3) is untouched.
    dm, strict_notes, strict_applied = _strict_prefilter(dm, cohort)
    if dm.is_empty():
        return replace(empty, cohort_notes=tuple(strict_notes))
    lr_stage = False
    lr_unrecoverable = 0
    if effective_lr and LR_AXIS in cont_specs and LR_AXIS in dm.columns:
        dm, n_sched_on, lr_unrecoverable = _apply_effective_lr(dm)
        lr_stage = n_sched_on > 0
    # complete-case on every declared axis
    present_discrete = [a for a in discrete_axes if a in dm.columns]
    present_continuous = [a for a in continuous_axes if a in dm.columns]
    if present_discrete:
        dm = dm.drop_nulls(present_discrete)
    if dm.is_empty():
        return empty

    # discrete level columns (canonicalized to match reachable point tuples) + point_id
    for a in present_discrete:
        dm = dm.with_columns(
            pl.col(a)
            .map_elements(lambda v: canon_level(v), return_dtype=pl.Utf8)
            .alias(f"ax__{a}")
        )
    cohort_notes: list[_CohortNote] = list(strict_notes)
    # Off-space values: a declared discrete axis whose logged value is none of its declared
    # levels (2026-06-21's continuous dropout draws, 2026-07-23's batch size 2048 runs in
    # mbert sh2). One-hot encoded they become singleton levels that eat df, can win the
    # LS-mean argmax, and alias with whatever run condition produced them; the same failure
    # as the continuous tf max_df on a declared grid (fixed 2026-10-03). Dropped with a note.
    if drop_off_space:
        for a in present_discrete:
            # str() first: params are logged as str(value), so a declared True must be
            # compared as "True" (bare canon_level(True) is "1" and would drop every trial).
            # Plus every value the space's own constraints produce (reachable points):
            # n_layers=1 is not declared but is forced whenever layer_aggregation=last.
            declared_set = {canon_level(str(v)) for v in space[a]}
            if a in reachable_axes:
                i = reachable_axes.index(a)
                declared_set |= {pt[i] for pt in reachable_points}
            declared = sorted(declared_set)
            off = dm.filter(~pl.col(f"ax__{a}").is_in(declared))
            if off.is_empty():
                continue
            counts = off.group_by(f"ax__{a}").len().sort("len", descending=True)
            shown = tuple(f"{v}:{n}" for v, n in counts.head(_SHOWN_LEVELS).iter_rows())
            cohort_notes.append(
                _CohortNote(
                    a,
                    "off_space",
                    ConfoundAction.FILTER,
                    (*shown, f"dropped {off.height} trial(s) outside the declared levels"),
                    counts.height,
                )
            )
            dm = dm.filter(pl.col(f"ax__{a}").is_in(declared))
        if dm.is_empty():
            return replace(empty, cohort_notes=tuple(cohort_notes))

    # Fold the aliased layer_aggregation x n_layers pair into one `layer_spec` axis: they are
    # two sides of one coin - normalize_layer_agg forces n_layers=1 whenever
    # layer_aggregation=="last", so an additive model over both is rank-deficient and their
    # "interaction" is purely the fold's own structural collinearity. "last@1" is one of the
    # ~7 reachable levels. Matches the retired hpo_stats engine's combine_layer_spec fold.
    if combine_layer_spec and _LAYER_AGG in present_discrete and _N_LAYERS in present_discrete:
        dm = _fold_layer_spec_column(dm, "ax__")
        present_discrete = sorted(
            [a for a in present_discrete if a not in (_LAYER_AGG, _N_LAYERS)] + [_LAYER_SPEC]
        )
        reachable_axes, reachable_points = _fold_layer_spec(reachable_axes, reachable_points)

    if present_discrete:
        dm = dm.with_columns(
            pl.concat_str([f"ax__{a}" for a in present_discrete], separator="|").alias(
                "point_id"
            )
        )
    else:
        dm = dm.with_columns(pl.lit("*").alias("point_id"))

    # inherited base-config axes → blk__ columns (stored → canonical for readability), with
    # the same layer_aggregation×n_layers fold applied. A base axis absent on some trials is
    # itself heterogeneity, so nulls become the "∅" level rather than dropping rows.
    base_axes: list[str] = []
    for s in base_stored:
        if s in dm.columns and dm[s].drop_nulls().len() > 0:
            canon = _STORED_TO_CANON.get(s, s)
            dm = dm.with_columns(
                pl.col(s)
                .map_elements(lambda v: canon_level(v), return_dtype=pl.Utf8)
                .fill_null(UNKNOWN_LEVEL)
                .alias(f"blk__{canon}")
            )
            base_axes.append(canon)
    if combine_layer_spec and _LAYER_AGG in base_axes and _N_LAYERS in base_axes:
        dm = _fold_layer_spec_column(dm, "blk__")
        base_axes = sorted(
            [b for b in base_axes if b not in (_LAYER_AGG, _N_LAYERS)] + [_LAYER_SPEC]
        )
    base_axes = sorted(base_axes)
    if base_axes:
        dm = dm.with_columns(
            pl.concat_str(
                [pl.lit(f"{b}=") + pl.col(f"blk__{b}") for b in base_axes], separator="|"
            ).alias("base_key")
        )
    else:
        dm = dm.with_columns(pl.lit("").alias("base_key"))

    # continuous covariates on the modeling scale (log10 for log axes)
    used_continuous: list[str] = []
    lr_peak_levels: list[float] = []
    for a in present_continuous:
        kind = cont_specs[a][0]
        col = pl.col(a).cast(pl.Float64, strict=False)
        # A log-scale axis with a non-positive raw value (e.g. a legacy trial logging
        # C=0/alpha=0) would otherwise silently produce -inf/NaN via log10() that isn't a
        # polars null - surviving the drop_nulls() below and poisoning the design matrix.
        # Route it through the same null path instead so it's dropped like any other gap.
        expr = pl.when(col > 0).then(col.log10()).otherwise(None) if is_log_scale(kind) else col
        dm = dm.with_columns(expr.alias(f"cov__{a}"))
        if lr_stage and a == LR_AXIS:
            # An LR that takes fewer than _LR_MIN_DISTINCT distinct values (a scheduler that
            # pins one peak per family/head is the normal sh3/uh1 case) carries no
            # dose-response to fit: a spline or GP over 1-3 x positions is a block contrast
            # dressed as a curve, and `range_resolution` would "narrow" it into a range that
            # feeds checkpoint deletion. Leave it out of the continuous axes; the distinct
            # peaks still enter as a regime block below, so level differences are adjusted.
            lr_peak_levels = sorted(dm[f"cov__{a}"].drop_nulls().unique().to_list())
            if len(lr_peak_levels) < _LR_MIN_DISTINCT:
                dm = dm.drop(f"cov__{a}")
                continue
        if dm[f"cov__{a}"].drop_nulls().len() > 0:
            used_continuous.append(a)
    if used_continuous:
        n_before = dm.height
        dm = dm.drop_nulls([f"cov__{a}" for a in used_continuous])
        if lr_stage and LR_AXIS in used_continuous and n_before > dm.height:
            cohort_notes.append(
                _CohortNote(
                    LR_AXIS,
                    "runtime",
                    ConfoundAction.FILTER,
                    (
                        f"{n_before - dm.height} trials without a recoverable applied LR excluded",
                    ),
                )
            )
    if dm.is_empty():
        return empty
    cov_cols = [f"cov__{a}" for a in used_continuous]
    if lr_stage and LR_AXIS not in used_continuous:
        lr_log = is_log_scale(cont_specs[LR_AXIS][0])
        lr_shown = ", ".join(f"{(10**v if lr_log else v):.3g}" for v in lr_peak_levels)
        note = (
            f"learning_rate not modelled: {len(lr_peak_levels)} distinct applied value(s)"
            + (f" ({lr_shown})" if lr_peak_levels else "")
            + f", {lr_unrecoverable} scheduler-on trial(s) without a recoverable peak"
        )
        cohort_notes.append(_CohortNote(LR_AXIS, "runtime", ConfoundAction.REPORT, (note,)))

    # Run conditions that vary inside the cell (LR scheduler on/off, early stopping,
    # precision…): trials under different conditions are not replicates. Adjusted as blocks
    # (default) or filtered to one level per `cohort`; never a partition key - they are not
    # inherited base configs, so `base_key`/`partitions()` ignore them. Before the sample_abs
    # covariate, which must see the rows that actually remain.
    extra_factors: dict[str, pl.Expr] = {}
    if lr_stage and LR_AXIS not in used_continuous and len(lr_peak_levels) >= 2:
        extra_factors["lr_applied"] = pl.col(LR_AXIS).cast(pl.Float64).round(9).cast(pl.Utf8)
    dm, regime_axes, regime_notes = _regime_factors(dm, cohort, extra_factors, strict_applied)
    cohort_notes.extend(regime_notes)
    if dm.is_empty():
        # e.g. a strict lr_sched=on filter over a legacy-only cell: say why it is empty
        return replace(empty, cohort_notes=tuple(cohort_notes))
    base_axes = sorted(set(base_axes) | set(regime_axes))

    # sample_abs (training size): covary log10(sample_abs) by default when it varies and is
    # fully present, so F1 is adjusted to a common size (docs addendum 2026-08-26). Pinning is
    # a read-time concern (Reporter._view), not handled here.
    sample_abs_varies = False
    if "sample_abs" in dm.columns:
        sa = dm["sample_abs"]
        sample_abs_varies = sa.drop_nulls().n_unique() > 1
        if sample_abs_varies and sa.null_count() == 0 and (sa > 0).all():
            dm = dm.with_columns(
                pl.col("sample_abs").cast(pl.Float64).log10().alias("cov__sample_abs")
            )
            cov_cols.append("cov__sample_abs")

    # noise-floor-only covariates (decision A5): epochs_run/early_stopped widen ONLY the
    # point-dummy-saturated noise-floor design (_fit_noise's `full`), never cov_cols/y_adj,
    # see _fit_noise's docstring for the mediator-bias reasoning. Left join, never inner:
    # many historical/tfidf trials predate this logging entirely, and an inner join would
    # silently shrink dm and could empty an otherwise-good cell.
    noise_quad_cov_cols: list[str] = []
    noise_linear_cov_cols: list[str] = []
    if adjust_noise_for_epochs:
        epoch_metrics = frames.metrics.filter(
            pl.col("metric").is_in([EPOCHS_RUN_METRIC, EARLY_STOPPED_METRIC])
        ).pivot(values="value", index="run_id", on="metric", aggregate_function="first")
        if not epoch_metrics.is_empty():
            dm = dm.join(epoch_metrics, on="run_id", how="left")
            if (
                EPOCHS_RUN_METRIC in dm.columns
                and dm[EPOCHS_RUN_METRIC].drop_nulls().len() > 0
            ):
                dm = dm.rename({EPOCHS_RUN_METRIC: "cov__epochs_run"})
                noise_quad_cov_cols.append("cov__epochs_run")
            if (
                EARLY_STOPPED_METRIC in dm.columns
                and dm[EARLY_STOPPED_METRIC].drop_nulls().len() > 0
            ):
                dm = dm.rename({EARLY_STOPPED_METRIC: "cov__early_stopped"})
                noise_linear_cov_cols.append("cov__early_stopped")

    # head-set-change audit (decision A2): only meaningful for the global target, where a
    # corpus gaining/losing a head mid-sweep silently redefines the mean-over-heads target.
    # One polars group_by pass over the per-run set of logged head metrics, no Python loop.
    head_set_varies = False
    head_set_n_distinct = 0
    head_set_values: list[str] = []
    if is_global_target and not dm.is_empty():
        run_ids = dm["run_id"].to_list()
        head_cols = [
            metric_key(metric, h)
            for h in heads_in(frames.metrics["metric"].unique().to_list(), metric)
        ]
        if head_cols:
            per_run = (
                frames.metrics.filter(
                    pl.col("run_id").is_in(run_ids)
                    & pl.col("metric").is_in(head_cols)
                    & pl.col("value").is_not_null()
                )
                .group_by("run_id")
                .agg(pl.col("metric").sort().alias("heads"))
                .with_columns(pl.col("heads").list.join("|").alias("head_set"))
            )
            if not per_run.is_empty():
                sigs = sorted(per_run["head_set"].unique().to_list())
                head_set_n_distinct = len(sigs)
                head_set_varies = head_set_n_distinct > 1
                head_set_values = sigs[:_SHOWN_LEVELS]

    # which factors need their own covariate curve (ANCOVA parallel-slopes check) - decided on
    # the full build only; derived views (pinned/sliced/partitions) carry the choice forward
    het_pairs: tuple[tuple[str, str], ...] = ()
    if model_heterogeneity and cov_cols:
        het_pairs = _select_heterogeneity(
            dm,
            [f"ax__{a}" for a in present_discrete] + [f"blk__{b}" for b in base_axes],
            cov_cols,
            het_alpha,
        )

    # covariate+block-adjusted y + noise floor (ANCOVA over point dummies + base blocks + cov)
    ms_error, df_error, sd_within, y_adj = _fit_noise(
        dm,
        base_axes,
        cov_cols,
        noise_quad_cov_cols=tuple(noise_quad_cov_cols),
        noise_linear_cov_cols=tuple(noise_linear_cov_cols),
        het_pairs=het_pairs,
    )
    dm = dm.with_columns(pl.Series("y_adj", y_adj))

    return _Prepared(
        family=family,
        target=target,
        dm=dm,
        discrete_axes=present_discrete,
        continuous_axes=used_continuous,
        cont_specs={a: cont_specs[a] for a in used_continuous},
        reachable_axes=reachable_axes,
        reachable_points=reachable_points,
        ms_error=ms_error,
        df_error=df_error,
        sd_within=sd_within,
        cov_cols=cov_cols,
        base_axes=base_axes,
        sample_abs_varies=sample_abs_varies,
        noise_quad_cov_cols=noise_quad_cov_cols,
        noise_linear_cov_cols=noise_linear_cov_cols,
        head_set_varies=head_set_varies,
        head_set_n_distinct=head_set_n_distinct,
        head_set_values=head_set_values,
        het_pairs=het_pairs,
        regime_axes=regime_axes,
        cohort_notes=tuple(cohort_notes),
    )
