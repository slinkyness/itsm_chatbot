# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair==6.2.2",
#     "crepes==0.9.1",
#     "marimo>=0.24.0",
#     "numpy==2.5.3",
#     "polars==1.44.2",
#     "psycopg2-binary; sys_platform != 'emscripten'",
#     "pyarrow",
#     "scikit-learn==1.9.0",
#     "statsmodels==0.15.0",
# ]
# ///
#
# Dependency ledger (module-level import closure, AST-checked by
# tests/eda/test_wasm_import_closure.py against the torch/transformers/mlflow/psycopg/
# sqlalchemy/spacy/pymc blocklist): third-party altair, crepes, marimo, numpy, polars, scipy,
# scikit-learn, statsmodels, threadpoolctl (psycopg2 only lazily, native side); first-party
# eda/_hpo_helpers.py, eda/_hpo_charts.py, eda/_chart_forms.py, eda/_chart_helpers.py,
# eda/_data_source.py, src/evaluation/{hpo_report,
# hpo_bayes,hpo_probe,stats_utils}, src/hpo/hpo_search_space, src/model/tfidf_model,
# src/schema/*, src/tracking/{trial_frames,mlflow_db,mlflow_logging,hp_log_format},
# src/config/{etl,model}, utils/{paths,logging_setup,timing}.

import marimo

__generated_with = "0.24.2"
app = marimo.App(width="full", app_title="ITSM TF-IDF HPO Advisor")


@app.cell
def _():
    import os
    import sys
    import warnings as _warnings
    # sklearn warnings carry the exporting machine's site-packages path; an --execute
    # bake would freeze that text into the published HTML's console output.
    _warnings.filterwarnings("ignore", module="sklearn")
    from pathlib import Path

    import _chart_helpers as ep
    import _data_source as data_source
    import _hpo_charts as hc
    import _hpo_helpers as hu
    import marimo as mo
    import polars as pl

    from src.config.etl import CORPUS_SPECS
    from src.evaluation.hpo_bayes import BayesEvaluator
    from src.evaluation.hpo_report import Reporter
    from src.schema.hpo_bayes import BayesOptions
    from src.schema.hpo_report import ReportOptions
    from src.schema.mlflow_naming import STAGES
    from src.tracking.mlflow_db import db_target_banner, get_pg_connection, is_production_db
    from src.tracking.mlflow_logging import EXPERIMENT_TFIDF

    return (
        BayesEvaluator,
        BayesOptions,
        CORPUS_SPECS,
        EXPERIMENT_TFIDF,
        ReportOptions,
        Reporter,
        STAGES,
        db_target_banner,
        data_source,
        ep,
        get_pg_connection,
        hc,
        hu,
        is_production_db,
        mo,
        pl,
        sys,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # ITSM TF-IDF HPO Advisor

    TF-IDF-specific sweep-to-sweep guidance (`tf1-3`). Split out from `eda/hpo_advisor.py`
    because TF-IDF's shape is fundamentally different from the transformer families it
    covers: every trial logs a **per-head** F1 (`f1__{head}__all__m`), never a pooled global
    metric, and its 4 classifier models (svm / logreg_saga / logreg_lbfgs / cnb) mostly don't
    share a hyperparameter space (`clf__C` vs `clf__alpha`, ...). Pick a head below (the
    metric everything is scored against) and a model (whose param space is actually being
    analyzed) before the freeze/tune/clip/exploration cells make sense.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    # The shared inventory of every experiment's runs (eda/_inventory_helpers.py).
    import _inventory_helpers as _inv

    _inv.section(mo, _inv.read_inventory(mo.notebook_location() / "public" / "precomputed"))
    return


@app.cell
def _(data_source):
    # The data-source radio, built here so the form cell below can read its default (marimo
    # forbids reading an element's value in the cell that creates it).
    data_source_picker = data_source.render_data_source_picker(snapshot=True)
    return (data_source_picker,)


@app.cell
def _(STAGES, data_source_picker, mo):
    # What to load, in one form: the data source and the stages are read together when "Load"
    # is pressed, so picking both costs one reload. Until the first press the defaults apply:
    # tf2 (about 10k trials). tf1 alone is about 130k trials: every section rebuilds its
    # Reporters for what is loaded, and a browser export recomputes that on page load.
    load_defaults = {"source": data_source_picker.value, "stages": ["tf2"]}
    load_form = mo.md("{source}\n\n{stages}").batch(
        source=data_source_picker,
        stages=mo.ui.multiselect([s for s in STAGES if s[:2] == "tf"], value=load_defaults["stages"],
                                 label="Stage (what to load)"),
    ).form(submit_button_label="Load", bordered=False)
    load_form
    return load_defaults, load_form


@app.cell
def _(data_source, load_defaults, load_form):
    # The submitted choice (the defaults before the first submit). db_target_label
    # ({"production", "docker_test"}) is part of every cache key below, so switching the
    # source never serves a partition loaded from the other one (see
    # data_source.apply_data_source's docstring).
    _choice = load_form.value or load_defaults
    db_target_label = data_source.apply_data_source(_choice["source"])
    uses_snapshot = data_source.uses_snapshot(_choice["source"])
    picked_stages = sorted(_choice["stages"])
    return db_target_label, picked_stages, uses_snapshot


@app.cell(hide_code=True)
def _(db_target_banner, db_target_label, is_production_db, mo, uses_snapshot):
    # No live-DB banner when the published snapshot is the source (always in the browser).
    if uses_snapshot:
        _banner = mo.callout(mo.md(f"**Precomputed snapshot** (`{db_target_label}`), no live DB."), kind="info")
    else:
        _banner = mo.callout(
            mo.md(f"**Connected to:** `{db_target_banner()}` (`{db_target_label}`)"),
            kind="danger" if is_production_db() else "success",
        )
    _banner
    return


@app.cell(hide_code=True)
def theme_switch_ui(ep, mo):
    theme_switch = ep.theme_switch(mo)
    theme_switch
    return (theme_switch,)


@app.cell
def _():
    # Every (source, stage) partition loaded so far in this session. This cell has no inputs,
    # so it runs once and the dict outlives every reload: re-picking a stage loaded earlier
    # (tf1 above all) reads nothing again. mo.persistent_cache would not do this in a browser
    # (its store lives in Pyodide's empty in-memory filesystem), a dict held by a cell does.
    loaded_partitions = {}
    return (loaded_partitions,)


@app.cell
def _(
    EXPERIMENT_TFIDF,
    db_target_label,
    get_pg_connection,
    hu,
    loaded_partitions,
    mo,
    picked_stages,
    uses_snapshot,
):
    # Where load_trial_pair_raw reads from: the form's data source. "Published snapshot" is
    # the trimmed MLflow mirror staged by `python -m scripts.precompute_hpo_cache --only
    # mlflow_trim` (the same tables, cut to what this notebook reads); it is the only option in
    # a browser and natively the default whenever it is staged, so an `--execute` export bakes
    # from exactly the data the browser later reads. Both sources give the same frames for the
    # same call, so the browser shows every trial (nothing is sampled) and the same numbers as
    # a live session. One load per stage partition, kept in loaded_partitions; the selection is
    # their concatenation, which equals one call over all of them (every per-run column is per
    # parent, and a parent belongs to one stage). verify_params/verify_metrics=True is what
    # surfaces the fake-head collapse and the pre-rewrite missing-metric gap as explicit rows
    # (runs.params_missing / metrics rows with a null value) rather than silently absent data.
    # The pivot to wide form happens later, per cell slice, never over the whole load: a
    # full-stage pivot of tf1 is what exhausted Pyodide's heap before.
    from src.tracking.trial_frames import TrialTables as _TrialTables
    from src.tracking.trial_frames import load_trial_pair_raw as _load_trial_pair_raw

    @mo.persistent_cache
    def _load_live(_stage: str, _db_target: str):
        # _db_target is unused in the body: it only widens the cache key (see
        # data_source.apply_data_source's docstring).
        return _load_trial_pair_raw(
            get_pg_connection, EXPERIMENT_TFIDF, {"stage": [_stage]}, verify_params=True, verify_metrics=True,
        )

    _trim_dir = mo.notebook_location() / "public" / "precomputed" / "mlflow_trim" / db_target_label
    _source_key = f"snapshot:{_trim_dir}" if uses_snapshot else f"live:{db_target_label}"
    _frames, _reused = [], 0
    for _stage in picked_stages:
        _key = (_source_key, _stage)
        if _key in loaded_partitions:
            _reused += 1
        elif uses_snapshot:
            try:
                # Only this stage's partition (plus the parents) is read.
                _tbl = _TrialTables.from_dir(_trim_dir, EXPERIMENT_TFIDF, [_stage])
                loaded_partitions[_key] = _load_trial_pair_raw(
                    _tbl, EXPERIMENT_TFIDF, {"stage": [_stage]}, verify_params=True, verify_metrics=True,
                )
            except Exception as _exc:  # pylint: disable=broad-exception-caught  (shown, then skipped)
                mo.output.append(mo.md(f"*(snapshot load of `{_stage}` failed: {_exc!r}; skipped)*"))
                continue
        else:
            loaded_partitions[_key] = _load_live(_stage, db_target_label)
        _frames.append(loaded_partitions[_key])
    trials_raw = hu.concat_trial_frames(_frames) if picked_stages else None
    _n_children = trials_raw.runs.height if trials_raw is not None else 0
    _n_parents = trials_raw.runs["parent_run_id"].n_unique() if _n_children else 0
    print(f"Loaded {_n_children} child runs from {_n_parents} parent runs "
          f"({_reused} of {len(picked_stages)} stage partitions from this session's cache).")
    if trials_raw is not None and "params_complete" in trials_raw.runs.columns:
        _n_incomplete = int((~trials_raw.runs["params_complete"]).sum())
        if _n_incomplete:
            print(f"  {_n_incomplete} child run(s) missing at least one required param.")
    return (trials_raw,)


@app.cell
def _(mo, trials_raw):
    if trials_raw is None or trials_raw.runs.is_empty():
        mo.stop(True, mo.callout(mo.md("_No trial data loaded — pick a stage above._"), kind="warn"))
    return


@app.cell
def _(mo, trials_raw):
    _corpora = sorted(trials_raw.runs["corpus"].drop_nulls().unique().to_list())
    corpus_picker = mo.ui.multiselect(_corpora, value=_corpora, label="Corpus")
    corpus_picker
    return (corpus_picker,)


@app.cell
def _(corpus_picker, mo, pl, trials_raw):
    _in_corpus = trials_raw.runs.filter(
        pl.col("corpus").is_in(corpus_picker.value) & pl.col("head").is_not_null() & (pl.col("head") != "")
    )
    _heads = sorted(_in_corpus["head"].unique().to_list()) if not _in_corpus.is_empty() else []
    if not _heads:
        mo.stop(True, mo.callout(mo.md("_No head-tagged trials in the current corpus selection._"), kind="warn"))
    head_picker = mo.ui.radio(options=_heads, value=_heads[0], label="Head (determines the target metric)")
    head_picker
    return (head_picker,)


@app.cell
def _(corpus_picker, head_picker, mo, pl, trials_raw):
    # df_head keeps trials_raw.runs' dense columns plus exactly ONE joined-in
    # metric column (target_col) -- a narrow filter+join against the long-form
    # metrics frame, not a full pivot. metrics.value is a real, non-NaN NULL for
    # an expected-but-missing metric (the source SQL already folds is_nan into
    # NULL -- see src/tracking/trial_frames.py's _query_db), so the post-join
    # is_not_null() filter is exactly equivalent to the original's
    # `col(target_col).is_not_null() if target_col in df_trials.columns` guard.
    target_col = f"f1__{head_picker.value}__all__m"
    _sub = trials_raw.runs.filter(
        pl.col("corpus").is_in(corpus_picker.value)
        & (pl.col("head") == head_picker.value)
        & (pl.col("status") != "FAILED")
    )
    _metric_vals = trials_raw.metrics.filter(pl.col("metric") == target_col).select(
        "run_id", pl.col("value").alias(target_col)
    )
    df_head = _sub.join(_metric_vals, on="run_id", how="inner")
    if df_head.is_empty():
        mo.stop(True, mo.callout(mo.md(f"_No trials with a populated `{target_col}` for this head/corpus selection._"), kind="warn"))
    return df_head, target_col


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Coverage — is this the head/corpus a run actually covers?
    """)
    return


@app.cell
def _(CORPUS_SPECS, corpus_picker, hu, mo, pl, trials_raw):
    # head_coverage is the direct detector for the queue/flattened collapse:
    # it compares each corpus's DECLARED heads (CorpusSpec.head_classes) against
    # heads that actually have a real metric, so a corpus sweeping a head it
    # never declared - the fake-head bug this rewrite fixes - shows up here
    # rather than silently inflating every other table's trial counts.
    # head_coverage's own contract needs a wide df (it checks column presence
    # per declared head) -- built here as a small, per-corpus, f1-metrics-only
    # pivot (never the full precomputed domain) via hu.to_wide() on a scoped
    # TrialFrames, matching that function's own documented "filter to the keys
    # you need and pivot just those" contract.
    _cov_parts = []
    for _c in corpus_picker.value:
        if _c not in CORPUS_SPECS:
            continue
        _runs_c = trials_raw.runs.filter(pl.col("corpus") == _c)
        # head_coverage only ever checks a `f1__{head}__all__m`-shaped column name --
        # str.starts_with("f1__") alone also matches per-language breakdowns, which
        # nothing here needs and which meaningfully widens the pivot for no reason.
        _metrics_c = trials_raw.metrics.filter(
            pl.col("run_id").is_in(_runs_c["run_id"].to_list())
            & pl.col("metric").str.starts_with("f1__") & pl.col("metric").str.ends_with("__all__m")
        )
        _wide_c = hu.to_wide(hu.TrialFrames(runs=_runs_c, metrics=_metrics_c, params=pl.DataFrame()))
        _cov_parts.append(hu.head_coverage(_wide_c, _c, CORPUS_SPECS))
    coverage_df = pl.concat(_cov_parts, how="diagonal_relaxed") if _cov_parts else pl.DataFrame()
    if coverage_df.is_empty():
        mo.stop(True, mo.callout(mo.md("_No coverage data for the selected corpora._"), kind="neutral"))
    mo.ui.table(coverage_df, label="Declared vs. observed heads, per corpus")
    return


@app.cell
def _(CORPUS_SPECS, corpus_picker, mo, pl, trials_raw):
    # head_coverage (above) only iterates a corpus's DECLARED heads, so it
    # cannot show the collapse bug by construction - this checks the other
    # direction directly: any head tag present in the data that the corpus does
    # not declare at all (the TF-IDF head-collapse bug that db_migrate repaired).
    _undeclared_rows = []
    for _c in corpus_picker.value:
        _spec = CORPUS_SPECS.get(_c)
        if _spec is None:
            continue
        _declared = set(_spec.head_names)
        _seen = (
            trials_raw.runs.filter(pl.col("corpus") == _c)["head"]
            .drop_nulls().unique().to_list()
        )
        for _h in _seen:
            if _h and _h not in _declared:
                _undeclared_rows.append({"corpus": _c, "head": _h})
    _ = (
        mo.callout(
            mo.md(
                "**Undeclared heads with real data:** "
                f"{pl.DataFrame(_undeclared_rows).to_dicts()}. "
                "This is the queue/flattened collapse signature — "
                "run src/tracking/db_migrate.py before trusting any table below."
            ),
            kind="danger",
        )
        if _undeclared_rows
        else None
    )
    _
    return


@app.cell
def _(df_head, mo, pl, target_col):
    mo.md(f"## Summary — best `{target_col}` per (corpus, model, stage)")
    summary_df = (
        df_head.group_by(["corpus", "model_name", "stage"])
        .agg(
            pl.col(target_col).max().alias("best_f1"),
            pl.col(target_col).quantile(0.25).alias("p25_f1"),
            pl.col(target_col).quantile(0.75).alias("p75_f1"),
            pl.len().alias("n_trials"),
        )
        .sort(["corpus", "model_name", "stage"])
    )
    mo.ui.table(summary_df, label="Best trial per group")
    return (summary_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Stage progression

    One panel per corpus (named above it). Within each phase the classifiers sit side by
    side, one colour each: the dot is the best trial's F1 and the vertical bar the
    trial-level p25-p75 spread. The y-axis is anchored at 0.
    """)
    return


@app.cell
def _(hc, mo, pl, summary_df, theme_switch):
    _prog = summary_df.with_columns(pl.col("stage").str.slice(-1).cast(pl.Int64).alias("phase"))
    _fig = (
        hc.plot_progression(_prog, color_col="model_name", style_col="corpus", dark=theme_switch.value)
        if not _prog.is_empty() else None
    )
    _fig if _fig is not None else mo.callout(mo.md("_No data to plot._"), kind="neutral")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Model competitiveness — every loaded stage x corpus at a glance

    One tab per (stage, corpus). Each bar is one TF-IDF classifier (solver) over the heads
    (label targets) it was compared on, split into the shares it won outright, tied for best
    within the margin, or was beaten in. Beside it: the resulting recommendation (BEST / KEEP /
    DROP / INSUFFICIENT), the solver's mean score across heads and the heads it won. Solvers
    are listed alphabetically, so every tab has the same rows. The recommendation counts
    heads won, so a solver can be BEST with a lower mean score than one that wins fewer heads.
    This fits Reporters, so it waits for **Compute statistics** below.
    """)
    return


@app.cell
def _(
    ReportOptions,
    Reporter,
    corpus_picker,
    hc,
    mo,
    picked_stages,
    stats_alpha,
    stats_margin,
    stats_requested,
    theme_switch,
    trials_raw,
):
    @mo.persistent_cache
    def _solver_selection(_stage: str, _cor: str, _margin: float, _alpha: float):
        return Reporter.solver_selection(
            trials_raw, _stage, _cor,
            options=ReportOptions(margin=_margin, conformal_alpha=_alpha),
        )

    # (stage, corpus) are mutually-exclusive peer facets the reader picks between, not a grid to
    # scan all at once - mo.ui.tabs replaces the earlier wrapping mo.hstack grid of full panels.
    _panels = {}
    for _stage in (picked_stages if stats_requested else []):
        for _cor in sorted(corpus_picker.value):
            try:
                _solver_df = _solver_selection(_stage, _cor, stats_margin, stats_alpha)
            except ValueError:
                continue
            if _solver_df.is_empty():
                continue
            _panels[f"{_stage} / {_cor}"] = hc.solver_selection_chart(_solver_df, dark=theme_switch.value)

    (
        mo.ui.tabs(_panels) if _panels
        else mo.callout(mo.md("_Press **Compute statistics** below._"), kind="neutral") if not stats_requested
        else mo.callout(mo.md("_No solver-selection data for the loaded stages/corpora._"), kind="neutral")
    )
    return


@app.cell
def _(df_head, mo, pl):
    _models = sorted(
        df_head.filter(pl.col("model_name").is_not_null() & (pl.col("model_name") != ""))["model_name"]
        .unique().to_list()
    )
    if not _models:
        mo.stop(True, mo.callout(mo.md("_No model_name tag on these trials._"), kind="warn"))
    # Multiselect (not radio) - models are peer facets like corpus, rendered as tabs
    # below, not a single "analyze one at a time" pick. Defaults to just the first
    # model (unlike corpus_picker's "all"): each additional model multiplies every
    # downstream Reporter/BayesEvaluator/GP-fit build by one more, and TF-IDF's 4
    # classifiers mostly don't share a param space anyway (clf__C vs clf__alpha), so
    # there's rarely a reason to look at more than one or two at once.
    model_picker = mo.ui.multiselect(
        options=_models, value=[_models[0]],
        label="Classifiers to analyse",
    )
    mo.vstack([
        mo.md(
            "## Model + stage — freeze/tune, clip, and exploration\n\n"
            f"The sections below analyse one classifier at a time by default ({_models[0]}). Add "
            f"more ({', '.join(_models[1:])}) in this picker; each one adds its own tab to every "
            "section and takes a while to recompute in the browser. The same picker is repeated "
            "next to the stage picker under *Stage detail*."
        ),
        model_picker,
    ])
    return (model_picker,)


@app.cell
def _(df_head, mo):
    # Every loaded tf-stage becomes its own top-level tab further down (fixed tf1→tf2→tf3
    # order, restricted to whatever's actually in df_head) -- replaces the old prev/next
    # phase-button single-stage picker, so switching stages is a click, never a re-run.
    STAGES_LOADED = sorted(df_head["stage"].drop_nulls().unique().to_list())
    mo.md(f"**Stages loaded:** {', '.join(f'`{_s}`' for _s in STAGES_LOADED) if STAGES_LOADED else '_none_'}")
    return (STAGES_LOADED,)


@app.cell
def _(STAGES_LOADED, df_head, hu, model_picker, pl, trials_raw):
    # One src_df per (stage, selected model), never pooled across models - unlike corpus
    # (same param space, different data), different TF-IDF models have genuinely
    # different param spaces (clf__C vs clf__alpha), so a pooled frame would mix
    # incomparable axes. Downstream (exploration map, convergence, best-trial)
    # needs real param_* columns by name, so each src_df gets its params pivoted
    # here -- but only for this (stage, model)'s own already-small run set, not
    # the full precomputed domain, via hu.to_wide() on a scoped TrialFrames
    # (metrics left empty: target_col is already a plain column on df_head). Eager
    # across every loaded stage -- build_reporter-style caching elsewhere means
    # revisiting a stage's tab later is free.
    src_dfs_by_stage = {}
    for _stage in STAGES_LOADED:
        _src_dfs = {}
        for _m in model_picker.value:
            _filtered = df_head.filter((pl.col("stage") == _stage) & (pl.col("model_name") == _m))
            if _filtered.is_empty():
                _src_dfs[_m] = _filtered
                continue
            _params_m = trials_raw.params.filter(pl.col("run_id").is_in(_filtered["run_id"].to_list()))
            _src_dfs[_m] = hu.to_wide(hu.TrialFrames(runs=_filtered, metrics=pl.DataFrame(), params=_params_m))
        src_dfs_by_stage[_stage] = _src_dfs
    return (src_dfs_by_stage,)


@app.cell
def _(mo, src_dfs_by_stage):
    if not any(
        not _df.is_empty() for _src_dfs in src_dfs_by_stage.values() for _df in _src_dfs.values()
    ):
        mo.stop(True, mo.callout(
            mo.md("_No trials for any selected model/stage — pick a different model, or load more stages above._"),
            kind="neutral",
        ))
    return


@app.cell
def _(mo):
    # The statistics settings are one form: every section that fits a Reporter (solver
    # selection, clip / widen, the Bayesian cross-check, the GP optimum, config ties,
    # interactions, model comparison, diagnostics) waits for "Compute statistics" and then
    # keeps the submitted settings, so moving a slider refits nothing until the next press.
    stats_defaults = {"margin": 0.01, "alpha": 0.10}
    stats_form = mo.md("{margin} {alpha}").batch(
        margin=mo.ui.slider(0.0, 0.05, value=stats_defaults["margin"], step=0.005,
                            label="Freeze a param when its F1 swing is below"),
        alpha=mo.ui.slider(
            0.02, 0.30, value=stats_defaults["alpha"], step=0.02,
            label="Conformal alpha (1-alpha coverage, feeds the config-winner conformal set)",
        ),
    ).form(submit_button_label="Compute statistics", bordered=False)
    stats_form
    return stats_defaults, stats_form


@app.cell
def _(stats_defaults, stats_form):
    # The submitted statistics settings (the defaults before the first press).
    _choice = stats_form.value or stats_defaults
    stats_requested = stats_form.value is not None
    stats_margin = float(_choice["margin"])
    stats_alpha = float(_choice["alpha"])
    return stats_alpha, stats_margin, stats_requested


@app.cell
def _(
    STAGES_LOADED,
    ReportOptions,
    Reporter,
    corpus_picker,
    head_picker,
    mo,
    model_picker,
    stats_alpha,
    stats_margin,
    stats_requested,
    trials_raw,
):
    # Reporter.build takes exactly one corpus and requires an explicit head for tfidf (it
    # trains one independent pipeline per head, so no single config spans heads) - one
    # Reporter per (stage, model, corpus), all peer facets (same pattern the solver-selection
    # cells already use), not a single-selection gate. Keyed by stage -> (model, corpus)
    # tuple, so every downstream cell shares one flat per-stage iteration shape. The cache is
    # a dict held by this cell: it works in a browser (mo.persistent_cache stores nothing
    # there) and is dropped whenever trials_raw changes. Before "Compute statistics" every
    # stage gets an empty dict, which each downstream section reads as "press the button";
    # no mo.stop here, which would blank the shared stage tabs.
    _built = {}

    def build_reporter(_stage: str, _name: str, _cor: str, _head: str, _margin: float, _alpha: float):
        _key = (_stage, _name, _cor, _head, _margin, _alpha)
        if _key not in _built:
            try:
                _built[_key] = Reporter.build(
                    trials_raw, _stage, _cor, _name,
                    head=_head, options=ReportOptions(margin=_margin, conformal_alpha=_alpha),
                )
            except ValueError as _exc:
                _built[_key] = _exc
        if isinstance(_built[_key], ValueError):
            raise _built[_key]
        return _built[_key]

    def _reporters_for_stage(_stage):
        _reps = {}
        if not stats_requested:
            return _reps
        for _name in model_picker.value:
            for _cor in sorted(corpus_picker.value):
                try:
                    _reps[(_name, _cor)] = build_reporter(
                        _stage, _name, _cor, head_picker.value, stats_margin, stats_alpha,
                    )
                except ValueError:
                    continue
        return _reps

    reporters_by_stage = {_stage: _reporters_for_stage(_stage) for _stage in STAGES_LOADED}
    (
        mo.callout(mo.md("_Press **Compute statistics** above: the sections below fit one Reporter "
                         "per selected classifier, corpus and stage._"), kind="neutral")
        if not stats_requested
        else mo.callout(mo.md("_No Reporter buildable for any selected model/corpus/stage._"), kind="neutral")
        if not any(reporters_by_stage.values()) else None
    )
    return (build_reporter, reporters_by_stage)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Clip / widen suggestions

    Continuous (log_uniform/uniform, e.g. `clf__C`, `clf__alpha`, `tfidf__min_df`) params
    only. Categorical/choice params (`tfidf__ngram_range`, `tfidf__sublinear_tf`, ...)
    have no range to narrow: see the exploration map's heatmap below instead.
    """)
    return


@app.cell
def _(STAGES_LOADED, mo, pl, reporters_by_stage):
    # range_resolution() measures against this model's EFFECTIVE (as-swept) range, which
    # matters more here than anywhere else: tf2/tf3 ranges are derived by IQR-narrowing from
    # the previous phase's winner (src/hpo/hpo_config_selection.resolve_stage_config), so the
    # declared range stops being the right reference the moment a phase narrows. One
    # range_resolution() per (stage, model, corpus) - all peer facets, never pooled.
    def _for_stage(_stage):
        _clip_dfs = {}
        _panels = {}
        for (_name, _cor), _rep in reporters_by_stage.get(_stage, {}).items():
            _cdf = _rep.range_resolution()
            if _cdf.is_empty():
                continue
            _cdf = _cdf.with_columns(pl.col("axis").alias("param"))
            _clip_dfs[(_name, _cor)] = _cdf
            _n_flag = int((_cdf["range_action"] != "HOLD").sum())
            _panels[f"{_name} / {_cor}"] = mo.ui.table(_cdf, label=f"Clip / widen suggestions — {_n_flag} param(s) flagged")
        _view = (
            mo.ui.tabs(_panels) if _panels
            else mo.callout(mo.md("_No continuous params (or not enough spread) for this model/stage, or **Compute statistics** not pressed yet._"), kind="neutral")
        )
        return _clip_dfs, _view

    _built = {_stage: _for_stage(_stage) for _stage in STAGES_LOADED}
    clip_dfs_by_stage = {_stage: _cdfs for _stage, (_cdfs, _view) in _built.items()}
    clip_view = {_stage: _view for _stage, (_cdfs, _view) in _built.items()}
    return clip_dfs_by_stage, clip_view


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Bayesian cross-check — does a probabilistic model agree?

    `src/evaluation/hpo_bayes.py`'s `BayesEvaluator`. Two fast (non-MCMC) methods run here, eagerly,
    for every stage:

    - **Continuous params** (`clf__C`, `clf__alpha`, `tfidf__min_df`, ...) —
      `gp_optimum()`'s posterior-mean argmax location and credible interval, cross-checked
      against the Clip / widen suggestion above (`agrees`).
    - **Categorical params** (`tfidf__ngram_range`, `tfidf__sublinear_tf`, ...) —
      `bayesian_ridge_levels()`'s absolute posterior mean/CI per level, with `agrees`
      against whichever level `range_resolution`'s own axis-level winner favors.

    The remaining, genuinely MCMC (`pymc`) methods — `hierarchical_level_effects`,
    `hierarchical_interaction`, `optuna_importance`, `config_win_probabilities` — stay
    behind the **"Compute Bayesian deep-dive"** button per stage further down, since each
    is a real fit per param per cell that can block for minutes.
    """)
    return


@app.cell
def _(STAGES_LOADED, BayesEvaluator, BayesOptions, mo, pl, reporters_by_stage, trials_raw):
    def _for_stage(_stage):
        _bayes_evaluators = {}
        _panels = {}
        for (_name, _cor), _rep in reporters_by_stage.get(_stage, {}).items():
            _bayes = BayesEvaluator.build(
                trials_raw, _rep.stage, _rep.corpus, _rep.model_name, head=_rep.head,
                options=BayesOptions(seed=_rep.options.seed), reporter=_rep,
            )
            _bayes_evaluators[(_name, _cor)] = _bayes
            _prep = _rep.prepared
            _levels_df = _rep.axis_levels()
            _winners = (
                {r["axis"]: r["level"] for r in _levels_df.filter(pl.col("is_winner")).select("axis", "level").rows(named=True)}
                if not _levels_df.is_empty() else {}
            )
            _rows = []
            for _axis in _prep.discrete_axes:
                _ridge = _bayes.bayesian_ridge_levels(_axis)
                if _ridge.is_empty():
                    continue
                _best = _ridge.sort("absolute_posterior_mean", descending=True).row(0, named=True)
                _rows.append({
                    "param": _axis, "kind": "discrete", "leading_level": _best["level"],
                    "point_estimate": _best["absolute_posterior_mean"],
                    "ci_lo": _best["ci_lo"], "ci_hi": _best["ci_hi"],
                    "classical_winner": _winners.get(_axis, ""),
                    "agrees": _winners.get(_axis) == _best["level"],
                })
            for _axis in _prep.continuous_axes:
                _gp = _bayes.gp_optimum(_axis)
                if _gp.n_samples == 0:
                    continue
                _rows.append({
                    "param": _axis, "kind": "continuous", "leading_level": "",
                    "point_estimate": _gp.posterior_mean_argmax,
                    "ci_lo": _gp.ci_lo, "ci_hi": _gp.ci_hi,
                    "classical_winner": "", "agrees": _gp.agrees_with_reporter_range,
                })
            _bdf = pl.DataFrame(_rows) if _rows else pl.DataFrame()
            if not _bdf.is_empty():
                _panels[f"{_name} / {_cor}"] = mo.ui.table(_bdf, label="Bayesian cross-check per param", selection=None)

        _view = (
            mo.ui.tabs(_panels) if _panels
            else mo.callout(mo.md("_No discrete/continuous param to cross-check for any selected model/corpus, or **Compute statistics** not pressed yet._"), kind="neutral")
        )
        return _bayes_evaluators, _view

    _built = {_stage: _for_stage(_stage) for _stage in STAGES_LOADED}
    bayes_evaluators_by_stage = {_stage: _ev for _stage, (_ev, _view) in _built.items()}
    bayes_view = {_stage: _view for _stage, (_ev, _view) in _built.items()}
    return bayes_evaluators_by_stage, bayes_view


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    #### Bayesian deep-dive (MCMC) — gated, per stage

    `hierarchical_level_effects()`/`hierarchical_interaction()`, `optuna_importance()`, and
    `config_win_probabilities()` — previously never called from this notebook either. Each
    is a real `pymc`/Optuna-bootstrap fit, so press the button below per stage.
    """)
    return


@app.cell
def _(STAGES_LOADED, mo):
    run_bayes_deepdive = mo.ui.dictionary({
        _stage: mo.ui.run_button(label=f"Compute Bayesian deep-dive — {_stage}")
        for _stage in STAGES_LOADED
    })
    run_bayes_deepdive
    return (run_bayes_deepdive,)


@app.cell
def _(
    BayesEvaluator,
    BayesOptions,
    STAGES_LOADED,
    build_reporter,
    stats_alpha,
    stats_margin,
    head_picker,
    mo,
    pl,
    reporters_by_stage,
    run_bayes_deepdive,
    trials_raw,
):
    # build_reporter is called fresh inside the cached function (not read off the
    # already-built reporters_by_stage closure) so margin/alpha stay part of this
    # cache's own key -- see eda/hpo_advisor.py's identical comment for why.
    @mo.persistent_cache
    def _deepdive_for_cell(_stage: str, _name: str, _cor: str, _margin: float, _alpha: float):
        try:
            _rep = build_reporter(_stage, _name, _cor, head_picker.value, _margin, _alpha)
        except ValueError:
            return None
        _bayes = BayesEvaluator.build(
            trials_raw, _stage, _cor, _name, head=head_picker.value,
            options=BayesOptions(seed=_rep.options.seed), reporter=_rep,
        )
        _prep = _rep.prepared
        _level_rows = [_bayes.hierarchical_level_effects(_a) for _a in _prep.discrete_axes]
        _level_df = pl.concat([_d for _d in _level_rows if not _d.is_empty()], how="diagonal_relaxed") if _level_rows else pl.DataFrame()
        _axes = list(_prep.discrete_axes)
        _inter_rows = [
            _bayes.hierarchical_interaction(_a, _b)
            for _i, _a in enumerate(_axes) for _b in _axes[_i + 1:]
        ]
        _inter_df = pl.concat([_d for _d in _inter_rows if not _d.is_empty()], how="diagonal_relaxed") if _inter_rows else pl.DataFrame()
        _importance = _bayes.optuna_importance("fanova")
        _win_prob = _bayes.config_win_probabilities()
        return {
            "level_effects": _level_df, "interactions": _inter_df,
            "importance": _importance, "win_prob": _win_prob,
        }

    def _view_for_stage(_stage):
        if not run_bayes_deepdive.value.get(_stage):
            return mo.callout(mo.md(f"_Press **Compute Bayesian deep-dive — {_stage}** above._"), kind="neutral")
        _margin = stats_margin
        _alpha = stats_alpha
        _cards = {}
        for _name, _cor in reporters_by_stage.get(_stage, {}):
            _res = _deepdive_for_cell(_stage, _name, _cor, _margin, _alpha)
            if _res is None:
                continue
            _blocks = []
            if not _res["level_effects"].is_empty():
                _blocks.append(mo.ui.table(_res["level_effects"], label="Hierarchical level effects", selection=None))
            if not _res["interactions"].is_empty():
                _blocks.append(mo.ui.table(_res["interactions"], label="Hierarchical pairwise interactions", selection=None))
            if not _res["importance"].is_empty():
                _blocks.append(mo.ui.table(_res["importance"], label="Optuna fANOVA importance", selection=None))
            if not _res["win_prob"].is_empty():
                _blocks.append(mo.ui.table(_res["win_prob"], label="Posterior p_best per configuration", selection=None))
            _cards[f"{_name} / {_cor}"] = (
                mo.vstack(_blocks, gap="0.5rem") if _blocks
                else mo.callout(mo.md("_Nothing estimable for this cell._"), kind="neutral")
            )
        return mo.ui.tabs(_cards) if _cards else mo.callout(mo.md("_No cell selected above, or **Compute statistics** not pressed yet._"), kind="neutral")

    bayes_deepdive_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (bayes_deepdive_view,)


@app.cell(hide_code=True)
def continuous_optimum_md(mo):
    mo.md("""
    ### Continuous-param optimum — where does the Bayesian posterior actually peak?

    `gp_curve()`/`gp_optimum()` per continuous param, per corpus: trial scatter + GP
    posterior mean line + uncertainty band + the directly-labeled argmax, against the
    declared (EFFECTIVE, as-swept) range and — where `range_resolution()` proposes an
    actual narrowing (not `HOLD`) — the proposed clip band. Complements the Bayesian
    cross-check table above with the actual shape of the posterior, not just its argmax.
    """)
    return


@app.cell
def continuous_optimum_charts(
    STAGES_LOADED,
    bayes_evaluators_by_stage,
    clip_dfs_by_stage,
    hc,
    hu,
    mo,
    pl,
    reporters_by_stage,
    stats_requested,
    target_col,
    theme_switch,
):
    def _view_for_stage(_stage):
        if not stats_requested:
            return mo.callout(mo.md("_Press **Compute statistics** above to fit this section._"), kind="neutral")
        _panels = {}
        for (_name, _cor), _rep in reporters_by_stage.get(_stage, {}).items():
            _bayes = bayes_evaluators_by_stage.get(_stage, {}).get((_name, _cor))
            if _bayes is None:
                continue
            _prep = _rep.prepared
            _cdf = clip_dfs_by_stage.get(_stage, {}).get((_name, _cor), pl.DataFrame())
            _charts = {}
            for _axis in _prep.continuous_axes:
                _optimum = _bayes.gp_optimum(_axis)
                if _optimum.n_samples == 0:
                    continue
                _curve = _bayes.gp_curve(_axis)
                _points = pl.DataFrame({
                    "x": _prep.dm[_axis].cast(pl.Float64).to_numpy(),
                    "y": _prep.dm["y"].to_numpy(),
                })
                _curve_df = pl.DataFrame({"x": _curve.grid, "mean": _curve.mean, "std": _curve.std})
                _argmax_y = max(_curve.mean)
                _kind = _prep.cont_specs[_axis][0]
                _proposed = None
                _row = _cdf.filter(pl.col("axis") == _axis) if not _cdf.is_empty() else pl.DataFrame()
                if not _row.is_empty() and _row.row(0, named=True)["range_action"] != "HOLD":
                    _r = _row.row(0, named=True)
                    _proposed = (float(_r["proposed_lo"]), float(_r["proposed_hi"]))
                _charts[_axis] = hc.continuous_optimum_chart(
                    _points, _curve_df, argmax_x=_optimum.posterior_mean_argmax, argmax_y=_argmax_y,
                    declared_range=(_optimum.grid_lo, _optimum.grid_hi), proposed_range=_proposed,
                    axis=_axis, target_col=target_col, log_x=hu.is_log_scale(_kind), dark=theme_switch.value,
                )
            if _charts:
                _panels[f"{_name} / {_cor}"] = mo.ui.tabs(_charts)

        return (
            mo.ui.tabs(_panels) if _panels
            else mo.callout(mo.md("_No continuous param with enough trials for a GP fit, for any selected model/corpus._"), kind="neutral")
        )

    continuous_optimum_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (continuous_optimum_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Hyperparameter-space exploration map
    """)
    return


@app.cell
def _(STAGES_LOADED, clip_dfs_by_stage, hu, mo, pl, src_dfs_by_stage):
    # One x/y picker pair PER (stage, model), never pooled - a model's param candidates
    # (and the clip_dfs ranking that seeds the default x/y) only mean something within
    # that model's own space, unlike corpus (same space, poolable).
    def _pickers_for_stage(_stage):
        _src_dfs = src_dfs_by_stage[_stage]
        _clip_dfs = clip_dfs_by_stage.get(_stage, {})
        _pickers = {}
        for _name, _src in _src_dfs.items():
            if _src.is_empty():
                continue
            _candidates = hu.numeric_candidates(_src) + hu.categorical_candidates(_src)
            if len(_candidates) < 2:
                continue
            _short = [c.replace("param_", "") for c in _candidates]
            # Cosmetic default (x, y) only. Ranked off this model's OWN clip_dfs entries
            # (pooled across its selected corpora, which do share a param space),
            # narrowest good-region first.
            _model_clip_dfs = [_cdf for (_m, _c), _cdf in _clip_dfs.items() if _m == _name]
            _clip_df = _model_clip_dfs[0] if _model_clip_dfs else pl.DataFrame()
            _ranked = (
                _clip_df.filter(pl.col("param").is_in(_short))
                .sort("span_ratio", nulls_last=True)["param"].to_list()
                if not _clip_df.is_empty() else []
            )
            _default_x = f"param_{_ranked[0]}" if len(_ranked) >= 1 else _candidates[0]
            _default_y = f"param_{_ranked[1]}" if len(_ranked) >= 2 else _candidates[1]
            _x = mo.ui.dropdown(options=_candidates, value=_default_x, label="x")
            _y = mo.ui.dropdown(options=_candidates, value=_default_y, label="y")
            _pickers[_name] = (_x, _y)
        return _pickers

    exploration_pickers_by_stage = {_stage: _pickers_for_stage(_stage) for _stage in STAGES_LOADED}
    exploration_controls_view = {
        _stage: (
            mo.ui.tabs({
                _name: mo.hstack([_x, _y], gap=2)
                for _name, (_x, _y) in _pickers.items()
            }) if _pickers
            else mo.callout(mo.md("_Need at least 2 params to build a 2D map for any selected model._"), kind="neutral")
        )
        for _stage, _pickers in exploration_pickers_by_stage.items()
    }
    return exploration_controls_view, exploration_pickers_by_stage


@app.cell
def _(STAGES_LOADED, exploration_pickers_by_stage, hc, mo, src_dfs_by_stage, target_col, theme_switch):
    # The binned cells of the coverage grid as a matrix (quantile bins on a continuous axis,
    # exact values on a choice axis): the same cells and counts as the grid's table below.
    def _view_for_stage(_stage):
        _panels = {}
        for _name, (_x, _y) in exploration_pickers_by_stage.get(_stage, {}).items():
            _chart = hc.exploration_chart(src_dfs_by_stage[_stage][_name], _x.value, _y.value, target_col,
                                          dark=theme_switch.value)
            if _chart is not None:
                _panels[_name] = _chart
        return mo.ui.tabs(_panels) if _panels else mo.callout(mo.md("_No map available._"), kind="neutral")

    exploration_map_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (exploration_map_view,)


@app.cell
def _(STAGES_LOADED, exploration_pickers_by_stage, hu, mo, src_dfs_by_stage, target_col):
    def _view_for_stage(_stage):
        _panels = {}
        for _name, (_x, _y) in exploration_pickers_by_stage.get(_stage, {}).items():
            _grid = hu.coverage_grid(src_dfs_by_stage[_stage][_name], _x.value, _y.value, target_col)
            if _grid.is_empty():
                continue
            _panels[_name] = mo.ui.table(_grid, label=f"Coverage grid — {_name}")
        return mo.ui.tabs(_panels) if _panels else mo.callout(mo.md("_Too few trials to bin, for any selected model._"), kind="neutral")

    coverage_grid_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (coverage_grid_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Tied heads & interaction effects

    **Per-head ties** (`Reporter.build_all(..., include_global=False)` — tfidf has no pooled
    global target, so this is the whole "tied heads" answer here): for each head, is this
    model's config SETTLED, TIED (several configurations Tukey/Dunnett/conformal cannot
    separate), or NOT YET SETTLED.

    **Interactions** (`Reporter.interactions()` + `Reporter.stable_winners()`, all three pair
    kinds — discrete×discrete, discrete×continuous, continuous×continuous): which axes
    interact, and for those that do, whether the axis's overall winner still wins once you
    condition on a partner axis's level — so a clip proposed on `clf__C` is qualified when it
    interacts with `tfidf__max_features` or `tfidf__sublinear_tf`, rather than presented as if
    it stood alone.
    """)
    return


@app.cell
def _(
    STAGES_LOADED,
    ReportOptions,
    Reporter,
    stats_alpha,
    corpus_picker,
    stats_margin,
    hc,
    mo,
    model_picker,
    pl,
    stats_requested,
    theme_switch,
    trials_raw,
):
    @mo.persistent_cache
    def _build_all(_stage: str, _name: str, _cor: str, _margin: float, _alpha: float):
        return Reporter.build_all(
            trials_raw, _stage, _cor, _name, include_global=False,
            options=ReportOptions(margin=_margin, conformal_alpha=_alpha),
        )

    def _view_for_stage(_stage):
        if not stats_requested:
            return mo.callout(mo.md("_Press **Compute statistics** above to fit this section._"), kind="neutral")
        _panels = {}
        for _name in model_picker.value:
            for _cor in sorted(corpus_picker.value):
                _by_head = _build_all(
                    _stage, _name, _cor,
                    stats_margin, stats_alpha,
                )
                if not _by_head:
                    continue
                _winners = pl.DataFrame([h.config_winner().as_row() for h in _by_head.values()])
                _panels[f"{_name} / {_cor}"] = hc.config_tie_chart(_winners, dark=theme_switch.value)
        return (
            mo.ui.tabs(_panels) if _panels
            else mo.callout(mo.md("_No head buildable for this stage for any selected model/corpus._"), kind="neutral")
        )

    config_ties_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (config_ties_view,)


@app.cell
def _(STAGES_LOADED, hc, mo, pl, reporters_by_stage, theme_switch):
    def _view_for_stage(_stage):
        _panels = {}
        for (_name, _cor), _rep in reporters_by_stage.get(_stage, {}).items():
            _bundle = _rep.bundle()
            _interactions = _bundle.interactions if _bundle.interactions is not None else pl.DataFrame()
            # Only pairs the test could estimate (a p-value): the rest had too few trials per
            # level combination and came back as omega2 0 / p null, which drew an empty chart.
            _axis_interactions = (
                _interactions.filter((pl.col("partner_kind") == "axis") & pl.col("p").is_not_null())
                if not _interactions.is_empty() else _interactions
            )
            if _axis_interactions.is_empty():
                _n_pairs = (
                    _interactions.filter(pl.col("partner_kind") == "axis").height
                    if not _interactions.is_empty() else 0
                )
                _panels[f"{_name} / {_cor}"] = mo.callout(mo.md(
                    f"_None of the {_n_pairs} axis pairs had enough trials per combination of levels "
                    "to estimate an interaction in this sweep, so there is nothing to chart._"
                ), kind="neutral")
                continue
            _blocks = [hc.interaction_matrix_chart(_axis_interactions, dark=theme_switch.value)]
            _stable = _bundle.stable_winners if _bundle.stable_winners is not None else pl.DataFrame()
            if not _stable.is_empty():
                _blocks.append(mo.md("###### Does the winner hold across a partner axis's levels?"))
                _blocks.append(hc.stable_winner_chart(_stable, dark=theme_switch.value))
            _panels[f"{_name} / {_cor}"] = mo.vstack(_blocks, gap="0.5rem")
        return (
            mo.ui.tabs(_panels) if _panels
            else mo.callout(mo.md("_No axis-axis interaction pair for any selected model/corpus, or **Compute statistics** not pressed yet._"), kind="neutral")
        )

    interactions_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (interactions_view,)


@app.cell
def _(STAGES_LOADED, ReportOptions, Reporter, corpus_picker, mo, pl, stats_alpha, stats_margin, stats_requested, trials_raw):
    # compare_models() -- whole score-DISTRIBUTION comparison between model_names
    # (Tukey-HSD/Dunnett), at the (stage, corpus) level, never called from this notebook
    # before this change.
    # Per head: TF-IDF trains one pipeline per head and logs no pooled global F1, so the
    # default (global) target always came back empty.
    @mo.persistent_cache
    def _compare_models_for(_stage: str, _cor: str, _head: str, _margin: float, _alpha: float):
        return Reporter.compare_models(
            trials_raw, _stage, _cor, head=_head, options=ReportOptions(margin=_margin, conformal_alpha=_alpha),
        )

    def _view_for_stage(_stage):
        if not stats_requested:
            return mo.callout(mo.md("_Press **Compute statistics** above to fit this section._"), kind="neutral")
        _margin = stats_margin
        _alpha = stats_alpha
        _panels = {}
        for _cor in sorted(corpus_picker.value):
            _heads = sorted(
                trials_raw.runs.filter((pl.col("stage") == _stage) & (pl.col("corpus") == _cor))["head"]
                .drop_nulls().unique().to_list()
            )
            _frames = [_compare_models_for(_stage, _cor, _h, _margin, _alpha) for _h in _heads]
            _cmp = pl.concat([f for f in _frames if not f.is_empty()], how="diagonal_relaxed") if any(
                not f.is_empty() for f in _frames
            ) else pl.DataFrame()
            if _cmp.is_empty():
                continue
            _cols = [c for c in ("head", "model_a", "model_b", "score_a", "score_b", "p_value", "significant", "winner")
                     if c in _cmp.columns]
            _panels[_cor] = mo.ui.table(
                _cmp.select(_cols).with_columns(pl.col(pl.Float64).round(4)), selection=None, page_size=12,
            )
        return (
            mo.vstack([
                mo.md(
                    "_Per head: every pair of classifiers compared on the distribution of their trial "
                    "scores (Tukey HSD). `winner` is empty where the difference is not significant._"
                ),
                mo.ui.tabs(_panels),
            ], gap="0.5rem")
            if _panels
            else mo.callout(mo.md("_Fewer than two classifiers have enough trials at this stage to compare._"), kind="neutral")
        )

    compare_models_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (compare_models_view,)


@app.cell
def _(mo):
    # numerical()/report() dump the FULL per-cell output -- gated the same way
    # eda/hpo_advisor.py's identical button is, since rendering it eagerly for every
    # selected cell in every loaded stage's tab is exactly the kind of per-cell blob that
    # made the old "render every stage's tabs at once" design too big to render at all.
    run_full_reports = mo.ui.run_button(label="Show full numerical frame / narrative report per cell")
    run_full_reports
    return (run_full_reports,)


@app.cell
def _(STAGES_LOADED, mo, reporters_by_stage, run_full_reports):
    # lack_of_fit()/sample_abs_stability()/sample_abs_variance_drift()/numerical()/report()
    # -- five more Reporter methods never called from this notebook before this change.
    # sample_abs_stability() is "Expensive (per-size axis_levels() fan-out)" per its own
    # docstring -- only paid where sample_abs actually varies in a cell (its own guard),
    # which is also exactly when the question is meaningful at all.
    def _card_for(_rep):
        _lof = _rep.lack_of_fit()
        _blocks = [mo.md(
            f"**Lack of fit**: sigma_ratio={_lof.sigma_ratio:.2f}"
            + (" — unmodeled interaction likely." if _lof.lack_of_fit_detected else " — additive model fits.")
        )]
        if _rep.prepared.sample_abs_varies:
            _stab = _rep.sample_abs_stability()
            _drift = _rep.sample_abs_variance_drift()
            if not _stab.is_empty():
                _blocks.append(mo.ui.table(
                    _stab.select(["axis", "partner_level", "global_winner", "local_winner", "winner_holds"]),
                    label="Winner stability across sample_abs sizes",
                ))
            _blocks.append(mo.md(
                f"**Variance drift across sample_abs**: {'YES' if _drift.variance_drift else 'no'} "
                f"(Brown-Forsythe p={_drift.p_value:.3g})"
            ))
        if run_full_reports.value:
            _blocks.append(mo.accordion({
                "Full numerical frame": mo.ui.table(_rep.numerical(), selection=None),
                "Full narrative report": mo.md(f"```\n{_rep.report()}\n```"),
            }))
        else:
            _blocks.append(mo.callout(
                mo.md("_Press **Show full numerical frame / narrative report per cell** above._"), kind="neutral",
            ))
        return mo.vstack(_blocks, gap="0.5rem")

    def _view_for_stage(_stage):
        _cards = {
            f"{_name} / {_cor}": _card_for(_rep)
            for (_name, _cor), _rep in reporters_by_stage.get(_stage, {}).items()
        }
        return mo.ui.tabs(_cards) if _cards else mo.callout(mo.md("_No cell selected above, or **Compute statistics** not pressed yet._"), kind="neutral")

    diagnostics_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (diagnostics_view,)


@app.cell
def _(STAGES_LOADED, hc, mo, pl, src_dfs_by_stage, target_col, theme_switch):
    from scipy.stats import spearmanr as _spearmanr

    def _view_for_stage(_stage):
        _corr_rows = []
        for _name, _src in src_dfs_by_stage[_stage].items():
            if _src.is_empty() or target_col not in _src.columns:
                continue
            for _pc in [c for c in _src.columns if c.startswith("param_")]:
                _col = _src[_pc]
                if _col.drop_nulls().n_unique() < 2:
                    continue
                _codes = (
                    _col.cast(pl.Categorical).to_physical().cast(pl.Float64)
                    if _col.dtype in (pl.Utf8, pl.Categorical, pl.String)
                    else _col.cast(pl.Float64, strict=False)
                )
                _paired = pl.DataFrame({"x": _codes, "y": _src[target_col].cast(pl.Float64)}).drop_nulls()
                if len(_paired) < 4 or _paired["x"].n_unique() < 2:
                    continue
                _rho, _p = _spearmanr(_paired["x"].to_numpy(), _paired["y"].to_numpy())
                _corr_rows.append({"head": "target", "model": _name, "param": _pc.removeprefix("param_"), "rho": float(_rho), "p": float(_p)})
        if not _corr_rows:
            return mo.callout(mo.md("_Not enough data per selected model._"), kind="neutral")
        _corr_df = pl.DataFrame(_corr_rows).with_columns((pl.col("model") + " | " + pl.col("head")).alias("target"))
        return hc.param_importance_chart(_corr_df, dark=theme_switch.value)

    correlation_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (correlation_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Next-sweep bounds
    `src/hpo/hpo_config_selection.py` is the production consumer of `Reporter.range_resolution()`/`axis_levels()` for the real tf2/tf3 stage-transition configs — there is no separate export step here; a manual JSON hand-off would be a second, possibly-stale source of truth competing with what the training pipeline actually reads.
    """)
    return


@app.cell
def _(STAGES_LOADED, mo, pl, src_dfs_by_stage, target_col):
    def _view_for_stage(_stage):
        _panels = {}
        for _name, _src in src_dfs_by_stage[_stage].items():
            if _src.is_empty():
                continue
            _param_cols = [c for c in _src.columns if c.startswith("param_")]
            _best_idx = _src[target_col].arg_max()
            if _best_idx is None:
                continue
            _row = _src.row(_best_idx, named=True)
            _rows = [{"param": c.replace("param_", ""), "value": _row.get(c)} for c in _param_cols if _row.get(c) is not None]
            _panels[_name] = mo.ui.table(
                pl.DataFrame(_rows).sort("param"), label=f"Best trial — {target_col}={_row.get(target_col):.4g}"
            )
        return mo.ui.tabs(_panels) if _panels else mo.callout(mo.md("_No best trial available for any selected model._"), kind="neutral")

    best_trial_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (best_trial_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Stage detail
    _Pick a stage; its detailed sections appear as tabs below. Only one stage's tabs are
    drawn at a time, so switching is quick._
    """)
    return


@app.cell
def _(STAGES_LOADED, mo, model_picker):
    stage_view_picker = mo.ui.dropdown(
        options=STAGES_LOADED, value=STAGES_LOADED[0] if STAGES_LOADED else None, label="Stage",
    )
    mo.hstack([stage_view_picker, model_picker], justify="start", gap=2)
    return (stage_view_picker,)


@app.cell
def _(
    bayes_deepdive_view,
    bayes_view,
    best_trial_view,
    clip_view,
    compare_models_view,
    config_ties_view,
    continuous_optimum_view,
    correlation_view,
    coverage_grid_view,
    diagnostics_view,
    exploration_controls_view,
    exploration_map_view,
    interactions_view,
    mo,
    stage_view_picker,
):
    # Only the PICKED stage's tab tree is built and displayed here -- every contributing
    # cell above still computes eagerly for every loaded stage, but only one stage's worth
    # of nested tabs x sections x model/corpus cells is ever serialized into this cell's
    # own output at a time.
    def _stage_tabs(_stage):
        return mo.ui.tabs({
            "Clip / widen": clip_view[_stage],
            "Bayesian cross-check": bayes_view[_stage],
            "Bayesian deep-dive (MCMC, gated)": bayes_deepdive_view[_stage],
            "Continuous optimum (GP)": continuous_optimum_view[_stage],
            "Exploration": mo.vstack([
                exploration_controls_view[_stage],
                exploration_map_view[_stage],
                mo.md(
                    "**Coverage grid**: the same x/y binned into a coarse grid (categorical axes "
                    "use their exact values); cells with fewer than 3 trials are under-explored "
                    "whatever their mean F1."
                ),
                coverage_grid_view[_stage],
            ], gap="0.75rem"),
            "Config ties": config_ties_view[_stage],
            "Interactions": interactions_view[_stage],
            "Compare models": compare_models_view[_stage],
            "Diagnostics (lack-of-fit, stability, full report)": diagnostics_view[_stage],
            "Correlation": correlation_view[_stage],
            "Best trial": best_trial_view[_stage],
        })

    (
        _stage_tabs(stage_view_picker.value) if stage_view_picker.value is not None
        else mo.callout(mo.md("_No stage loaded._"), kind="neutral")
    )
    return


if __name__ == "__main__":
    app.run()
