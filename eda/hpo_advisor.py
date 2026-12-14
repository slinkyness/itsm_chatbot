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
#     "scipy==1.18.1",
#     "statsmodels==0.15.0",
# ]
# ///
#
# Dependency ledger (module-level import closure, AST-checked by
# tests/eda/test_wasm_import_closure.py against the torch/transformers/mlflow/psycopg/
# sqlalchemy/spacy/pymc blocklist): third-party altair, crepes, marimo, numpy, polars, scipy, scikit-learn,
# statsmodels, threadpoolctl (psycopg2/mlflow only lazily, native side; pymc is not a script
# dependency: the MCMC methods skip themselves when it is absent, see hpo_bayes); first-party
# eda/_hpo_helpers.py, eda/_hpo_charts.py, eda/_chart_forms.py, eda/_chart_helpers.py,
# eda/_data_source.py, src/evaluation/{hpo_report,
# hpo_bayes,hpo_probe,stats_utils}, src/hpo/{hpo_config_selection,hpo_search_space},
# src/model/tfidf_model, src/schema/*, src/tracking/{trial_frames,mlflow_db,mlflow_logging,
# hp_log_format}, src/config/{etl,model}, utils/{paths,logging_setup,timing}.

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full", app_title="ITSM HPO Advisor")


@app.cell
def _():
    import os
    import sys
    import warnings as _warnings
    # sklearn warnings carry the exporting machine's site-packages path; an --execute
    # bake would freeze that text into the published HTML's console output.
    _warnings.filterwarnings("ignore", module="sklearn")
    from dataclasses import replace
    from datetime import date
    from pathlib import Path

    import _data_source as data_source
    import _chart_helpers as ep
    import _hpo_charts as hc
    import _hpo_helpers as hu
    import marimo as mo
    import polars as pl

    from src.config.etl import CORPUS_SPECS
    from src.config.model import LR_SCHED_PEAK_EVIDENCE, LR_SCHED_PEAK_EVIDENCE_BY_HEAD
    from src.evaluation import hpo_probe
    from src.evaluation.hpo_bayes import BayesEvaluator
    from src.evaluation.hpo_report import Reporter
    from src.hpo.hpo_config_selection import SELECTION_MARGIN_TRANSFORMER, resolve_stage_config, selection_options
    from src.hpo.hpo_search_space import stage_corpus_force, stage_space
    from src.schema.hpo_bayes import BayesOptions
    from src.schema.hpo_report import ReportOptions

    # marimo scopes every _-prefixed name to its own cell, so the schema's
    # private rename map has to be aliased to a public name HERE - importing it
    # inside a consumer cell binds a name no other cell (and not even that
    # cell's own signature) can reference. That is exactly how the two coverage
    # cells below used to die on a NameError.
    from src.schema.mlflow_naming import _TRIAL_PARAM_RENAME as TRIAL_PARAM_RENAME
    from src.schema.mlflow_naming import STAGES_INDEPENDENT, STAGES_SHARED
    from src.tracking.mlflow_db import db_target_banner, get_pg_connection, is_production_db

    # Only needed by the native (non-Pyodide) branch of the trials_raw loading cell below
    # - importing the bare function reference here is safe under Pyodide too (psycopg2
    # itself is imported lazily inside get_pg_connection's own body, per src/tracking/mlflow_db.py,
    # not at this module's top level), it's just never called there.
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
    STAGES = list(STAGES_SHARED) + list(STAGES_INDEPENDENT)
    # STAGE_SPACES/STAGE_CORPUS_FORCE stay in scope for the pure-coverage cells below
    # (hu.joint_coverage/hu.space_coverage) - everything that computes a verdict/tie/
    # interaction reads Reporter.build(...)'s OWN internal resolution instead, which
    # never asks a caller for the space/rename/corpus-force triple at all (see
    # Reporter._resolve_space's own docstring for why: a caller passing the wrong
    # rename map used to silently empty the design, the dominant historical bug found in the
    # 2026-08-23 cleanup of the HPO statistics code).
    STAGE_SPACES = {
        (_stage, _kind): stage_space(_stage, _kind)
        for _stage in STAGES
        for _kind in ("subword", "byt5")
    }
    # Mirrors STAGE_SPACES' shape exactly - passed through to hu.space_coverage/
    # joint_coverage so an axis with no meaning on a flat corpus (byt5's parent_signal,
    # alongside the shared family's cascade_mode/child_weight/fusion_point) reports N/A
    # instead of a false coverage gap.
    STAGE_CORPUS_FORCE = {
        (_stage, _kind): stage_corpus_force(_stage, _kind)
        for _stage in STAGES
        for _kind in ("subword", "byt5")
    }
    # The canonical (current-schema) global-F1 column name - src/tracking/mlflow_logging.py's
    # own docstring calls this "the canonical metric schema" and every trial in
    # production/docker_test confirms it directly (checked across all three HPO
    # notebooks' precomputed metrics: f1__global_all__m/f1_mean/f1_macro, the three
    # legacy spellings, have zero rows anywhere - db_migrate has already normalised every historical run into
    # this name, so there is no live data left for this notebook to defend against).
    GLOBAL_F1_METRIC = "f1__global__all__m"

    def verdict_options(stage: str, margin: float, alpha: float, seed: int) -> ReportOptions:
        """The ReportOptions real selection uses for `stage` (`selection_options`: family margin,
        winner-set DECISIVE, tested UNSTABLE, mean-CI settle, scheduler-only cohort on sh3/uh1),
        with the margin/alpha/seed widgets applied on top. At the widget defaults every verdict
        here is the one the training pipeline acts on."""
        return replace(selection_options(stage, ReportOptions(conformal_alpha=alpha, seed=seed)), margin=margin)

    return (
        BayesEvaluator,
        BayesOptions,
        CORPUS_SPECS,
        EXPERIMENT_BY_FAMILY,
        GLOBAL_F1_METRIC,
        LR_SCHED_PEAK_EVIDENCE,
        LR_SCHED_PEAK_EVIDENCE_BY_HEAD,
        ReportOptions,
        Reporter,
        SELECTION_MARGIN_TRANSFORMER,
        STAGES,
        STAGE_CORPUS_FORCE,
        STAGE_SPACES,
        TRIAL_PARAM_RENAME,
        data_source,
        date,
        db_target_banner,
        ep,
        get_pg_connection,
        hc,
        hpo_probe,
        hu,
        is_production_db,
        mo,
        pl,
        resolve_stage_config,
        selection_options,
        sys,
        verdict_options,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # ITSM HPO Advisor

    Focused sweep-to-sweep guidance for the **shared** and **independent** transformer
    architectures (mBERT / XLM-R / ByT5) — did the stage you just ran move the needle, and
    what should change before the next one: which hyperparameters are safe to freeze, which
    still need a tighter `--clip_ranges`, which need *more* trials at their current range, and
    which regions of the search space are still unexplored.

    TF-IDF has its own notebook — `eda/tfidf_hpo_advisor.py` — since it logs per-head (not
    pooled global) metrics and its 4 classifier models don't share a hyperparameter space.
    For the full multi-family dashboard (training health, TF-IDF test-set eval, per-head
    heatmaps) see `eda/worker_analysis.py`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    # The shared inventory of every experiment's runs (eda/_inventory_helpers.py).
    import _inventory_helpers as _inv

    _inv.section(mo, _inv.read_inventory(mo.notebook_location() / "public" / "precomputed"))
    return


@app.cell(hide_code=True)
def theme_switch_ui(ep, mo):
    theme_switch = ep.theme_switch(mo)
    theme_switch
    return (theme_switch,)


@app.cell
def _(data_source):
    # The data-source radio, built here so the form cell below can read its default (marimo
    # forbids reading an element's value in the cell that creates it).
    data_source_picker = data_source.render_data_source_picker(snapshot=True)
    return (data_source_picker,)


@app.cell
def _(STAGES, data_source_picker, mo):
    # What to load, in one form: the data source, the families and the stages are read together
    # when "Load" is pressed, so picking three things costs one reload, not three. Until the
    # first press the defaults below apply: XLM-R sh2 only (about 2.5k trials, and the family
    # the sh2 -> sh3 handoff reads). Every section below rebuilds for whatever is loaded, so
    # 3 families x sh1+sh2 (about 29k trials) took well over ten minutes to open in a browser.
    load_defaults = {"source": data_source_picker.value, "families": ["xlmr"], "stages": ["sh2"], "all_stages": False}
    load_form = mo.md("{source}\n\n{families} {stages} {all_stages}").batch(
        source=data_source_picker,
        families=mo.ui.multiselect(["mbert", "xlmr", "byt5"], value=load_defaults["families"],
                                   label="Model family (what to load)"),
        stages=mo.ui.multiselect(STAGES, value=load_defaults["stages"], label="Stage (what to load)"),
        all_stages=mo.ui.checkbox(value=False, label="Load every stage"),
    ).form(submit_button_label="Load", bordered=False)
    load_form
    return load_defaults, load_form


@app.cell
def _(STAGES, data_source, load_defaults, load_form):
    # The submitted choice (the defaults before the first submit). db_target_label
    # ({"production", "docker_test"}) is part of every cache key below, so switching the
    # source never serves a partition loaded from the other one (see
    # data_source.apply_data_source's docstring).
    _choice = load_form.value or load_defaults
    db_target_label = data_source.apply_data_source(_choice["source"])
    uses_snapshot = data_source.uses_snapshot(_choice["source"])
    picked_families = sorted(_choice["families"])
    picked_stages = sorted(STAGES if _choice["all_stages"] else _choice["stages"])
    return db_target_label, picked_families, picked_stages, uses_snapshot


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


@app.cell
def _():
    # Every (source, experiment, stage) partition loaded so far in this session: its trimmed
    # mirror tables (None from a live DB) and its TrialFrames. This cell has no inputs, so it
    # runs once and the dict outlives every reload; re-picking a stage loaded earlier reads
    # nothing again. mo.persistent_cache would not do this in a browser (its store lives in
    # Pyodide's empty in-memory filesystem), a dict held by a cell does.
    loaded_partitions = {}
    return (loaded_partitions,)


@app.cell
def _(
    EXPERIMENT_BY_FAMILY,
    db_target_label,
    get_pg_connection,
    hu,
    loaded_partitions,
    mo,
    picked_families,
    picked_stages,
    uses_snapshot,
):
    # Where load_trial_pair_raw reads from: the form's data source. "Published snapshot" is
    # the trimmed MLflow mirror staged by `python -m scripts.precompute_hpo_cache --only
    # mlflow_trim` (the same tables, cut to what this notebook reads); it is the only option in
    # a browser and natively the default whenever it is staged, so an `--execute` export bakes
    # from exactly the data the browser later reads. Both sources give the same frames for the
    # same call, so every cell below runs identical code in either mode, on every trial
    # (nothing is sampled). One load per (experiment, stage) partition, kept in
    # loaded_partitions; the selection is their concatenation, which equals one call over all
    # of them (every per-run column is per parent, and a parent belongs to one stage). The
    # pivot to wide form happens later, per cell slice (src_df_by_stage), never over the whole
    # load: a full-stage pivot of tf1-sized data is what exhausted Pyodide's heap before. The
    # loss-curve and stage-handoff cells read `trial_source`, the loaded partitions' mirror
    # tables combined (each keeps its own step history, read once).
    from src.tracking.trial_frames import TrialTables as _TrialTables
    from src.tracking.trial_frames import load_trial_pair_raw as _load_trial_pair_raw

    @mo.persistent_cache
    def _load_live(_exp: str, _stage: str, _db_target: str):
        # _db_target is unused in the body: it only widens the cache key (see
        # data_source.apply_data_source's docstring).
        return _load_trial_pair_raw(get_pg_connection, [_exp], {"stage": [_stage]})

    _exp_names = sorted({EXPERIMENT_BY_FAMILY[_f] for _f in picked_families if _f in EXPERIMENT_BY_FAMILY})
    _trim_dir = mo.notebook_location() / "public" / "precomputed" / "mlflow_trim" / db_target_label
    _source_key = f"snapshot:{_trim_dir}" if uses_snapshot else f"live:{db_target_label}"
    _tables, _frames, _reused = [], [], 0
    for _exp in _exp_names:
        for _stage in picked_stages:
            _key = (_source_key, _exp, _stage)
            if _key in loaded_partitions:
                _reused += 1
            elif uses_snapshot:
                try:
                    # Only this stage's partition (plus the experiment's parents) is read.
                    _tbl = _TrialTables.from_dir(_trim_dir, [_exp], [_stage])
                    loaded_partitions[_key] = (_tbl, _load_trial_pair_raw(_tbl, [_exp], {"stage": [_stage]}))
                except Exception as _exc:  # pylint: disable=broad-exception-caught  (shown, then skipped)
                    mo.output.append(mo.md(f"*(snapshot load of `{_exp}` / `{_stage}` failed: {_exc!r}; skipped)*"))
                    continue
            else:
                loaded_partitions[_key] = (None, _load_live(_exp, _stage, db_target_label))
            _tbl, _fr = loaded_partitions[_key]
            if _tbl is not None:
                _tables.append(_tbl)
            _frames.append(_fr)
    trial_source = hu.combine_tables(_tables) if uses_snapshot else get_pg_connection
    trials_loaded = hu.concat_trial_frames(_frames)
    _n_children = trials_loaded.runs.height
    _n_parents = trials_loaded.runs["parent_run_id"].n_unique() if _n_children else 0
    # mo.md, not print: print goes to the console stream below the cell, which is
    # not part of the notebook's rendered output.
    mo.md(
        f"Loaded **{_n_children}** child runs from **{_n_parents}** parent runs "
        f"({'trimmed MLflow snapshot' if uses_snapshot else 'live DB'}, scoped to the form above; "
        f"{_reused} of {len(_exp_names) * len(picked_stages)} family/stage partitions came from "
        "this session's cache)."
    )
    return trial_source, trials_loaded


@app.cell
def _(date, mo):
    # Defaults off/None, so leaving these alone reproduces the old unfiltered
    # `trials_raw` exactly. Turning either on filters every stage, including
    # the config-source stage itself, since a validated base config or a
    # cutoff is just as meaningful for judging that stage as for the ones
    # downstream of it.
    cutoff_enabled = mo.ui.checkbox(value=False, label="Ignore trials before cutoff date")
    cutoff_date_picker = mo.ui.date(value=date(2026, 8, 1), label="Cutoff date")
    mo.hstack([cutoff_enabled, cutoff_date_picker], gap=1)
    return cutoff_date_picker, cutoff_enabled


@app.cell
def _(STAGES, mo):
    # Which stage's hyperparameters count as "the agreed base config" - sh1 to
    # validate sh2 (and later sh3) against a frozen sh1 config, sh2 to filter
    # sh3 against a frozen sh2 config, etc. Not tied to a specific run: the
    # axis dropdowns below are populated from every distinct value actually
    # logged for this stage, so freezing e.g. only n_layers/layer_agg while
    # leaving other axes on "any" is exactly what a per-axis dropdown lets you do.
    config_stage_picker = mo.ui.dropdown(options=STAGES, value="sh2", label="Config source stage")
    mo.vstack([
        mo.md(
            "**Optional trial filter.** The dropdowns below list every hyperparameter logged in the "
            "config source stage. Each one left empty keeps all trials. Picking a value keeps only "
            "trials that ran with it, in every stage, so later stages are judged only on runs built "
            "on that base configuration. Nothing is filtered by default."
        ),
        config_stage_picker,
    ])
    return (config_stage_picker,)


@app.cell
def _(config_stage_picker, mo, pl, trials_loaded):
    # Bookkeeping params (seed, precision/tf32 toggles, checkpoint path) were
    # never a sweep axis. `dist__*` are sample/label-distribution METRICS
    # (src/hpo/hpo_stage_tfidf.py's own docstrings), tfidf-only and never a
    # real HP either way. byt5__emb_dim/parent_signal (and their pre-rename
    # spellings byt5__l1_signal/l1_signal) are retired axes -- db_migrate.py's
    # _null_retired_byt5_params nulls them to the shared "None" sentinel
    # (src/schema/mlflow_naming.py::_NULL_PARAM_STR) on every run rather than
    # dropping the row, so they'd otherwise show up here as a single
    # not-actually-a-choice "None" option.
    _RETIRED_BYT5_PARAMS = frozenset({
        "byt5__emb_dim", "byt5__parent_signal", "byt5__l1_signal", "l1_signal",
    })
    _NOT_AN_AXIS = frozenset({
        "trial__seed", "trial__error", "model__precision", "model__tf32", "model__checkpoint",
    }) | _RETIRED_BYT5_PARAMS
    _stage_runs = (
        trials_loaded.runs.filter(pl.col("stage") == config_stage_picker.value)
        if not trials_loaded.runs.is_empty() else trials_loaded.runs
    )
    _stage_params = (
        trials_loaded.params.join(_stage_runs.select("run_id"), on="run_id", how="inner")
        if not _stage_runs.is_empty() else trials_loaded.params.clear()
    )
    _axis_names = (
        sorted(
            n for n in _stage_params["param"].unique().to_list()
            if n not in _NOT_AN_AXIS and not n.startswith("dist__") and not n.endswith("__source")
        )
        if not _stage_params.is_empty() else []
    )
    _axis_pickers = {}
    for _name in _axis_names:
        _vals = sorted(
            v for v in _stage_params.filter(pl.col("param") == _name)["value"].unique().to_list()
            if v is not None
        )
        _axis_pickers[_name] = mo.ui.dropdown(options=_vals, value=None, label=_name)
    base_config_pickers = mo.ui.dictionary(_axis_pickers)
    (
        base_config_pickers
        if _axis_names
        else mo.callout(mo.md(f"_No params logged for `{config_stage_picker.value}` yet._"), kind="neutral")
    )
    return (base_config_pickers,)


@app.cell
def _(
    base_config_pickers,
    cutoff_date_picker,
    cutoff_enabled,
    hu,
    pl,
    trials_loaded,
):
    # The single filtered frame every other cell in this notebook reads as
    # `trials_raw` (same variable name as before this cell existed, so nothing
    # downstream needed to change) - see the picker cells above for why both
    # filters default to a no-op.
    _runs = trials_loaded.runs
    _params = trials_loaded.params

    if cutoff_enabled.value and not _runs.is_empty():
        # start_time is mlflow's raw epoch-milliseconds int, not a Date/Datetime
        # dtype -- strict_cast(Date) on an i64 fails outright (it reads as a
        # year-number, not a timestamp), hence from_epoch first.
        _runs = _runs.filter(
            pl.from_epoch(pl.col("start_time"), time_unit="ms").cast(pl.Date) >= cutoff_date_picker.value
        )

    # Only axes actually set away from "any" constrain anything; a run that
    # never logged a given axis at all is left alone (nothing to contradict),
    # so this also works for stages that don't share every axis with the
    # config-source stage.
    _selected = {_k: _v for _k, _v in base_config_pickers.value.items() if _v is not None}
    if _selected and not _runs.is_empty():
        _expected = pl.DataFrame({"param": list(_selected.keys()), "expected": list(_selected.values())})
        _mismatched_run_ids = (
            _params.join(_expected, on="param", how="inner")
            .filter(pl.col("value") != pl.col("expected"))["run_id"]
            .unique()
            .to_list()
        )
        _runs = _runs.filter(~pl.col("run_id").is_in(_mismatched_run_ids))

    if _runs.height == trials_loaded.runs.height:
        trials_raw = trials_loaded
    else:
        _kept_ids = _runs["run_id"].to_list()
        trials_raw = hu.TrialFrames(
            runs=_runs,
            metrics=trials_loaded.metrics.filter(pl.col("run_id").is_in(_kept_ids)),
            params=trials_loaded.params.filter(pl.col("run_id").is_in(_kept_ids)),
        )
    return (trials_raw,)


@app.cell
def _(Reporter, trials_raw, verdict_options):
    # Shared cache for Stage Navigator's single most repeated call: Reporter.build(trials_raw,
    # stage, corpus, name, options=ReportOptions(margin, conformal_alpha, seed)) for the SAME
    # (stage, name, corpus) at the SAME margin/alpha/seed (verdict_margin/verdict_alpha/
    # verdict_seed - one shared form for the whole section). Six cells below used to
    # each define their OWN cell-local @mo.persistent_cache-wrapped closure around this exact
    # call (the cross-model comparison, the per-cell verdict cards, the Bayesian cross-check,
    # the cross-stage power table, and the next-sweep action table) -- structurally identical
    # bodies, but each a SEPARATE Python function object, so @mo.persistent_cache never shared
    # a cache hit between them: picking a cell under test already built for the verdict
    # cards, then opening the Bayesian cross-check for the same cell, recomputed Reporter.build
    # from scratch a second time, and so on for every other consumer. One shared function here
    # means the first cell to ask for a given (stage, name, corpus, margin, alpha, seed) builds
    # it once; every other cell downstream gets a cache hit instead of its own rebuild -- a real
    # "loading time" win now that trials_raw can be a full, uncapped live-DB pull (native) or
    # the full precomputed domain (WASM), not just a cosmetic one. The cache is a dict held by
    # this cell: it works in a browser (mo.persistent_cache stores nothing there), and it is
    # dropped whenever trials_raw changes, since this cell then re-runs (mo.persistent_cache
    # keys on the call's arguments only, so a changed cutoff or base-config filter could
    # serve a Reporter built on other trials). A cell that cannot be built is remembered too.
    _built = {}

    def build_reporter(_stage: str, _name: str, _cor: str, _margin: float, _alpha: float, _seed: int):
        _key = (_stage, _name, _cor, _margin, _alpha, _seed)
        if _key not in _built:
            try:
                _built[_key] = Reporter.build(
                    trials_raw, _stage, _cor, _name,
                    options=verdict_options(_stage, _margin, _alpha, _seed),
                )
            except ValueError as _exc:
                _built[_key] = _exc
        if isinstance(_built[_key], ValueError):
            raise _built[_key]
        return _built[_key]

    return (build_reporter,)


@app.cell
def _(mo, trials_raw):
    _corpora = sorted(trials_raw.runs["corpus"].drop_nulls().unique().to_list())
    # Guards live here rather than in a standalone cell: mo.stop halts the calling
    # cell AND its descendants, and descendants are the cells consuming the names
    # it defines - so a guard cell that defines nothing gates nothing at all.
    mo.stop(
        trials_raw.runs.is_empty(),
        mo.callout(mo.md("_No trial data loaded — pick a family and stage above._"), kind="warn"),
    )
    corpus_picker = mo.ui.multiselect(_corpora, value=_corpora, label="Corpus")
    corpus_picker
    return (corpus_picker,)


@app.cell
def _(GLOBAL_F1_METRIC, corpus_picker, hu, mo, pl, trials_raw):
    _runs_sub = trials_raw.runs.filter(
        pl.col("corpus").is_in(corpus_picker.value) & (pl.col("status") != "FAILED")
    )
    _metric_vals = trials_raw.metrics.filter(pl.col("metric") == GLOBAL_F1_METRIC).pivot(
        index="run_id", on="metric", values="value"
    )
    _sub = _runs_sub.join(_metric_vals, on="run_id", how="left") if not _metric_vals.is_empty() else _runs_sub
    _tgt = hu.resolve_target(_sub, head=None)
    if _sub.is_empty() or _tgt is None:
        mo.stop(True, mo.callout(mo.md("_No global-F1 data for the current filters._"), kind="warn"))

    _model_col = "model_name" if _sub["model_name"].drop_nulls().len() > 0 else "model_family"
    _group = ["corpus", "model_family", _model_col, "stage"]
    summary_df = (
        _sub.group_by(_group)
        .agg(
            pl.col(_tgt).max().alias("best_f1"),
            pl.col(_tgt).quantile(0.25).alias("p25_f1"),
            pl.col(_tgt).quantile(0.75).alias("p75_f1"),
            pl.len().alias("n_trials"),
        )
        .sort(["corpus", "stage", "model_family", _model_col])
    )
    mo.vstack([
        mo.md("## Summary — best trial per (corpus, family, model, stage)"),
        mo.ui.table(summary_df, label="Best trial per group"),
    ])
    return (summary_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Search-space coverage — declared vs. observed

    Every axis each selected `(stage, family)` **declares** in `STAGE_SPACES`, against what
    the loaded runs actually contain. This reads the opposite way round from the value-count
    and heatmap views below: those start from the columns that exist, so an axis that was
    never logged has no column and simply looks like missing data. Here a declared axis with
    no param column is reported as **NEVER LOGGED** at 0% — which is how `fusion_point` still
    sits at zero trials, added to `S3_SPACE` on 2026-07-31 with no `sh3` sweep since (the last
    ran 2026-07-28). `layer_aggregation`/`n_layers` were in the same state until `sh1` swept
    them, and now have data.

    `PARTIAL` = some declared values never drawn (the `missing` column lists them).
    `THIN` = a continuous axis with under 10 distinct sampled values.
    `OFF-SPACE` = the runs contain values the sampler cannot emit today (the `off_space`
    column lists them). `missing` is `declared − observed`, so it structurally cannot see
    drift in that direction.

    **An off-space value is a prompt to look, not a verdict.** Four different causes land
    in that column and only one of them is a defect:

    | cause | instance | how to tell |
    |---|---|---|
    | deliberate `--fixed_params` pin | `model__bs=2048` on the Colab `sh2`/`uh1` runs | `sample_stage_hp` *cannot* emit it: it only draws from the declared grid, so a value above the declared max came from outside the sampler |
    | legacy regime | 31 mBERT `sh2` trials with continuously-sampled dropout | all dated before 2026-07-18; no xlmr trial affected |
    | constraint added afterwards | `sh3` multi_lang `cascade_mode`/`child_weight` | forced to `independent`/`None` today, so earlier soft/hard trials are retroactively off-space — same fact as `unreachable_points` |
    | **genuine defect** | `pooling=cls` on ByT5 `sh1` multi_lang | ByT5 has no trained `[CLS]` token, so those trials read out at a meaningless position — `BYT5_S1_SPACE` declares only `eos`/`mean`/`max` |

    Telling them apart needs run dates and the launching config, so this table reports the
    raw fact rather than guessing — mislabelling a deliberate pin as a defect is worse.

    Read `observed` (declared values seen) against `observed_total` (all distinct values
    seen): they diverge exactly when `off_space` is non-empty, which is why a row can
    legitimately read `coverage: 100%` while its status is `OFF-SPACE`. `missing` holds
    only missing *declared* values — a continuous axis has none, so its bounds are in
    `declared_range`.

    The reachable set comes from the constrained product, not the literal declared list,
    so `layer_aggregation="last"` collapsing `n_layers` to 1 is **not** reported as drift.

    One caveat on the continuous axes: the Colab notebooks also pass
    `--clip_ranges learning_rate=1e-5,5e-5`, so `model__lr` mixes two effective ranges.
    Its "N distinct" reading equals the trial count (every trial drew a unique lr), which
    describes the sampler rather than coverage.
    """)
    return


@app.cell
def _(corpus_picker, hu, mo, pl, picked_families, picked_stages, trials_raw):
    # cell_census only ever groups by model_family/stage/corpus (dense, native
    # runs columns) - no metric/param pivot needed at all.
    _sub = trials_raw.runs.filter(pl.col("corpus").is_in(corpus_picker.value))
    _census_df = hu.cell_census(
        _sub, picked_families, picked_stages, sorted(corpus_picker.value)
    )
    _empty = _census_df.filter(pl.col("status") == "EMPTY").height if not _census_df.is_empty() else 0
    mo.vstack([
        mo.md(
            f"##### Cell census — **{_empty} expected (family, stage, corpus) cell(s) have zero trials**"
            if _empty else "##### Cell census — every expected cell has at least one trial"
        ),
        mo.ui.table(_census_df, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Joint coverage — how many reachable combinations have actually been tried

    The per-axis table below is a set of **marginals**, and marginals flatter badly: four axes
    each reading "100%" can still have visited a few percent of their product. This counts
    distinct points in the cartesian product, with the sampler's own constraints applied
    (`last`→`n_layers=1`, multi_lang forcing `cascade_mode` to its one reachable value and
    `child_weight`/`fusion_point` to not-applicable, `fusion_point=post` forcing
    `cascade_mode=independent`), so `possible` is what `sample_stage_hp` can really emit.

    Two percentages, because they answer different questions:

    - **`joint_pct`** — against today's declared space. Structurally **0%** whenever any axis
      was never logged, since a point needs every axis specified. That is a true statement
      about what you can reconstruct, not a rounding artefact.
    - **`logged_pct`** — against the sub-space of axes that *do* have data: what the existing
      trials can actually tell you. Read `never_logged_axes` to see which axes were dropped
      to get there.

    **Three trial counts, and only one of them belongs in a ratio.** `trials` is every run
    in the cell. `trials_full` is the subset carrying *every* declared axis — the only runs
    that can land on a `covered` point at all. `trials_logged` is the same for the logged
    sub-space. Where an axis arrived mid-sweep the gap is large: `layer_aggregation`/
    `n_layers` entered `S1_SPACE` on 2026-07-31, so roughly half of `xlmr`'s `sh1` runs
    predate them and `trials_full` is about half of `trials`.

    `trials_per_point` is redundancy — high values mean the budget went on re-measuring
    points already visited rather than on new ones. It divides the *matching* pair
    (`trials_full`/`covered`, or `trials_logged`/`logged_covered` when no full point
    exists). It previously divided `trials` by `covered`, mixing two populations and
    overstating `xlmr` `sh1` redundancy by ~2.2×.

    `unreachable_points` counts combinations that **were** run but the sampler can no longer
    emit, because a constraint was added afterwards (e.g. multi_lang now forces
    `cascade_mode=independent`/`child_weight=None`, so older sh3 multi_lang trials that swept
    those axes sit outside today's space). A cell with many trials, 0% coverage and a high
    `unreachable_points` is not a bug — its history is simply no longer valid evidence for
    the current configuration.

    **Coverage is not power, and neither substitutes for the other.** Coverage asks *did you
    ever try this combination* — a count over the reachable grid, blind to how noisy each
    measurement was. 42/42 points at 100% tells you nothing about whether the winner is real.
    Power asks *given how noisy one trial is, could this sweep have detected a difference
    worth acting on* — a statement about the within-point spread and the replicate counts,
    blind to the points you never visited. An axis can be fully covered and `UNDERSWEPT`
    (every level tried, none distinguishable), or thinly covered and `DECISIVE`. Coverage
    says where to look; power says whether what you found is worth believing. The
    **axis resolution** table further down is the power half.
    """)
    return


@app.cell
def _(
    STAGE_CORPUS_FORCE,
    STAGE_SPACES,
    TRIAL_PARAM_RENAME,
    corpus_picker,
    hu,
    mo,
    pl,
    trials_raw,
):
    # joint_coverage needs the full declared-param-space shape (many named param
    # columns) per (family, stage, corpus) triple -- pivoted HERE, one small triple
    # at a time, never the whole corpus_picker-filtered selection at once (which,
    # with "Load all stages" pressed, can approach the full domain and crash
    # Pyodide's WASM heap -- see the loading cell's comment above).
    _sub_runs = trials_raw.runs.filter(pl.col("corpus").is_in(corpus_picker.value))
    _triples = sorted(
        {(r["model_family"], r["stage"], r["corpus"])
         for r in _sub_runs.select("model_family", "stage", "corpus").rows(named=True)}
    )
    _rows = []
    for _f, _s, _c in _triples:
        _runs_t = _sub_runs.filter(
            (pl.col("model_family") == _f) & (pl.col("stage") == _s) & (pl.col("corpus") == _c)
        )
        _params_t = trials_raw.params.filter(pl.col("run_id").is_in(_runs_t["run_id"].to_list()))
        _wide_t = hu.to_wide(hu.TrialFrames(runs=_runs_t, metrics=pl.DataFrame(), params=_params_t))
        _r = hu.joint_coverage(
            _wide_t, _s, _f, _c, STAGE_SPACES, TRIAL_PARAM_RENAME,
            stage_corpus_force=STAGE_CORPUS_FORCE,
        )
        if _r:
            _rows.append(_r)
    _joint_df = pl.DataFrame(_rows) if _rows else pl.DataFrame()
    if _joint_df.is_empty():
        mo.stop(True, mo.callout(
            mo.md("_No stage with a declared discrete space in the current selection._"), kind="neutral"
        ))

    _tot_p, _tot_c = _joint_df["possible"].sum(), _joint_df["covered"].sum()
    _loaded_stages = sorted(_joint_df["stage"].unique().to_list())
    # Which combinations are missing, per cell: the count alone left the reader guessing.
    _missing_tabs = {
        f"{_r['family']} / {_r['stage']} / {_r['corpus']}: {len(_r['missing_points'])} missing": mo.ui.table(
            pl.DataFrame({"combination never tried": _r["missing_points"]}, schema={"combination never tried": pl.Utf8}),
            selection=None, page_size=10,
        )
        for _r in _rows if _r.get("missing_points")
    }
    mo.vstack([
        mo.md(
            f"**{_tot_c} of {_tot_p} reachable combinations visited "
            f"({100.0 * _tot_c / max(_tot_p, 1):.1f}%)** across the selected cells "
            f"(stages loaded: {', '.join(_loaded_stages)}). Only the stages loaded with the "
            "stage picker above are counted."
        ),
        (
            mo.accordion({"Show the combinations that were never tried": mo.ui.tabs(_missing_tabs)})
            if _missing_tabs else mo.md("_Every reachable combination was tried at least once._")
        ),
        mo.ui.table(
            _joint_df.sort(["joint_pct", "logged_pct"]).select(
                "family", "stage", "corpus", "trials", "trials_full", "trials_logged",
                "possible", "covered", "joint_pct",
                "logged_possible", "logged_covered", "logged_pct", "unreachable_points",
                "trials_per_point", "never_logged_axes", "continuous",
            ),
            selection=None,
        ),
    ])
    return


@app.cell
def _(
    corpus_picker,
    hc,
    hu,
    mo,
    pl,
    STAGE_CORPUS_FORCE,
    STAGE_SPACES,
    theme_switch,
    TRIAL_PARAM_RENAME,
    trials_raw,
):
    # Same "pivot per already-narrow triple, never the whole selection at once"
    # shape as joint_coverage above, and for the same reason.
    _sub_runs = trials_raw.runs.filter(pl.col("corpus").is_in(corpus_picker.value))
    _cards = {}
    _summary_rows = []
    _tagged_covs = []
    # Grouped by CORPUS as well as (family, stage): the declared spaces differ per
    # corpus (a flat corpus like multi_lang forces cascade_mode to its one reachable
    # value, and child_weight/fusion_point/byt5's parent_signal to not-applicable,
    # see space_coverage's own docstring), and pooling corpora hides a corpus-specific
    # hole behind the other corpus's coverage.
    for _fam, _stg, _cor in sorted(
        {
            (r["model_family"], r["stage"], r["corpus"])
            for r in _sub_runs.select("model_family", "stage", "corpus").rows(named=True)
        }
    ):
        _runs_t = _sub_runs.filter(
            (pl.col("model_family") == _fam) & (pl.col("stage") == _stg) & (pl.col("corpus") == _cor)
        )
        _params_t = trials_raw.params.filter(pl.col("run_id").is_in(_runs_t["run_id"].to_list()))
        _wide_t = hu.to_wide(hu.TrialFrames(runs=_runs_t, metrics=pl.DataFrame(), params=_params_t))
        _cov = hu.space_coverage(
            _wide_t,
            _stg, _fam, STAGE_SPACES, TRIAL_PARAM_RENAME,
            corpus=_cor, stage_corpus_force=STAGE_CORPUS_FORCE,
        )
        if _cov.is_empty():
            continue
        # status not in {"ok", "N/A"}: OFF-SPACE counts as a gap (an axis whose declared
        # values are all covered but whose runs contain undeclared ones shouldn't pass
        # silently), but N/A (an axis this corpus can never log - e.g. child_weight on a
        # flat corpus) must NOT, or every multi_lang/sh3 row reads as under-explored for
        # axes that were never expected to have data here in the first place.
        _gaps = _cov.filter(~pl.col("status").is_in(["ok", "N/A"])).height
        _summary_rows.append({"family": _fam, "stage": _stg, "corpus": _cor, "gaps": _gaps})
        _cards[f"`{_fam}` / `{_stg}` / `{_cor}` — {_gaps} axis/axes with gaps"] = mo.ui.table(_cov, selection=None)
        _tagged_covs.append(_cov.with_columns(family=pl.lit(_fam), stage=pl.lit(_stg), corpus=pl.lit(_cor)))

    if not _cards:
        _coverage_view = mo.callout(
            mo.md("_No stage with a declared search space in the current selection (tf\\* have none)._"),
            kind="neutral",
        )
    else:
        # Ranked overview first (worst first, mirrors joint_coverage's own
        # sort-by-least-covered above) so a gap can be spotted without reading every
        # per-triple block below it - those stay as the per-axis drill-down, now
        # collapsible (multiple=True) so several can be compared open at once.
        _summary = pl.DataFrame(_summary_rows).sort("gaps", descending=True)
        try:
            _dot_block = [
                mo.md(
                    "**Coverage at a glance**: one row per axis, one column per loaded cell, each "
                    "cell filled by the share of declared values seen, with the status printed "
                    "under it where it is not ok. off_space is a prompt to look, not folded into "
                    "the fill: check the detail table below for it."
                ),
                hc.coverage_chart(pl.concat(_tagged_covs, how="diagonal_relaxed"), dark=theme_switch.value),
            ]
        except ValueError:
            # Every loaded cell is continuous-only (no choice-kind axes to plot),
            # the tables below still carry the full picture, just not this chart.
            _dot_block = []
        _coverage_view = mo.vstack(_dot_block + [
            mo.ui.table(_summary, label="Gaps per family/stage/corpus, worst first", selection=None),
            mo.accordion(_cards, multiple=True),
        ])
    _coverage_view
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Head coverage — declared heads vs. heads with a metric

    A head is not a hyperparameter, so a head that is configured, built, forward-propagated
    and then **never supervised** leaves no trace in `params` — only an absent metric. The
    search-space table above structurally cannot see it. `NEVER TRAINED` here means the
    corpus declares the head in `CorpusSpec.head_classes` but no loaded trial has an
    `f1__<head>__all__m` value.
    """)
    return


@app.cell
def _(CORPUS_SPECS, corpus_picker, hu, mo, pl, trials_raw):
    # head_coverage needs a wide df with f1__*__all__m-shaped metric columns per
    # corpus -- built here as a small, per-corpus, f1-only pivot (never the full
    # domain), same pattern as eda/tfidf_hpo_advisor.py's coverage cell.
    def _head_cov_for(_cor):
        _runs_c = trials_raw.runs.filter(pl.col("corpus") == _cor)
        # head_coverage only ever checks a `f1__{head}__all__m`-shaped column name
        # (hu.head_coverage's own _metric_col call) -- str.starts_with("f1__") alone
        # also matches per-language breakdowns (f1__priority__en__m etc.), which
        # nothing here needs and which meaningfully widens the pivot for no reason.
        _metrics_c = trials_raw.metrics.filter(
            pl.col("run_id").is_in(_runs_c["run_id"].to_list())
            & pl.col("metric").str.starts_with("f1__") & pl.col("metric").str.ends_with("__all__m")
        )
        _wide_c = hu.to_wide(hu.TrialFrames(runs=_runs_c, metrics=_metrics_c, params=pl.DataFrame()))
        return hu.head_coverage(_wide_c, _cor, CORPUS_SPECS)

    _frames = [_head_cov_for(_cor) for _cor in sorted(corpus_picker.value)]
    _frames = [f for f in _frames if not f.is_empty()]
    _head_cov_df = pl.concat(_frames) if _frames else pl.DataFrame()
    _dead = _head_cov_df.filter(pl.col("status") == "NEVER TRAINED").height if not _head_cov_df.is_empty() else 0
    mo.vstack([
        mo.md(f"**{_dead} declared head(s) have no metric on any loaded trial**" if _dead
              else "**Every declared head has a metric.**"),
        mo.ui.table(_head_cov_df, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## GPU time by device

    `device` comes from `mlflow.source.name` — Colab checks out to `/content/`, the local box
    runs from the repo path. That is the reliable signal: **precision alone does not identify
    the GPU**, since fp32 runs exist on both (Colab fp32+tf32, and the home card's fp32 with
    no tf32). `tf32=True` does imply Ampere+, but it is an opt-in flag, so a Colab run
    launched without `--tf32` would be misfiled too.

    `numerics` is the separate question of what the GPU was told to compute in
    (`model__precision` + whether `--tf32` was passed). Comparing `median_sec` for the same
    stage across two devices is what gives the real speedup ratio — and the number to use
    when deciding what to route where.
    """)
    return


@app.cell
def _(corpus_picker, hu, mo, pl, trials_raw):
    # gpu_hours only reads elapsed_seconds (metric), source_name (dense, native to
    # runs), and param_model__precision/param_model__tf32 (2 specific params) --
    # a narrow, fixed-column join, not a full pivot.
    _runs_sub = trials_raw.runs.filter(pl.col("corpus").is_in(corpus_picker.value))
    _run_ids_sub = _runs_sub["run_id"].to_list()
    _metrics_sub = trials_raw.metrics.filter(
        pl.col("run_id").is_in(_run_ids_sub) & (pl.col("metric") == "elapsed_seconds")
    ).select("run_id", pl.col("value").alias("elapsed_seconds"))
    _params_sub = trials_raw.params.filter(
        pl.col("run_id").is_in(_run_ids_sub)
        & pl.col("param").is_in(["model__precision", "model__tf32"])
    ).with_columns(("param_" + pl.col("param")).alias("param")).pivot(
        index="run_id", on="param", values="value"
    )
    _sub = _runs_sub.join(_metrics_sub, on="run_id", how="left")
    if not _params_sub.is_empty():
        _sub = _sub.join(_params_sub, on="run_id", how="left")
    _totals = hu.gpu_hours(_sub)
    if _totals.is_empty():
        mo.stop(True, mo.callout(
            mo.md("_No `elapsed_seconds` in the current selection — nothing to total._"), kind="warn"
        ))

    _gpu_time_df = hu.gpu_hours(_sub, by=["model_family", "stage"])
    mo.vstack([
        mo.md(f"**Total: {_totals['gpu_hours'].sum():.1f} GPU-hours** over {_totals['n_trials'].sum()} timed trials"),
        mo.md("##### By device and numerics"),
        mo.ui.table(_totals, selection=None),
        mo.md("##### By device x family x stage — compare `median_sec` across devices for the speedup"),
        mo.ui.table(_gpu_time_df, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Stage progression

    One panel per architecture — **shared** (`sh1-3`) and **independent** (`uh1-3`) never
    share a phase axis: both stage tracks reuse the digits 1-3, so plotting them together
    collapsed `sh1`/`uh1` onto the same x-position with no visual distinction between
    them. Within each tab: one panel per corpus (named above it), colour = model family,
    y-axis anchored at 0 so slopes are honestly comparable, vertical bar = trial-level
    p25-p75 spread at each phase (not just the winner).
    """)
    return


@app.cell
def _(hc, mo, pl, summary_df, theme_switch):
    _ARCH_PREFIX = {"Shared": "sh", "Independent": "uh"}
    _panels = {}
    for _label, _prefix in _ARCH_PREFIX.items():
        _prog = (
            summary_df.filter(pl.col("stage").str.starts_with(_prefix))
            .with_columns(pl.col("stage").str.slice(-1).cast(pl.Int64).alias("phase"))
        )
        _chart = (
            hc.plot_progression(_prog, color_col="model_family", style_col="corpus", dark=theme_switch.value)
            if not _prog.is_empty() else None
        )
        _panels[_label] = _chart if _chart is not None else mo.callout(mo.md("_No data to plot._"), kind="neutral")
    mo.ui.tabs(_panels)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Stage navigator

    Every loaded stage renders below as its own top-level tab, so switching stages is a
    click, never a re-run. The load form at the top (families, stages, data source) and the
    corpus picker control what is in `trials_raw`; every stage that ends up loaded gets a
    tab here, in `sh1→sh2→sh3`/`uh1→uh2→uh3` order. The statistical sections fill in once
    **Compute verdicts** is pressed.
    """)
    return


@app.cell
def _(STAGES, trials_raw):
    # Fixed sh1..sh3/uh1..uh3 order (not load order) restricted to whatever's actually
    # in trials_raw - this replaces the old single arch_picker/phase_picker radio pair.
    # Every downstream Stage Navigator view below builds ONE dict entry per stage here
    # (never gated behind a picker), so opening a different stage's tab costs nothing
    # more than the click - see build_reporter's cache for why recomputation isn't the
    # actual bottleneck (it's building N stages instead of 1 up front that is).
    STAGES_LOADED = [
        _s for _s in STAGES if _s in set(trials_raw.runs["stage"].drop_nulls().unique().to_list())
    ]
    return (STAGES_LOADED,)


@app.cell
def _(mo, picked_families):
    # "Already settled elsewhere, does it settle here too" - e.g. xlmr's sh2 config vs
    # mbert's own sh2 sweep. point_id is directly comparable across model_name at the same
    # (stage, kind) since it's built only from ax__ columns, never model identity.
    reference_model_picker = mo.ui.dropdown(
        options=picked_families,
        value=picked_families[0] if picked_families else None,
        label="Reference model — check whether ITS settled config also settles for the others",
    )
    reference_model_picker
    return (reference_model_picker,)


@app.cell
def _(
    STAGES_LOADED,
    build_reporter,
    verdict_alpha,
    corpus_picker,
    verdict_margin,
    mo,
    pl,
    reference_model_picker,
    trials_raw,
    verdict_seed,
    verdicts_requested,
):
    # Not a Reporter method: compare_models() compares whole score DISTRIBUTIONS between
    # model_names (Tukey-HSD), and head_config_agreement() compares heads WITHIN one
    # model_name - neither is "does model B's own sweep land on model A's winning point_id".
    # Built only from already-public Reporter pieces; if this proves broadly useful beyond
    # this one notebook cell, promote it to Reporter itself, backed by its own tests.

    def _check_cross_model_settlement(rep_reference, rep_target):
        _ref_winner = rep_reference.config_winner()
        _tgt_winner = rep_target.config_winner()
        _tgt_means = rep_target.point_means()
        _ref_point = _ref_winner.best_point_id
        _in_target_winner_set = _ref_point in _tgt_winner.winner_set.split("|")
        _delta = _tgt_means.get(_ref_point, float("nan")) - _tgt_winner.best_mean
        _settles_too = _in_target_winner_set or (
            _delta == _delta and abs(_delta) <= rep_target.options.margin
        )
        return {
            "reference_model": rep_reference.model_name, "target_model": rep_target.model_name,
            "reference_best_point_id": _ref_point, "target_best_point_id": _tgt_winner.best_point_id,
            "agree": _ref_point == _tgt_winner.best_point_id,
            "in_target_winner_set": _in_target_winner_set, "delta": _delta, "settles_too": _settles_too,
        }

    # A local function with early `return`s, not mo.stop -- a stopped cell's names
    # vanish from program memory, which would blank every OTHER stage's tab too, not
    # just this one, since the final consolidation cell reads every stage's entry.
    def _build_cross_model_view(_stage):
        if not verdicts_requested:
            return mo.callout(mo.md("_Press **Compute verdicts** above to fit this check._"), kind="neutral")
        if reference_model_picker.value is None:
            return mo.callout(
                mo.md("_Pick a reference model above to check whether its settled config also "
                      "settles for the others._"),
                kind="neutral",
            )
        _margin = verdict_margin
        _alpha = verdict_alpha
        _seed = verdict_seed
        _other_names = sorted(
            n for n in trials_raw.runs.filter(pl.col("stage") == _stage)["model_name"]
            .drop_nulls().unique().to_list()
            if n and n != reference_model_picker.value
        )
        _rows = []
        for _cor in sorted(corpus_picker.value):
            try:
                _rep_ref = build_reporter(
                    _stage, reference_model_picker.value, _cor, _margin, _alpha, _seed
                )
            except ValueError:
                continue
            for _name in _other_names:
                try:
                    _rep_tgt = build_reporter(_stage, _name, _cor, _margin, _alpha, _seed)
                except ValueError:
                    continue
                _row = _check_cross_model_settlement(_rep_ref, _rep_tgt)
                _row["corpus"] = _cor
                _rows.append(_row)

        if not _rows:
            return mo.callout(
                mo.md("_No second model with trials at this stage, so there is nothing to check the "
                      "reference model's configuration against. Add a family in the picker at the top "
                      "to compare._"),
                kind="neutral",
            )
        return mo.vstack([
            mo.md(
                f"##### Does `{reference_model_picker.value}`'s settled `{_stage}` config also "
                "settle for the other loaded models?\n"
                "_`settles_too` is True when the reference's winning config is either inside the "
                "target's own Tukey/Dunnett winner set, or within the equivalence margin of the "
                "target's own best mean — the same answer, not a coincidentally close one._"
            ),
            mo.ui.table(
                pl.DataFrame(_rows).select([
                    "corpus", "reference_model", "target_model", "reference_best_point_id",
                    "target_best_point_id", "agree", "in_target_winner_set", "delta", "settles_too",
                ]),
                selection=None,
            ),
        ])

    # One entry per loaded stage -- built eagerly for all of them (build_reporter's own
    # cache means opening a different stage's tab later is free), not gated behind a picker.
    cross_model_view = {_stage: _build_cross_model_view(_stage) for _stage in STAGES_LOADED}
    return (cross_model_view,)


@app.cell
def _(STAGES_LOADED, corpus_picker, hu, pl, trials_raw):
    # src_df_by_stage needs real param_*/metric columns (numeric_candidates/axis plots/
    # Reporter target resolution downstream all read named columns off it) -- pivoted
    # here ONE STAGE AT A TIME (never the whole selection at once), so each pivot stays
    # the same narrow ~1/9th-of-full-domain slice this used to be for a single picked
    # stage. Eagerly looping every loaded stage keeps every stage's tab pre-built
    # (this notebook's whole "all stages at a moment's notice" point), at the cost of
    # holding N narrow pivots in memory instead of 1 -- still far short of pivoting the
    # full domain at once, which is the shape that actually crashes Pyodide's WASM heap.
    def _build_src_df(_stage):
        _runs_stage = trials_raw.runs.filter(
            (pl.col("stage") == _stage) & pl.col("corpus").is_in(corpus_picker.value) & (pl.col("status") != "FAILED")
        )
        _run_ids = _runs_stage["run_id"].to_list()
        # __all__m-suffixed (language-aggregated) metrics only -- nothing downstream
        # (resolve_target, axis_effect_strip's target_col) ever reads a per-language
        # breakdown column, and this notebook's metrics table is wide enough (354
        # distinct names / 3.7M rows across the full domain) that pivoting every
        # per-language variant too is a real, unnecessary crash-risk multiplier, not
        # just wasted work -- confirmed directly for this exact shape in
        # eda/worker_analysis.py (a 128K-row single stage fatally crashed Pyodide's
        # WASM heap on an unnarrowed metrics+params pivot). The canonical global-F1
        # name (f1__global__all__m) already ends with "__all__m" by construction, so
        # it needs no separate is_in() check alongside this suffix filter -- an
        # earlier version of this notebook OR'd in GLOBAL_METRIC_CANDIDATES here too,
        # but that only ever existed to catch three legacy spellings db_migrate has
        # since normalised out of every row in the live data (see GLOBAL_F1_METRIC's
        # definition in the imports cell).
        _metrics_stage = trials_raw.metrics.filter(
            pl.col("run_id").is_in(_run_ids) & pl.col("metric").str.ends_with("__all__m")
        )
        _params_stage = trials_raw.params.filter(pl.col("run_id").is_in(_run_ids))
        return hu.to_wide(hu.TrialFrames(runs=_runs_stage, metrics=_metrics_stage, params=_params_stage))

    src_df_by_stage = {_stage: _build_src_df(_stage) for _stage in STAGES_LOADED}
    return (src_df_by_stage,)


@app.cell
def _(STAGES_LOADED, mo, pl, src_df_by_stage, trial_source):
    # mo.stop's first argument is the PREDICATE. Passing a non-empty string here
    # made it unconditionally truthy, so this whole cell used to stop on every
    # run and the confound warnings below were never computed, let alone shown.
    # A local function with an early `return`, not mo.stop -- a stopped cell's names
    # vanish from program memory, which would blank every OTHER stage's entry too.
    # Marimo cell bodies are not ordinary Python functions (an early `return` right in
    # the cell body is a syntax error -- `marimo check` catches this directly), so the
    # early-exit has to live inside a real nested function instead.
    from src.tracking.trial_frames import load_loss_curves_raw as _load_loss_curves_raw

    def _build_confounds_view(src_df):
        if src_df.is_empty() or "run_id" not in src_df.columns:
            return mo.md("")

        # sample_abs is the parent's value, joined onto every child as a runs column.
        _n_sample_vals = src_df["sample_abs"].drop_nulls().n_unique() if "sample_abs" in src_df.columns else 0
        _sample_vals = sorted(src_df["sample_abs"].drop_nulls().unique().to_list()) if _n_sample_vals else []

        # Loss history for just these runs, from the live DB or the trimmed mirror.
        _loss_error = None
        try:
            _loss_df = _load_loss_curves_raw(
                trial_source, src_df["run_id"].to_list(), keys=["loss__train_loss"]
            )
        except Exception as _exc:  # pylint: disable=broad-exception-caught  (named in the epoch-count note)
            _loss_df = pl.DataFrame()
            _loss_error = repr(_exc)
        if _loss_df.is_empty():
            _loss_df = pl.DataFrame({"run_id": [], "key": [], "step": [], "value": []})
        # loss__* mixes two logging granularities under one prefix: loss__train_loss/
        # loss__val_loss/loss__batch_size at step=epoch (small numbers), and
        # loss__batch_train_loss at step=a continuous global batch index across the whole
        # run (can run into the thousands). Taking max(step) over every key indiscriminately
        # used to blend the two, reporting e.g. "spans 7 distinct values (1-6692)" as if that
        # were all early-stopping variance in epoch count, when most of that range was really
        # batch indices. loss__train_loss is the one key logged at epoch granularity by every
        # stage that logs curves at all (sh1/sh2/sh3/uh1's _fit and uh2/uh3's
        # run_ensemble_trial both log it; only _fit-based stages also log the batch series).
        _epoch_loss_df = _loss_df.filter(pl.col("key") == "loss__train_loss") if not _loss_df.is_empty() else _loss_df
        _epoch_by_run = (
            _epoch_loss_df.group_by("run_id").agg(pl.col("step").max().alias("max_step"))
            if not _epoch_loss_df.is_empty() else None
        )
        _epoch_counts = _epoch_by_run["max_step"] if _epoch_by_run is not None else None
        _n_epoch_vals = _epoch_counts.n_unique() if _epoch_counts is not None else 0

        _warnings = []
        if _n_sample_vals > 1:
            _warnings.append(
                f"**sample_abs** spans {_n_sample_vals} distinct values in this stage: {_sample_vals} — "
                "F1 comparisons below aren't sample-size-controlled except in the LR-scatter cell "
                "further down, which pins to one shared sample_abs value across every "
                "corpus/model_family (see its own `sample_abs` picker)."
            )
        if _n_epoch_vals > 1:
            _warnings.append(
                f"**epochs trained** (proxied via `loss__train_loss`'s max epoch) spans {_n_epoch_vals} "
                f"distinct values ({int(_epoch_counts.min())}–{int(_epoch_counts.max())}) — likely early "
                "stopping; trials that stopped early may not be comparable to full-length runs."
            )
        elif _loss_error is not None:
            _warnings.append(f"_epoch-count check skipped: the loss-curve query failed ({_loss_error})._")
        elif _epoch_loss_df.is_empty():
            _warnings.append("_epoch-count check skipped — no loss-curve data logged for this stage's trials._")

        # max_seq_length is the one axis where a "shorter wins" result is easy to
        # over-read as "truncation helps" when it's really early-stopping/patience
        # exhausting the iteration budget faster for cheap-per-step (short-seq_len)
        # trials than for expensive-per-step (long-seq_len) ones - same wall-clock/
        # trial-count budget, but very different epoch counts reached. Surfacing the
        # per-seq_len mean epoch count turns that from a hunch into a checkable number.
        if _epoch_by_run is not None and not _epoch_by_run.is_empty() and "param_model__seq_len" in src_df.columns:
            _seq_len_epochs = (
                src_df.select(["run_id", "param_model__seq_len"])
                .join(_epoch_by_run, on="run_id", how="inner")
                .drop_nulls("param_model__seq_len")
            )
            if _seq_len_epochs["param_model__seq_len"].n_unique() > 1:
                _by_seq_len = (
                    _seq_len_epochs.group_by("param_model__seq_len")
                    .agg(pl.col("max_step").mean().alias("mean_epochs"), pl.col("max_step").len().alias("n"))
                    .sort("param_model__seq_len")
                )
                _min_mean, _max_mean = _by_seq_len["mean_epochs"].min(), _by_seq_len["mean_epochs"].max()
                if _max_mean and (_max_mean - _min_mean) / _max_mean > 0.2:
                    _rows_str = "; ".join(
                        f"seq_len={int(_r['param_model__seq_len'])}: {_r['mean_epochs']:.1f} epochs (n={_r['n']})"
                        for _r in _by_seq_len.iter_rows(named=True)
                    )
                    _warnings.append(
                        f"**max_seq_length vs epochs-trained confound**: mean epoch count differs "
                        f"materially across `max_seq_length` values — {_rows_str}. A shorter seq_len "
                        "winning the F1 comparison may reflect it reaching more effective training "
                        "under the same early-stopping/iteration budget, not truncation itself helping."
                    )

        # batch_size should not vary systematically with max_seq_length - that's the
        # confound that let XLM-R's sh2 seq_len=256 VRAM-clamp-to-8 go unnoticed (fixed
        # 2026-09-13 by dropping the static clamp in src/hpo/hpo_search_space.py in favor
        # of transformer_worker.py's reactive OOM-halving). learning_rate is sampled
        # independently of batch_size, so a seq_len group whose batch_size collapses
        # (VRAM-limited or otherwise) may really be training with an LR tuned for a
        # much larger batch - a seq_len effect on F1 may actually be this mismatch.
        if "param_model__seq_len" in src_df.columns and "param_model__bs" in src_df.columns:
            _bs_by_seq_len_df = (
                src_df.select(["param_model__seq_len", "param_model__bs"])
                .drop_nulls()
            )
            if _bs_by_seq_len_df["param_model__seq_len"].n_unique() > 1:
                _bs_by_seq_len = (
                    _bs_by_seq_len_df.group_by("param_model__seq_len")
                    .agg(
                        pl.col("param_model__bs").mean().alias("mean_bs"),
                        pl.col("param_model__bs").std().alias("std_bs"),
                        pl.col("param_model__bs").len().alias("n"),
                    )
                    .sort("param_model__seq_len")
                )
                _min_mean_bs, _max_mean_bs = _bs_by_seq_len["mean_bs"].min(), _bs_by_seq_len["mean_bs"].max()
                if _max_mean_bs and (_max_mean_bs - _min_mean_bs) / _max_mean_bs > 0.2:
                    _bs_rows_str = "; ".join(
                        f"seq_len={int(_r['param_model__seq_len'])}: mean batch_size={_r['mean_bs']:.1f}"
                        + (" (std=0, fully clamped)" if not _r["std_bs"] else f" (std={_r['std_bs']:.1f})")
                        + f" (n={_r['n']})"
                        for _r in _bs_by_seq_len.iter_rows(named=True)
                    )
                    _warnings.append(
                        f"**max_seq_length vs batch_size confound**: mean `param_model__bs` differs "
                        f"materially across `max_seq_length` values — {_bs_rows_str}. Since "
                        "`learning_rate` is sampled independently of batch_size, a seq_len group with a "
                        "systematically smaller (possibly VRAM-limited) batch size may be training with "
                        "an LR tuned for a larger batch — a seq_len effect on F1 may really be this "
                        "LR/batch-size mismatch rather than sequence length itself."
                    )

        if _warnings:
            return mo.callout(mo.md("  \n".join(_warnings)), kind="warn")
        return mo.callout(mo.md("_No sample-size or epoch-count confounds detected in this stage._"), kind="success")

    confounds_view = {_stage: _build_confounds_view(src_df_by_stage[_stage]) for _stage in STAGES_LOADED}
    return (confounds_view,)


@app.cell
def _(hu, mo, src_df_by_stage):
    # target_col is the same canonical column name in every stage's src_df (the
    # GLOBAL_F1_METRIC comment in the imports cell confirms there is no live data left
    # anywhere on the legacy fallback spellings), so this resolves it once against
    # whichever loaded stage has data, rather than threading a per-stage lookup through
    # every downstream chart cell for a value that never actually varies by stage.
    target_col = next(
        (hu.resolve_target(_df, head=None) for _df in src_df_by_stage.values() if not _df.is_empty()),
        None,
    )
    if target_col is None:
        mo.stop(True, mo.callout(mo.md("_No global-F1 target for any loaded stage._"), kind="neutral"))
    return (target_col,)


@app.cell
def _(ReportOptions, SELECTION_MARGIN_TRANSFORMER, mo, trials_raw):
    # Reporter.build/build_all key on model_name, not model_family - at uh2/uh3 the
    # logged model_family carries a "-ensemble" bookkeeping suffix (Reporter strips it
    # internally via _family_of/_resolve_space, but a picker built from model_family
    # would hand Reporter a value like "byt5-ensemble" that isn't a real model_name and
    # silently get an empty design). A multiselect (not a single-select dropdown) lets
    # several (model_name, corpus) cells be compared side by side below, each in its own
    # accordion card. Defaults to every pair present across every LOADED stage (not just
    # one) - the same cell selection now applies uniformly across every stage's tab.
    _pairs = sorted(
        {
            (r["model_name"], r["corpus"])
            for r in trials_raw.runs.select(["model_name", "corpus"]).unique().rows(named=True)
            if r["model_name"] and r["corpus"]
        }
    ) if not trials_raw.runs.is_empty() else []
    mo.stop(not _pairs, mo.callout(mo.md("_No (model, corpus) cell loaded._"), kind="neutral"))
    # The cells and the verdict settings are one form: every section that fits a Reporter
    # (verdicts, power, the Bayesian cross-check, interactions, the cross-model check, the sh2
    # learning-rate optimum) waits for "Compute verdicts" and then keeps the submitted
    # settings, so moving a slider refits nothing until the next press. The axis plots and
    # correlations, which fit nothing, read the defaults (every cell) until then.
    verdict_defaults = {
        "cells": [f"{_m}|{_c}" for _m, _c in _pairs], "margin": SELECTION_MARGIN_TRANSFORMER,
        "alpha": ReportOptions().conformal_alpha, "seed": ReportOptions().seed,
    }
    verdict_form = mo.md("{cells}\n\n{margin} {alpha} {seed}").batch(
        cells=mo.ui.multiselect(
            options={f"{_m} / {_c}": f"{_m}|{_c}" for _m, _c in _pairs},
            value=[f"{_m} / {_c}" for _m, _c in _pairs],
            label="Cells under test (applies across every stage tab)",
        ),
        margin=mo.ui.slider(
            0.0, 0.05, value=SELECTION_MARGIN_TRANSFORMER, step=0.0025,
            label="Equivalence margin: an F1 difference this small is not worth acting on (default: selection's)",
        ),
        alpha=mo.ui.slider(
            0.02, 0.30, value=ReportOptions().conformal_alpha, step=0.02,
            label="Conformal alpha (1-alpha coverage, feeds the config-winner conformal set)",
        ),
        seed=mo.ui.number(value=ReportOptions().seed, start=1, stop=2**31 - 1, step=1, label="Seed"),
    ).form(submit_button_label="Compute verdicts", bordered=False)
    verdict_form
    return verdict_defaults, verdict_form


@app.cell
def _(verdict_defaults, verdict_form):
    # The submitted verdict settings (the defaults before the first press).
    _choice = verdict_form.value or verdict_defaults
    verdicts_requested = verdict_form.value is not None
    selected_pairs = [tuple(_v.split("|")) for _v in _choice["cells"]]
    verdict_margin = float(_choice["margin"])
    verdict_alpha = float(_choice["alpha"])
    verdict_seed = int(_choice["seed"])
    return selected_pairs, verdict_alpha, verdict_margin, verdict_seed, verdicts_requested


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Statistical verdicts — is this sweep big enough to decide?

    One card per selected cell under test — expand several at once to compare. Every verdict
    below comes from `src.evaluation.hpo_report.Reporter`, answering seven fixed questions per cell.
    Terms used below, in plain language:

    - **coverage** (Q1) — did the sweep visit every reachable design point.
    - **confounds** — the equal-grounds audit: which non-swept factors (an inherited base
      config, `sample_abs`, precision/tf32) varied across this cell's trials, and what was
      done about each (partitioned, covariate-adjusted, pinned, or just flagged).
    - **config winner** (Q4) — the whole cell's best configuration, and whether it's
      **SETTLED** (a single winner, adequately powered, conformal interval inside the
      margin), **TIED** (same conditions, but more than one config is practically
      indistinguishable — a result, not a failure to decide), or **NOT YET SETTLED**.
    - **axis levels** (Q5) — one row per (axis, level): its adjusted mean, the gap to the
      axis's own winner with a simultaneous Tukey confidence interval and Dunnett-vs-best
      p-value, and a derived verdict — `DECISIVE` (significant and adequately powered),
      `FLAT` (equivalence asserted inside the margin — safe to freeze), `UNDERSWEPT`
      (neither shown yet), `UNSTABLE` (a real effect whose winner moves depending on another
      axis — see the interaction panel below), or `INSUFFICIENT` (nothing estimable).
    """)
    return


@app.cell
def _(mo):
    # numerical()/report() dump the FULL per-cell output (a long tidy frame + a multi-
    # paragraph narrative) -- harmless to compute, but rendering it eagerly for every
    # selected cell, in every loaded stage's tab, is exactly the kind of per-cell blob
    # that made the old "render every stage's tabs at once" design too big to render at
    # all; gated the same way the Bayesian deep-dive/sweep-axis-plots buttons already are.
    run_full_reports = mo.ui.run_button(label="Show full numerical frame / narrative report per cell")
    run_full_reports
    return (run_full_reports,)


@app.cell
def _(
    STAGES_LOADED,
    build_reporter,
    verdict_alpha,
    verdict_margin,
    mo,
    pl,
    run_full_reports,
    selected_pairs,
    verdict_seed,
    verdicts_requested,
):
    # Reporter.build is the single entry point for every verdict/tie/interaction below - it
    # resolves the design space, rename map and stage_corpus_force internally (a caller
    # passing the wrong rename map used to silently empty the whole design, the dominant
    # historical bug behind this notebook's old hs.design_matrix calls), so nothing but the
    # cell key is needed here. Nothing is fitted before "Compute verdicts": every stage then
    # gets an empty Reporter dict, which each downstream section reads as "press the button".
    _selected_pairs = list(selected_pairs)

    def _build_verdicts_for_stage(_stage):
        _cards = {}
        _reps = {}
        if not verdicts_requested:
            return _reps, mo.callout(
                mo.md("_Press **Compute verdicts** above: this fits one Reporter per selected cell "
                      "and stage, so it waits for the button._"), kind="neutral")
        for _name, _cor in _selected_pairs:
            try:
                _rep = build_reporter(
                    _stage, _name, _cor,
                    verdict_margin, verdict_alpha, verdict_seed,
                )
            except ValueError as _e:
                _cards[f"`{_name}` / `{_cor}`"] = mo.callout(mo.md(f"_{_e}_"), kind="neutral")
                continue
            _reps[(_name, _cor)] = _rep

            _cov = _rep.coverage()
            _confounds = _rep.confounds()
            _het = _confounds.filter(~pl.col("homogeneous")) if not _confounds.is_empty() else pl.DataFrame()
            _winner = _rep.config_winner()
            _state = "SETTLED" if _winner.settle else ("TIED" if _winner.tied else "NOT YET SETTLED")
            _levels = _rep.axis_levels()
            # lack_of_fit()/sample_abs_variance_drift() are cheap whole-cell diagnostics
            # Reporter itself never surfaced anywhere in this notebook before -- one line
            # each, so folding them into the same card costs nothing worth gating.
            _lof = _rep.lack_of_fit()

            _blocks = [
                mo.md(
                    f"**{_cov.n_visited}/{_cov.n_reachable}** reachable points visited "
                    f"({100.0 * _cov.coverage_frac:.1f}%)."
                    + (f"  \n⚠️ not constant across trials: {', '.join(_het['column'].to_list())}"
                       if not _het.is_empty() else "")
                ),
                mo.md(
                    f"**Config winner: {_state}** — best `{_winner.best_point_id}` "
                    f"(mean={_winner.best_mean:.4f}). {_winner.reason}"
                ),
                mo.md(
                    f"**Lack of fit**: sigma_ratio={_lof.sigma_ratio:.2f}"
                    + (" — unmodeled interaction likely; read DECISIVE verdicts below with that in mind."
                       if _lof.lack_of_fit_detected else " — additive model already captures the structure.")
                ),
            ]
            if not _levels.is_empty():
                _blocks.append(mo.ui.table(
                    _levels.select([
                        "axis", "level", "is_winner", "ls_mean", "ci_lo", "ci_hi", "n_reps",
                        "diff_vs_winner", "tukey_ci_lo", "tukey_ci_hi", "dunnett_p", "equivalent",
                        "omega2_partial", "axis_verdict",
                    ]),
                    label="Axis levels — DECISIVE/FLAT safe to freeze, UNDERSWEPT/UNSTABLE need more work",
                ))
            # sample_abs_stability() is an "Expensive (per-size axis_levels() fan-out)"
            # call per its own docstring -- only paid where sample_abs actually varies in
            # this cell (its own internal guard), which is also exactly when the question
            # is meaningful at all.
            if _rep.prepared.sample_abs_varies:
                _stab = _rep.sample_abs_stability()
                _drift = _rep.sample_abs_variance_drift()
                _stab_blocks = []
                if not _stab.is_empty():
                    _stab_blocks.append(mo.ui.table(
                        _stab.select(["axis", "partner_level", "global_winner", "local_winner", "winner_holds"]),
                        label="Does an axis's winner change across observed sample_abs sizes?",
                    ))
                _stab_blocks.append(mo.md(
                    f"**Variance drift across sample_abs**: {'YES' if _drift.variance_drift else 'no'} "
                    f"(Brown-Forsythe p={_drift.p_value:.3g}, sizes={_drift.sizes})"
                ))
                _blocks.append(mo.accordion({"Stability across sample_abs sizes": mo.vstack(_stab_blocks, gap="0.5rem")}))
            if run_full_reports.value:
                _blocks.append(mo.accordion({
                    "Full numerical frame (every question, one tidy table)": mo.ui.table(_rep.numerical(), selection=None),
                    "Full narrative report": mo.md(f"```\n{_rep.report()}\n```"),
                }))
            else:
                _blocks.append(mo.callout(
                    mo.md("_Press **Show full numerical frame / narrative report per cell** above for this cell's "
                          "full `numerical()`/`report()` dump._"),
                    kind="neutral",
                ))
            _cards[f"`{_name}` / `{_cor}`"] = mo.vstack(_blocks, gap="0.5rem")
        return _reps, (mo.ui.tabs(_cards) if _cards else mo.callout(mo.md("_No Reporter buildable for any selected cell._"), kind="neutral"))

    # Eager across every loaded stage -- an empty dict for a stage propagates as ordinary
    # falsy data through every downstream section keyed by the same stage, rather than
    # mo.stop's cascade blanking sibling stages/sections.
    _by_stage = {_stage: _build_verdicts_for_stage(_stage) for _stage in STAGES_LOADED}
    reporters_by_stage_pair = {_stage: _reps for _stage, (_reps, _view) in _by_stage.items()}
    verdicts_view = {_stage: _view for _stage, (_reps, _view) in _by_stage.items()}
    return reporters_by_stage_pair, verdicts_view


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Bayesian cross-check — does a probabilistic model agree?

    A second, independent engine over the same cells: `src/evaluation/hpo_bayes.py`'s
    `BayesEvaluator`. Two fast (non-MCMC) methods run here, eagerly, for every stage:

    - **Discrete axes** — `bayesian_ridge_levels()`: the absolute posterior mean/CI of
      each level from one closed-form `BayesianRidge` fit over the full joint design.
      `agrees` is True when the level with the highest posterior mean is the SAME level
      `axis_levels()` above already named the classical winner — corroboration, not a
      contradiction, when both independently read a level as best on an axis that's
      still UNDERSWEPT.
    - **Continuous axes** — `gp_optimum()`: a Gaussian-Process posterior fit on the axis,
      giving a point estimate and credible interval for the argmax LOCATION (not F1
      itself — see `GPOptimumRow`'s own docstring). `agrees` cross-checks that location
      against the `range_resolution()`/Next-sweep-action-table's own proposed region.

    The remaining, genuinely MCMC (`pymc`) methods — `hierarchical_level_effects`,
    `hierarchical_interaction`, `optuna_importance`, `config_win_probabilities` — are a
    real fit per axis per cell that can block for minutes, so they stay behind the
    **"Compute Bayesian deep-dive"** button per stage below, rather than eager.
    """)
    return


@app.cell
def _(
    BayesEvaluator,
    BayesOptions,
    STAGES_LOADED,
    build_reporter,
    verdict_alpha,
    verdict_margin,
    mo,
    pl,
    reporters_by_stage_pair,
    trials_raw,
    verdict_seed,
):
    # Rebuilt via the shared build_reporter cache (see its own definition, right after
    # trials_raw's loading cell) rather than threading the already-built Reporter objects
    # out of reporters_by_stage_pair - Reporter itself is cheap to rebuild once genuinely
    # cached; what used to make this NOT free was every cell keeping its own separate
    # cache silo for the identical call, not the rebuild itself.
    @mo.persistent_cache
    def _bayes_axis_rows(_stage: str, _name: str, _cor: str, _margin: float, _alpha: float, _seed: int):
        try:
            _rep = build_reporter(_stage, _name, _cor, _margin, _alpha, _seed)
        except ValueError:
            return pl.DataFrame()
        _bayes = BayesEvaluator.build(
            trials_raw, _stage, _cor, _name, options=BayesOptions(seed=_seed), reporter=_rep
        )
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
                "axis": _axis, "kind": "discrete", "leading_level": _best["level"],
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
                "axis": _axis, "kind": "continuous", "leading_level": "",
                "point_estimate": _gp.posterior_mean_argmax,
                "ci_lo": _gp.ci_lo, "ci_hi": _gp.ci_hi,
                "classical_winner": "", "agrees": _gp.agrees_with_reporter_range,
            })
        return pl.DataFrame(_rows) if _rows else pl.DataFrame()

    _margin = verdict_margin
    _alpha = verdict_alpha
    _seed = verdict_seed

    def _view_for_stage(_stage):
        _cards = {}
        for _name, _cor in reporters_by_stage_pair.get(_stage, {}):
            _df = _bayes_axis_rows(_stage, _name, _cor, _margin, _alpha, _seed)
            _cards[f"`{_name}` / `{_cor}`"] = (
                mo.ui.table(_df, label="Bayesian cross-check per axis", selection=None)
                if not _df.is_empty()
                else mo.callout(mo.md("_No discrete/continuous axis to cross-check for this cell._"), kind="neutral")
            )
        return mo.ui.tabs(_cards) if _cards else mo.callout(mo.md("_No cell selected above, or **Compute verdicts** not pressed yet._"), kind="neutral")

    # Eager across every loaded stage -- see verdicts_view's own comment for why an
    # empty per-stage entry (not mo.stop) is what keeps sibling stages/sections alive.
    bayesian_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (bayesian_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    #### Bayesian deep-dive (MCMC) — gated, per stage

    `hierarchical_level_effects()`/`hierarchical_interaction()` (partial-pooling
    Bayesian ANOVA per axis / per axis-pair), `optuna_importance()` (fANOVA/PED-ANOVA
    surrogate cross-check), and `config_win_probabilities()` (posterior `p_best` per
    whole configuration) — `BayesEvaluator`'s three primary deliverables per its own
    docstring, and previously never called from this notebook at all. Each is a real
    `pymc`/Optuna-bootstrap fit, so press the button below per stage rather than have
    it run on every reactive re-run.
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
    verdict_alpha,
    verdict_margin,
    mo,
    pl,
    reporters_by_stage_pair,
    run_bayes_deepdive,
    trials_raw,
    verdict_seed,
):
    # build_reporter is called fresh INSIDE the cached function (not read off the
    # already-built reporters_by_stage_pair closure) so margin/alpha/seed stay part of
    # this cache's own key -- reading a captured Reporter object from outside would let
    # a margin/alpha change elsewhere go unnoticed and silently serve a stale deep-dive.
    @mo.persistent_cache
    def _deepdive_for_cell(_stage: str, _name: str, _cor: str, _margin: float, _alpha: float, _seed: int):
        try:
            _rep = build_reporter(_stage, _name, _cor, _margin, _alpha, _seed)
        except ValueError:
            return None
        _bayes = BayesEvaluator.build(
            trials_raw, _stage, _cor, _name, options=BayesOptions(seed=_seed), reporter=_rep
        )
        _prep = _rep.prepared
        _level_rows = [
            _bayes.hierarchical_level_effects(_a) for _a in _prep.discrete_axes
        ]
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
            return mo.callout(
                mo.md(f"_Press **Compute Bayesian deep-dive — {_stage}** above._"), kind="neutral"
            )
        _margin = verdict_margin
        _alpha = verdict_alpha
        _seed = verdict_seed
        _cards = {}
        for _name, _cor in reporters_by_stage_pair.get(_stage, {}):
            _res = _deepdive_for_cell(_stage, _name, _cor, _margin, _alpha, _seed)
            if _res is None:
                continue
            _blocks = []
            if not _res["level_effects"].is_empty():
                _blocks.append(mo.ui.table(
                    _res["level_effects"], label="Hierarchical level effects (posterior mean/HDI/p_is_best)", selection=None,
                ))
            if not _res["interactions"].is_empty():
                _blocks.append(mo.ui.table(
                    _res["interactions"], label="Hierarchical pairwise interactions", selection=None,
                ))
            if not _res["importance"].is_empty():
                _blocks.append(mo.ui.table(
                    _res["importance"], label="Optuna fANOVA importance (bootstrapped)", selection=None,
                ))
            if not _res["win_prob"].is_empty():
                _blocks.append(mo.ui.table(
                    _res["win_prob"], label="Posterior p_best per configuration", selection=None,
                ))
            _cards[f"`{_name}` / `{_cor}`"] = (
                mo.vstack(_blocks, gap="0.5rem") if _blocks
                else mo.callout(mo.md("_Nothing estimable for this cell._"), kind="neutral")
            )
        return mo.ui.tabs(_cards) if _cards else mo.callout(mo.md("_No cell selected above, or **Compute verdicts** not pressed yet._"), kind="neutral")

    bayes_deepdive_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (bayes_deepdive_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### sh2 `learning_rate` vs `train_loss` — Bayesian optimum & the sh3/XLM-R clip range

    sh2 exists specifically to sweep `learning_rate`; this is the one chart in the
    notebook that actually models that relationship rather than showing it as a table
    row. `train_loss` is the last-epoch `loss__train_loss` step metric (already the
    highest-step row per trial in `TrialFrames.metrics` — no new query), sign-flipped
    so the same higher-is-better GP machinery applies
    (`src.tracking.trial_frames.train_loss_optimum_frame`).

    Shows: the GP posterior mean curve + uncertainty band (`BayesEvaluator.gp_curve`),
    the directly-labeled argmax + its own location credible interval
    (`.gp_optimum`), the CURRENT declared sh2 range, and the literal range sh3 will
    inherit for XLM-R (`src.hpo.hpo_config_selection.resolve_stage_config`) — the answer
    to "how tightly should sh2's range be clipped before handing off to sh3." XLM-R
    only: that handoff is the specific edge this decision is about.
    """)
    return


@app.cell
def _(
    BayesEvaluator,
    BayesOptions,
    verdict_alpha,
    verdict_margin,
    hc,
    hu,
    mo,
    pl,
    Reporter,
    reporters_by_stage_pair,
    ReportOptions,
    resolve_stage_config,
    theme_switch,
    trial_source,
    trials_raw,
    verdict_options,
    verdict_seed,
):
    # Cache the DATA only, never the chart - matching every other cached cell in
    # this notebook (_build_reporter/_build_all_and_agreement/_bayes_axis_rows all
    # return plain DataFrames). An alt.Chart isn't the kind of object
    # mo.persistent_cache is meant to round-trip through pickle; returning one from
    # a cached function was silently producing no output at all (no error, no
    # chart - chart-building has to happen fresh on every reactive run instead).
    @mo.persistent_cache
    def _lr_train_loss_data(_cor: str, _margin: float, _alpha: float, _seed: int):
        _loss_rows = hu.train_loss_optimum_frame(trials_raw)
        if _loss_rows.is_empty():
            return None, "_No `loss__train_loss` rows in the loaded trials — nothing to chart._"

        _expected = trials_raw.runs.filter(
            (pl.col("stage") == "sh2") & (pl.col("corpus") == _cor) & (pl.col("model_name") == "xlmr")
        )
        _n_trials = _expected.height
        _n_with_loss = _loss_rows.filter(pl.col("run_id").is_in(_expected["run_id"].to_list())).height

        _augmented_metrics = (
            trials_raw.metrics.vstack(_loss_rows) if not trials_raw.metrics.is_empty() else _loss_rows
        )
        _aug = hu.TrialFrames(runs=trials_raw.runs, metrics=_augmented_metrics, params=trials_raw.params)
        _opts = verdict_options("sh2", _margin, _alpha, _seed)
        try:
            _rep = Reporter.build(_aug, "sh2", _cor, "xlmr", metric="train_loss", options=_opts)
        except ValueError as _e:
            return None, f"_No train_loss Reporter buildable for `xlmr`/`{_cor}`: {_e}_"
        if "learning_rate" not in _rep.prepared.continuous_axes:
            return None, "_`learning_rate` is not a continuous axis in this cell._"

        _bayes = BayesEvaluator.build(
            _aug, "sh2", _cor, "xlmr", metric="train_loss", options=BayesOptions(seed=_seed), reporter=_rep,
        )
        _optimum = _bayes.gp_optimum("learning_rate")
        if _optimum.n_samples == 0:
            return None, "_GP fit skipped — too few sh2 trials with a usable `train_loss` row._"
        _curve = _bayes.gp_curve("learning_rate")

        _prep = _rep.prepared
        _points = pl.DataFrame({
            "x": _prep.dm["learning_rate"].cast(pl.Float64).to_numpy(),
            "y": -_prep.dm["y"].to_numpy(),  # flip train_loss back to its own true (positive) units
        })
        _curve_df = pl.DataFrame({"x": _curve.grid, "mean": [-m for m in _curve.mean], "std": _curve.std})
        _argmax_y = -max(_curve.mean)

        # resolve_stage_config is src/hpo/hpo_config_selection.py's real PRODUCTION
        # consumer (the training pipeline calls it to decide the next stage's config).
        # It reads the prior stage's trials itself; `source=trial_source` points it at the
        # same data this notebook loaded from (the live DB natively, the trimmed MLflow
        # mirror in a browser), so the handoff also works offline. Still caught: the
        # mirror only holds the families picked above, and without XLM-R there is no
        # sh2 history to resolve from.
        try:
            _handoff = resolve_stage_config(_cor, "xlmr", "sh2", "sh3", options=_opts, source=trial_source)
            _lr_override = _handoff.range_overrides.get("learning_rate")
            _proposed = (float(_lr_override[1]), float(_lr_override[2])) if _lr_override else None
            _handoff_note = (
                f"sh3/XLM-R handoff (`resolve_stage_config`): settled={_handoff.settled}, "
                + (f"range=[{_proposed[0]:.2e}, {_proposed[1]:.2e}]" if _proposed else "range=(frozen/unresolved)")
            )
        except Exception as _exc:  # pylint: disable=broad-exception-caught  (named in the handoff note)
            _proposed = None
            _handoff_note = (
                f"sh3/XLM-R handoff: unavailable ({_exc!r}); without XLM-R sh2 trials loaded, "
                "pick the xlmr family above"
            )

        _classical = _rep.range_resolution().filter(pl.col("axis") == "learning_rate")
        if not _classical.is_empty():
            _cr = _classical.row(0, named=True)
            _classical_note = (
                f"classical `range_resolution()` (f1-based): **{_cr['range_action']}** "
                f"-> [{_cr['proposed_lo']:.2e}, {_cr['proposed_hi']:.2e}]"
            )
        else:
            _classical_note = "classical `range_resolution()`: no row for `learning_rate`"
        _coverage_note = f"`train_loss` coverage: {_n_with_loss}/{_n_trials} sh2 trials"
        _payload = {
            "points": _points, "curve_df": _curve_df,
            "argmax_x": _optimum.posterior_mean_argmax, "argmax_y": _argmax_y,
            "declared_range": (_optimum.grid_lo, _optimum.grid_hi), "proposed_range": _proposed,
        }
        return _payload, f"{_coverage_note}. {_classical_note}; {_handoff_note}."

    _margin = verdict_margin
    _alpha = verdict_alpha
    _seed = verdict_seed
    _cards = {}
    for _name, _cor in reporters_by_stage_pair.get("sh2", {}):
        if _name != "xlmr":
            continue
        _payload, _note = _lr_train_loss_data(_cor, _margin, _alpha, _seed)
        if _payload is None:
            _cards[f"`xlmr` / `{_cor}`"] = mo.callout(mo.md(_note), kind="neutral")
            continue
        _chart = hc.continuous_optimum_chart(
            _payload["points"], _payload["curve_df"],
            argmax_x=_payload["argmax_x"], argmax_y=_payload["argmax_y"],
            declared_range=_payload["declared_range"], proposed_range=_payload["proposed_range"],
            axis="learning_rate", target_col="train_loss", log_x=True, dark=theme_switch.value,
        )
        _cards[f"`xlmr` / `{_cor}`"] = mo.vstack([_chart, mo.md(f"_{_note}_")], gap="0.5rem")

    # This chart only ever concerns sh2/xlmr (hardcoded above), so it's a single view,
    # not a per-stage dict like its neighbors -- the final consolidation cell slots it
    # into the "sh2" stage tab specifically instead of every stage's tab.
    sh2_lr_view = (
        mo.ui.tabs(_cards) if _cards
        else mo.callout(
            mo.md("_The sh2 `learning_rate`/`train_loss` chart needs an `xlmr` cell selected "
                  "above, with `sh2` loaded and **Compute verdicts** pressed._"),
            kind="neutral",
        )
    )
    return (sh2_lr_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### sh2 peak-LR evidence — bucketed early-stop/F1 vs the hardcoded scheduler peak

    `WarmupCosinePlateauScheduler` (`src/model/training_loop.py`) drives every sh3/uh1 trial
    with one FIXED per-family peak learning rate, taken from `LR_SCHED_PEAK_EVIDENCE`
    (mirrored here from `src.model.train_runtime._LR_SCHED_PEAK_EVIDENCE`, which this
    notebook never imports directly — that module pulls in `torch` at load time, fatal
    under WASM export) — NOT from that trial's own sampled `learning_rate`. This section
    derives what that peak *could* be read as from the raw sh2 evidence, bucketed by
    `model__lr`, alongside — not instead of — the classical/Bayesian machinery above.

    This bucketing is a HEURISTIC informed by human judgment (in particular, protecting
    whichever head turns out to be most fragile past the peak), not a formula
    guaranteed to reproduce today's `3e-5` / `5e-5` / `2e-5` exactly.
    `Reporter.range_resolution()` / `BayesEvaluator.gp_optimum()` may legitimately
    report WIDEN/HOLD with a wide credible interval on this same axis below — that is
    not a contradiction, it means those engines answer "where's the F1 optimum" while
    this bucketing answers the narrower "how high can LR go before early-stopping
    starts to break."

    Only sh2 trials carrying `train__n_epochs_max` are used
    (`hu.filter_instrumented`) — a legacy pre-instrumentation cohort was retagged into
    `sh2` by a stage-unification migration and lacks this param; for XLM-R, every sh2
    trial above ~7e-5 `model__lr` turns out to belong to that cohort, which would
    otherwise silently pull the suggested peak upward.
    """)
    return


@app.cell
def _(mo, pl, trials_raw):
    _families = sorted(
        trials_raw.runs.filter(pl.col("stage") == "sh2")["model_name"].drop_nulls().unique().to_list()
    )
    # One form: the bucketing fits a Reporter and a GP per family, so it waits for the button
    # and keeps the submitted settings.
    lr_evidence_form = mo.md("{families} {f1_frac} {early_stop} {n_bins}").batch(
        families=mo.ui.multiselect(_families, value=_families, label="Family"),
        f1_frac=mo.ui.slider(
            0.90, 1.00, value=0.97, step=0.005,
            label="Peak candidate must reach this fraction of the best bucket's F1",
        ),
        early_stop=mo.ui.slider(
            0.0, 0.50, value=0.15, step=0.01,
            label="Peak candidate's mean early-stop rate must stay at/below this",
        ),
        n_bins=mo.ui.number(value=8, start=4, stop=16, step=1, label="LR buckets"),
    ).form(submit_button_label="Compute LR-peak evidence", bordered=False)
    lr_evidence_form
    return (lr_evidence_form,)


@app.cell
def _(
    BayesEvaluator,
    BayesOptions,
    hc,
    hu,
    LR_SCHED_PEAK_EVIDENCE,
    lr_evidence_form,
    mo,
    pl,
    Reporter,
    ReportOptions,
    selection_options,
    theme_switch,
    trials_raw,
):
    _LO, _HI = 1e-5, 5e-4  # src.hpo.hpo_search_space._S2_LR_RANGE bounds (sh2/sh3/uh1-shared)

    @mo.persistent_cache
    def _lr_evidence_data(_family: str, _f1_frac: float, _es_thresh: float, _n_bins: int):
        _sh2_runs = trials_raw.runs.filter(
            (pl.col("stage") == "sh2") & (pl.col("model_name") == _family)
        )
        if _sh2_runs.is_empty():
            return None, f"_No sh2 trials loaded for `{_family}`._"
        _ids = _sh2_runs["run_id"].to_list()
        _frames = hu.TrialFrames(
            runs=_sh2_runs,
            metrics=trials_raw.metrics.filter(pl.col("run_id").is_in(_ids)),
            params=trials_raw.params.filter(pl.col("run_id").is_in(_ids)),
        )
        _frames = hu.filter_instrumented(_frames)
        if _frames.runs.is_empty():
            return None, f"_All sh2 `{_family}` trials lack `train__n_epochs_max` (legacy cohort only)._"

        _corpora = sorted(_frames.runs["corpus"].drop_nulls().unique().to_list())
        _per_corpus = {
            _cor: hu.sh2_lr_bucket_frame(_frames, "sh2", _cor, _family, lo=_LO, hi=_HI, n_bins=_n_bins)
            for _cor in _corpora
        }
        # Pooled across every corpus this family has sh2 evidence in -- the headline
        # suggested peak. The per-corpus tables below are what justify pooling (or not):
        # requirement is to SHOW the per-corpus agreement, not silently pool without it.
        _pooled = hu.sh2_lr_bucket_frame(_frames, "sh2", _corpora, _family, lo=_LO, hi=_HI, n_bins=_n_bins)
        _suggestion = hu.suggest_lr_peak(_pooled, _f1_frac, _es_thresh)

        # Per-head breakdown -- same trials/buckets, substituting f1__{head}__all__m.
        _heads = Reporter.heads(_frames) if not _frames.metrics.is_empty() else []
        _head_rows = []
        for _h in _heads:
            _hb = hu.sh2_lr_bucket_frame(_frames, "sh2", _corpora, _family, head=_h, lo=_LO, hi=_HI, n_bins=_n_bins)
            _hsugg = hu.suggest_lr_peak(_hb, _f1_frac, _es_thresh) if not _hb.is_empty() else None
            _top_bucket = _hb.sort("bucket_lo").tail(1) if not _hb.is_empty() else pl.DataFrame()
            _still_climbing = (
                not _top_bucket.is_empty()
                and _top_bucket["mean_f1"][0] is not None
                and _suggestion is not None
                and _top_bucket["mean_f1"][0] >= (_suggestion["best_f1"] * _f1_frac)
                and _top_bucket["bucket_hi"][0] >= _HI * 0.9
            )
            _head_rows.append({
                "head": _h,
                "suggested_peak": _hsugg["suggested_peak"] if _hsugg else None,
                "top_bucket_f1": _top_bucket["mean_f1"][0] if not _top_bucket.is_empty() else None,
                "top_bucket_early_stop": _top_bucket["mean_early_stopped"][0] if not _top_bucket.is_empty() else None,
                "still_climbing_at_top": _still_climbing,
            })
        _head_df = pl.DataFrame(_head_rows) if _head_rows else pl.DataFrame()

        # Classical/Bayes cross-check on one representative corpus -- a cross-check
        # display, not the headline number; every corpus's own numbers are already
        # visible in the per-corpus table above.
        _classical_note, _bayes_note = "", ""
        if _corpora:
            _cor0 = _corpora[0]
            try:
                _rep = Reporter.build(_frames, "sh2", _cor0, _family, options=selection_options("sh2"))
                if "learning_rate" in _rep.prepared.continuous_axes:
                    _rr = _rep.range_resolution().filter(pl.col("axis") == "learning_rate")
                    if not _rr.is_empty():
                        _r = _rr.row(0, named=True)
                        _classical_note = (
                            f"classical (`{_cor0}`): **{_r['range_action']}** "
                            f"-> [{_r['proposed_lo']:.2e}, {_r['proposed_hi']:.2e}]"
                        )
                    _bayes = BayesEvaluator.build(
                        _frames, "sh2", _cor0, _family, options=BayesOptions(), reporter=_rep,
                    )
                    _gp = _bayes.gp_optimum("learning_rate")
                    if _gp.n_samples and not _gp.identified:
                        _bayes_note = (
                            f"Bayes GP (`{_cor0}`): optimum not placed (status `{_gp.status}`): "
                            f"{_gp.posterior_mean_argmax:.2e}, but anywhere in "
                            f"[{_gp.ci_lo:.2e}, {_gp.ci_hi:.2e}] is as good on the sampled range"
                        )
                    elif _gp.n_samples:
                        _bayes_note = (
                            f"Bayes GP argmax (`{_cor0}`): {_gp.posterior_mean_argmax:.2e} "
                            f"(CI [{_gp.ci_lo:.2e}, {_gp.ci_hi:.2e}])"
                        )
            except ValueError:
                pass

        return {
            "per_corpus": _per_corpus, "suggestion": _suggestion, "head_df": _head_df,
            "classical_note": _classical_note, "bayes_note": _bayes_note, "corpora": _corpora,
        }, None

    _cards = {}
    _lr_choice = lr_evidence_form.value
    for _family in (_lr_choice["families"] if _lr_choice is not None else []):
        _data, _err = _lr_evidence_data(
            _family, float(_lr_choice["f1_frac"]), float(_lr_choice["early_stop"]), int(_lr_choice["n_bins"]),
        )
        if _data is None:
            _cards[f"`{_family}`"] = mo.callout(mo.md(_err), kind="neutral")
            continue

        _sugg = _data["suggestion"]
        _hardcoded = LR_SCHED_PEAK_EVIDENCE.get(_family)
        if _sugg is None:
            _headline = mo.callout(
                mo.md(f"_No bucket satisfies the F1/early-stop thresholds for `{_family}` — "
                      "try loosening the sliders above._"), kind="warn",
            )
        else:
            if _hardcoded:
                _drift = abs(_sugg["suggested_peak"] - _hardcoded) / _hardcoded
                _drift_note = (
                    f"hardcoded scheduler peak: **{_hardcoded:.2e}** "
                    f"({'material drift' if _drift > 0.5 else 'consistent'}, {_drift * 100:.0f}% relative diff)"
                )
            else:
                _drift_note = "no hardcoded value on file for this family"
            _headline = mo.md(
                f"**Suggested peak (bucketed, pooled across {len(_data['corpora'])} corpus/corpora): "
                f"{_sugg['suggested_peak']:.2e}** — bucket F1={_sugg['bucket_f1']:.4f}, "
                f"early-stop={_sugg['bucket_early_stop']:.2f}, best bucket F1={_sugg['best_f1']:.4f}.\n\n"
                f"{_drift_note}.\n\n{_data['classical_note']}. {_data['bayes_note']}."
            )

        _per_corpus_tables = [
            mo.vstack([
                hc.lr_bucket_chart(
                    _tbl, _sugg["suggested_peak"] if _sugg else None, f"{_family} / {_cor}", dark=theme_switch.value,
                    family=_family,
                ),
                mo.accordion({"Bucket table": mo.ui.table(_tbl, selection=None)}),
            ])
            for _cor, _tbl in _data["per_corpus"].items() if not _tbl.is_empty()
        ]
        _head_table = (
            mo.ui.table(_data["head_df"], label="Per-head: still-climbing / fragile flags", selection=None)
            if not _data["head_df"].is_empty()
            else mo.callout(mo.md("_No per-head F1 metrics found for this family's sh2 trials._"), kind="neutral")
        )
        _cards[f"`{_family}`"] = mo.vstack(
            [_headline, mo.md("###### Per-corpus buckets"), *_per_corpus_tables,
             mo.md("###### Per-head breakdown"), _head_table],
            gap="0.75rem",
        )

    # if/else, not mo.stop -- see sh2_lr_view's comment above for why.
    if _lr_choice is None:
        lr_peak_evidence_view = mo.callout(
            mo.md("_Press **Compute LR-peak evidence** above: it fits a Reporter and a GP per family._"),
            kind="neutral",
        )
    elif not _cards:
        lr_peak_evidence_view = mo.callout(mo.md("_Pick at least one family above._"), kind="neutral")
    else:
        lr_peak_evidence_view = mo.ui.tabs(_cards)
    return (lr_peak_evidence_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Scheduler-peak probes — does any other peak LR beat the one on file?

    The sh3/uh1 trials are deliberate probes: a reference recipe re-run at a few peak learning
    rates with everything else held. `src.evaluation.hpo_probe.probe_table` reads them the way the
    selection-side analysis does: the reference is the family's peak in `LR_SCHED_PEAK_EVIDENCE`
    (or the per-head entry in `LR_SCHED_PEAK_EVIDENCE_BY_HEAD`), every other applied peak with
    the reference's recipe is an arm, and each arm gets a Dunnett T3 interval on the F1 difference.
    `ADOPT` means the arm beats the reference by at least the margin, `WORSE`/`EQUIVALENT` say the
    reference holds, `NOT_SHOWN` means too few trials to tell, and `MIXED` means a parameter other
    than the LR differs between the two sides, so the comparison is refused. Only
    scheduler-on trials are read, and only stages loaded with the stage picker appear.
    """)
    return


@app.cell
def _(LR_SCHED_PEAK_EVIDENCE, LR_SCHED_PEAK_EVIDENCE_BY_HEAD, hpo_probe, hu, mo, pl, trials_raw):
    # The recipe axes a probe holds fixed besides the LR: the reference is the most common
    # combination among the trials at the peak on file, so an arm only differs in the LR.
    _RECIPE_KEYS = (
        "model__train_layers",
        "train__n_epochs_max",
        "train__lr_sched_plateau_patience",
        "model__fusion_mode",
    )

    def _probe_rows(_stage: str, _family: str, _cor: str, _head: str):
        _ids = trials_raw.runs.filter(
            (pl.col("stage") == _stage) & (pl.col("model_name") == _family) & (pl.col("corpus") == _cor)
        )["run_id"].to_list()
        if not _ids:
            return None
        _frames = hu.TrialFrames(
            runs=trials_raw.runs.filter(pl.col("run_id").is_in(_ids)),
            metrics=trials_raw.metrics.filter(pl.col("run_id").is_in(_ids)),
            params=trials_raw.params.filter(pl.col("run_id").is_in(_ids)),
        )
        _target = hpo_probe.GLOBAL_F1 if _head == "global" else f"f1__{_head}__all__m"
        _table = hpo_probe.trial_table(_frames, _target)
        if _table.is_empty() or hpo_probe.LR_SCHED_PARAM not in _table.columns:
            return None
        _table = _table.filter(pl.col(hpo_probe.LR_SCHED_PARAM) == hpo_probe.LR_SCHED_ON)
        if _head != "global" and "head" in _table.columns:
            _table = _table.filter(pl.col("head") == _head)
        _peak = LR_SCHED_PEAK_EVIDENCE_BY_HEAD.get((_family, _head), LR_SCHED_PEAK_EVIDENCE.get(_family))
        if _table.is_empty() or _peak is None:
            return None
        _lr_col = hpo_probe.LR_NOMINAL_PARAM
        _at_peak = _table.filter(
            pl.col(_lr_col).map_elements(lambda v: hpo_probe.values_equal(v, str(_peak)), return_dtype=pl.Boolean)
        )
        _reference = {_lr_col: str(_peak)}
        for _k in _RECIPE_KEYS:
            if _k in _at_peak.columns and _at_peak[_k].drop_nulls().len():
                _reference[_k] = _at_peak[_k].drop_nulls().mode().sort()[0]
        _levels = sorted(
            {_v for _v in _table[_lr_col].drop_nulls().to_list() if not hpo_probe.values_equal(_v, str(_peak))},
            key=float,
        )
        if not _levels:
            return None
        _spec = hpo_probe.ProbeSpec(
            reference=_reference,
            arms={f"peak {float(_v):.1e}": {_lr_col: _v} for _v in _levels},
            target="y",
        )
        _res = hpo_probe.probe_table(_table, _spec)
        if _res.is_empty():
            return None
        return _res.with_columns(
            pl.lit(_stage).alias("stage"), pl.lit(_cor).alias("corpus"), pl.lit(_head).alias("head"),
            pl.lit(f"{_peak:.1e}").alias("reference_peak"),
        )

    _cards = {}
    _runs = trials_raw.runs
    for _family in sorted(_runs.filter(pl.col("stage").is_in(["sh3", "uh1"]))["model_name"].drop_nulls().unique().to_list()):
        _frames_out = []
        for _stage in ("sh3", "uh1"):
            _cells = _runs.filter((pl.col("stage") == _stage) & (pl.col("model_name") == _family))
            for _cor in sorted(_cells["corpus"].drop_nulls().unique().to_list()):
                _heads = (
                    ["global"] if _stage == "sh3"
                    else sorted(_cells.filter(pl.col("corpus") == _cor)["head"].drop_nulls().unique().to_list())
                )
                for _head in _heads:
                    _r = _probe_rows(_stage, _family, _cor, _head)
                    if _r is not None:
                        _frames_out.append(_r)
        if _frames_out:
            _df = pl.concat(_frames_out, how="diagonal_relaxed").select(
                "stage", "corpus", "head", "reference_peak", "arm", "verdict", "n", "mean", "ref_n", "ref_mean",
                "diff", "ci_lo", "ci_hi", "n_needed", "cost_ratio", "paired_split", "note",
            )
            _cards[f"`{_family}`"] = mo.ui.table(_df, selection=None)
        else:
            _cards[f"`{_family}`"] = mo.callout(
                mo.md("_No scheduler-on trial at another peak with the reference recipe._"), kind="neutral"
            )
    lr_probe_view = (
        mo.ui.tabs(_cards) if _cards
        else mo.callout(mo.md("_Load `sh3` or `uh1` with the stage picker to see the scheduler-peak probes._"), kind="neutral")
    )
    return (lr_probe_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Scheduled trials vs. prior-stage evidence

    For every trial in the current stage that ran with `train__lr_sched == "on"` (the
    fixed-peak scheduler, not a sampled learning rate), this compares its own F1
    against the PRIOR stage's bucketed evidence (`hu.sh2_lr_bucket_frame`, the same
    bucketing the section above uses — not reimplemented here) at the SAME
    `train__lr_sched_peak` and the SAME `model__train_layers` (capacity confound: sh2's
    entire mBERT/XLM-R evidence base was collected fully frozen,
    `model__train_layers=0`, since sh2 never sweeps that axis — comparing an unfrozen
    scheduled trial against frozen sh2 buckets would be comparing across two different
    models, not just two LR-selection methods).

    When no prior-stage bucket exists at that capacity (expected whenever the prior
    stage never swept that `model__train_layers` value), this falls back to reporting
    the all-time-best global F1 ever recorded at `(stage, corpus, family,
    model__train_layers)` across any LR — never an error.
    """)
    return


@app.cell
def _(STAGES_LOADED, hu, mo, pl, reporters_by_stage_pair, trials_raw):
    _PRIOR_STAGE_OF = {"sh2": "sh1", "sh3": "sh2", "uh1": "sh2", "uh2": "uh1", "uh3": "uh2"}

    @mo.persistent_cache
    def _scheduled_rows(_stage: str, _prior: str, _cor: str, _family: str):
            _stage_runs = trials_raw.runs.filter(
                (pl.col("stage") == _stage) & (pl.col("corpus") == _cor) & (pl.col("model_name") == _family)
            )
            if _stage_runs.is_empty():
                return pl.DataFrame()
            _ids = _stage_runs["run_id"].to_list()
            _params = trials_raw.params.filter(pl.col("run_id").is_in(_ids))
            _sched_ids = _params.filter(
                (pl.col("param") == "train__lr_sched") & (pl.col("value") == "on")
            )["run_id"].unique().to_list()
            if not _sched_ids:
                return pl.DataFrame()
            _peak_by_run = dict(
                _params.filter(pl.col("param") == "train__lr_sched_peak").select("run_id", "value").rows()
            )
            _layers_by_run = dict(
                _params.filter(pl.col("param") == "model__train_layers").select("run_id", "value").rows()
            )
            _f1_by_run = dict(
                trials_raw.metrics.filter(
                    pl.col("run_id").is_in(_sched_ids) & (pl.col("metric") == "f1__global__all__m")
                ).select("run_id", "value").rows()
            )

            _rows = []
            for _rid in _sched_ids:
                _peak = _peak_by_run.get(_rid)
                _layers = _layers_by_run.get(_rid)
                _own_f1 = _f1_by_run.get(_rid)
                if _peak is None or _layers is None or _own_f1 is None:
                    continue
                _layers_f = float(_layers)
                _peak_f = float(_peak)
                _bucket_df = hu.sh2_lr_bucket_frame(trials_raw, _prior, _cor, _family, train_layers=_layers_f)
                _match = (
                    _bucket_df.filter((pl.col("bucket_lo") <= _peak_f) & (_peak_f <= pl.col("bucket_hi")))
                    if not _bucket_df.is_empty() else pl.DataFrame()
                )
                if not _match.is_empty():
                    _prior_f1 = _match["mean_f1"][0]
                    _mode = "bucket_match"
                else:
                    # Fallback: all-time best global F1 at (stage, corpus, family,
                    # model__train_layers), any LR -- never raises, always produces a
                    # comparison (or a clean "no evidence at all" signal).
                    _prior_runs = trials_raw.runs.filter(
                        (pl.col("stage") == _prior) & (pl.col("corpus") == _cor) & (pl.col("model_name") == _family)
                    )
                    _prior_ids = _prior_runs["run_id"].to_list()
                    _prior_layer_ids = trials_raw.params.filter(
                        pl.col("run_id").is_in(_prior_ids)
                        & (pl.col("param") == "model__train_layers")
                        & (pl.col("value").cast(pl.Float64, strict=False) == _layers_f)
                    )["run_id"].unique().to_list()
                    _prior_f1_all = trials_raw.metrics.filter(
                        pl.col("run_id").is_in(_prior_layer_ids) & (pl.col("metric") == "f1__global__all__m")
                    )["value"]
                    _prior_f1 = _prior_f1_all.max() if len(_prior_f1_all) else None
                    _mode = "fallback_all_time_best" if _prior_f1 is not None else "no_prior_evidence"

                _rows.append({
                    "run_id": _rid, "model__train_layers": _layers_f, "train__lr_sched_peak": _peak_f,
                    "own_f1": float(_own_f1), "prior_reference_f1": _prior_f1, "mode": _mode,
                    "delta_vs_prior": (float(_own_f1) - _prior_f1) if _prior_f1 is not None else None,
                    "new_high": bool(
                        _mode == "fallback_all_time_best" and _prior_f1 is not None and float(_own_f1) > _prior_f1
                    ),
                })
            return pl.DataFrame(_rows) if _rows else pl.DataFrame()

    def _view_for_stage(_stage):
        _prior_stage = _PRIOR_STAGE_OF.get(_stage)
        if _prior_stage is None:
            return mo.callout(mo.md(f"_No defined prior stage for `{_stage}`._"), kind="neutral")
        _pairs = reporters_by_stage_pair.get(_stage, {})
        if not _pairs:
            return mo.callout(
                mo.md("_No cell selected above, or **Compute verdicts** not pressed yet (same selection as the Statistical Verdicts)._"),
                kind="neutral",
            )
        _cards = {}
        for _name, _cor in _pairs:
            _df = _scheduled_rows(_stage, _prior_stage, _cor, _name)
            _cards[f"`{_name}` / `{_cor}`"] = (
                mo.ui.table(_df, label=f"Scheduled {_stage} trials vs. {_prior_stage} evidence", selection=None)
                if not _df.is_empty()
                else mo.callout(
                    mo.md(f"_No scheduled (`train__lr_sched=on`) trials for `{_name}`/`{_cor}` at `{_stage}`._"),
                    kind="neutral",
                )
            )
        return mo.ui.tabs(_cards) if _cards else mo.callout(
            mo.md("_No scheduled trials found for the selected cells._"), kind="neutral",
        )

    scheduled_vs_prior_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (scheduled_vs_prior_view,)


@app.cell
def _(STAGES_LOADED, mo, pl, reporters_by_stage_pair):
    def _view_for_stage(_stage):
        _cards = {}
        for (_name, _cor), _rep in reporters_by_stage_pair.get(_stage, {}).items():
            _power = _rep.power_sufficiency()
            _under = _power.filter(~pl.col("powered_medium")) if not _power.is_empty() else pl.DataFrame()
            if _under.is_empty():
                _suggestion = mo.callout(
                    mo.md("_Every axis is adequately powered for a medium effect — no additional "
                          "trials suggested._"),
                    kind="success",
                )
            else:
                _n_suggested = int(_under["n_additional_needed"].fill_null(0).max())
                _cmd = (
                    f"python -m src.hpo.transformer_hpo --stage {_stage} --family {_name} "
                    f"--corpus {_cor} --n_trials {_n_suggested} --n_epochs 3 --device cuda --fixed_params ..."
                )
                _suggestion = mo.vstack([
                    mo.md("###### Suggested next-sweep command"),
                    mo.ui.table(
                        _under.select(["axis", "effect_size", "effect_class", "power_medium", "n_additional_needed"]),
                        label="Axes driving the suggestion", selection=None,
                    ),
                    mo.md(f"```bash\n{_cmd}\n```"),
                ], gap="0.5rem")

            _cards[f"`{_name}` / `{_cor}`"] = mo.vstack([
                mo.ui.table(
                    _power.select([
                        "axis", "effect_size", "effect_ci_lo", "effect_ci_hi", "effect_class",
                        "power_medium", "mde_f1", "n_reps", "n_additional_needed",
                    ]).sort([pl.col("power_medium"), pl.col("effect_size")], descending=[False, True])
                    if not _power.is_empty() else _power,
                    label="Power — is this sweep big enough to trust the axis-level verdicts above?",
                ),
                _suggestion,
            ], gap="0.75rem")

        return mo.vstack([
            mo.md(
                "#### Power — is any axis under-swept, and what would fix it?\n"
                "_For each axis: the observed effect size (partial ω²) with its bootstrap CI, "
                "whether this sweep had enough power to detect a medium effect, and how many more "
                "trials/point would reach it — the same numbers the axis-level UNDERSWEPT/"
                "INSUFFICIENT verdicts above are derived from, surfaced directly as a sweep-budget "
                "view rather than only a verdict word._"
            ),
            mo.ui.tabs(_cards) if _cards else mo.callout(mo.md("_No cell selected above, or **Compute verdicts** not pressed yet._"), kind="neutral"),
        ])

    power_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (power_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Sweep-axis plots — every axis this stage sweeps, plotted against F1

    One small-multiples panel per axis, per `(family, corpus)` cell under test (from
    the cells-under-test picker above): does the target metric visibly separate across that
    axis's levels, or do the points barely move? That's the direct visual answer to
    "which HP can be fixed" — read alongside the tested effect size/equivalence-margin
    numbers in the Statistical Verdicts section above, not instead of them. A flat
    corpus has fewer panels than a hierarchical one wherever an axis (`cascade_mode`,
    `child_weight`, `fusion_point`, `parent_signal`) has no meaning without a hierarchy
    edge, so panel counts can legitimately differ across corpora at the same stage.

    Each trial is a thin tick at its level (a continuous axis is cut into bins, log-spaced for
    a log-uniform axis, the bin means joined); the bold tick is the level's mean, printed above
    it with the trial count.
    """)
    return


@app.cell
def _(mo):
    # One axis_effect_panel per axis x per selected (model, corpus) pair - with
    # the cells under test defaulting to every pair, this fans out wide enough (each panel
    # embedding its own per-trial point cloud) to blow past marimo's output-size ceiling.
    # Gated rather than run on load, same as the cross-stage power-sufficiency button below.
    run_axis_plots = mo.ui.run_button(label="Render sweep-axis plots")
    run_axis_plots
    return (run_axis_plots,)


@app.cell
def _(
    hc,
    hu,
    mo,
    pl,
    run_axis_plots,
    src_df_by_stage,
    STAGES_LOADED,
    selected_pairs,
    target_col,
    theme_switch,
):
    # A local function with early `return`s, not mo.stop -- see confounds_view's
    # comment above for why.
    def _build_sweep_plots_view(_stage):
        if not run_axis_plots.value:
            return mo.callout(
                mo.md("_Press **Render sweep-axis plots** above. This renders one panel per axis "
                      "per selected (model, corpus) cell, so it is gated rather than run on load._"),
                kind="neutral",
            )
        _src_df = src_df_by_stage[_stage]
        _selected_pairs = list(selected_pairs)
        _cards = {}
        for _name, _cor in _selected_pairs:
            _pair_df = _src_df.filter((pl.col("model_name") == _name) & (pl.col("corpus") == _cor))
            _axes = sorted(
                c.removeprefix("param_")
                for c in hu.numeric_candidates(_pair_df) + hu.categorical_candidates(_pair_df)
            )
            if not _axes:
                _cards[f"`{_name}` / `{_cor}`"] = mo.callout(
                    mo.md("_No plottable swept axis for this stage/corpus._"), kind="neutral",
                )
                continue
            _cards[f"`{_name}` / `{_cor}`"] = hc.axis_effect_grid(_pair_df, _axes, target_col, dark=theme_switch.value)

        if not _cards:
            return mo.callout(mo.md("_No cell selected above._"), kind="neutral")
        return mo.ui.tabs(_cards)

    # One run_axis_plots button gates every stage at once -- pressing it renders every
    # loaded stage's panels together, matching "fully eager" once the button is pressed.
    sweep_plots_view = {_stage: _build_sweep_plots_view(_stage) for _stage in STAGES_LOADED}
    return (sweep_plots_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Hyperparameter ↔ metric correlation

    Spearman rank correlation between each swept param and the target metric, one panel per
    selected `(model, corpus)` cell (`hc.param_importance_chart`): params ranked by the size
    of `rho`, the dot blue for a positive and vermillion for a negative `rho`, hollow because
    `rho` carries no interval here, with `rho`, its stars and its p-value printed. Categorical
    params are integer-coded before correlating (an ordering `rho`'s sign/magnitude
    doesn't literally endorse — read the DIRECTION as "levels coded this way trend up
    or down with the metric," not as a claim about level ordering itself).
    """)
    return


@app.cell
def _(
    hc,
    mo,
    pl,
    src_df_by_stage,
    STAGES_LOADED,
    selected_pairs,
    target_col,
    theme_switch,
):
    from scipy.stats import spearmanr as _spearmanr

    def _corr_view_for_stage(_stage):
        _src_df = src_df_by_stage[_stage]
        _selected_pairs = list(selected_pairs)
        _corr_rows = []
        for _name, _cor in _selected_pairs:
            _pair_df = _src_df.filter((pl.col("model_name") == _name) & (pl.col("corpus") == _cor))
            if _pair_df.is_empty() or target_col not in _pair_df.columns:
                continue
            _param_cols = [c for c in _pair_df.columns if c.startswith("param_")]
            for _pc in _param_cols:
                _col = _pair_df[_pc]
                if _col.drop_nulls().n_unique() < 2:
                    continue
                _codes = (
                    _col.cast(pl.Categorical).to_physical().cast(pl.Float64)
                    if _col.dtype in (pl.Utf8, pl.Categorical, pl.String)
                    else _col.cast(pl.Float64, strict=False)
                )
                _paired = pl.DataFrame({
                    "x": _codes, "y": _pair_df[target_col].cast(pl.Float64),
                }).drop_nulls()
                if len(_paired) < 4 or _paired["x"].n_unique() < 2:
                    continue
                _rho, _p = _spearmanr(_paired["x"].to_numpy(), _paired["y"].to_numpy())
                _corr_rows.append({
                    "head": "global", "model": f"{_name}/{_cor}",
                    "param": _pc.removeprefix("param_"), "rho": float(_rho), "p": float(_p),
                })
        if not _corr_rows:
            return mo.callout(mo.md("_Not enough data per selected cell._"), kind="neutral")
        _corr_df = pl.DataFrame(_corr_rows).with_columns(
            (pl.col("model") + " | " + pl.col("head")).alias("target")
        )
        return hc.param_importance_chart(_corr_df, dark=theme_switch.value)

    correlation_view = {_stage: _corr_view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (correlation_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Tied heads & interaction effects

    Two questions the axis-levels table above can't answer on its own: does **every head**
    agree on a winning config, or are several heads settled on *different*, tied
    configurations — and does an axis's recommended value hold regardless of the rest of the
    configuration, or does it flip depending on a partner axis (an interaction)?

    - **Per-head ties** (`Reporter.config_winner()`, fanned out per head via
      `Reporter.build_all`) — SETTLED (one clear winner), TIED (several configurations
      Tukey/Dunnett/conformal cannot separate — a real result, not a failure to decide), or
      NOT YET SETTLED, for each head separately.
    - **Cross-head agreement** (`Reporter.head_config_agreement()`) — does the config that
      wins *on average* across heads (`global`) also win each individual head, and by how much.
    - **Interactions** (`Reporter.interactions()` + `Reporter.stable_winners()`) — which axis
      pairs interact, and for those that do, whether the axis's overall winner level still
      wins once you condition on one specific level of the partner axis. A red point in the
      chart below is the actionable signal: the additive "freeze this axis at its overall
      winner" call is *not* safe at that partner level — this is what separates "has a main
      effect" from "the recommended value depends on a partner axis."

    **Scope note.** The legacy fANOVA/PED-ANOVA importance bands, conformal *level-mean*
    intervals and prediction-powered inference over the unvisited grid (all present in the
    retired hpo_stats free-function API this section used to call) have no
    counterpart in `Reporter`'s seven questions and are not reproduced here — `Reporter`'s
    `power_sufficiency()` (see the Power section above) already answers the practical "is this
    sweep big enough" question its own way, and carrying a second, parallel statistics engine
    forward would reintroduce exactly the drift this migration exists to end. If a genuine
    need for importance-with-a-band or PPI resurfaces, it belongs as a new `Reporter` question,
    not a reach back into the old module.
    """)
    return


@app.cell
def _(mo):
    # The cross-stage power table below spans every LOADED stage x cell, so it fans out far
    # wider than the single-stage cards above and must not fire on notebook load.
    # mo.ui.run_button is the gate; @mo.persistent_cache keeps a second click cheap.
    run_sufficiency = mo.ui.run_button(label="Compute cross-stage power sufficiency")
    run_sufficiency
    return (run_sufficiency,)


@app.cell
def _(
    verdict_alpha,
    corpus_picker,
    verdict_margin,
    hc,
    mo,
    pl,
    Reporter,
    reporters_by_stage_pair,
    ReportOptions,
    STAGES_LOADED,
    selected_pairs,
    theme_switch,
    trials_raw,
    verdict_options,
    verdict_seed,
    verdicts_requested,
):
    # Reporter.build_all/head_config_agreement used to run uncached here, unlike the
    # pooled reporters_by_stage_pair cell above - same @mo.persistent_cache shape as
    # build_reporter there. Returns plain DataFrames rather than the raw per-head
    # Reporter dict, so the cached artifact stays small and simple to restore.
    @mo.persistent_cache
    def _build_all_and_agreement(_stage: str, _name: str, _cor: str, _margin: float, _alpha: float, _seed: int):
        _opts = verdict_options(_stage, _margin, _alpha, _seed)
        _by_head = Reporter.build_all(trials_raw, _stage, _cor, _name, options=_opts)
        _winners = pl.DataFrame([h.config_winner().as_row() for h in _by_head.values()])
        _agreement = Reporter.head_config_agreement(
            trials_raw, _stage, _cor, _name, options=_opts, reporters=_by_head
        )
        return _winners, _agreement

    # compare_models() answers a DIFFERENT question than the per-model cards below (which
    # models still land on the reference's own winning point_id) -- whole score-DISTRIBUTION
    # comparison between model_names (Tukey-HSD/Dunnett), at the (stage, corpus) level, not
    # per model. Never called from this notebook before this change.
    @mo.persistent_cache
    def _compare_models_for(_stage: str, _cor: str, _margin: float, _alpha: float, _seed: int):
        return Reporter.compare_models(
            trials_raw, _stage, _cor, options=verdict_options(_stage, _margin, _alpha, _seed),
        )

    _selected_pairs = list(selected_pairs)
    _margin = verdict_margin
    _alpha = verdict_alpha
    _seed = verdict_seed

    def _view_for_stage(_stage):
        if not verdicts_requested:
            return mo.callout(mo.md("_Press **Compute verdicts** above to fit this section._"), kind="neutral")
        _cards = {}
        for _name, _cor in _selected_pairs:
            _rep = reporters_by_stage_pair.get(_stage, {}).get((_name, _cor))
            if _rep is None:
                _cards[f"`{_name}` / `{_cor}`"] = mo.callout(mo.md("_No Reporter for this cell._"), kind="neutral")
                continue

            # Each analytical lens (config ties / cross-head agreement / interactions) is a distinct
            # relationship, not one relationship shown multiple ways - an inner mo.ui.tabs keeps them
            # from being crammed into one flat vstack (the visualisation guidelines' "tabs = peer
            # facets" convention).
            _lens_tabs = {}

            # Per-head ties: one config_winner() per head, stacked - does each head have a
            # single settled config, or a set Tukey/Dunnett/conformal cannot tell apart.
            _winners, _agreement = _build_all_and_agreement(_stage, _name, _cor, _margin, _alpha, _seed)
            _lens_tabs["Config ties"] = hc.config_tie_chart(_winners, dark=theme_switch.value)

            # Cross-head agreement: does the config that wins on average across heads also win
            # (or, within margin, tie) each individual head.
            if not _agreement.is_empty():
                _lens_tabs["Cross-head agreement"] = hc.head_agreement_chart(_agreement, margin=_margin, dark=theme_switch.value)

            # Interactions: which axis pairs interact, and - for those that do - whether the
            # axis's overall winner still wins once you condition on the partner's level. The
            # stable-winner chart is a direct drill-down of the interaction chart (only meaningful
            # for the pairs it identifies), so the two stay together in one "Interactions" tab
            # rather than splitting further - a deliberately linked pair, not an ad hoc grouping.
            _bundle = _rep.bundle()
            _interactions = _bundle.interactions if _bundle.interactions is not None else pl.DataFrame()
            # Only pairs the test could estimate (a p-value): the rest had too few trials per
            # level combination and came back as omega2 0 / p null, which drew an empty chart.
            _axis_interactions = (
                _interactions.filter((pl.col("partner_kind") == "axis") & pl.col("p").is_not_null())
                if not _interactions.is_empty() else _interactions
            )
            if not _axis_interactions.is_empty():
                _interaction_blocks = [hc.interaction_matrix_chart(_axis_interactions, dark=theme_switch.value)]
                _stable = _bundle.stable_winners if _bundle.stable_winners is not None else pl.DataFrame()
                if not _stable.is_empty():
                    _interaction_blocks.append(mo.md("###### Does the winner hold across a partner axis's levels?"))
                    _interaction_blocks.append(hc.stable_winner_chart(_stable, dark=theme_switch.value))
                _lens_tabs["Interactions"] = mo.vstack(_interaction_blocks, gap="0.5rem")
            else:
                _lens_tabs["Interactions"] = mo.callout(
                    mo.md("_No axis pair in this cell had enough trials per combination of levels to "
                          "estimate an interaction, so there is nothing to chart._"), kind="neutral"
                )

            _cards[f"`{_name}` / `{_cor}`"] = mo.ui.tabs(_lens_tabs)

        _compare_blocks = []
        for _cor in sorted(corpus_picker.value):
            _cmp = _compare_models_for(_stage, _cor, _margin, _alpha, _seed)
            if not _cmp.is_empty():
                _compare_blocks.append(mo.md(f"###### `{_cor}`"))
                _compare_blocks.append(mo.ui.table(_cmp, selection=None))
        if _compare_blocks:
            _cards["Compare models (whole-distribution)"] = mo.vstack(_compare_blocks, gap="0.5rem")

        return mo.ui.tabs(_cards) if _cards else mo.callout(mo.md("_No cell selected above, or **Compute verdicts** not pressed yet._"), kind="neutral")

    interactions_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (interactions_view,)


@app.cell
def _(
    build_reporter,
    verdict_alpha,
    corpus_picker,
    verdict_margin,
    mo,
    pl,
    run_sufficiency,
    picked_stages,
    trials_raw,
    verdict_seed,
):
    # A local function with early `return`s, not mo.stop -- see confounds_view's
    # comment above for why.
    def _build_cross_stage_power_view():
        if not run_sufficiency.value:
            return mo.callout(
                mo.md("_Press **Compute cross-stage power sufficiency** above. This spans every "
                      "loaded stage x (model, corpus) cell, so it is gated rather than run on load._"),
                kind="neutral",
            )

        _margin = verdict_margin
        _alpha = verdict_alpha
        _seed = verdict_seed

        @mo.persistent_cache
        def _power_for(_stage: str, _name: str, _cor: str) -> pl.DataFrame:
            try:
                _rep = build_reporter(_stage, _name, _cor, _margin, _alpha, _seed)
            except ValueError:
                return pl.DataFrame()
            return _rep.power_sufficiency()

        # Cell discovery via polars set ops (only combos actually present for the
        # selected stages/corpora) instead of blindly crossing the loaded stages x every model name x
        # corpus_picker. Dense columns only (stage/model_name/corpus) -- no pivot needed.
        _cells = (
            trials_raw.runs
            .filter(pl.col("stage").is_in(picked_stages) & pl.col("corpus").is_in(corpus_picker.value))
            .select("stage", "model_name", "corpus")
            .drop_nulls("model_name")
            .unique()
            .sort(["stage", "model_name", "corpus"])
        )
        _frames = [
            _f for _stg, _name, _cor in _cells.iter_rows()
            for _f in [_power_for(_stg, _name, _cor)] if not _f.is_empty()
        ]
        power_all = pl.concat(_frames, how="diagonal_relaxed") if _frames else pl.DataFrame()
        if power_all.is_empty():
            return mo.callout(mo.md("_No Reporter buildable for any stage/cell in the current selection._"), kind="warn")

        return mo.vstack([
            mo.md(
                "#### Which axes are not swept enough — every loaded stage x cell, side by side\n"
                "_Same `power_sufficiency()` numbers as the single-stage cards above, spanning "
                "every loaded stage and (model, corpus) cell at once so an under-swept axis two "
                "stages back is visible without switching the Stage Navigator back and forth._"
            ),
            mo.ui.table(
                power_all.select([
                    "stage", "model_name", "corpus", "head", "axis", "effect_size", "effect_class",
                    "power_medium", "powered_medium", "mde_f1", "n_additional_needed",
                ]).sort("powered_medium"),
                label="Power — every loaded stage x cell x axis, least-powered first",
                selection=None,
            ),
        ])

    cross_stage_power_view = _build_cross_stage_power_view()
    return (cross_stage_power_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    #### Is the sweep done? — best score found so far, in the order trials actually ran

    No compound statistic here, no verdict — the real per-run outcome each trial produced,
    plotted as it happened. A line still visibly climbing means the sweep has not converged
    yet regardless of what any individual axis's verdict says; a flat tail means extending
    it further is unlikely to move the winner. Read this alongside (not instead of) the
    Statistical Verdicts/Axis Resolution sections above — this is the empirical cross-check,
    those are the tested claims.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Next-sweep action table — what blocks each stage transition, and what would settle it

    One row per unresolved axis of every (corpus, family[, head]) cell at every stage
    transition (`sh1->sh2`, `sh2->sh3`, `sh2->uh1` per head, `uh2->uh3`). The rows are the
    selection engine's own answer, not a notebook re-derivation: `settled` and the `blocker`
    reason come from `resolve_stage_config` (the function the training pipeline calls to pick
    the next stage's config), `n_additional_needed`/`trials_per_point_needed` from that cell's
    `Reporter.power_sufficiency()`, `sample_abs_interaction` from `Reporter.interactions()`,
    and the `bayes_*` columns from the fast (non-MCMC) `BayesEvaluator` cross-check. A settled
    cell is one row with an empty `axis`; a cell with no trials yet says so in `blocker`.

    Resolving every cell takes about an hour against the full trial history, so the table is
    staged offline as `investment_actions.parquet` next to this notebook's other precomputed
    files and read here in both the browser and a local session. Without that file the section
    says so instead of computing it live.
    """)
    return


@app.cell
def _(corpus_picker, db_target_label, mo, pl, picked_families):
    def _build_action_table_view():
        _path = mo.notebook_location() / "public" / "precomputed" / "hpo_advisor" / db_target_label / "investment_actions.parquet"
        try:
            _report = pl.read_parquet(str(_path))
        except Exception:  # pylint: disable=broad-except
            return mo.callout(
                mo.md("_This table is computed offline (about an hour over the full trial history) and is "
                      "not part of this data snapshot, so there is nothing to show here._"),
                kind="neutral",
            )
        # TF-IDF edges belong to tfidf_hpo_advisor.py; this notebook covers the encoder families.
        _report = _report.filter(
            ~pl.col("edge").str.starts_with("tf")
            & pl.col("corpus").is_in(corpus_picker.value)
            & pl.col("cell").is_in(picked_families)
        )
        if _report.is_empty():
            return mo.callout(mo.md("_No staged action rows for the selected corpora and families._"), kind="neutral")
        _cols = [
            "corpus", "cell", "head", "settled", "axis", "blocker", "n_additional_needed",
            "trials_per_point_needed", "n_reps", "sample_abs_interaction", "bayes_kind",
            "bayes_leading_level", "bayes_point_estimate", "bayes_ci_lo", "bayes_ci_hi", "bayes_agrees",
        ]
        _tabs = {}
        for _edge in sorted(_report["edge"].unique().to_list()):
            _rows = _report.filter(pl.col("edge") == _edge)
            _n_cells = _rows.select("corpus", "cell", "head").unique().height
            _n_settled = _rows.filter(pl.col("settled")).select("corpus", "cell", "head").unique().height
            _tabs[f"`{_edge}` ({_n_settled}/{_n_cells} settled)"] = mo.ui.table(
                _rows.select([c for c in _cols if c in _rows.columns]).sort(
                    ["settled", "n_additional_needed", "corpus", "cell", "head"]
                ),
                selection=None,
            )
        return mo.vstack([
            mo.md("_Each stage inherits the previous stage's winner, so read the transitions in order: an "
                  "unsettled early transition undermines everything chosen after it._"),
            mo.ui.tabs(_tabs),
        ])

    action_table_view = _build_action_table_view()
    return (action_table_view,)


@app.cell
def _(hu, mo, pl, reporters_by_stage_pair, src_df_by_stage):
    # x_param_picker/y_param_picker are GLOBAL (one shared pair across every stage tab,
    # not one per stage) -- options are the UNION of candidates across every loaded
    # stage's src_df, so picking one x/y pair once gives a consistent axis choice to
    # compare across stages; a stage whose src_df lacks the picked param just shows a
    # "not applicable at this stage" callout in its own exploration/coverage-grid tab
    # instead of erroring. Also read directly by exploration_map_view and
    # coverage_grid_view below -- so on a `< 2 candidates overall` case they still need
    # a defined, safe .value (None) rather than being altogether undefined.
    _candidates = sorted({
        c for _df in src_df_by_stage.values()
        for c in hu.numeric_candidates(_df) + hu.categorical_candidates(_df)
    })
    if len(_candidates) < 2:
        exploration_controls_view = mo.callout(
            mo.md("_Need at least 2 params to build a 2D map._"), kind="neutral"
        )
        x_param_picker = mo.ui.dropdown(options=[], value=None, label="x")
        y_param_picker = mo.ui.dropdown(options=[], value=None, label="y")
    else:
        _short = [c.replace("param_", "") for c in _candidates]
        # Picks a sensible default (x, y) pair for the map below - a cosmetic default, not a
        # finding, so it's computed privately here rather than surfaced as its own table. Ranks
        # on the first available Reporter's own Reporter.range_resolution() span_ratio (narrowest
        # good-region first: the axis whose top trials occupy the smallest fraction of its
        # swept range is the one worth looking at).
        _first_rep = next(
            (_rep for _pairs in reporters_by_stage_pair.values() for _rep in _pairs.values()), None,
        )
        _ranges = _first_rep.range_resolution() if _first_rep is not None else pl.DataFrame()
        _ranked = (
            _ranges.filter(pl.col("axis").is_in(_short))
            .sort("span_ratio", nulls_last=True)["axis"].to_list()
            if not _ranges.is_empty() else []
        )
        _default_x = f"param_{_ranked[0]}" if len(_ranked) >= 1 else _candidates[0]
        _default_y = f"param_{_ranked[1]}" if len(_ranked) >= 2 else _candidates[1]
        x_param_picker = mo.ui.dropdown(options=_candidates, value=_default_x, label="x")
        y_param_picker = mo.ui.dropdown(options=_candidates, value=_default_y, label="y")
        exploration_controls_view = mo.hstack([y_param_picker, x_param_picker], gap=2)
    return exploration_controls_view, x_param_picker, y_param_picker


@app.cell
def _(
    STAGES_LOADED,
    hc,
    mo,
    src_df_by_stage,
    target_col,
    theme_switch,
    x_param_picker,
    y_param_picker,
):
    # x_param_picker.value is None exactly when the controls cell above found fewer
    # than 2 candidate params to offer -- guarded here (not mo.stop) for the same
    # "don't blank every other Stage Navigator tab" reason as elsewhere in this file.
    def _view_for_stage(_stage):
        _src_df = src_df_by_stage[_stage]
        if x_param_picker.value is None or y_param_picker.value is None:
            return mo.callout(mo.md("_Need at least 2 params to build a 2D map._"), kind="neutral")
        if x_param_picker.value not in _src_df.columns or y_param_picker.value not in _src_df.columns:
            return mo.callout(mo.md("_Not applicable at this stage._"), kind="neutral")
        # The binned cells of the coverage grid as a matrix (quantile bins on a continuous axis,
        # exact values on a choice axis): the same cells and counts as the grid's table.
        _chart = hc.exploration_chart(_src_df, x_param_picker.value, y_param_picker.value, target_col,
                                      dark=theme_switch.value)
        return _chart if _chart is not None else mo.callout(mo.md("_Too few trials to bin._"), kind="neutral")

    exploration_map_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (exploration_map_view,)


@app.cell
def _(STAGES_LOADED, hu, mo, pl, src_df_by_stage):
    # sample_abs_picker is per-stage (mo.ui.dictionary, not one shared dropdown) --
    # unlike x_param_picker/y_param_picker's shared choice, the meaningful sample_abs
    # SIZES genuinely differ per stage, so sharing one picker across stages would force
    # an apples-to-oranges comparison the original per-stage picker never allowed either.
    def _build(_stage):
        _src_df = src_df_by_stage[_stage]
        _base = _src_df.filter(
            (pl.col("param_model__lr").is_not_null()) & (pl.col("f1__global__all__m").is_not_null())
        )
        _sa_coverage = hu.sample_abs_coverage(_base, by=["corpus", "model_family"])
        _sa_options = {
            f"{int(_v)}  ({_n} groups, {_t} trials)": _v for _v, _n, _t in _sa_coverage.iter_rows()
        }
        _picker = mo.ui.dropdown(options=_sa_options, value=next(iter(_sa_options), None), label="sample_abs")
        return _base, _sa_coverage, _picker

    _built = {_stage: _build(_stage) for _stage in STAGES_LOADED}
    lr_base_data_by_stage = {_stage: _base for _stage, (_base, _cov, _picker) in _built.items()}
    sample_abs_pickers = mo.ui.dictionary({_stage: _picker for _stage, (_base, _cov, _picker) in _built.items()})
    sample_abs_controls_view = {
        _stage: mo.vstack([
            mo.md(
                "`sample_abs` coverage — how many corpus/model_family groups have runs at "
                "each size (pick one for an apples-to-apples LR comparison):"
            ),
            mo.ui.table(_cov, selection=None),
            sample_abs_pickers[_stage],
        ])
        for _stage, (_base, _cov, _picker) in _built.items()
    }
    return lr_base_data_by_stage, sample_abs_controls_view, sample_abs_pickers


@app.cell
def _(
    hc,
    lr_base_data_by_stage,
    mo,
    pl,
    sample_abs_pickers,
    STAGE_SPACES,
    STAGES_LOADED,
    target_col,
    theme_switch,
):
    def _view_for_stage(_stage):
        # learning_rate isn't swept at every stage (e.g. sh1 fixes it at a fallback
        # constant - see src.schema.hp_registry.HP_REGISTRY) - every trial would land on
        # the same x value, making a log-scale F1-vs-LR scatter a single vertical stripe
        # rather than a real chart. Skip it there instead of rendering something misleading.
        _lr_is_swept = any(
            "learning_rate" in STAGE_SPACES.get((_stage, _kind), {}) for _kind in ("subword", "byt5")
        )
        _lr_base_data = lr_base_data_by_stage[_stage]
        _sample_abs_picker = sample_abs_pickers[_stage]
        if not _lr_is_swept:
            return mo.callout(
                mo.md(
                    f"`learning_rate` isn't swept at `{_stage}` — every trial gets the same "
                    "fallback value, so this chart would just be a single vertical stripe. Use the "
                    f"hyperparameter-space exploration map above to compare F1 against `{_stage}`'s "
                    "own swept axes instead."
                ),
                kind="neutral",
            )
        if _sample_abs_picker.value is None:
            return mo.callout(
                mo.md("**No `sample_abs` values available** — nothing to plot."), kind="neutral"
            )

        _selected_sa = _sample_abs_picker.value

        # One shared sample_abs value across every corpus/model_family, not each group's own
        # independent mode - see sample_abs_coverage's docstring for why that used to risk
        # comparing different sample sizes across families with no visual indication.
        _before = len(_lr_base_data)
        _lr_data = _lr_base_data.filter(pl.col("sample_abs") == _selected_sa)
        _all_groups = _lr_base_data.select(["corpus", "model_family"]).unique()
        _covered_groups = _lr_data.select(["corpus", "model_family"]).unique()
        _missing_groups = _all_groups.join(_covered_groups, on=["corpus", "model_family"], how="anti")

        # These diagnostics used to be print() calls, i.e. console output the rendered
        # notebook never shows - including the "empty after filtering" error, which is
        # the one case where you most need to see them.
        _diagnostics = mo.vstack([
            mo.md(f"##### F1 vs. learning rate — sample-size-controlled (`sample_abs = {int(_selected_sa)}`)"),
            mo.md(
                f"**{len(_lr_data)}** rows (of {_before} with LR/F1 logged) — "
                f"{_covered_groups.height}/{_all_groups.height} corpus/model_family groups covered at this size"
            ),
        ] + (
            [mo.md(f"Not covered at this size: {_missing_groups.rows()}")] if _missing_groups.height else []
        ))
        if _lr_data.is_empty():
            return mo.vstack([
                _diagnostics,
                mo.callout(mo.md("**No trials left after filtering** — nothing to plot."), kind="danger"),
            ])
        _fig = hc.axis_effect_strip(_lr_data, "model__lr", target_col, dark=theme_switch.value)
        return mo.vstack([_diagnostics, _fig]) if _fig is not None else _diagnostics

    lr_scatter_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (lr_scatter_view,)


@app.cell
def _(
    STAGES_LOADED,
    hu,
    mo,
    src_df_by_stage,
    target_col,
    x_param_picker,
    y_param_picker,
):
    # x_param_picker.value is None exactly when the controls cell found fewer than 2
    # candidate params -- guarded here (not mo.stop) for the same "don't blank every
    # other Stage Navigator tab" reason as elsewhere in this file.
    def _view_for_stage(_stage):
        _src_df = src_df_by_stage[_stage]
        if x_param_picker.value is None or y_param_picker.value is None:
            return mo.callout(mo.md("_Need at least 2 params to build a 2D map._"), kind="neutral")
        if x_param_picker.value not in _src_df.columns or y_param_picker.value not in _src_df.columns:
            return mo.callout(mo.md("_Not applicable at this stage._"), kind="neutral")
        _grid = hu.coverage_grid(_src_df, x_param_picker.value, y_param_picker.value, target_col)
        if _grid.is_empty():
            return mo.callout(mo.md("_Too few trials to bin._"), kind="neutral")
        return mo.vstack([
            mo.md(
                "Bins x/y into a coarse grid (categorical axes use their exact values); cells with "
                "fewer than 3 trials are under-explored regardless of their mean F1."
            ),
            mo.ui.table(_grid, label="Coverage grid"),
        ], gap="0.75rem")

    coverage_grid_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (coverage_grid_view,)


@app.cell
def _(
    hc,
    mo,
    pl,
    src_df_by_stage,
    STAGES_LOADED,
    theme_switch,
    trial_source,
):
    # loss_df_by_stage has no other consumer in this notebook besides the batch-loss-vs-LR
    # cell below, so an empty result just becomes a tab's own callout, same pattern as the
    # other panels merged into the tabs cell below.

    # Same source as the confounds cell above: the live DB or the trimmed mirror.
    from src.tracking.trial_frames import load_loss_curves_raw as _load_loss_curves_raw

    def _build(_stage):
        _src_df = src_df_by_stage[_stage]
        try:
            # The trajectory and batch-loss x LR views read these four series. Batch series run to
            # thousands of steps per run, so each is thinned to ~500 points (the same cap the
            # trimmed browser mirror uses for scheduler runs).
            _loss_df = _load_loss_curves_raw(
                trial_source,
                _src_df["run_id"].to_list(),
                keys=["loss__train_loss", "loss__val_loss", "loss__batch_train_loss", "loss__batch_lr"],
                max_points=500,
            )
            _loss_error = None
        except Exception as _exc:  # pylint: disable=broad-exception-caught  (shown in the tab's callout)
            _loss_df = pl.DataFrame()
            _loss_error = repr(_exc)
        if _loss_df.is_empty():
            _loss_df = pl.DataFrame({"run_id": [], "key": [], "step": [], "value": []})
        if _loss_error is not None:
            _view = mo.callout(mo.md(f"_The loss-curve query failed ({_loss_error})._"), kind="warn")
        elif _loss_df.is_empty():
            _view = mo.callout(
                mo.md("_No loss-curve data logged for this stage's trials (phase 3 only)._"), kind="neutral"
            )
        else:
            # Faceted by model_family with hue=train/val/batch, not colored by an arbitrary
            # swept param -- with run counts in the hundreds, coloring by a param put nearly
            # every run in one of a handful of colors with no way to tell curves apart, and the
            # per-epoch-only curves couldn't show intra-epoch (batch-to-batch) noise at all.
            _family_by_run = dict(zip(_src_df["run_id"].to_list(), _src_df["model_family"].to_list()))
            _fig = hc.loss_trajectory_chart(_loss_df, _family_by_run, dark=theme_switch.value)
            _view = mo.vstack([
                mo.md(
                    "Full-dataset loss curves for every trial in this stage, two SEPARATE panels per "
                    "model family (own y-axis each) rather than one shared axes: per-epoch train "
                    "(solid) and validation (dashed) loss on the left, per-batch train loss on the "
                    "right. Each line is the median over the family's runs and the band the middle "
                    "half of the runs, so hundreds of runs read as one curve with its spread. Kept "
                    "apart deliberately: the per-batch series is far noisier and can sit at a visibly "
                    "different scale than the epoch-level curve it is part of."
                ),
                _fig if _fig is not None else mo.callout(mo.md("_Nothing to draw._"), kind="neutral"),
            ], gap="0.75rem")
        return _loss_df, _view

    _built = {_stage: _build(_stage) for _stage in STAGES_LOADED}
    loss_df_by_stage = {_stage: _df for _stage, (_df, _view) in _built.items()}
    loss_trajectory_view = {_stage: _view for _stage, (_df, _view) in _built.items()}
    return loss_df_by_stage, loss_trajectory_view


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ###### Batch loss × batch LR — the scheduler's actual effect on training

    `loss__batch_train_loss` and `loss__batch_lr` are logged at the SAME raw batch-step
    index for every `train__lr_sched == "on"` trial (`WarmupCosinePlateauScheduler`,
    `src/model/training_loop.py`). Per run, the loss panel sits directly above the learning-rate
    panel on the same batch-step axis, so the two line up step for step instead of being read
    off two separate, unaligned views. The warmup ramp, the cosine decay, and any plateau-triggered LR drop should
    all show up as visible inflections in the loss curve at the matching step; if they
    don't, that's itself evidence the scheduler isn't doing anything for that trial.
    """)
    return


@app.cell
def _(STAGES_LOADED, mo, pl, src_df_by_stage):
    def _build(_stage):
        _src_df = src_df_by_stage[_stage]
        _sched_col = "param_train__lr_sched"
        _scheduled_ids = (
            sorted(_src_df.filter(pl.col(_sched_col) == "on")["run_id"].to_list())
            if _sched_col in _src_df.columns else []
        )
        _picker = mo.ui.multiselect(
            _scheduled_ids, value=_scheduled_ids[:3],
            label="Scheduled trial(s) (train__lr_sched=on)",
        )
        return _picker

    batch_lr_run_pickers = mo.ui.dictionary({_stage: _build(_stage) for _stage in STAGES_LOADED})
    batch_lr_run_pickers
    return (batch_lr_run_pickers,)


@app.cell
def _(
    batch_lr_run_pickers,
    hc,
    loss_df_by_stage,
    mo,
    STAGES_LOADED,
    theme_switch,
):
    # if/else, not mo.stop -- this feeds the shared exploration_tabs_view cell below,
    # same cascade reasoning as every other panel merged into that tabs group.
    def _view_for_stage(_stage):
        _picker = batch_lr_run_pickers[_stage]
        if not _picker.value:
            return mo.callout(
                mo.md("_Pick at least one scheduled trial above (or none loaded — this chart only "
                      "applies to sh3/uh1 trials trained with `WarmupCosinePlateauScheduler`)._"),
                kind="neutral",
            )
        _chart = hc.batch_loss_lr_chart(loss_df_by_stage[_stage], _picker.value, dark=theme_switch.value)
        return _chart if _chart is not None else mo.callout(
            mo.md("_No batch-level loss or learning-rate data for the selected run(s)._"), kind="neutral")

    batch_loss_lr_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (batch_loss_lr_view,)


@app.cell
def _(STAGES_LOADED, mo, pl, src_df_by_stage, target_col):
    def _view_for_stage(_stage):
        _src_df = src_df_by_stage[_stage]
        _param_cols = [c for c in _src_df.columns if c.startswith("param_")]
        _best_idx = _src_df[target_col].arg_max() if target_col in _src_df.columns and not _src_df.is_empty() else None
        if _best_idx is None:
            return mo.callout(mo.md("_No best trial available._"), kind="neutral")
        _row = _src_df.row(_best_idx, named=True)
        _rows = [{"param": c.replace("param_", ""), "value": _row.get(c)} for c in _param_cols if _row.get(c) is not None]
        return mo.vstack([
            mo.md(
                "Reference only, not the primary answer — pooled across every (family, corpus) "
                "loaded for this stage, not scoped to a single cell under test. See the per-cell "
                "action table above for the per-(family, corpus) best trial."
            ),
            mo.ui.table(pl.DataFrame(_rows).sort("param"), label=f"Best trial — {target_col}={_row.get(target_col):.4g}"),
        ], gap="0.75rem")

    best_trial_view = {_stage: _view_for_stage(_stage) for _stage in STAGES_LOADED}
    return (best_trial_view,)


@app.cell
def _(
    STAGES_LOADED,
    batch_loss_lr_view,
    best_trial_view,
    coverage_grid_view,
    exploration_controls_view,
    exploration_map_view,
    loss_trajectory_view,
    lr_scatter_view,
    mo,
    sample_abs_controls_view,
):
    # These six were previously six separate single-item accordions stacked one after another
    # - mutually-relevant diagnostic views the reader picks between, not sequential optional
    # detail, so they're merged into one mo.ui.tabs group per stage instead (plan's tabs
    # convention), then further nested under that stage's own tab in the final cell below.
    # The x/y pickers drive the exploration map and coverage grid, and the sample_abs picker
    # drives the LR scatter, so each is shown next to what it controls.
    exploration_tabs_view = {
        _stage: mo.ui.tabs({
            "Exploration map": mo.vstack([exploration_controls_view, exploration_map_view[_stage]]),
            "LR scatter": mo.vstack([sample_abs_controls_view[_stage], lr_scatter_view[_stage]]),
            "Coverage grid": mo.vstack([exploration_controls_view, coverage_grid_view[_stage]]),
            "Loss trajectories": loss_trajectory_view[_stage],
            "Batch loss × LR": batch_loss_lr_view[_stage],
            "Pooled best-trial": best_trial_view[_stage],
        })
        for _stage in STAGES_LOADED
    }
    return (exploration_tabs_view,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Stage detail
    _Pick a stage; its detailed sections appear as tabs below. Only one stage's tabs are
    drawn at a time, so switching is quick._
    """)
    return


@app.cell
def _(STAGES_LOADED, mo):
    stage_view_picker = mo.ui.dropdown(
        options=STAGES_LOADED, value=STAGES_LOADED[0] if STAGES_LOADED else None, label="Stage",
    )
    stage_view_picker
    return (stage_view_picker,)


@app.cell
def _(
    bayes_deepdive_view,
    bayesian_view,
    confounds_view,
    correlation_view,
    cross_model_view,
    exploration_tabs_view,
    interactions_view,
    mo,
    power_view,
    scheduled_vs_prior_view,
    sh2_lr_view,
    stage_view_picker,
    sweep_plots_view,
    verdicts_view,
):
    # Only the PICKED stage's tab tree is built and displayed here -- every contributing
    # cell above still computes eagerly for every loaded stage (so switching this picker
    # re-renders from already-cached Reporter/BayesEvaluator results, not a fresh compute),
    # but only one stage's worth of nested tabs x sections x cells is ever serialized into
    # this cell's own output at a time. Its ten peer sections replace what used to be one
    # overloaded "Verdicts, power & Bayesian" tab vstacking six distinct dashboard sections
    # together -- each is its own peer tab instead.
    # Each tab opens with the one question it answers, so a reader knows what to look for
    # before the tables and charts.
    _QUESTIONS = {
        "Cross-model & confounds": "Does the configuration that settled for the reference model also "
                                   "settle for the others, and which uncontrolled factors (sample size, "
                                   "epochs trained, batch size) could bias the comparisons?",
        "Verdicts & config winner": "Per hyperparameter: does its value make a measurable difference, "
                                    "and which full configuration wins?",
        "Power": "Were enough trials run per value to detect a medium-sized effect, and if not, how many "
                 "more would be needed?",
        "Bayesian cross-check": "Does a Bayesian model of the same trials reach the same verdicts?",
        "Bayesian deep-dive (MCMC, gated)": "Full posterior for one cell. Slow, so it runs only when you "
                                            "press its button.",
        "Interactions & compare models": "Do pairs of hyperparameters interact, and how do the models' "
                                         "score distributions compare?",
        "Correlation": "How strongly does each hyperparameter move the score, and in which direction?",
        "Sweep-axis plots (gated)": "Score per value of each swept hyperparameter. Drawn when you press "
                                    "its button.",
        "Scheduled vs prior": "Did trials with the fixed-peak learning-rate scheduler beat the previous "
                              "stage's evidence at the same peak and the same number of trained layers?",
        "Exploration": "Which parts of the search space were sampled, and where do the best trials sit?",
        "sh2 LR vs train_loss": "Where is the learning-rate optimum at sh2, and which range does sh3 inherit?",
    }

    def _with_question(_name, _view):
        return mo.vstack([mo.md(f"_{_QUESTIONS[_name]}_"), _view], gap="0.75rem")

    def _stage_tabs(_stage):
        _tabs = {
            "Cross-model & confounds": mo.vstack([cross_model_view[_stage], confounds_view[_stage]], gap="1rem"),
            "Verdicts & config winner": verdicts_view[_stage],
            "Power": power_view[_stage],
            "Bayesian cross-check": bayesian_view[_stage],
            "Bayesian deep-dive (MCMC, gated)": bayes_deepdive_view[_stage],
            "Interactions & compare models": interactions_view[_stage],
            "Correlation": correlation_view[_stage],
            "Sweep-axis plots (gated)": sweep_plots_view[_stage],
            "Scheduled vs prior": scheduled_vs_prior_view[_stage],
            "Exploration": exploration_tabs_view[_stage],
        }
        if _stage == "sh2":
            _tabs["sh2 LR vs train_loss"] = sh2_lr_view
        return mo.ui.tabs({_name: _with_question(_name, _view) for _name, _view in _tabs.items()})

    (
        _stage_tabs(stage_view_picker.value) if stage_view_picker.value is not None
        else mo.callout(mo.md("_No stage loaded._"), kind="neutral")
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Cross-stage sections
    _Each of these already spans every loaded stage on its own, so they sit outside the per-stage picker above rather than being duplicated into every stage's tab._
    """)
    return


# One cell per cross-stage section, each collapsed in its own accordion. marimo's output size
# limit is per cell: the five in one tabs cell exceeded it ("Your output is too large"), and
# mo.lazy tabs fetched their content over an RPC that times out while the browser kernel is
# still busy, leaving "RPC request timed out" in the tab with no retry.
@app.cell
def _(lr_probe_view, mo):
    mo.accordion({"Scheduler-peak probes (sh3/uh1)": lr_probe_view})
    return


@app.cell
def _(lr_peak_evidence_view, mo):
    mo.accordion({"sh2 LR-peak evidence (all families)": lr_peak_evidence_view})
    return


@app.cell
def _(cross_stage_power_view, mo):
    mo.accordion({"Cross-stage power (all stages)": cross_stage_power_view})
    return


@app.cell
def _(action_table_view, mo):
    mo.accordion({"Next-sweep action table (all stages)": action_table_view})
    return


if __name__ == "__main__":
    app.run()
