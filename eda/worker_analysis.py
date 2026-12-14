# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair==6.2.2",
#     "marimo>=0.24.0",
#     "numpy==2.5.3",
#     "polars==1.44.2",
#     "pyarrow",
# ]
# ///
#
# Dependency ledger (module-level import closure, AST-checked by
# tests/eda/test_wasm_import_closure.py against the torch/transformers/mlflow/psycopg/
# sqlalchemy/spacy/pymc blocklist): third-party altair, marimo, numpy, polars (numpy via
# src/tracking/mlflow_logging); first-party eda/_worker_analysis_helpers.py,
# eda/_chart_forms.py, eda/_chart_helpers.py, eda/_inventory_helpers.py,
# src/schema/{display_names,hp_registry,hpo_report,mlflow_naming,cohort,corpus},
# src/tracking/{trial_frames,hp_log_format,mlflow_logging}, src/config/{etl,model}, utils/paths.
# No database: the notebook reads the phase summary, the trimmed MLflow mirror, the data
# inventory and the result lineage that scripts/precompute_hpo_cache.py writes, natively and
# in the browser alike.
import marimo

__generated_with = "0.23.9"
app = marimo.App(width="full", app_title="ITSM HPO Phase Summary")


@app.cell
def _():
    import _chart_helpers as ch
    import _inventory_helpers as inv
    import _worker_analysis_helpers as wa
    import altair as alt
    import marimo as mo
    import polars as pl

    from src.config.etl import CORPUS_SPECS
    from src.schema.display_names import CORPUS_NAMES
    from src.schema.mlflow_naming import HEAD_GLOBAL
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
    from src.tracking.trial_frames import TrialTables, load_trial_pair_raw

    # Trial-level charts below can pass Altair's 5,000-row default; they cap their own rows.
    alt.data_transformers.disable_max_rows()

    # The snapshot an export ships (scripts/precompute_hpo_cache.py, target "production").
    PRECOMPUTED = mo.notebook_location() / "public" / "precomputed"
    SNAPSHOT_TARGET = "production"
    return (
        CORPUS_NAMES,
        CORPUS_SPECS,
        EXPERIMENT_BY_FAMILY,
        HEAD_GLOBAL,
        PRECOMPUTED,
        SNAPSHOT_TARGET,
        TrialTables,
        alt,
        ch,
        inv,
        load_trial_pair_raw,
        mo,
        pl,
        wa,
    )


@app.cell(hide_code=True)
def _(ch, mo):
    dark_mode = ch.theme_switch(mo)
    mo.vstack([
        mo.md("""
        # HPO phase summary: from the searches to the results

        How the results on [the findings page](../findings/index.html) came about. One summary per hyperparameter-optimisation phase, for every model family and corpus:
        what the phase swept, how many trials it ran, the best observed configuration and its
        validation score, what the next phase carried forward, and what the phase cost.

        Phases: TF-IDF `tf1`-`tf3`; shared encoder `sh1`-`sh3` (one encoder feeds every head);
        independent specialists `uh1`-`uh3` (one model per head plus a combiner).
        Phase four (`tf4`/`sh4`/`uh4`) scores one promoted configuration per design on the test
        split; it is not a sweep, so it appears in the last section, from search to test score.
        How a sweep evolved, which parameters matter and where to narrow next are in
        `eda/hpo_advisor.py` and `eda/tfidf_hpo_advisor.py`.
        """),
        dark_mode,
    ])
    return (dark_mode,)


@app.cell(hide_code=True)
def _(PRECOMPUTED, SNAPSHOT_TARGET, inv, mo):
    inv.section(mo, inv.read_inventory(PRECOMPUTED, SNAPSHOT_TARGET))
    return


@app.cell
def _(PRECOMPUTED, SNAPSHOT_TARGET, pl, wa):
    # A few hundred rows (scripts/precompute_hpo_cache.py stage_worker_analysis): reading every
    # phase's trials instead would mean about 130k tf1 trials in the browser for one overview.
    try:
        summary = pl.read_parquet(str(PRECOMPUTED / "worker_analysis" / SNAPSHOT_TARGET / "phase_summary.parquet"))
    except Exception:  # noqa: BLE001 - a missing or unreadable snapshot is shown as a callout
        summary = pl.DataFrame(schema=wa.PHASE_SUMMARY_SCHEMA)
    summary = summary.with_columns(
        pl.col("model_family").replace_strict(wa.FAMILY_LABELS, default=pl.col("model_family")).alias("family"),
        (pl.col("stage") + " · " + pl.col("model_family").replace_strict(
            wa.FAMILY_LABELS, default=pl.col("model_family"))).alias("phase_family"),
    )
    return (summary,)


@app.cell(hide_code=True)
def _(SNAPSHOT_TARGET, mo, summary):
    if summary.is_empty():
        _note = mo.callout(
            mo.md(
                f"**No phase summary found** for `{SNAPSHOT_TARGET}`. Build it with "
                "`python -m scripts.precompute_hpo_cache --only mlflow_trim worker_analysis`."
            ),
            kind="warn",
        )
    else:
        _note = mo.callout(
            mo.md(
                f"**Published snapshot** (`{SNAPSHOT_TARGET}`): {summary['n_trials'].filter(summary['target'] == summary['selected_by']).sum():,} "
                "trials across the phases below. Scores are validation macro F1 (0 to 1)."
            ),
            kind="info",
        )
    _note
    return


@app.cell
def _(CORPUS_SPECS, HEAD_GLOBAL, summary, wa):
    # Fixed category orders for every chart and table below.
    phases_present = [s for s in wa.PHASE_ORDER if s in set(summary["stage"].to_list())]
    corpora = [c for c in CORPUS_SPECS if c in set(summary["corpus"].to_list())]

    def target_order(corpus: str) -> list[str]:
        """global, then the corpus's heads in CORPUS_SPECS order, then anything else."""
        present = set(summary.filter(summary["corpus"] == corpus)["target"].to_list())
        known = [HEAD_GLOBAL, *CORPUS_SPECS[corpus].head_names] if corpus in CORPUS_SPECS else [HEAD_GLOBAL]
        return [t for t in known if t in present] + sorted(present - set(known))

    return corpora, phases_present, target_order


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## What each phase does

    | Phase | Lineage | Purpose |
    |---|---|---|
    | `tf1` | TF-IDF | Broad randomised search on a stratified sample. |
    | `tf2` | TF-IDF | Search over ranges narrowed to the interquartile range of `tf1`'s strongest candidates, on a larger sample. |
    | `tf3` | TF-IDF | Tight final search on the full training split; the winning classifier is chosen from cross-validation evidence only. |
    | `sh1` | Shared encoder | Structural sweep: pooling and input settings. |
    | `sh2` | Shared encoder | Optimisation sweep: learning rate, dropout, batch size and maximum sequence length. |
    | `sh3` | Shared encoder | Regularisation sweep: unfrozen layers, learning rate, fusion mode and child weight. |
    | `uh1` | Independent | One single-task specialist per head. |
    | `uh2` | Independent | Combiner structural search on cached specialist embeddings. |
    | `uh3` | Independent | Combiner optimisation sweep, inheriting `uh2`'s structural winner. |

    A phase that has no trials in the snapshot yet does not appear in the charts.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Cross-phase overview

    Each cell is the best observed validation macro F1 of one phase and family for one target.
    For the shared encoder, the head columns show the per-head F1 of the trial with the best
    global F1 among the trials that logged per-head scores (some earlier trials logged global
    F1 only), not the best score per head. The specialists' combiner phases (`uh2`, `uh3`)
    are one model over every head and are read the same way. TF-IDF and the specialists
    (`uh1`) train one pipeline per head and are chosen on that head's own F1. An empty cell
    means no trial of that phase and family logged the target.
    """)
    return


@app.cell(hide_code=True)
def _(mo, summary, wa):
    mo.md(wa.overview_reading(summary))
    return


@app.cell
def _(CORPUS_NAMES, corpora, dark_mode, mo, pl, summary, target_order, wa):
    def _counts(corpus: str):
        rows = summary.filter((pl.col("corpus") == corpus) & (pl.col("target") == pl.col("selected_by")))
        return mo.ui.table(
            rows.group_by("stage", "family", maintain_order=True)
            .agg(
                pl.col("n_trials").sum().alias("trials"),
                pl.col("n_sweeps").sum().alias("sweeps"),
                pl.col("compute_hours").sum().round(1).alias("compute hours"),
            )
            .to_dicts(),
            selection=None,
            label="Trials, sweeps (parent runs) and compute hours per phase and family",
        )

    mo.ui.tabs({
        CORPUS_NAMES.get(c, c): mo.hstack(
            [wa.overview_chart(summary, c, target_order(c), dark=dark_mode.value), _counts(c)], align="start", gap=2
        )
        for c in corpora
    }) if corpora else mo.md("")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Cost by phase

    Summed wall-clock time of every trial in the phase, on whichever machine ran it (the
    phase detail below names the machines). TF-IDF runs on the CPU and logs its time per
    sweep rather than per trial, so its bars are sweep time and not GPU time. VRAM and
    inference latency are in `eda/cost_report.py`.
    """)
    return


@app.cell(hide_code=True)
def _(mo, summary, wa):
    mo.md(wa.cost_reading(summary))
    return


@app.cell
def _(dark_mode, mo, summary, wa):
    _chart = wa.cost_chart(summary, dark=dark_mode.value)
    _chart if _chart is not None else mo.md("_No compute time logged in this snapshot._")
    return


@app.cell(hide_code=True)
def _(mo, phases_present):
    phase_picker = mo.ui.dropdown(
        options=phases_present or ["sh3"],
        value="sh3" if "sh3" in phases_present else (phases_present[0] if phases_present else "sh3"),
        label="Phase",
    )
    mo.vstack([
        mo.md("""
        ## Phase detail

        Pick a phase. The table has one row per family, corpus and target:

        - **swept**: the parameters that took more than one value in the phase's trials, with
          the number of distinct values (observed, not the declared search space);
        - **selected config**: what the phase chose for those parameters, read from what the
          next phase ran (**read from**): the value it held fixed, or the range it swept again.
          The choice came from the selection rules (margins over repeated trials) and launch
          decisions, not from the single best trial;
        - **best trial matches**: how many of the fixed values the best single trial shares.
          A low count means the best score came from a configuration that was not carried on;
        - **next-phase reason**: the reason the next stage's runs logged for what they inherited.
        """),
        phase_picker,
    ])
    return (phase_picker,)


@app.cell(hide_code=True)
def _(mo, phase_picker, summary, wa):
    mo.md(wa.detail_reading(summary, phase_picker.value))
    return


@app.cell
def _(HEAD_GLOBAL, mo, phase_picker, pl, summary, wa):
    _rows = summary.filter(pl.col("stage") == phase_picker.value)
    _family_rank = {f: i for i, f in enumerate(wa.FAMILY_ORDER)}
    _table = (
        _rows.with_columns(pl.col("model_family").replace_strict(_family_rank, default=99).alias("_rank"))
        .sort("_rank", "corpus", pl.col("target") != HEAD_GLOBAL, "target")
        .select(
            "family",
            "corpus",
            "target",
            pl.col("selected_by").alias("chosen on"),
            pl.col("n_trials").alias("trials"),
            pl.col("n_sweeps").alias("sweeps"),
            pl.col("best_f1").round(3).alias("best F1"),
            pl.col("median_f1").round(3).alias("median F1"),
            pl.when(pl.col("model_family") == "tfidf").then(pl.col("best_model_name")).otherwise(pl.lit("")).alias("classifier"),
            "swept",
            pl.col("selected_config").alias("selected config"),
            pl.col("selected_from").alias("read from"),
            pl.col("best_matches").alias("best trial matches"),
            pl.col("next_reason").alias("next-phase reason"),
            pl.col("compute_hours").round(1).alias("compute hours"),
            pl.col("cost_source").alias("hours from"),
            "devices",
        )
    )
    _next = wa.next_phase(phase_picker.value)
    if _next is not None:
        _note = (
            f"_The selected config is read from what `{_next}` ran; it is empty where `{_next}` "
            "has no runs for that family and corpus._"
        )
    elif phase_picker.value == "uh1":
        _note = (
            "_`uh2` trains a combiner on the specialists' embeddings and inherits none of "
            "`uh1`'s settings, so no selected config is shown here._"
        )
    else:
        _note = (
            "_Phase 3 is the last sweep of its lineage, so no selected config is shown here. What "
            "was promoted and scored on the test split is in the section below, from search to "
            "test score._"
        )
    mo.vstack([
        mo.ui.table(_table.to_dicts(), selection=None, page_size=20) if not _table.is_empty()
        else mo.md(f"_No `{phase_picker.value}` rows in this snapshot._"),
        mo.md(_note),
    ])
    return


@app.cell(hide_code=True)
def _(mo, phase_picker):
    # tf1 holds about 130k trials: reading them in a browser takes a while, so it is opt-in.
    load_tf1 = mo.ui.switch(value=False, label="Read tf1's trials (about 130k, slow in the browser)")
    load_tf1 if phase_picker.value == "tf1" else mo.md("")
    return (load_tf1,)


@app.cell
def _(EXPERIMENT_BY_FAMILY, PRECOMPUTED, SNAPSHOT_TARGET, TrialTables, load_tf1, load_trial_pair_raw, phase_picker):
    # Trial-level scores for the picked phase only, from the trimmed MLflow mirror (the same
    # reader the advisors use): one stage's partitions plus the parent runs.
    if phase_picker.value == "tf1" and not load_tf1.value:
        phase_trials = None
    else:
        _exp_names = sorted(set(EXPERIMENT_BY_FAMILY.values()))
        try:
            _tables = TrialTables.from_dir(
                PRECOMPUTED / "mlflow_trim" / SNAPSHOT_TARGET, _exp_names, [phase_picker.value]
            )
            phase_trials = load_trial_pair_raw(_tables, _exp_names, {"stage": phase_picker.value})
        except Exception:  # noqa: BLE001 - a missing mirror leaves the chart empty, with a note
            phase_trials = None
    return (phase_trials,)


@app.cell
def _(dark_mode, mo, phase_picker, phase_trials, wa):
    # One row per trial and target: the metric each trial was chosen on (wa.selection_scores,
    # the same rule as the summary table).
    _stage = phase_picker.value
    _chart = (
        None if phase_trials is None or phase_trials.runs.is_empty()
        else wa.trial_distribution_chart(wa.selection_scores(phase_trials), dark=dark_mode.value)
    )
    if _chart is None:
        _out = mo.md(
            "_Trial distribution not loaded._" if _stage == "tf1" and phase_trials is None
            else f"_No `{_stage}` trials in the trimmed mirror._"
        )
    else:
        _out = mo.vstack([
            _chart,
            mo.md(
                f"_One tick per trial (at most {wa.MAX_POINTS:,} per family and target are drawn, a "
                "random sample); the bold tick marks the median, and the count, best and median above "
                "each column use every trial. Shared-encoder and combiner (`uh2`, `uh3`) trials are "
                "shown on global F1, the others on their own head's F1._"
            ),
        ])
    _out
    return


@app.cell
def _(PRECOMPUTED, SNAPSHOT_TARGET, pl):
    # One row per corpus, design and target (scripts/precompute_hpo_cache.py --only lineage,
    # src/evaluation/hpo_lineage.py).
    try:
        lineage = pl.read_parquet(str(PRECOMPUTED / "worker_analysis" / SNAPSHOT_TARGET / "lineage.parquet"))
    except Exception:  # noqa: BLE001 - not staged: the section says so
        lineage = pl.DataFrame()
    return (lineage,)


@app.cell(hide_code=True)
def _(CORPUS_NAMES, lineage, mo, wa):
    _intro = """
    ## From search to test score

    *How did each design arrive at its result?* Per design and target: the settings phases one
    and two carried forward, the recipe the last search settled on, the configuration phase four
    scored and its macro F1 on the test split with a 95 % interval. For the transformers the
    recipe is the most replicated configuration of the recipe stage (`sh3`, or `uh1` per target)
    and phase four scored its best checkpoint, not the best single trial of any sweep. Whether
    a difference between designs holds up is tested on
    [the findings page](../findings/index.html).
    """
    if lineage.is_empty():
        _body = [mo.md("_Not staged: `python -m scripts.precompute_hpo_cache --only lineage`._")]
    else:
        _body = [
            mo.md(wa.lineage_reading(lineage)),
            mo.ui.tabs({
                name: mo.ui.table(wa.lineage_table(lineage, corpus), selection=None, page_size=30,
                                  show_column_summaries=False, wrapped_columns=["After phase 1", "After phase 2",
                                                                                "Recipe", "Scored in phase 4"])
                for corpus, name in CORPUS_NAMES.items()
            }),
        ]
    mo.vstack([mo.md(_intro), *_body])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Reading these numbers

    - **Best is the observed maximum, not the selected configuration.** The best trial is the
      argmax of a noisy validation score over many trials, so it tends to overstate what the
      configuration scores on a rerun, and in a phase made of several sweeps it can mix
      settings no sweep chose. The configuration a phase actually carried on is the selected
      config column; the best-F1 columns describe the best single trial only.
    - **Phases are not directly comparable.** Earlier phases train on samples and with fewer
      epochs than later ones, so a rise from one phase to the next mixes the effect of tuning
      with the effect of more data and longer training.
    - **Cost depends on the machine.** Trials ran on a local GPU and on Colab GPUs of different
      speeds (see the devices column), so hours compare budgets, not efficiency.
    - **Coverage differs between families.** A family with fewer trials in a phase has had less
      chance to find a strong configuration; the advisors' coverage sections show how much of
      each search space was explored.
    """)
    return


if __name__ == "__main__":
    app.run()
