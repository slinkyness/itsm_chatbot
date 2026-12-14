# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair==6.2.2",
#     "marimo>=0.24.0",
#     "mlflow==3.16.0",
#     "polars==1.44.2",
#     "psycopg2-binary==2.9.13; sys_platform != 'emscripten'",
# ]
# ///
#
# LOCAL-ONLY: a live-Postgres maintenance notebook (experiment run counts, run-naming
# validation, orphan/stale runs, key coverage, database health). It is never exported to WASM;
# run it with `marimo edit eda/worker_admin.py` against a reachable DB. The health section reads
# the snapshot `python -m scripts.precompute_hpo_cache --only db_health` writes.
# mlflow stays a dependency because the naming audit reuses
# src.tracking.db_migrate.run_name_conforms, and db_migrate imports mlflow at module level.
import marimo

__generated_with = "0.23.9"
app = marimo.App(width="full", app_title="ITSM Worker Admin")


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import polars as pl

    from src.schema.mlflow_naming import STAGES, stage_prefixes
    from src.tracking.mlflow_db import db_target_banner, get_pg_connection, is_production_db
    from src.tracking.mlflow_logging import (
        EXPERIMENT_BYT5,
        EXPERIMENT_MBERT,
        EXPERIMENT_TFIDF,
        EXPERIMENT_XLMR,
    )
    import _worker_admin_helpers as hu

    return (
        EXPERIMENT_BYT5,
        EXPERIMENT_MBERT,
        EXPERIMENT_TFIDF,
        EXPERIMENT_XLMR,
        STAGES,
        db_target_banner,
        get_pg_connection,
        hu,
        is_production_db,
        mo,
        pl,
        stage_prefixes,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # ITSM Worker Admin

    DB-audit / eval appendix, split out of `eda/worker_analysis.py`
    to keep that notebook to results: direct-SQL
    integrity checks against the live Postgres/MLflow backend, independent
    of any family/stage selection, and the database-health snapshot. This is a maintenance tool for whoever
    runs the pipeline, not a results artifact — always runs live, no
    snapshot mode, and (unlike every other notebook touched in this pass)
    deliberately **not** WASM-exportable: DB-audit tooling has no
    meaningful static/offline form, since it exists to run live queries.
    """)
    return


@app.cell(hide_code=True)
def _(db_target_banner, is_production_db, mo):
    mo.callout(
        mo.md(f"**Connected to:** `{db_target_banner()}`"),
        kind="danger" if is_production_db() else "success",
    )
    return


@app.cell
def _(mo):
    mo.md("""
    # DB Audit

    Direct-SQL integrity checks across the 4 unified experiments. Ported from
    `param_comparison.py`'s PSQL audit queries, re-targeted at the
    post-migration schema: parent run name
    `hpo__<corpus>__[<model>__]s{1,2,3}_<timestamp>`, child run name
    `trial__NNN` (or TF-IDF's `trial__eval` / `trial__pass`).
    """)
    return


@app.cell
def _(
    EXPERIMENT_BYT5,
    EXPERIMENT_MBERT,
    EXPERIMENT_TFIDF,
    EXPERIMENT_XLMR,
    get_pg_connection,
    mo,
    pl,
):
    mo.md("### Experiment run counts")
    _exp_names = [EXPERIMENT_TFIDF, EXPERIMENT_MBERT, EXPERIMENT_XLMR, EXPERIMENT_BYT5]
    _conn = get_pg_connection()
    _cur = _conn.cursor()
    _cur.execute(
        """
        SELECT
            e.name,
            COUNT(r.run_uuid) FILTER (WHERE r.lifecycle_stage = 'active')                                     AS total_active,
            COUNT(r.run_uuid) FILTER (WHERE r.lifecycle_stage = 'active' AND r.status = 'FINISHED')            AS finished,
            COUNT(r.run_uuid) FILTER (WHERE r.lifecycle_stage = 'active' AND r.status = 'RUNNING')             AS running,
            COUNT(r.run_uuid) FILTER (WHERE r.lifecycle_stage = 'active' AND r.status IN ('FAILED','KILLED'))  AS failed,
            COUNT(r.run_uuid) FILTER (WHERE r.lifecycle_stage = 'deleted')                                     AS deleted
        FROM experiments e
        LEFT JOIN runs r ON r.experiment_id = e.experiment_id
        WHERE e.name = ANY(%s) AND e.lifecycle_stage = 'active'
        GROUP BY e.name
        ORDER BY e.name;
        """,
        (_exp_names,),
    )
    _rows = _cur.fetchall()
    _cur.close()
    _conn.close()
    df_exp_audit = pl.DataFrame(
        _rows,
        schema=["experiment", "total_active", "finished", "running", "failed", "deleted"],
        orient="row",
    )
    mo.ui.table(df_exp_audit, label="Experiment run counts")
    return


@app.cell
def _(
    EXPERIMENT_BYT5,
    EXPERIMENT_MBERT,
    EXPERIMENT_TFIDF,
    EXPERIMENT_XLMR,
    get_pg_connection,
    hu,
):
    # Fetched once and shared with the naming/orphan/stale cells below via their
    # `scope=` parameter, so the three audits cost one DB round trip total instead
    # of three (eda/_worker_admin_helpers.py's scoped_run_audit).
    _exp_names = [EXPERIMENT_TFIDF, EXPERIMENT_MBERT, EXPERIMENT_XLMR, EXPERIMENT_BYT5]
    run_audit_scope = hu.scoped_run_audit(get_pg_connection, _exp_names)
    return (run_audit_scope,)


@app.cell
def _(
    EXPERIMENT_BYT5,
    EXPERIMENT_MBERT,
    EXPERIMENT_TFIDF,
    EXPERIMENT_XLMR,
    get_pg_connection,
    hu,
    mo,
    run_audit_scope,
):
    mo.md("### Run-naming validation")
    _exp_names = [EXPERIMENT_TFIDF, EXPERIMENT_MBERT, EXPERIMENT_XLMR, EXPERIMENT_BYT5]
    df_naming_audit = hu.run_naming_audit(get_pg_connection, _exp_names, scope=run_audit_scope)
    mo.ui.table(df_naming_audit, label="Run-name validation counts")
    return


@app.cell
def _(
    EXPERIMENT_BYT5,
    EXPERIMENT_MBERT,
    EXPERIMENT_TFIDF,
    EXPERIMENT_XLMR,
    get_pg_connection,
    hu,
    mo,
    run_audit_scope,
):
    mo.md("### Orphan runs — grandchildren / missing-parent children")
    _exp_names = [EXPERIMENT_TFIDF, EXPERIMENT_MBERT, EXPERIMENT_XLMR, EXPERIMENT_BYT5]
    df_orphans_audit = hu.orphan_runs_audit(get_pg_connection, _exp_names, scope=run_audit_scope)
    (
        mo.callout(mo.md("_No orphaned runs found — DB integrity OK._"), kind="success")
        if df_orphans_audit.is_empty()
        else mo.ui.table(df_orphans_audit, label="Orphan runs")
    )
    return


@app.cell
def _(
    EXPERIMENT_BYT5,
    EXPERIMENT_MBERT,
    EXPERIMENT_TFIDF,
    EXPERIMENT_XLMR,
    get_pg_connection,
    hu,
    mo,
    run_audit_scope,
):
    mo.md("### Stale runs — failed/killed, or RUNNING but stuck")
    _exp_names = [EXPERIMENT_TFIDF, EXPERIMENT_MBERT, EXPERIMENT_XLMR, EXPERIMENT_BYT5]
    df_stale_audit = hu.stale_runs_audit(get_pg_connection, _exp_names, scope=run_audit_scope)
    (
        mo.callout(mo.md("_No stale/failed runs found._"), kind="success")
        if df_stale_audit.is_empty()
        else mo.ui.table(df_stale_audit, label="Stale / failed runs")
    )
    return


@app.cell
def _(
    EXPERIMENT_BYT5,
    EXPERIMENT_MBERT,
    EXPERIMENT_TFIDF,
    EXPERIMENT_XLMR,
    STAGES,
    get_pg_connection,
    hu,
    mo,
    pl,
    stage_prefixes,
):
    mo.md(
        "### Loaded-run key coverage (debug)  "
        "(adapted from param_comparison.py's tag/param/metric key-frequency "
        "prints — run against every family/stage this notebook can reach, "
        "not a picker-driven subset, since worker_admin.py has no picker "
        "stack of its own — see this file's own docstring)"
    )

    @mo.persistent_cache
    def _load_for_audit(_exp_name: str, _family: str, _stage: str) -> pl.DataFrame:
        return hu.to_wide(
            hu.load_trial_pair_raw(
                get_pg_connection, _exp_name, {"stage": _stage, "model_family": _family}
            )
        )

    _family_exp = {
        "tfidf": EXPERIMENT_TFIDF,
        "mbert": EXPERIMENT_MBERT,
        "xlmr": EXPERIMENT_XLMR,
        "byt5": EXPERIMENT_BYT5,
    }
    _frames = []
    for _family, _exp_name in _family_exp.items():
        for _stage in [s for s in STAGES if s.startswith(stage_prefixes(_family))]:
            _part = _load_for_audit(_exp_name, _family, _stage)
            if not _part.is_empty():
                _frames.append(_part)
    df_trials_audit = pl.concat(_frames, how="diagonal_relaxed") if _frames else pl.DataFrame()

    if df_trials_audit.is_empty():
        mo.stop(True, mo.callout(mo.md("_No trial data found in the connected DB._"), kind="neutral"))

    _meta = {"run_id", "run_name", "status", "model_family", "stage", "corpus",
             "parent_run_id", "head", "model_name", "best_for_head"}
    _param_cols = sorted(c for c in df_trials_audit.columns if c.startswith("param_"))
    _metric_cols = sorted(c for c in df_trials_audit.columns if c not in _meta and not c.startswith("param_"))
    print(f"{len(df_trials_audit.columns)} columns loaded for {len(df_trials_audit)} trials.")
    print(f"\n{len(_param_cols)} param_* columns:")
    for _c in _param_cols:
        print(f"  {_c}")
    print(f"\n{len(_metric_cols)} metric columns (non-param, non-meta):")
    for _c in _metric_cols:
        print(f"  {_c}")
    return


@app.cell
def _(mo):
    # The database-health section draws a staged snapshot with the shared chart theme.
    import _chart_helpers as ch
    import altair as alt

    dark_mode = ch.theme_switch(mo)
    dark_mode
    return alt, ch, dark_mode


@app.cell
def _(mo, pl):
    # The database-health snapshot (scripts/precompute_hpo_cache.py --only db_health, read-only
    # against the store; src/tracking/db_health.py documents how each number is counted).
    #
    # db_health.parquet: one row per number.
    #   view        size | space | history | growth | runs | completeness | reader_keys |
    #               provenance | migration
    #   experiment  MLflow experiment ("" for a database-wide row)
    #   stage       stage tag ("" where it does not apply)
    #   item        what is counted: a table, an index ("<table>.<index>"), a metric key class, a
    #               week (its Monday), a run status, a key, a migration step
    #   status      its sub-division: "rows"/"bytes"/"deleted rows", "heap"/"indexes"/"toast"/
    #               "packed"/"planner rows"/"scans", "rows"/"series"/"beyond 500" (+ " (deleted)"),
    #               "runs"/"metric rows", a lifecycle, "missing param"/"missing tag"/
    #               "unrecoverable", a source value, ...
    #   value       the number (rows, bytes, runs; a share between 0 and 1 for "... share")
    # db_health_source.json: staged_on, db_bytes, log_pass_at, dry_run, runs_fetched.
    import json as _json

    import _db_health_helpers as dbh
    from _data_source import read_text_any

    _dir = mo.notebook_location() / "public" / "precomputed" / "db_health" / "production"
    try:
        health = pl.read_parquet(str(_dir / "db_health.parquet"))
    except Exception:  # noqa: BLE001 - not staged yet: the section says so
        health = pl.DataFrame(schema=dbh.SNAPSHOT_SCHEMA)
    try:
        # In the browser the folder is a URL path with no read_text; read_text_any fetches it.
        health_meta = _json.loads(read_text_any(_dir / "db_health_source.json"))
    except Exception:  # noqa: BLE001
        health_meta = {}
    return dbh, health, health_meta


@app.cell(hide_code=True)
def _(dbh, health, health_meta, mo):
    _checks = dbh.summary(health, health_meta)
    _worst = dbh.overall(_checks)
    _size = health_meta.get("db_bytes")
    mo.vstack([
        mo.md(f"""
        ## Database health

        *Is the experiment store complete enough for its readers?* A read-only snapshot of the
        MLflow database taken on {health_meta.get('staged_on', 'an unknown date')}
        ({_size / 2**30:,.1f} GiB in all). Each check below is one line; the
        tables under it show where a problem sits. The rules:

        - **Required keys** are red when any search trial or sweep still misses a tag or a
          parameter that the migration's own check requires and nobody has marked as
          unrecoverable. Legacy sweeps from June and July whose values no record holds any more
          are marked so and counted apart.
        - **Reader keys** are red when a compute-cost cell run lacks a field the cost table
          needs to pair it with its partner (this is the check that would have shown the lost
          batch sizes).
        - **Soft-deleted runs** without a deletion time are counted but not coloured: MLflow's own
          cleanup cannot see them, so they keep taking space, and how many may wait is for a
          retention rule that has not been set yet.
        - **Newest migration pass** is amber when the last pass in the log is older than
          {dbh.MIGRATION_DAYS} days or was a dry run.
        - **Provenance markers** are information only: how many values a backfill or an import
          wrote, by key and source.
        - **Planner statistics** are amber when the row count the database plans with is more than
          {dbh.STALE_STATS:.0%} off the real count of a table (statistics are refreshed by ANALYZE).
        - **Reclaimable space** is amber when rebuilding the tables and indexes would hand back more
          than {dbh.SLACK_SHARE:.0%} of the database.

        Both thresholds, and the rules in section 6, are recommendations still waiting for a decision.
        """) if _size else mo.md("""
        ## Database health

        _No health snapshot staged yet. Stage it with
        `python -m scripts.precompute_hpo_cache --only db_health` (read-only against the store)._
        """),
        mo.callout(mo.md(f"**Overall: {_worst}.**"), kind=dbh.VERDICT_KIND[_worst]) if _size else mo.md(""),
        mo.ui.table(_checks, selection=None, label="Checks") if _size else mo.md(""),
        mo.md(f"**{dbh.next_step(health, health_meta)}**") if _size else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(alt, ch, dark_mode, dbh, health, health_meta, mo, pl):
    _dark = dark_mode.value
    _ink = ch.palette(_dark).ink
    _label = alt.Text("label:N")

    def _bars(rows, y, color, title, sort, width=420):
        # One horizontal bar per row, its value written at the bar end (room kept for the label).
        _base = alt.Chart(rows).encode(
            y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=ch.LABEL_LIMIT * 2)),
            x=alt.X("GiB:Q", title="GiB", axis=alt.Axis(grid=False),
                    scale=alt.Scale(domain=[0, float(rows["GiB"].max()) * 1.45])),
            tooltip=list(rows.columns),
        )
        _chart = _base.mark_bar(cornerRadiusEnd=4, height=18).encode(color=color) + _base.mark_text(
            align="left", dx=4, fontSize=ch.FONT_SIZE_BODY, color=_ink).encode(text=_label)
        return ch.apply_chart_theme(_chart.properties(title=title, width=width, height=alt.Step(30)), dark=_dark)

    _comp = dbh.space_components(health, health_meta)
    _opts = dbh.reduction_options(health)
    _weekly = dbh.weekly_growth(health, health_meta)
    _low, _mid, _high = dbh.growth_band(_weekly)
    _total = (health_meta.get("db_bytes") or 0) / dbh.GIB
    if _comp.is_empty():
        _out = mo.md("_The space, growth and reduction views are not staged yet (re-stage the snapshot)._")
    else:
        _comp = _comp.sort("GiB", descending=True).with_columns(
            (pl.col("GiB").round(1).cast(pl.Utf8) + " GiB").alias("label"))
        _space = _bars(_comp.filter(pl.col("GiB") >= 0.05), "component", alt.Color(
            "kind:N", title=None, legend=alt.Legend(orient="top"),
            scale=alt.Scale(domain=["holds data", "empty space"], range=[ch.CATEGORICAL[4], ch.CATEGORICAL[0]])),
            # A layered chart keeps only min/max/count sorts when it unions the y domains.
            f"What takes the {_total:,.1f} GiB", sort=alt.EncodingSortField(field="GiB", op="max", order="descending"))
        _opts = _opts.with_columns(
            (pl.col("GiB").round(1).cast(pl.Utf8) + " GiB · " + pl.col("risk") + " risk").alias("label"))
        _free = _bars(_opts, "option", alt.Color(
            "risk:N", title="Risk", legend=alt.Legend(orient="top"),
            scale=ch.status_color_scale(_dark, domain=["low", "medium", "high"],
                                        key_map={"low": "ok", "medium": "warn", "high": "danger"})),
            "What each step would free (in this order, each after the ones above)", sort="ascending")
        _weeks = _weekly.with_columns(pl.when(pl.col("partial")).then(pl.lit("week in progress"))
                                      .otherwise(pl.lit("complete week")).alias("week kind"))
        _band = alt.Chart(pl.DataFrame({"low": [_low], "high": [_high]})).mark_rect(
            opacity=0.18, color=ch.CATEGORICAL[4]).encode(y="low:Q", y2="high:Q")
        _line = alt.Chart(_weeks).mark_bar(cornerRadiusEnd=4, width=12).encode(
            x=alt.X("week:T", title="Week the runs started", axis=alt.Axis(format="%d %b", grid=False)),
            y=alt.Y("GiB:Q", title="GiB added that week"),
            color=alt.Color("week kind:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["complete week", "week in progress"],
                                            range=[ch.CATEGORICAL[4], ch.palette(_dark).point_cloud])),
            tooltip=["week:T", alt.Tooltip("runs:Q", format=","), alt.Tooltip("metric rows:Q", format=","),
                     alt.Tooltip("GiB:Q", format=".2f")],
        )
        _band_label = alt.Chart(pl.DataFrame({"y": [_high], "t": [f"normal week: {_low:.2f} to {_high:.2f} GiB"]})).mark_text(
            align="left", baseline="bottom", dx=4, dy=-2, fontSize=ch.FONT_SIZE_NOTE, color=_ink).encode(
            x=alt.value(0), y="y:Q", text="t:N")
        _growth = ch.apply_chart_theme((_band + _line + _band_label).properties(
            title="Space added per week (metric history at today's bytes per row)", width=520, height=220), dark=_dark)
        _out = mo.vstack([
            _space,
            mo.md("*Good:* data dominates and the empty space inside the tables and indexes stays under "
                  f"{dbh.SLACK_SHARE:.0%} of the total; a large orange bar means a rebuild is due."),
            _growth,
            mo.md(f"*Good:* a normal week falls in the shaded band (the middle 80 % of the last {dbh.GROWTH_WEEKS} "
                  f"complete weeks, median {_mid:.2f} GiB). A week far above it points at a new run kind "
                  "logging more history per step than before."),
            _free,
            mo.md("*Good:* the low-risk rebuild covers most of the gain; the medium-risk steps change what "
                  "is stored and wait for an accepted retention rule (section 6). Amounts are estimates."),
            mo.accordion({"The numbers behind the three charts": mo.vstack([
                mo.ui.table(_comp.drop("label"), selection=None, label="Space by component"),
                mo.ui.table(_weekly, selection=None, label="Weekly growth"),
                mo.ui.table(_opts.drop("label"), selection=None, label="Reduction options")])}),
        ])
    mo.vstack([
        mo.md("""
        ### 1 · Space: what takes it, how it grows, what could be freed

        Plain sizes, no schema needed. The first chart splits the database into what it holds;
        "empty space" is room inside the tables and indexes that deleted or moved rows left behind,
        which a rebuild returns to the disk.
        """),
        _out,
    ])
    return


@app.cell(hide_code=True)
def _(dbh, health, mo):
    _bytes, _rows = dbh.table_bytes(health), dbh.size_table(health)
    mo.vstack([
        mo.md("""
        #### Rows per table

        Space per table and rows per table and experiment. *Good:* the metrics history and
        parameters grow with the trials that are kept; a table growing faster than the runs it
        belongs to points at duplicates or rows left behind by deleted runs.
        """),
        mo.hstack([mo.ui.table(_bytes, selection=None, label="GiB per table"),
                   mo.ui.table(_rows, selection=None, label="Rows per table and experiment")],
                  justify="start", gap=2, align="start") if not _rows.is_empty() else mo.md("_Not staged._"),
    ])
    return


@app.cell(hide_code=True)
def _(dbh, health, mo):
    _runs, _detail = dbh.runs_table(health), dbh.runs_by_stage(health)
    mo.vstack([
        mo.md("""
        ### 2 · Runs by experiment, status and lifecycle

        *Good:* active runs are finished, failed runs are few and explained, and every
        soft-deleted run has its deletion time (the last column is zero).
        """),
        mo.ui.table(_runs, selection=None, label="Runs per experiment") if not _runs.is_empty() else mo.md("_Not staged._"),
        mo.accordion({"Active runs per stage and status": mo.ui.table(_detail, selection=None)}) if not _detail.is_empty()
        else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(dbh, health, mo):
    _gaps, _reader, _cov = dbh.completeness_table(health), dbh.reader_table(health), dbh.coverage_table(health)
    mo.vstack([
        mo.md("""
        ### 3 · Completeness

        Search runs missing a key the migration's required-key check expects, per experiment,
        stage and key; then the compute-cost cell runs against the fields their reader needs,
        and, for the other experiments outside the search, the keys some finished runs lack.
        *Good:* no open gaps (marked-unrecoverable rows only), every compute-cost cell
        complete, and keys missing from part of a non-search experiment explained by how that
        experiment logs (for example a key only some run kinds carry).
        """),
        mo.ui.table(_gaps, selection=None, label="Required-key gaps") if not _gaps.is_empty()
        else mo.callout(mo.md("No required-key gaps."), kind="success"),
        mo.ui.table(_reader, selection=None, label="compute_cost cell runs") if not _reader.is_empty() else mo.md(""),
        mo.accordion({"Keys carried by part of a non-search experiment": mo.ui.table(_cov, selection=None)})
        if not _cov.is_empty() else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(dbh, health, health_meta, mo):
    _prov, _mig = dbh.provenance_table(health), dbh.migration_table(health)
    mo.vstack([
        mo.md("""
        ### 4 · Provenance

        Values a correction wrote instead of the run that measured them carry a `__source`
        marker naming the step or file. *Good:* every derived value has one, and the sources
        are steps you recognise.
        """),
        mo.ui.table(_prov, selection=None, label="Values per marked key and source") if not _prov.is_empty()
        else mo.md("_No markers staged._"),
        mo.md(f"""
        ### 5 · Newest migration pass

        The steps of the last migration pass that changed rows, and how many stale parameter
        rows it deleted ({health_meta.get('log_pass_at') or 'no pass found'}{', dry run' if health_meta.get('dry_run') else ''}).
        The migration writes no structured report of a pass, so these come from its block in the
        shared model log: the lines from its last "Fetched:" line on. *Good:* recent, and only the
        steps you expected to act.
        """),
        mo.ui.table(_mig, selection=None, label="Steps with rows") if not _mig.is_empty() else mo.md("_No pass in the log._"),
    ])
    return


@app.cell(hide_code=True)
def _(dbh, mo):
    # Mirrors the rules page of the database-health analysis of 18 Nov 2026; every
    # threshold is a recommendation until the user accepts it.
    mo.md(f"""
    ### 6 · Rules, expected values and routine (recommended, not yet accepted)

    **Healthy means**

    | Check | Healthy | Why |
    |---|---|---|
    | Required keys | no open gap | a missing key drops a trial from its comparison |
    | Reader keys | every compute-cost cell complete | the cost table pairs cells by these keys |
    | Newest migration pass | within {dbh.MIGRATION_DAYS} days, not a dry run | corrections reach new runs within a week |
    | Planner statistics | every table within {dbh.STALE_STATS:.0%} of its real row count | stale counts make the database pick slow plans |
    | Reclaimable space | under {dbh.SLACK_SHARE:.0%} of the database | above it, a rebuild is cheaper than the disk it holds |
    | Weekly growth | inside the shaded band of section 1 | a week far above it means a run logs more per step than before |
    | Soft-deleted runs | (no colour yet) every one has a deletion time; none older than 30 days after the thesis is handed in | so the purge can work by age |

    **Retention.** Soft-deleted runs: keep them until 30 days after submission, then remove those
    of the search experiments for good (they hold about 2 % of the rows). Per-batch training
    curves: keep 500 evenly spaced points per run and curve, plus the last point; keep everything
    else, every per-epoch loss and every final score, in full. The alternatives (remove now, keep
    for ever, thin to 100 points) and their sizes are in the analysis.

    **Never removed:** phase-four runs (`tf4`, `sh4`, `uh4`) and their seed replicates, anything a
    thesis table or figure reads, every `__source` provenance marker, and every run of the
    experiments outside the search (agent evaluation, the ticketing-system benchmark, raw-text
    re-scoring, the two TF-IDF variant arms, compute cost).

    **Routine**

    | When | What | Who |
    |---|---|---|
    | weekly, and after each migration write pass | re-stage this snapshot and read the checks | the researcher |
    | weekly | `VACUUM (ANALYZE)` on runs, params, tags, metrics, latest_metrics (no lock, no data change) | the researcher, from psql |
    | when reclaimable space is amber | fresh dump, verify it, `REINDEX TABLE CONCURRENTLY metrics`, then `VACUUM (ANALYZE)` | the researcher |
    | once a retention rule is accepted | the cleanup as a scoped migration step: dry run, backup, write run, verify, vacuum | written as a migration step, run by the researcher |

    **Expected size:** about 22 GiB today, of which about a third is empty space a rebuild would
    return (about 14 GiB after it); a search trial adds from about 10 kB (TF-IDF) to 7 to 25 MB (a
    phase-three transformer trial with per-batch curves), and a normal week falls in the band of
    section 1.
    """)
    return


if __name__ == "__main__":
    app.run()
