# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair==6.2.2",
#     "marimo>=0.24.0",
#     "numpy==2.5.3",
#     "polars==1.44.2",
#     "psycopg2-binary; sys_platform != 'emscripten'",
#     "pyarrow",
#     "scikit-learn==1.9.0",
# ]
# ///
#
# Dependency ledger (module-level import closure, AST-checked by
# tests/eda/test_wasm_import_closure.py against the torch/transformers/mlflow/psycopg/
# sqlalchemy/spacy/pymc blocklist): third-party altair, marimo, numpy, polars (torch/joblib/psycopg2
# and src.tracking.trial_frames / src.evaluation.model_peak_vram only inside the native branch); first-party
# src/tracking/{latency_bench,model_footprint,mlflow_db,mlflow_logging},
# src/schema/{checkpoint_layout,mlflow_naming,corpus}, src/config/{etl,model},
# src/schema/display_names, utils/{paths,logging_setup}, eda/_cost_report_readings.py,
# eda/_cost_report_charts.py, eda/_chart_forms.py, eda/_chart_helpers.py.

# torch is deliberately NOT a script dependency above (unlike psycopg2-binary's
# `sys_platform != 'emscripten'` marker): Pyodide has no torch wheel at all, not
# even a marker-excludable one, and a WASM export's browser-side package loader
# was confirmed (2026-09-27) to try installing every dependency in this header
# regardless of its marker, crashing page load with "Can't find a pure Python 3
# wheel for 'torch'" before any cell even runs. The offline-latency cell below
# imports torch lazily, only inside its run_button-gated native branch, relying
# on the ambient interpreter or `marimo edit`'s own environment)
# already having it installed as a normal project dependency -- exactly how
# `python eda/cost_report.py` (plain script mode) already runs it today.

"""eda/cost_report.py: SQ4 (training cost / inference latency / deployment
footprint) read-only reporting notebook for the cost and deployment metrics.

Never trains or promotes anything: every cell either reads MLflow (training
cost, peak VRAM once L1 lands) or measures an already-materialised model file
on disk (latency, parameter count, artefact size). A missing measure (no
checkpoint on disk yet, or a pre-L1 trial with no peak_vram_mb logged) prints
`<MISSING DATA>` rather than raising: this notebook's whole point is to show
which SQ4 numbers exist today and which don't.
"""

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full", app_title="ITSM Cost & Deployment Metrics")


@app.cell
def _():
    import sys
    import warnings as _warnings
    # sklearn warnings carry the exporting machine's site-packages path; an --execute
    # bake would freeze that text into the published HTML's console output.
    _warnings.filterwarnings("ignore", module="sklearn")
    from pathlib import Path

    import _chart_helpers as ch
    import _cost_report_charts as charts
    import _cost_report_readings as readings
    import marimo as mo
    import polars as pl

    from src.schema.mlflow_naming import (
        STAGES_INDEPENDENT,
        STAGES_SHARED,
        STAGES_TFIDF,
        arch_of_stage,
    )
    from src.tracking.mlflow_db import db_target_banner, get_pg_connection
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
    from src.tracking import model_footprint
    from src.config.model import ALL_CORPORA
    from src.schema.display_names import MISSING
    from utils import paths

    ALL_STAGES = list(STAGES_TFIDF) + list(STAGES_SHARED) + list(STAGES_INDEPENDENT)

    def read_precomputed(name: str) -> pl.DataFrame:
        """A frame scripts/precompute_hpo_cache.py staged for the browser under
        public/precomputed/cost_report/production/, or an empty frame when it is absent.
        The browser has no DB, no checkpoints/ and no torch, so it only shows these."""
        _path = mo.notebook_location() / "public" / "precomputed" / "cost_report" / "production" / name
        try:
            return pl.read_parquet(str(_path))
        except Exception:  # pylint: disable=broad-exception-caught
            return pl.DataFrame()

    return (
        ALL_CORPORA,
        ALL_STAGES,
        EXPERIMENT_BY_FAMILY,
        MISSING,
        Path,
        arch_of_stage,
        ch,
        charts,
        db_target_banner,
        get_pg_connection,
        mo,
        model_footprint,
        paths,
        pl,
        read_precomputed,
        readings,
        sys,
    )


@app.cell
def _(read_precomputed, sys):
    # One switch for every cell, as the HPO advisors default to their staged snapshot: whenever
    # scripts/precompute_hpo_cache.py's cost_report stage is staged (always in the browser, and so
    # also at --execute bake time) every cell reads it, and the live DB, checkpoints/ and the
    # latency button are used only when nothing is staged. A bake that took the live branches
    # froze the DB banner, absolute checkpoint paths and warning text with the exporting
    # machine's paths into the published page, and loaded every trial live.
    use_snapshot = sys.platform == "emscripten" or not read_precomputed("trials_wide.parquet").is_empty()
    return (use_snapshot,)


@app.cell
def _(ch, db_target_banner, mo, use_snapshot):
    _banner = "(precomputed snapshot — no live DB)" if use_snapshot else db_target_banner()
    dark_mode = ch.theme_switch(mo)
    mo.vstack([mo.md(f"# Cost & deployment metrics (SQ4)\n\n{_banner}"), dark_mode])
    return (dark_mode,)


@app.cell
def _(ALL_STAGES, EXPERIMENT_BY_FAMILY, arch_of_stage, get_pg_connection, mo, pl, read_precomputed, use_snapshot):
    # Training cost - one row per (experiment, stage, corpus, source_name) from
    # elapsed_seconds (every family logs it) and peak_vram_mb/peak_vram_reserved_mb
    # (the peak-VRAM logging; absent on any trial logged before it shipped, or on a
    # CPU-only trial, e.g. TF-IDF).
    #
    # The snapshot is the to_wide() frame, sliced to the columns the cost cells use, that the
    # cost_report stage builds from the trimmed mirror: the live loader returns every metric of
    # every run, which over ~130k TF-IDF trials runs out of memory. Without a staged frame a
    # native run queries every stage and experiment directly.
    trials_wide = read_precomputed("trials_wide.parquet") if use_snapshot else pl.DataFrame()
    if not use_snapshot:
        from src.tracking.trial_frames import load_trial_pair_raw, to_wide

        try:
            _frames = load_trial_pair_raw(
                get_pg_connection, sorted(set(EXPERIMENT_BY_FAMILY.values())), {"stage": ALL_STAGES}
            )
            trials_wide = to_wide(_frames) if not _frames.runs.is_empty() else pl.DataFrame()
        except Exception as _exc:  # pylint: disable=broad-exception-caught
            mo.output.append(mo.md(f"*(training-cost query failed: {_exc!r} — showing no rows)*"))
            trials_wide = pl.DataFrame()

    if not trials_wide.is_empty():
        trials_wide = trials_wide.with_columns(
            pl.col("stage").map_elements(arch_of_stage, return_dtype=pl.Utf8).alias("arch")
        )
    return (trials_wide,)


@app.cell
def _(MISSING, mo, pl, readings, trials_wide):
    # GPU-hours per experiment x stage x corpus, plus median/IQR seconds per
    # trial, grouped by source_name (mlflow.source.name - Colab vs. the home box;
    # there is no separate "worker" tag, see the plan's verified-anchors note).
    if trials_wide.is_empty() or "elapsed_seconds" not in trials_wide.columns:
        cost_table = pl.DataFrame()
        mo.output.append(mo.md(f"### Training cost\n\n{MISSING}: no trial rows with elapsed_seconds."))
    else:
        _group_cols = ["model_family", "arch", "stage", "corpus", "source_name"]
        cost_table = (
            trials_wide.filter(pl.col("elapsed_seconds").is_not_null())
            .group_by(_group_cols)
            .agg(
                pl.col("elapsed_seconds").sum().alias("total_seconds"),
                pl.col("elapsed_seconds").median().alias("median_seconds"),
                (pl.col("elapsed_seconds").quantile(0.75) - pl.col("elapsed_seconds").quantile(0.25)).alias(
                    "iqr_seconds"
                ),
                pl.len().alias("n_trials"),
            )
            .with_columns((pl.col("total_seconds") / 3600.0).alias("gpu_hours"))
            .sort("gpu_hours", descending=True)
        )
        mo.output.append(
            mo.vstack(
                [
                    mo.md("### Training cost: GPU-hours by experiment x stage x corpus"),
                    mo.md(readings.training_cost_reading(cost_table)),
                    cost_table,
                ]
            )
        )
    return (cost_table,)


@app.cell
def _(charts, cost_table, dark_mode):
    # GPU-hours per phase and family, one panel per corpus, bars from zero in the family colour.
    charts.training_cost_chart(cost_table, dark=dark_mode.value)
    return


@app.cell
def _(MISSING, get_pg_connection, mo, pl, read_precomputed, readings, trials_wide, use_snapshot):
    # Peak VRAM of each family's carried recipe (src/evaluation/model_peak_vram.py): the recipe cell
    # of sh3 (shared) / uh1 (specialists) as the GPU-hour investment report reads it, with the device,
    # batch size, sequence length and precision it ran on. This, not a sweep's max, is what the
    # summary reports. The sweep envelope (max over every trial) is shown below it for context only:
    # it is whichever probe arm was most expensive. Absent before L1 (2026-09-28) and on CPU-only
    # trials (TF-IDF).
    if use_snapshot:
        vram_table = read_precomputed("vram_recipe.parquet")
    else:
        from src.evaluation.model_peak_vram import recipe_peak_vram

        try:
            vram_table = recipe_peak_vram(get_pg_connection)
        except Exception as _exc:  # pylint: disable=broad-exception-caught
            mo.output.append(mo.md(f"*(recipe peak-VRAM query failed: {_exc!r} — showing no rows)*"))
            vram_table = pl.DataFrame()
    if vram_table.is_empty():
        mo.output.append(mo.md(f"### Peak VRAM (carried recipe)\n\n{MISSING}: no sh3/uh1 trials found."))
    else:
        mo.output.append(
            mo.vstack(
                [
                    mo.md(
                        "### Peak VRAM of the carried recipe (sh3 shared, uh1 specialists)\n\n"
                        "`status` NO_VRAM = the recipe's trials predate the metric; NOT_RUN = no "
                        "scheduler-on trials; AMBIGUOUS = the most-replicated cells differ in depth (an "
                        "LR-only tie shares one footprint and stays OK, `recipe` lists each cell). "
                        f"All but OK show as {MISSING} in the summary."
                    ),
                    mo.md(readings.peak_vram_reading(vram_table)),
                    vram_table.sort(["corpus", "model_family", "stage"]),
                ]
            )
        )
    if not trials_wide.is_empty() and "peak_vram_mb" in trials_wide.columns:
        _envelope = (
            trials_wide.filter(pl.col("peak_vram_mb").is_not_null())
            .group_by(["model_family", "arch", "stage", "corpus"])
            .agg(
                pl.col("peak_vram_mb").max().alias("peak_vram_mb"),
                pl.col("peak_vram_reserved_mb").max().alias("peak_vram_reserved_mb"),
                pl.len().alias("n_trials"),
            )
            .sort("peak_vram_mb", descending=True)
        )
        mo.output.append(
            mo.vstack([mo.md("#### Sweep envelope: max over every trial (context, not a model figure)"), _envelope])
        )
    return (vram_table,)


@app.cell
def _(charts, dark_mode, vram_table):
    # The carried recipe's peak per family and design, with the batch size and device it ran on.
    charts.peak_vram_chart(vram_table, dark=dark_mode.value)
    return


@app.cell
def _(ALL_CORPORA, read_precomputed, use_snapshot):
    # Discover materialised models on disk - the latency/footprint cells only
    # ever measure what's actually present, never train or download anything.
    # Shared with the `python -m src.tracking.latency_bench` CLI, so the stored
    # docs/results/latency/ numbers cover the same model set as this notebook.
    # latency_bench has no top-level torch import (see its docstring).
    # The snapshot lists the models the precompute found (paths relative to the repo; the
    # browser has no checkpoints/ at all).
    if use_snapshot:
        _fp = read_precomputed("footprint.parquet")
        _keys = [c for c in ("corpus", "arch", "family", "head", "path") if c in _fp.columns]
        discovered_models = _fp.select(_keys).to_dicts() if _keys else []
    else:
        from src.tracking.latency_bench import discover_models

        discovered_models = discover_models(ALL_CORPORA)
    return (discovered_models,)


@app.cell
def _(MISSING, discovered_models, mo, use_snapshot):
    if not discovered_models:
        mo.output.append(
            mo.md(
                f"### Materialised models\n\n{MISSING}: no checkpoint/pkl found under checkpoints/ — "
                "the latency and footprint cells below have nothing to measure."
            )
        )
    else:
        mo.output.append(
            mo.vstack(
                [
                    mo.md(f"### Materialised models found: {len(discovered_models)}"),
                    mo.ui.table([{k: str(v) for k, v in m.items()} for m in discovered_models]),
                ]
            )
        )
    run_latency = mo.ui.run_button(label="Measure offline latency (loads every discovered model)")
    if not use_snapshot:
        mo.output.append(run_latency)
    return (run_latency,)


@app.cell
def _(discovered_models, mo, model_footprint, read_precomputed, readings, use_snapshot):
    # Footprint (parameter count + on-disk size) - cheap, always computed for
    # every discovered model, no run_button gate (unlike latency below, this
    # never loads the model onto a device or runs inference). Transformer
    # parameter counts come from the latency cell, or from L3's logged
    # param_count in the summary. The snapshot shows the precomputed rows.
    if use_snapshot:
        footprint_rows = read_precomputed("footprint.parquet").to_dicts()
    else:
        footprint_rows = [model_footprint.footprint_row(m) for m in discovered_models]
    if footprint_rows:
        mo.output.append(
            mo.vstack(
                [
                    mo.md("### Footprint (artefact size; parameter count for TF-IDF)"),
                    mo.md(readings.footprint_reading(footprint_rows)),
                    mo.ui.table(
                        [
                            {
                                "corpus": r["corpus"],
                                "arch": r["arch"],
                                "family": r["family"],
                                "artefact_mb": round(r["artefact_bytes"] / 2**20, 2),
                                "param_count": r.get("param_count"),
                            }
                            for r in footprint_rows
                        ]
                    ),
                ]
            )
        )
    return (footprint_rows,)


@app.cell
def _(charts, dark_mode, footprint_rows):
    charts.footprint_chart(footprint_rows, dark=dark_mode.value)
    return


@app.cell
def _(MISSING, discovered_models, mo, read_precomputed, readings, run_latency, use_snapshot):
    # Offline latency - gated by run_button (loads every discovered model onto
    # CPU, and GPU if available; not something to pay on every reactive
    # re-execution). Delegates the actual torch-touching work to
    # src.tracking.latency_bench (batch sizes 1/32, 20-call warmup,
    # torch.cuda.synchronize() before each GPU reading - plan Part 1 step 3):
    # this notebook file must never itself spell `import torch`, or marimo's
    # WASM export statically detects it and tries (and fails) to micropip-
    # install it in the browser at page load, before any cell - including this
    # button-gated one - has even run. See latency_bench.py's own docstring.
    latency_rows: list[dict] = []
    if use_snapshot:
        # The last stored `python -m src.tracking.latency_bench` run, staged by the precompute.
        latency_rows = read_precomputed("latency.parquet").to_dicts()
        mo.output.append(
            mo.vstack(
                [
                    mo.md("### Offline latency (stored measurement, p50/p95 ms)"),
                    mo.md(readings.latency_reading(latency_rows)),
                    mo.ui.table(latency_rows),
                ]
            )
            if latency_rows
            else mo.md(f"### Offline latency\n\n{MISSING}: no stored latency measurement.")
        )
    elif not discovered_models:
        mo.output.append(mo.md(f"### Offline latency\n\n{MISSING}: nothing discovered to measure."))
    elif not run_latency.value:
        mo.output.append(mo.md("### Offline latency\n\nClick the button above to measure — not run automatically."))
    else:
        from src.tracking import latency_bench

        latency_rows = latency_bench.measure_all(discovered_models)
        mo.output.append(
            mo.vstack(
                [
                    mo.md("### Offline latency (p50/p95 ms, throughput examples/s)"),
                    mo.md(readings.latency_reading(latency_rows)),
                    mo.ui.table(latency_rows),
                ]
            )
        )
    return (latency_rows,)


@app.cell
def _(charts, dark_mode, latency_rows):
    charts.latency_chart(latency_rows, dark=dark_mode.value)
    return


@app.cell
def _(
    MISSING,
    Path,
    cost_table,
    footprint_rows,
    latency_rows,
    mo,
    pl,
    readings,
    trials_wide,
    use_snapshot,
    vram_table,
):
    # Summary table: one row per (corpus, arch, family), so shared and independent
    # runs of one family stay separate. TF-IDF sums its per-head pipelines (serving
    # loads and runs every head). Values stay numeric (null when absent) and only
    # become <MISSING DATA> strings for display/export - a column mixing floats and
    # placeholder strings can't be built into a frame. Exported to
    # docs/results/cost_summary.csv (Part 1 step 5) on a live native run only: the browser
    # has no writable docs/ folder, and a run on the snapshot (an export's bake included)
    # must not overwrite the live figures.
    _num_cols = {
        "gpu_hours": pl.Float64,
        "peak_vram_mb": pl.Float64,
        "p50_latency_cpu_bs1_ms": pl.Float64,
        "p50_latency_gpu_bs1_ms": pl.Float64,
        "parameters_m": pl.Float64,
        "artefact_mb": pl.Float64,
    }
    _by_key: dict[tuple, dict] = {}

    def _entry(corpus, arch, family):
        return _by_key.setdefault((corpus, arch, family), {"corpus": corpus, "arch": arch, "family": family})

    def _add(entry, col, value):
        entry[col] = (entry.get(col) or 0.0) + value

    for _row in cost_table.iter_rows(named=True):
        _add(_entry(_row["corpus"], _row["arch"], _row["model_family"]), "gpu_hours", _row["gpu_hours"])
    for _row in vram_table.iter_rows(named=True):
        # one recipe row per (corpus, arch, family): sh3 is the shared row, uh1 the independent one
        _e = _entry(_row["corpus"], _row["arch"], _row["model_family"])
        _e["peak_vram_mb"] = _row["peak_vram_mb"]
        _e["peak_vram_device"] = _row["device"]
    for _r in footprint_rows:
        _e = _entry(_r["corpus"], _r["arch"], _r["family"])
        _add(_e, "artefact_mb", _r["artefact_bytes"] / 2**20)
        if _r.get("param_count") is not None:
            _add(_e, "parameters_m", _r["param_count"] / 1e6)
    _latency_col = {"cpu": "p50_latency_cpu_bs1_ms", "cuda": "p50_latency_gpu_bs1_ms"}
    for _r in latency_rows:
        if "p50_ms_bs1" not in _r:
            continue
        _e = _entry(_r["corpus"], _r["arch"], _r["family"])
        _add(_e, _latency_col[_r["device"]], _r["p50_ms_bs1"])
        # transformer param counts come from here (the footprint cell can't count
        # them); counted once, on the CPU row, not per device
        if _r["arch"] != "tfidf" and _r["device"] == "cpu" and _r.get("param_count") is not None:
            _add(_e, "parameters_m", _r["param_count"] / 1e6)
    if not trials_wide.is_empty() and "param_count" in trials_wide.columns:
        # L3 fallback: param_count logged at sh4/uh4 promotion, for families whose
        # latency wasn't measured this session. TF-IDF's per-head pipelines are
        # counted from disk above instead.
        _l3 = (
            trials_wide.filter(pl.col("param_count").is_not_null() & (pl.col("arch") != "tfidf"))
            .group_by(["corpus", "arch", "model_family"])
            .agg(pl.col("param_count").max())
        )
        for _row in _l3.iter_rows(named=True):
            _e = _entry(_row["corpus"], _row["arch"], _row["model_family"])
            if _e.get("parameters_m") is None:
                _e["parameters_m"] = _row["param_count"] / 1e6

    _key_schema = {"corpus": pl.Utf8, "arch": pl.Utf8, "family": pl.Utf8}
    # the GPU the peak_vram_mb figure was measured on (value counts when the recipe ran on several)
    _text_cols = {"peak_vram_device": pl.Utf8}
    summary_table = pl.DataFrame(
        [{c: _e.get(c) for c in [*_key_schema, *_num_cols, *_text_cols]} for _e in _by_key.values()],
        schema={**_key_schema, **_num_cols, **_text_cols},
    ).sort(["corpus", "arch", "family"])
    _display = summary_table.with_columns(
        *(pl.col(c).round(3).cast(pl.Utf8).fill_null(MISSING) for c in _num_cols),
        *(pl.col(c).fill_null(MISSING) for c in _text_cols),
    )
    csv_path = None
    if not use_snapshot:
        out_dir = Path("docs") / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "cost_summary.csv"
        _display.write_csv(csv_path)
    _exported = f"\n\nExported to `{csv_path}`." if csv_path else ""

    mo.output.append(
        mo.vstack(
            [
                mo.md(f"### Summary — one row per (corpus, arch, family){_exported}"),
                mo.md(readings.summary_reading(summary_table, list(_num_cols))),
                mo.ui.table(_display) if _display.height else mo.md(f"{MISSING}: nothing to summarise yet."),
            ]
        )
    )
    return (csv_path, summary_table)


if __name__ == "__main__":
    app.run()
