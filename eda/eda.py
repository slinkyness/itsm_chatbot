# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo==0.24.1",
#     "polars==1.41.2",
#     "altair==6.2.1",
#     "datasketch==1.10.0",
#     "pyarrow",
# ]
# [tool.marimo.runtime]
# output_max_bytes = 15_000_000
# ///
#
# WASM EXPORT STATUS (2026-09-14): DONE via a sibling-file rewrite, superseding
# the 2026-09-10 note below (kept for its still-true operational findings).
# marimo shipped a fix (PR #10071, marimo-team/marimo, merged 2026-07-15,
# first in 0.23.15-dev17) for exactly the "no mechanism to bundle extra local
# files" gap this note originally described -- confirmed directly against
# marimo 0.24.1 (this file's pin, above): a same-directory sibling .py file
# now bundles as a real `public/wheels/*.whl`, installed via micropip, and
# imports/executes correctly in a real browser. The 2026-09-10 sibling-file
# test below predates the fix (ran under a stale exact `marimo==0.23.9` pin);
# it wasn't wrong, just outdated.
#
# Helpers live in a same-directory sibling, eda/_eda_helpers.py (imported as `hu`),
# which marimo bundles as one small wheel. It draws every chart with the shared forms of
# eda/_chart_forms.py, re-exports the shared primitives of eda/_chart_helpers.py and takes
# its corpus constants from src/config/etl.py, so
# nothing it holds is a hand-synced copy of code elsewhere.
# `eda/_eda_spacy_stopwords.py` and `eda/_eda_precomputed_tok_stats.py` are frozen
# plain data (no logic) generated offline, since transformers/spacy cannot run in the
# browser build.
#
# Dependency ledger (module-level import closure, AST-checked by
# tests/eda/test_wasm_import_closure.py against the torch/transformers/mlflow/psycopg/
# sqlalchemy/spacy/pymc blocklist): third-party altair, marimo, polars (datasketch
# imported lazily in the near-duplicate cell); first-party eda/_eda_helpers.py,
# eda/_chart_forms.py, eda/_chart_helpers.py, eda/_eda_precomputed_tok_stats.py, eda/_eda_spacy_stopwords.py,
# src/config/etl.py, src/schema/corpus.py.
#
# Still true, unaffected by the fix above:
# `transformers`/`spacy` still can't be declared as dependencies at all
# (marimo's WASM bootstrap installs every declared dependency unconditionally
# before any cell runs, ignoring `sys_platform` markers) -- already worked
# around by freezing their output to plain data ahead of time (the two
# sibling data files above). `datasketch` is fine as-is (pure Python,
# installs via Pyodide's micropip PyPI fallback). Any local file this
# notebook reads (none currently, but if that changes) needs
# `mo.notebook_location() / "public" / ...` -- NOT `Path(__file__)` -- and
# every filesystem-only Path method needs a URL-safe replacement, per
# data_statistics.py's already-proven pattern, because `mo.notebook_location()`
# returns a bare `pathlib.PurePosixPath` in WASM, not a real filesystem `Path`.
# Its `[tool.marimo.runtime]` lines are live marimo configuration, not commented-out
# code: `output_max_bytes` raises marimo's per-cell output size limit for this notebook.
# The PEP 723 block above must stay in place -- removing it is a regression,
# not a step toward anything: declaring marimo/altair/datasketch in the
# PROJECT's pyproject.toml instead has no effect on the sandboxed export,
# confirmed directly (`uv run --isolated --no-project --with-requirements
# <tmp file>` never reads it).
#
# NOTE for whoever next runs `marimo export` on this file: marimo rewrites
# this script-metadata block in place on every export run (pins versions,
# adds [tool.marimo.export] lock_kind, and - confirmed the hard way - will
# happily replace it with a minimal auto-generated block if an export is
# ever run after this block has been removed). Diff this header after
# every export before committing.

import marimo

__generated_with = "0.24.1"
app = marimo.App(width="full", app_title="Corpora EDA", sql_output="native")


@app.cell
def _():
    import functools
    import os
    import re
    import sys
    from collections import Counter
    from pathlib import Path

    import _eda_helpers as hu
    import marimo as mo
    import polars as pl
    from _eda_helpers import HIERARCHICAL_CONCATENATION
    from _eda_precomputed_tok_stats import OOV_STATS, TOK_COUNTS
    from _eda_spacy_stopwords import SPACY_STOPWORDS

    hu.register_altair_theme()

    # This notebook never reads .value from any mo.ui.altair_chart(...) wrapper (confirmed
    # by grep -- no downstream cell consumes a chart selection), but the wrapper's
    # auto-injected chart_selection/legend_selection (both default True) triggers Vega-Lite
    # "Cannot project a selection on encoding channel ... which has no field" warnings against
    # every layered chart this notebook builds (each _chart_forms.py panel is a main mark
    # with text or tick layers on top), and for at least one such layered shape compiles into a spec the
    # bundled vega-lite JS renderer rejects outright with "Unrecognized signal name: if"
    # (confirmed via a real browser run against this file). Patched once, here, rather than
    # passing chart_selection=False/legend_selection=False at each of this notebook's ~25
    # mo.ui.altair_chart(...) call sites individually.
    mo.ui.altair_chart = functools.partial(mo.ui.altair_chart, chart_selection=False, legend_selection=False)

    return (
        Counter,
        HIERARCHICAL_CONCATENATION,
        OOV_STATS,
        SPACY_STOPWORDS,
        TOK_COUNTS,
        hu,
        mo,
        os,
        pl,
        re,
        sys,
    )


@app.cell
def _(hu):
    """
    Shared colour palette: one source of truth for every chart in the notebook.
    Sourced from eda/_chart_helpers.py's colour-blind-safe Okabe-Ito palette (identity
    colours: which dimension/model/length metric) and status triad (ok/warn/danger:
    is this value acceptable) instead of this file's own ad hoc hex table, from
    the declutter pass that rewrote this notebook. Hues are reused across
    constants that never appear in the same chart (e.g. C_LANGUAGE and C_MBERT both
    pull the palette's blue): colour identity only needs to hold within one figure.
    """
    C_LANGUAGE = hu.CATEGORICAL[4]  # blue - language dimension bars
    C_LABEL = hu.CATEGORICAL[2]  # bluish green - label dimension bars
    # Same hue as C_LABEL, lightened - a sub-breakdown of the label dimension, not an
    # unrelated category, so it reads as "label, drilled down" rather than a fifth colour.
    C_LABEL_L2 = "#{:02x}{:02x}{:02x}".format(
        *(int((c * 0.45 + 0.55) * 255) for c in hu.hex_to_rgb01(C_LABEL))
    )
    C_TYPE = hu.CATEGORICAL[0]  # orange - type dimension bars
    C_PRIORITY = hu.CATEGORICAL[6]  # reddish purple - priority dimension bars
    C_TEXT_LEN = hu.CATEGORICAL[1]  # sky blue - text length histograms
    C_COVERAGE = hu.CATEGORICAL[3]  # yellow - subject/body ratio distribution
    C_SUBJ_LEN = hu.CATEGORICAL[5]  # vermillion - subject length
    C_BODY_LEN = hu.CATEGORICAL[0]  # orange - body length
    C_STOPWORD = hu.STATUS_COLORS["danger"]  # stopwords
    C_OK = hu.STATUS_COLORS["ok"]  # neutral default bars (branching); feasibility bars take
    # the status triad of the light or dark palette directly (hu.feasibility_chart)
    C_CONTENT = hu.CATEGORICAL[2]  # bluish green - content words
    from src.schema.display_names import FAMILY_COLOURS as _FAMILY_COLOURS

    C_MBERT = _FAMILY_COLOURS["mbert"]  # the family colours of every notebook
    C_XLMR = _FAMILY_COLOURS["xlmr"]
    C_BYT5 = _FAMILY_COLOURS["byt5"]
    C_NEAR_DUP = hu.CATEGORICAL[6]  # reddish purple - near-duplicate Jaccard
    return (
        C_BODY_LEN,
        C_BYT5,
        C_CONTENT,
        C_COVERAGE,
        C_LABEL,
        C_LABEL_L2,
        C_LANGUAGE,
        C_MBERT,
        C_NEAR_DUP,
        C_OK,
        C_PRIORITY,
        C_STOPWORD,
        C_SUBJ_LEN,
        C_TEXT_LEN,
        C_TYPE,
        C_XLMR,
    )


@app.cell
def _(mo):
    # NORMALIZED_DATA follows data_statistics.py's proven pattern: built from
    # mo.notebook_location(), so it resolves to eda/ locally and to the page's own URL in a
    # WASM export, where nothing outside eda/public/ is ever bundled. The text widgets hold
    # only a FILE NAME, joined onto NORMALIZED_DATA in the load cell: a widget's default
    # value is baked into the exported HTML, so a full default path would publish the
    # exporting machine's directory layout. Typing an absolute path still repoints a
    # dataset locally, because joining an absolute path onto NORMALIZED_DATA yields it as is.
    NORMALIZED_DATA = mo.notebook_location() / "public" / "data" / "normalized"
    multi_lang_path = mo.ui.text(value="multi_lang.csv",
                                 label="Multi-Language CSV",
                                 full_width=True)
    german_simple_path = mo.ui.text(value="dataset-tickets-german_normalized.csv",
                                    label="German simple CSV",
                                    full_width=True)
    german_complex_path = mo.ui.text(value="dataset-tickets-german_normalized_50_5_2.csv",
                                     label="German complex CSV",
                                     full_width=True)
    cs_path = mo.ui.text(value="customer_support_tickets.csv",
                         label="Customer Support CSV",
                         full_width=True)
    # Linux ships as parquet (23 MB, same rows and schema) rather than the 110 MB CSV, so the
    # exported page downloads a fifth of the bytes. The read cell picks the reader by suffix.
    linux_path = mo.ui.text(value="linux_bugs.parquet",
                            label="Linux Bugs (parquet)",
                            full_width=True)
    dataset_selector = mo.ui.multiselect(
        options={
            "Multi-Language": "multi_lang",
            "German simple": "german_simple",
            "German complex": "german_complex",
            "Customer Support": "customer_support",
            "Linux": "linux"
        },
        value=["Multi-Language", "Linux"],
        label="Active datasets",
    )
    mo.vstack([
        mo.md("### Dataset Paths"),
        mo.md("File names inside `public/data/normalized/` (or an absolute local path)."),
        multi_lang_path, german_simple_path, german_complex_path, cs_path, linux_path,
        mo.md("### Select Datasets to Load"),
        dataset_selector,
    ])
    return (
        NORMALIZED_DATA,
        cs_path,
        dataset_selector,
        german_complex_path,
        german_simple_path,
        linux_path,
        multi_lang_path,
    )


@app.cell
def _(
    NORMALIZED_DATA,
    cs_path,
    dataset_selector,
    german_complex_path,
    german_simple_path,
    linux_path,
    mo,
    multi_lang_path,
    pl,
):
    _path_map = {
        "multi_lang": str(NORMALIZED_DATA / multi_lang_path.value),
        "german_simple": str(NORMALIZED_DATA / german_simple_path.value),
        "german_complex": str(NORMALIZED_DATA / german_complex_path.value),
        "customer_support": str(NORMALIZED_DATA / cs_path.value),
        "linux": str(NORMALIZED_DATA / linux_path.value),
    }
    dfs: dict[str, pl.DataFrame] = {}
    _errors: list[str] = []
    for _key in dataset_selector.value:
        try:
            if _path_map[_key].endswith("csv"):
                dfs[_key] = pl.read_csv(_path_map[_key], infer_schema_length=1000)
            if _path_map[_key].endswith("parquet"):
                dfs[_key] = pl.read_parquet(_path_map[_key])
        except Exception as _e:  # pylint: disable=broad-exception-caught  (listed in the callout below)
            _errors.append(f"`{_key}` — {_path_map[_key]}: {_e}")
    if _errors:
        mo.stop(
            True,
            mo.callout(
                mo.md("**Failed to load:**\n" + "\n".join(f"- {e}" for e in _errors)),
                kind="danger",
            ),
        )
    _summary = "\n".join(
        f"- **{k}**: `{df.shape[0]:,} rows × {df.shape[1]} cols`"
        for k, df in dfs.items()
    )
    mo.callout(mo.md(f"**Loaded {len(dfs)} dataset(s)**\n{_summary}"), kind="success")
    return (dfs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Visual Selection
    """)
    return


@app.cell
def _(dfs: "dict[str, pl.DataFrame]", hu, mo):
    # No active-dataset picker: every currently-loaded corpus is analyzed and shown via
    # mo.ui.tabs at each section's outermost level, so switching between corpora is a display
    # toggle, not a recompute. `dfs` (whatever `dataset_selector` above currently has loaded) is
    # the corpus universe every downstream cell now loops over.
    raw_text_col = mo.ui.text(value="raw_text", label="Text column")
    label_col = mo.ui.text(value="label", label="Label column")
    type_col = mo.ui.text(value="type", label="Type column")
    priority_col = mo.ui.text(value="priority", label="Priority column")
    language_col = mo.ui.text(value="language", label="Language column")
    analysis_sample_size = mo.ui.slider(
        start=500, stop=53_000, step=500, value=3_000,
        label="Max rows to sample", show_value=True,
    )
    sample_full = mo.ui.checkbox(value=False, label="Use full dataset (disable sampling)")
    test_frac = mo.ui.slider(
        start=0.05, stop=0.4, step=0.05, value=0.2,
        label="Test fraction (held-out evaluation set)", show_value=True,
    )
    cv_folds = mo.ui.slider(
        start=2, stop=10, step=1, value=5,
        label="CV folds on train+val remainder", show_value=True,
    )
    dark_mode = hu.theme_switch(mo)
    mo.vstack([
        mo.md("### Global Controls"),
        dark_mode,
        mo.md("**Column mapping**"),
        mo.hstack([raw_text_col, label_col, type_col, priority_col, language_col]),
        mo.md("**Sampling**"),
        mo.hstack([analysis_sample_size, sample_full]),
        mo.md("**Split feasibility**"),
        mo.hstack([test_frac, cv_folds]),
    ])
    return (
        analysis_sample_size,
        cv_folds,
        dark_mode,
        label_col,
        language_col,
        priority_col,
        raw_text_col,
        sample_full,
        test_frac,
        type_col,
    )


@app.cell
def _(
    HIERARCHICAL_CONCATENATION,
    analysis_sample_size,
    dfs: "dict[str, pl.DataFrame]",
    hu,
    label_col,
    language_col,
    mo,
    pl,
    priority_col,
    raw_text_col,
    sample_full,
    type_col,
):
    if not dfs:
        mo.stop(True, mo.callout(mo.md("No dataset selected."), kind="warn"))

    COL_RAW = raw_text_col.value
    COL_LBL = label_col.value
    COL_TYPE = type_col.value
    COL_PRIO = priority_col.value
    COL_LANG = language_col.value

    # One entry per currently-loaded corpus (from dfs, not a single active_dataset picker) - every
    # downstream section loops over these dicts and wraps its final output in mo.ui.tabs keyed by
    # corpus, instead of a single `enriched` gated by a picker that forced a recompute on switch.
    enriched_by_corpus: dict = {}
    hier_by_corpus: dict = {}
    multilabel_by_corpus: dict = {}
    has_lang_by_corpus: dict = {}
    has_subj_by_corpus: dict = {}
    has_body_by_corpus: dict = {}

    for _name in sorted(dfs.keys()):
        _df = dfs[_name]
        _cols = set(_df.columns)

        _hier = _name == "linux"
        _multilabel = _name == "multi_lang"
        _has_lang = (COL_LANG in _df.columns and _df[COL_LANG].drop_nulls().n_unique() > 1)
        _has_subj = "_subject" in _df.columns and _df["_subject"].null_count() < len(_df)
        _has_body = "_body" in _df.columns and _df["_body"].null_count() < len(_df)
        if COL_RAW in _cols:
            _df = hu.parse_ticket_columns(_df, COL_RAW)

        if _hier and COL_LBL in _cols:
            _concat_sep = HIERARCHICAL_CONCATENATION.decode()
            _split = (
                pl.col(COL_LBL).cast(pl.Utf8).fill_null(f"unknown{_concat_sep}unknown")
                .str.splitn(_concat_sep, 2)
            )
            _df = _df.with_columns(
                _split.struct.field("field_0").alias("_label_l1"),
                _split.struct.field("field_1").fill_null("unknown").alias("_label_l2"),
            )

        hier_by_corpus[_name] = _hier
        multilabel_by_corpus[_name] = _multilabel
        has_lang_by_corpus[_name] = _has_lang
        has_subj_by_corpus[_name] = _has_subj
        has_body_by_corpus[_name] = _has_body
        enriched_by_corpus[_name] = (
            _df if sample_full.value or len(_df) <= analysis_sample_size.value
            else _df.sample(analysis_sample_size.value, seed=42)
        )

    return (
        COL_LANG,
        COL_LBL,
        COL_PRIO,
        COL_TYPE,
        enriched_by_corpus,
        has_body_by_corpus,
        has_lang_by_corpus,
        has_subj_by_corpus,
        hier_by_corpus,
        multilabel_by_corpus,
    )


@app.cell
def _(COL_LANG, dark_mode, hu, mo):
    """Thin bindings over eda/_eda_helpers.py: marimo-dependent rendering and the
    language-column default, so call sites below stay short. Every chart is one of the shared
    forms of eda/_chart_forms.py, prints its values beside its marks, and follows the dark-mode
    switch above. The chart/statistics logic itself lives in that file."""

    has_data = hu.has_data

    def show(chart):
        """A chart for the page, or nothing when its helper had nothing to draw."""
        return mo.md("") if chart is None else mo.ui.altair_chart(chart)

    def feasibility_check(df, col, label, frac, folds):
        """Mirrors the pipeline's rank-based stratified split. Returns
        ({"items", "chart", "n_ok", "n_miss", "n_thin"}, n_ok, n_missing_test, n_thin_cv)."""
        if not has_data(df, col):
            return {"items": [], "chart": mo.md(""), "n_ok": 0, "n_miss": 0, "n_thin": 0}, 0, 0, 0

        _counts = hu.feasibility_counts(df, col, frac, folds)
        _missing = _counts.filter(_counts["_status"] == "absent from test")
        _thin = _counts.filter(_counts["_status"] == "thin for CV")
        _ok = _counts.filter(_counts["_status"] == "ok")

        _lines = [f"### {label} · test={frac:.0%} · CV={folds}",
                  f"✅ {len(_ok)} ok · ⚠️ {len(_thin)} thin · ⛔ {len(_missing)} missing test"]
        for _r in _missing.iter_rows(named=True):
            _lines.append(f"- ⛔ `{_r[col]}` n={_r['n']:,} test={_r['n_test']:,}")
        for _r in _thin.iter_rows(named=True):
            _lines.append(f"- ⚠️ `{_r[col]}` n={_r['n']:,} train={_r['n_trainval']:,}")

        _severity = "danger" if len(_missing) else "warn" if len(_thin) else "success"
        _callout = mo.hstack([mo.callout(mo.md("\n\n".join(_lines)), kind=_severity)], justify="center")

        _chart = mo.hstack([show(hu.feasibility_chart(_counts, col, label, dark_mode.value))], justify="center")

        return {"items": [_callout], "chart": _chart,
                "n_ok": len(_ok), "n_miss": len(_missing),
                "n_thin": len(_thin)}, len(_ok), len(_missing), len(_thin)

    def for_each_language(df, fn):
        return hu.for_each_language(df, COL_LANG, fn)

    return feasibility_check, for_each_language, has_data, show


@app.cell
def _(mo):
    mo.md("""
    # 2 · Corpus Profile
    """)
    return


@app.cell
def _(mo):
    """Section 2 controls."""
    min_ir_threshold = mo.ui.slider(start=0, stop=2000, step=10, value=100,
                                    label="Min samples threshold (imbalance warning)", show_value=True)
    _ALL_DIMS = [("language", "Language", "🌐"), ("label", "Label", "🏷️"),
                 ("type", "Type", "📂"), ("priority", "Priority", "🔴")]
    dim_selector = mo.ui.multiselect(
        options={f"{e} {l}": k for k, l, e in _ALL_DIMS},
        value=[f"{e} {l}" for k, l, e in _ALL_DIMS],
        label="Dimensions to display",
    )
    mo.hstack([min_ir_threshold, dim_selector])
    return dim_selector, min_ir_threshold


@app.cell
def _(
    COL_LANG,
    COL_LBL,
    COL_PRIO,
    COL_TYPE,
    C_LABEL,
    C_LABEL_L2,
    C_LANGUAGE,
    C_PRIORITY,
    C_TYPE,
    dark_mode,
    dim_selector,
    enriched_by_corpus,
    has_data,
    has_lang_by_corpus,
    hier_by_corpus,
    hu,
    min_ir_threshold,
    mo,
    show,
):
    """Label / language / type / priority distribution: one tab per loaded corpus. One chart per
    dimension: each class's share of tickets as a ranked bar with its count, a count below the
    min-samples threshold in vermillion, and the cumulative share beside it (blue up to the
    classes that reach hu.COVERAGE_TARGETS' first share of the tickets)."""
    _min_n = min_ir_threshold.value
    _selected = set(dim_selector.value)

    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _hier = hier_by_corpus[_corpus]
        _has_lang = has_lang_by_corpus[_corpus]

        _ALL_DIMS = [
            ("language", "Language", "🌐", COL_LANG, C_LANGUAGE),
            ("label", "Label", "🏷️", "_label_l1" if _hier else COL_LBL, C_LABEL),
            ("type", "Type", "📂", COL_TYPE, C_TYPE),
            ("priority", "Priority", "🔴", COL_PRIO, C_PRIORITY),
        ]
        _sections = []

        def _row(col, label, color, max_classes=40):
            return mo.hstack([show(hu.class_share_chart(_enriched, col, label, color, dark_mode.value,
                                                        min_n=_min_n, max_classes=max_classes))],
                             justify="center")

        for _key, _label, _emoji, _col, _color in _ALL_DIMS:
            if _key not in _selected:
                continue
            if _key == "language" and not _has_lang:
                _sections.append(mo.vstack([
                    mo.md(f"## {_emoji} {_label}"),
                    mo.md("_Single-language corpus — distribution chart omitted._"),
                ], gap="1rem"))
                continue
            if _key == "label" and _hier and has_data(_enriched, "_label_l2"):
                _rows = [
                    _row("_label_l1", "Label L1", _color),
                    _row("_label_l2", "Label L2", C_LABEL_L2, max_classes=30),
                ]
                if has_data(_enriched, COL_LBL):
                    _rows.append(mo.md("#### Flattened (raw label, pre-hierarchy-split)"))
                    _rows.append(_row(COL_LBL, "Label (flattened)", C_LABEL, max_classes=83))
            else:
                if not (has_data(_enriched, _col) if _col else False):
                    continue
                _rows = [_row(_col, _label, _color)]
            # The reading describes the section's first chart row (L1 on a hierarchical label).
            _read_col, _read_label = (
                ("_label_l1", "L1 label") if _key == "label" and _hier and has_data(_enriched, "_label_l2")
                else (_col, _label.lower())
            )
            _sections.append(mo.vstack([
                mo.md(f"## {_emoji} {_label}"),
                mo.md(hu.distribution_reading(_enriched, _read_col, _read_label)),
                *_rows,
            ], gap="1rem"))

        _corpus_tabs[_corpus] = (
            mo.vstack(_sections, gap="2rem") if _sections
            else mo.callout(mo.md("No dimensions selected."), kind="warn")
        )

    mo.ui.tabs(_corpus_tabs)
    return


@app.cell
def _(
    C_BODY_LEN,
    C_COVERAGE,
    C_SUBJ_LEN,
    C_TEXT_LEN,
    dark_mode,
    enriched_by_corpus,
    has_body_by_corpus,
    has_data,
    has_subj_by_corpus,
    hu,
    mo,
    show,
):
    """Character length distributions and subject/body structure: one tab per corpus."""
    # One shared set of 1-2-5 length bins for every length chart in both corpora: subjects are
    # tens of characters and bodies thousands, so per-chart bins made same-looking charts mean
    # very different lengths. The bins span the 1st/99th percentiles pooled over all of them;
    # the first and last bins hold everything below and above.
    _len_cols = ["_text_len", "_subject_len", "_body_len"]
    _pooled = [
        _enriched[_c].drop_nulls()
        for _enriched in enriched_by_corpus.values()
        for _c in _len_cols if has_data(_enriched, _c)
    ]
    _edges = hu.log_edges(
        min(float(_s.quantile(0.01)) for _s in _pooled), max(float(_s.quantile(0.99)) for _s in _pooled)
    ) if _pooled else [1.0, 2.0]
    _share_edges = hu.even_edges(0.0, 1.0, 10, decimals=1)

    def _len_hist(df, col, title, color):
        return show(hu.histogram_chart(df[col], _edges, title=title, x_title="Characters (bins shared by all length charts)",
                                       colour=color, dark=dark_mode.value, unit="chars"))

    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _has_subj = has_subj_by_corpus[_corpus]
        _has_body = has_body_by_corpus[_corpus]

        _row1, _row2 = [], []
        if has_data(_enriched, "_text_len"):
            _row1.append(_len_hist(_enriched, "_text_len", "Text length (chars)", C_TEXT_LEN))
        if _has_subj:
            _row1.append(show(hu.histogram_chart(
                _enriched["_subject_ratio"], _share_edges, title="Subject / body ratio",
                x_title="Subject share of ticket text", colour=C_COVERAGE, dark=dark_mode.value, over=False,
                decimals=1, stat_format=".2f")))
            _row2.append(_len_hist(_enriched, "_subject_len", "Subject length (chars)", C_SUBJ_LEN))
        if _has_body:
            _row2.append(_len_hist(_enriched, "_body_len", "Body length (chars)", C_BODY_LEN))

        _rows = [mo.hstack(r, gap="1rem") for r in [_row1, _row2] if r]
        _corpus_tabs[_corpus] = (
            mo.vstack([
                mo.md("## 📏 Text lengths & structure"),
                mo.md(hu.text_length_reading(_enriched)),
                *_rows,
            ], gap="1rem") if _rows else mo.md("")
        )

    mo.ui.tabs(_corpus_tabs)
    return


@app.cell
def _(
    COL_LANG,
    COL_LBL,
    COL_PRIO,
    COL_TYPE,
    enriched_by_corpus,
    has_data,
    has_lang_by_corpus,
    hier_by_corpus,
    mo,
):
    """Builds the per-corpus groupable-dimension lookup and the group-by dropdown picker
    for the subject/body ratio boxplots below. Split into its own cell because the dropdowns'
    `.value` is read downstream: marimo forbids reading a UI element's value in the same
    cell that constructed it.

    The dropdowns themselves are NOT created inside a per-corpus for-loop: marimo can't
    assign a UI element created inside a for-loop a stable per-iteration identity (each one
    collides on the same call site), which is what caused the render issue reported here,
    creating a fresh mo.ui.dropdown() per corpus this way produced a duplicate-element failure
    on interaction / rerender. mo.ui.dictionary is marimo's sanctioned fix for exactly this
    "dynamic number of UI elements" case: one composite element with a stable id, built in a
    single dict comprehension up front, then indexed by corpus downstream."""
    _groupable_by_corpus = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _hier = hier_by_corpus[_corpus]
        _has_lang = has_lang_by_corpus[_corpus]

        _candidates = [
            (COL_LANG, "Language"),
            ("_label_l1" if _hier else COL_LBL, "Label L1"),
            ("_label_l2" if _hier else None, "Label L2"),
            (COL_TYPE, "Type"),
            (COL_PRIO, "Priority"),
        ]
        _groupable = {
            lbl: col for col, lbl in _candidates
            if col and has_data(_enriched, col) and (col != COL_LANG or _has_lang)
        }
        _groupable_by_corpus[_corpus] = (_enriched, _groupable)

    group_by_dropdowns = mo.ui.dictionary({
        _corpus: mo.ui.dropdown(options=list(_groupable.keys()),
                                 value=list(_groupable.keys())[0] if _groupable else None,
                                 label="Group by")
        for _corpus, (_enriched, _groupable) in _groupable_by_corpus.items()
    })
    groupable_by_corpus = _groupable_by_corpus
    return group_by_dropdowns, groupable_by_corpus


@app.cell
def _(
    C_BODY_LEN,
    C_SUBJ_LEN,
    C_TEXT_LEN,
    dark_mode,
    group_by_dropdowns,
    groupable_by_corpus,
    has_data,
    hu,
    mo,
    pl,
    show,
):
    """Subject/body ratio and lengths per group of the per-corpus dimension picker built
    above, as strips (a tick per ticket, the mean as a bold tick, median and n above each
    group): one outer tab per corpus, each holding its own dropdown plus inner metric tabs
    (four distinct metrics, not small multiples of one relationship)."""
    _corpus_tabs = {}
    for _corpus, (_enriched, _groupable) in groupable_by_corpus.items():
        _group_by = group_by_dropdowns[_corpus]

        if not _groupable or not has_data(_enriched, "_text_len"):
            _corpus_tabs[_corpus] = mo.vstack([
                _group_by,
                mo.callout(mo.md("_No groupable dimension / text length column found._"), kind="warn"),
            ], gap="0.5rem")
            continue

        _col = _groupable[_group_by.value]
        _order = (_enriched.select([_col, "_subject_ratio"]).drop_nulls()
                  .group_by(_col).agg(pl.col("_subject_ratio").median().alias("_med"))
                  .sort("_med", descending=True)[_col].to_list())

        _METRICS = [
            ("_subject_ratio", f"Subject / body ratio by {_group_by.value}", C_TEXT_LEN, "Subject share of ticket text"),
            ("_text_len", f"Text length by {_group_by.value}", C_TEXT_LEN, "Text length (characters, log scale)"),
            ("_subject_len", f"Subject length by {_group_by.value}", C_SUBJ_LEN, "Subject length (characters, log scale)"),
            ("_body_len", f"Body length by {_group_by.value}", C_BODY_LEN, "Body length (characters, log scale)"),
        ]
        _metric_tabs = {
            _title: show(hu.group_strip_chart(
                _enriched.select([_col, _vc]).drop_nulls(), _col, _vc, _order, title=_title, y_title=_y_title,
                colour=_color, dark=dark_mode.value, log=_vc != "_subject_ratio",
                value_format=".2f" if _vc == "_subject_ratio" else ",.0f",
                domain=(0.0, 1.0) if _vc == "_subject_ratio" else None))
            for _vc, _title, _color, _y_title in _METRICS
            if has_data(_enriched, _vc)
        }
        _corpus_tabs[_corpus] = mo.vstack([
            _group_by,
            mo.md(hu.ratio_by_group_reading(_enriched, _col, _group_by.value)),
            mo.ui.tabs(_metric_tabs) if _metric_tabs else mo.md(""),
        ], gap="0.5rem")

    mo.vstack([mo.md("## ↔️ Subject / body ratio — by dimension"), mo.ui.tabs(_corpus_tabs)], gap="0.5rem")
    return


@app.cell
def _(mo):
    mo.md("""
    # 3 · Label Health
    """)
    return


@app.cell
def _(hier_by_corpus, mo, multilabel_by_corpus):
    _lines = []
    for _corpus in sorted(hier_by_corpus.keys()):
        if hier_by_corpus[_corpus]:
            _lines.append(f"🗂 **{_corpus}** — Hierarchical dataset — showing hierarchy health and split feasibility")
        elif multilabel_by_corpus[_corpus]:
            _lines.append(f"🏷️ **{_corpus}** — Multi-label dataset — showing co-occurrence analysis and per-label split feasibility")
        else:
            _lines.append(f"📋 **{_corpus}** — Flat label dataset — showing split feasibility")
    mo.callout(mo.md("\n\n".join(_lines)), kind="info")
    return


@app.cell
def _(enriched_by_corpus, has_data, hier_by_corpus, mo, pl):
    """
    Hierarchy health (HIER corpora only): one tab per corpus.

    Checks the post-merge L1/L2 structure:
    - How many L2 labels each L1 parent has (branching factor)
    - Whether any L1 was left with a single viable L2 after merging
    - L2 sample counts per parent so thin branches are immediately visible
    """
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _hier = hier_by_corpus[_corpus]

        if not _hier:
            _corpus_tabs[_corpus] = mo.md("_Not a hierarchical dataset — nothing to show here._")
            continue
        if not (has_data(_enriched, "_label_l1") and has_data(_enriched, "_label_l2")):
            _corpus_tabs[_corpus] = mo.callout(mo.md("No L1/L2 columns found."), kind="warn")
            continue

        _counts = (_enriched.group_by(["_label_l1", "_label_l2"])
                   .agg(pl.len().alias("n"))
                   .sort(["_label_l1", "_label_l2"]))

        _branching = (_counts.group_by("_label_l1")
                      .agg(pl.len().alias("n_l2"), pl.col("n").sum().alias("n_total"))
                      .sort("n_l2", descending=True))

        _single_branch = _branching.filter(pl.col("n_l2") == 1)
        _n_single = len(_single_branch)

        # ── summary callout ────────────────────────────────────────────────────────
        _severity = "success" if _n_single == 0 else "warn"
        _summary_items = [
            mo.callout(mo.md(
                f"### Hierarchy summary\n\n"
                f"| metric | value |\n|---|---|\n"
                f"| L1 classes | **{_branching['_label_l1'].n_unique():,}** |\n"
                f"| L2 classes | **{_counts['_label_l2'].n_unique():,}** |\n"
                f"| Mean L2 per L1 | **{_branching['n_l2'].mean():.1f}** |\n"
                f"| Max L2 per L1  | **{_branching['n_l2'].max()}** |\n"
                f"| Min L2 per L1  | **{_branching['n_l2'].min()}** |\n"
                f"| L1s with single L2 | **{_n_single}**"
                + (" ← hierarchy collapses to flat for these" if _n_single > 0 else " ✅") + " |\n"
            ), kind=_severity)
        ]

        if _n_single > 0:
            _single_names = _single_branch["_label_l1"].to_list()
            _summary_items.append(mo.callout(
                mo.md("⚠️ **L1 parents with only one L2** — hierarchical prediction is equivalent to flat for these:\n\n"
                      + "\n".join(f"- `{n}`" for n in _single_names)),
                kind="warn"
            ))

        # ── L2 counts per L1 accordion ────────────────────────────────────────────
        _cards = {}
        for _l1 in _branching["_label_l1"].to_list():
            _sub = _counts.filter(pl.col("_label_l1") == _l1).sort("n", descending=True)
            _n_l2 = len(_sub)
            _n_tot = int(_sub["n"].sum())
            _rows_md = "| L2 label | n |\n|---|---|\n"
            _rows_md += "".join(f"| `{r['_label_l2']}` | {r['n']:,} |\n" for r in _sub.iter_rows(named=True))
            _cards[f"{_l1}  ·  {_n_l2} L2 labels  ·  {_n_tot:,} samples"] = mo.md(_rows_md)

        _summary_items.append(mo.accordion(_cards))
        _corpus_tabs[_corpus] = mo.vstack(_summary_items, gap="1rem")

    mo.ui.tabs(_corpus_tabs)
    return


@app.cell
def _(C_OK, dark_mode, enriched_by_corpus, has_data, hier_by_corpus, hu, mo, pl, show):
    """Branching factor distribution chart (HIER corpora only): one tab per corpus."""
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _hier = hier_by_corpus[_corpus]

        if not _hier or not (has_data(_enriched, "_label_l1") and has_data(_enriched, "_label_l2")):
            _corpus_tabs[_corpus] = mo.md("_Not a hierarchical dataset — nothing to show here._")
            continue

        _branching = (_enriched.group_by(["_label_l1", "_label_l2"]).agg(pl.len())
                      .group_by("_label_l1").agg(pl.len().alias("value"))
                      .sort(["value", "_label_l1"], descending=[True, False]).head(30)
                      .select(pl.col("_label_l1").cast(pl.Utf8).fill_null("(missing)").alias("row"), "value"))

        _corpus_tabs[_corpus] = mo.hstack([show(hu.ranked_chart(
            _branching, title="L2 branching factor per L1 parent", x_title="L2 labels", colour=C_OK,
            dark=dark_mode.value))], justify="center")

    mo.ui.tabs(_corpus_tabs)
    return


@app.cell
def _(
    COL_LBL,
    COL_PRIO,
    COL_TYPE,
    dark_mode,
    enriched_by_corpus,
    has_data,
    hu,
    mo,
    multilabel_by_corpus,
    show,
):
    """
    Multi-output target co-occurrence (MULTILABEL corpora only): one outer tab per corpus.

    Multi-label prediction here means predicting Label, Type, and Priority
    simultaneously.  This section shows how those three target dimensions
    relate to each other, which label+type or label+priority combinations
    actually exist, how evenly distributed they are, and whether any
    combination is so rare it will be absent from the test split.

    A per-language accordion breaks down the same co-occurrence by language
    slice, since class distributions may shift across languages.
    """
    _dim_pairs = [
        (COL_LBL, COL_TYPE, "Label", "Type"),
        (COL_LBL, COL_PRIO, "Label", "Priority"),
        (COL_TYPE, COL_PRIO, "Type", "Priority"),
    ]

    _corpus_tabs = {}
    available_by_corpus: dict = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        if not multilabel_by_corpus[_corpus]:
            _corpus_tabs[_corpus] = mo.md("_Not a multi-label dataset — nothing to show here._")
            continue

        _available = [(a, b, la, lb) for a, b, la, lb in _dim_pairs
                      if has_data(_enriched, a) and has_data(_enriched, b)]
        available_by_corpus[_corpus] = _available
        if not _available:
            _corpus_tabs[_corpus] = mo.callout(mo.md("No target dimension columns found."), kind="warn")
            continue

        # Each dimension pair is a distinct relationship, not one relationship shown three ways,
        # mo.ui.tabs replaces the earlier flat mo.hstack row showing all three charts at once.
        _tabs = {
            f"{la} × {lb}": mo.vstack([
                mo.md(hu.cooccurrence_reading(_enriched, a, b, la, lb)),
                show(hu.cooc_chart(_enriched, a, b, la, lb, f"{la} × {lb}", dark_mode.value)),
            ], gap="0.5rem")
            for a, b, la, lb in _available
        }
        _corpus_tabs[_corpus] = mo.ui.tabs(_tabs)

    mo.vstack([
        mo.md("## 🔀 Target dimension co-occurrence"),
        mo.ui.tabs(_corpus_tabs),
    ], gap="1rem")
    return (available_by_corpus,)


@app.cell
def _(
    COL_LANG,
    available_by_corpus,
    dark_mode,
    enriched_by_corpus,
    has_lang_by_corpus,
    hu,
    mo,
    multilabel_by_corpus,
    pl,
    show,
):
    """Per-language co-occurrence breakdown (MULTILABEL corpora only): one outer tab per corpus."""
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        if not multilabel_by_corpus[_corpus]:
            _corpus_tabs[_corpus] = mo.md("_Not a multi-label dataset — nothing to show here._")
            continue
        if not has_lang_by_corpus[_corpus]:
            _corpus_tabs[_corpus] = mo.md("*(No `language` column — per-language breakdown skipped.)*")
            continue

        _enriched = enriched_by_corpus[_corpus]
        _available = available_by_corpus.get(_corpus, [])
        _lang_cards = {}
        for _lc in sorted(_enriched[COL_LANG].drop_nulls().unique().to_list()):
            _sub = _enriched.filter(pl.col(COL_LANG) == _lc)
            # Same "3 distinct relationships, not 3 views of 1" reasoning as the cell above,
            # inner tabs per dimension pair instead of a flat mo.hstack of all 3 charts.
            _ltabs = {f"{la} × {lb}": show(hu.cooc_chart(_sub, a, b, la, lb, f"{la} × {lb}", dark_mode.value))
                      for a, b, la, lb in _available}
            _lang_cards[f"🌐 {_lc}  ·  {len(_sub):,} tickets"] = mo.ui.tabs(_ltabs)
        _corpus_tabs[_corpus] = mo.accordion(_lang_cards)

    mo.ui.tabs(_corpus_tabs)
    return


@app.cell
def _(
    COL_LBL,
    COL_PRIO,
    COL_TYPE,
    cv_folds,
    enriched_by_corpus,
    feasibility_check,
    has_lang_by_corpus,
    hier_by_corpus,
    hu,
    mo,
    multilabel_by_corpus,
    pl,
    test_frac,
):
    """
    Split feasibility, mirrors the pipeline's rank-based stratified split, one outer tab per
    corpus.

    HIER corpora:       runs on L1 and L2 independently.
    MULTILABEL corpora: runs on Label, Type, and Priority independently,
                         plus a per-language breakdown to catch language-skewed classes.
    Others:              runs on the flat label column.
    """
    def _feasibility_grid(df):
        _rows = "| dimension | ✅ ok | ⚠️ thin CV | ⛔ missing test |\n|---|---|---|---|\n"
        _charts = []
        _counts = []
        _any_issue = False
        for _col, _lbl in [(COL_LBL, "Label"), (COL_TYPE, "Type"), (COL_PRIO, "Priority")]:
            _r, *_ = feasibility_check(df, _col, _lbl, test_frac.value, cv_folds.value)
            _rows += f"| {_lbl} | {_r['n_ok']} | {_r['n_thin']} | {_r['n_miss']} |\n"
            _counts.append((_lbl, _r["n_ok"], _r["n_thin"], _r["n_miss"]))
            _charts.append(_r["chart"])
            _any_issue |= bool(_r["n_miss"] or _r["n_thin"])
        _grid = mo.vstack([mo.hstack(_charts[i:i + 2], gap="1rem", justify="center") for i in range(0, len(_charts), 2)], gap="1rem")
        return mo.md(_rows), _grid, _any_issue, _counts

    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _hier = hier_by_corpus[_corpus]
        _multilabel = multilabel_by_corpus[_corpus]
        _has_lang = has_lang_by_corpus[_corpus]
        _all_items = []

        if _hier:
            # Label L1 / L2 / flattened are peer facets (mutually exclusive granularities), not
            # sequential optional detail - mo.ui.tabs replaces the earlier flat stack of all three.
            _dim_tabs = {}
            for _col, _lbl in [("_label_l1", "Label L1"), ("_label_l2", "Label L2"), (COL_LBL, "Label (flattened)")]:
                _r, *_ = feasibility_check(_enriched, _col, _lbl, test_frac.value, cv_folds.value)
                _dim_tabs[_lbl] = mo.vstack([*_r["items"], _r["chart"]], gap="0.5rem")
            _all_items.append(mo.ui.tabs(_dim_tabs))
        elif _multilabel:
            # The markdown summary table and the bar-chart grid are a table glued to charts for
            # convenience, not a linked small-multiples set - split into tabs rather than one flat
            # vstack (plan's tightened "plain layout stays rare" rule).
            _tbl, _grid, _, _counts = _feasibility_grid(_enriched)
            _all_items.append(mo.md(hu.feasibility_reading(_counts)))
            _all_items.append(mo.ui.tabs({"Summary": _tbl, "Charts": _grid}))
            if _has_lang:
                _lang_cards = {}
                for _lc in sorted(_enriched["_language"].drop_nulls().unique().to_list()):
                    _sub = _enriched.filter(pl.col("_language") == _lc)
                    _tbl, _grid, _issue, _ = _feasibility_grid(_sub)
                    _lang_cards[f"{'⚠️' if _issue else '✅'} {_lc}  ·  {len(_sub):,} tickets"] = mo.ui.tabs(
                        {"Summary": _tbl, "Charts": _grid}
                    )
                _all_items.append(mo.accordion(_lang_cards))
        else:
            _r, *_ = feasibility_check(_enriched, COL_LBL, "Label", test_frac.value, cv_folds.value)
            _all_items.extend(_r["items"])
            _all_items.append(_r["chart"])

        _corpus_tabs[_corpus] = mo.vstack(_all_items, gap="1rem")

    mo.vstack([mo.md("## ✂️ Split Feasibility"), mo.ui.tabs(_corpus_tabs)], gap="1rem")
    return


@app.cell
def _(mo):
    mo.md(r"""
    # 4 · Tokenisation & Sequence Length

    How well does each model's input representation fit the corpus?

    | model | unit | hard cap |
    |---|---|---|
    | **ByT5** | UTF-8 bytes | 1 024 bytes |
    | **mBERT** | WordPiece subword tokens | 512 tokens |
    | **XLM-R** | SentencePiece subword tokens | 512 tokens |
    | **TF-IDF** | whitespace tokens | no hard cap |

    The overview below shows all four distributions together for direct comparison.
    Detailed per-language breakdowns and fragmentation follow in the sections below.
    """)
    return


@app.cell
def _(
    C_BYT5,
    C_MBERT,
    C_TEXT_LEN,
    C_XLMR,
    dark_mode,
    enriched_by_corpus,
    has_data,
    hu,
    mo,
    pl,
    show,
    tok_counts_df_by_corpus,
):
    """
    Per-model sequence length distribution: mBERT, XLM-R (subword tokens, cap=512), ByT5
    (bytes, cap=1024), TF-IDF (whitespace tokens, no cap). Outer tab per corpus, inner tab per
    model: a reader compares one model's tokenizer behaviour at a time, not all four
    simultaneously: the previous flat two-row grid had no way to focus on a single model
    without the other three in view.
    """
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _tok_counts_df = tok_counts_df_by_corpus.get(_corpus, pl.DataFrame())

        if not has_data(_enriched, "_text"):
            _corpus_tabs[_corpus] = mo.md("")
            continue

        _n = _enriched.filter(
            pl.col("_text").is_not_null() & (pl.col("_text").str.strip_chars() != "")
        ).height

        _tabs = {}
        _lengths = []  # (model, lengths, input cap, unit) of the capped tabs, for the reading
        # Capped models: equal-width bins up to the input cap and one bin above it, so mBERT and
        # XLM-R (same cap) share their bins and the last column is the tickets the cap cuts.
        for _mname, _color, _cap in [("mBERT", C_MBERT, 512), ("XLM-R", C_XLMR, 512)]:
            _c = _tok_counts_df.filter(pl.col("model") == _mname)["tokens"] if not _tok_counts_df.is_empty() else pl.Series([])
            _lengths.append((_mname, _c, _cap, "tokens"))
            _tabs[_mname] = show(hu.histogram_chart(
                _c, hu.even_edges(0, _cap, 8), title=f"{_mname} subword tokens (cap {_cap:,})", x_title="Tokens",
                colour=_color, dark=dark_mode.value, unit="tokens", cap=True))

        if has_data(_enriched, "_text_bytes"):
            _lengths.append(("ByT5", _enriched["_text_bytes"], 1024, "bytes"))
            _tabs["ByT5"] = show(hu.histogram_chart(
                _enriched["_text_bytes"], hu.even_edges(0, 1024, 8), title=f"ByT5 bytes (cap {1024:,})",
                x_title="Bytes", colour=C_BYT5, dark=dark_mode.value, unit="bytes", cap=True))

        # Vectorised (was a per-row Python split/strip loop): count whitespace tokens
        # that contain ≥1 non-punctuation char - equivalent to the old edge-strip +
        # drop-empties rule (a token strips to empty iff it's all punctuation).
        _PUNCT_WORD = r"\S*[^\s.,!?;:\"'()\[\]{}]\S*"
        _tok_df = (
            _enriched.select(
                pl.col("_text").str.to_lowercase().str.count_matches(_PUNCT_WORD).alias("tokens")
            ).filter(pl.col("tokens") > 0)
        )

        if _tok_df.height:
            _tf_edges = hu.log_edges(float(_tok_df["tokens"].quantile(0.01)), float(_tok_df["tokens"].quantile(0.99)))
            _tabs["TF-IDF"] = mo.vstack([
                show(hu.histogram_chart(_tok_df["tokens"], _tf_edges, title="TF-IDF whitespace tokens",
                                        x_title="Tokens", colour=C_TEXT_LEN, dark=dark_mode.value, unit="tokens")),
                mo.md("_TF-IDF has no hard cap. Unlike ByT5/mBERT/XLM-R, this chart has no "
                      "bin above an input cap, since no such limit exists for this representation._"),
            ], gap="0.5rem")

        _corpus_tabs[_corpus] = mo.vstack([
            mo.md(f"n={_n:,}"),
            mo.md(hu.over_cap_reading(_lengths)),
            mo.ui.tabs(_tabs),
        ], gap="1rem")

    mo.vstack([
        mo.md("## 📊 Sequence length overview"),
        mo.ui.tabs(_corpus_tabs),
    ], gap="1rem")
    return


@app.cell
def _(mo):
    """Section 4 controls."""
    oov_top_n = mo.ui.slider(start=10, stop=60, step=5, value=30,
                             label="Top-N most-fragmented tokens", show_value=True)
    sw_min_freq = mo.ui.slider(start=1, stop=2000, step=1, value=5,
                               label="Min token frequency for top-N chart", show_value=True)
    sw_top_n = mo.ui.slider(start=10, stop=60, step=5, value=30,
                            label="Top-N tokens to display", show_value=True)
    mo.hstack([oov_top_n, sw_min_freq, sw_top_n])
    return oov_top_n, sw_min_freq, sw_top_n


@app.cell
def _(C_BYT5, dark_mode, enriched_by_corpus, for_each_language, has_data, hu, mo, show):
    """ByT5 per-language byte length breakdown: one tab per corpus."""
    _CAP = 1024
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        if not has_data(_enriched, "_text_bytes"):
            _corpus_tabs[_corpus] = mo.md("")
            continue

        _s = _enriched["_text_bytes"].drop_nulls()
        _pct_over = float((_s > _CAP).sum()) / max(len(_s), 1)
        _severity = "success" if _pct_over < 0.01 else "warn" if _pct_over < 0.05 else "danger"

        _summary = mo.callout(mo.md(
            f"### ByT5 — byte lengths\n\n"
            f"| metric | value |\n|---|---|\n"
            f"| Mean bytes | **{float(_s.mean()):.0f}** |\n"
            f"| Median | **{float(_s.median()):.0f}** |\n"
            f"| p95 | **{float(_s.quantile(0.95)):.0f}** |\n"
            f"| p99 | **{float(_s.quantile(0.99)):.0f}** |\n"
            f"| Tickets > {_CAP} bytes | **{int((_s > _CAP).sum()):,}** ({_pct_over:.1%}) |\n"
        ), kind=_severity)

        # Every language tab shares one set of bins (up to the cap, one above it), so the panels
        # compare directly.
        _lang_edges = hu.even_edges(0, _CAP, 8)

        def _byt5_lang(lc, sub):
            _n = len(sub)
            _pct = float((sub["_text_bytes"] > _CAP).sum()) / max(_n, 1)
            return (f"{'⚠️' if _pct > 0.05 else '✅'} {lc}  ·  {_n:,}  ·  {_pct:.1%} > {_CAP}b",
                    show(hu.histogram_chart(sub["_text_bytes"], _lang_edges, title=f"ByT5 · {lc}", x_title="Bytes",
                                            colour=C_BYT5, dark=dark_mode.value, unit="bytes", cap=True)))

        _lang_cards = {k: v for k, v in for_each_language(_enriched, _byt5_lang).values()}

        _items = [_summary]
        if _lang_cards:
            # Per-language panels are peer facets - inner tabs replace the earlier flat
            # header+chart stack inside the accordion, consistent with the mBERT/XLM-R fix above.
            _items.append(mo.accordion({"🌐 Per-language distribution": mo.ui.tabs(_lang_cards)}))
        _corpus_tabs[_corpus] = mo.vstack(_items, gap="1rem")

    mo.vstack([mo.md("## 🧬 ByT5 — byte sequence lengths"), mo.ui.tabs(_corpus_tabs)], gap="1rem")
    return


@app.cell
def _(TOK_COUNTS, dfs: "dict[str, pl.DataFrame]", pl):
    """
    Per-row mBERT/XLM-R subword token counts, one frame per currently-loaded corpus: the
    overview and per-language sections below both filter these frames instead of re-tokenizing
    per view, per language. Sourced from eda/_eda_precomputed_tok_stats.py
    (scripts/precompute_eda_tok_stats.py), not live tokenization:
    `transformers` cannot be declared as a WASM dependency at all: confirmed
    via an actual `marimo export html-wasm --execute` + browser run,
    `safetensors` has no pure-Python wheel and merely declaring the package
    breaks the page on load regardless of any runtime guard. Frozen at
    eda.py's own default widget settings (see that script's docstring); a
    dataset outside {multi_lang, linux} or a materially different sample
    size falls back to empty rather than stale/wrong numbers.
    """
    _schema = {"model": pl.Utf8, "language": pl.Utf8, "tokens": pl.Int64}
    tok_counts_df_by_corpus: dict = {}
    for _corpus in sorted(dfs.keys()):
        _rows = TOK_COUNTS.get(_corpus, [])
        tok_counts_df_by_corpus[_corpus] = pl.DataFrame(_rows, schema=_schema) if _rows else pl.DataFrame(schema=_schema)
    return (tok_counts_df_by_corpus,)


@app.cell
def _(C_MBERT, C_XLMR, dark_mode, enriched_by_corpus, has_data, hu, mo, pl, show, tok_counts_df_by_corpus):
    """mBERT / XLM-R per-language subword token breakdown: outer tab per corpus, inner tab per
    model. mBERT vs. XLM-R are peer facets (mutually exclusive, same schema): mo.ui.tabs replaces
    the earlier two full accordions glued side by side via hstack. Per-language breakdown inside
    each model tab is likewise N peer facets (one per language), so it gets its own inner
    mo.ui.tabs rather than being flat-stacked one after another."""
    _CAP = 512
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _tok_counts_df = tok_counts_df_by_corpus.get(_corpus, pl.DataFrame())

        if not has_data(_enriched, "_text"):
            _corpus_tabs[_corpus] = mo.md("")
            continue

        _model_tabs = {}
        for _mname, _color in [("mBERT", C_MBERT), ("XLM-R", C_XLMR)]:
            _m_df = (
                _tok_counts_df.filter(pl.col("model") == _mname)
                if not _tok_counts_df.is_empty() else _tok_counts_df
            )
            _s = _m_df["tokens"] if not _m_df.is_empty() else pl.Series([])
            _over = int((_s > _CAP).sum())
            _pct = _over / max(len(_s), 1)

            _severity = "success" if _pct < 0.01 else "warn" if _pct < 0.05 else "danger"
            _summary = mo.callout(mo.md(
                f"### {_mname}\n\n"
                f"| metric | value |\n|---|---|\n"
                f"| Mean tokens | **{float(_s.mean()):.1f}** |\n"
                f"| Median | **{float(_s.median()):.1f}** |\n"
                f"| p95 | **{float(_s.quantile(0.95)):.0f}** |\n"
                f"| p99 | **{float(_s.quantile(0.99)):.0f}** |\n"
                f"| Tickets > {_CAP} tokens | **{_over:,}** ({_pct:.1%}) |\n"
            ), kind=_severity)

            _lang_cards = {}
            # Every language tab shares one set of bins (up to the cap, one above it), so the
            # panels compare directly.
            _lang_edges = hu.even_edges(0, _CAP, 8)
            for _lc in sorted(_m_df["language"].drop_nulls().unique().to_list()):
                _sub_s = _m_df.filter(pl.col("language") == _lc)["tokens"]
                _sub_pct = float((_sub_s > _CAP).sum()) / max(len(_sub_s), 1)
                _lang_cards[f"{'⚠️' if _sub_pct > 0.05 else '✅'} {_lc}  ·  {len(_sub_s):,}  ·  {_sub_pct:.1%} > {_CAP}"] = (
                    show(hu.histogram_chart(_sub_s, _lang_edges, title=f"{_mname} · {_lc}", x_title="Subword tokens",
                                            colour=_color, dark=dark_mode.value, unit="tokens", cap=True)))

            _blocks = [_summary]
            if _lang_cards:
                _blocks.append(mo.accordion({"🌐 Per-language breakdown": mo.ui.tabs(_lang_cards)}))
            _model_tabs[_mname] = mo.vstack(_blocks, gap="1rem")

        _corpus_tabs[_corpus] = mo.ui.tabs(_model_tabs)

    mo.vstack([
        mo.md("## 🔢 mBERT & XLM-R — subword token lengths"),
        mo.ui.tabs(_corpus_tabs),
    ], gap="1.5rem")
    return


@app.cell
def _(SPACY_STOPWORDS):
    """
    spaCy stopword sets: a frozen copy of each language's built-in
    `Defaults.stop_words` (eda/_eda_spacy_stopwords.py), not a live spaCy
    import: spaCy has no WASM wheel at all (C extensions, no Pyodide build,
    no PyPI pure-Python fallback either: confirmed via an actual export +
    browser run), and merely *declaring* it as a dependency breaks the page
    on load regardless of any runtime guard, since marimo's WASM bootstrap
    installs every declared top-level dependency unconditionally before any
    cell runs. These lists are static vocabulary, not a computation, so
    freezing them costs nothing and needs no cache.
    """
    spacy_sw_sets: dict[str, set[str]] = {k: set(v) for k, v in SPACY_STOPWORDS.items()}
    spacy_sw_all: set[str] = set().union(*spacy_sw_sets.values())
    return spacy_sw_all, spacy_sw_sets


@app.cell
def _(
    C_CONTENT,
    C_STOPWORD,
    Counter,
    dark_mode,
    enriched_by_corpus,
    has_data,
    has_lang_by_corpus,
    hu,
    mo,
    pl,
    show,
    spacy_sw_all: set[str],
    spacy_sw_sets: dict[str, set[str]],
    sw_min_freq,
    sw_top_n,
):
    """
    TF-IDF vocabulary analysis: one tab per corpus.

    Whitespace-split tokenisation: the same granularity as TfidfVectorizer(analyzer='word').
    Reports corpus-level stopword rates, top-N stopwords and content words,
    tokens-per-ticket distribution, and per-language rates. The token-counting pass (pure-Python,
    the least vectorized cell in this notebook) is @mo.persistent_cache'd per corpus: previously
    uncached, which mattered less when only one active_dataset was ever computed at a time but
    would otherwise multiply cost across every currently-loaded corpus on any unrelated re-render.
    """
    _min_f = sw_min_freq.value
    _top_n = sw_top_n.value

    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _has_lang = has_lang_by_corpus[_corpus]

        if not has_data(_enriched, "_text"):
            _corpus_tabs[_corpus] = mo.md("")
            continue

        @mo.persistent_cache
        def _compute_tfidf_vocab():
            _texts = _enriched["_text"].to_list()
            _langs = _enriched["_language"].to_list() if _has_lang else [None] * len(_texts)

            _total = _sw = 0
            _tok_ctr = Counter()
            _sw_ctr = Counter()
            _per_ticket: list[int] = []
            for _text, _lang in zip(_texts, _langs):
                if not isinstance(_text, str): continue
                _sw_set = spacy_sw_sets.get(_lang, spacy_sw_all) if _lang else spacy_sw_all
                _n_tok = 0
                for _raw in _text.lower().split():
                    _w = _raw.strip(".,!?;:\"'()[]{}")
                    if not _w: continue
                    _total += 1
                    _n_tok += 1
                    _tok_ctr[_w] += 1
                    if _w in _sw_set: _sw += 1; _sw_ctr[_w] += 1
                if _n_tok > 0: _per_ticket.append(_n_tok)

            # ── per-language stopword rates, same pass shape, folded into the same cache entry
            _lang_rows3 = []
            if _has_lang:
                for _lc in sorted(_enriched["_language"].drop_nulls().unique().to_list()):
                    _sub3 = _enriched.filter(pl.col("_language") == _lc)
                    _sw_s3 = spacy_sw_sets.get(_lc, spacy_sw_all)
                    _tot3 = _hit3 = 0
                    _vset3: set = set()
                    _svset3: set = set()
                    for _t3 in _sub3["_text"].drop_nulls():
                        for _w3 in (_r.strip(".,!?;:\"'()[]{}") for _r in _t3.lower().split()):
                            if not _w3: continue
                            _tot3 += 1
                            _vset3.add(_w3)
                            if _w3 in _sw_s3: _hit3 += 1; _svset3.add(_w3)
                    _lang_rows3.append({
                        "language": _lc,
                        "sw_token_rate": round(_hit3 / max(_tot3, 1), 4),
                        "sw_vocab_rate": round(len(_svset3) / max(len(_vset3), 1), 4),
                    })

            return _tok_ctr, _sw_ctr, _per_ticket, _total, _sw, _lang_rows3

        _tok_ctr, _sw_ctr, _per_ticket, _total, _sw, _lang_rows3 = _compute_tfidf_vocab()

        _vocab = len(_tok_ctr)
        _sw_voc = sum(1 for t in _tok_ctr if t in spacy_sw_all)
        _sw_rate = _sw / max(_total, 1)
        _sv_rate = _sw_voc / max(_vocab, 1)

        # ── corpus summary callout ─────────────────────────────────────────────────
        _summary_callout = mo.callout(mo.md(
            f"### TF-IDF — {_corpus} · n={len(_enriched):,}\n\n"
            f"| metric | value |\n|---|---|\n"
            f"| Total tokens | **{_total:,}** |\n"
            f"| Stopword tokens | **{_sw:,}** ({_sw_rate:.1%}) |\n"
            f"| Content tokens  | **{_total - _sw:,}** ({1 - _sw_rate:.1%}) |\n"
            f"| Unique types (vocab) | **{_vocab:,}** |\n"
            f"| Stopword types | **{_sw_voc:,}** ({_sv_rate:.1%}) |\n"
            f"| Content types  | **{_vocab - _sw_voc:,}** ({1 - _sv_rate:.1%}) |\n"
            f"\n*spaCy stopword lists — "
            f"en={len(spacy_sw_sets['en'])}, de={len(spacy_sw_sets['de'])}, "
            f"fr={len(spacy_sw_sets['fr'])}, es={len(spacy_sw_sets['es'])}, "
            f"pt={len(spacy_sw_sets['pt'])}*"
        ), kind="info")

        # ── top-N stopwords / content words ───────────────────────────────────────
        _tok_charts = []
        for _ctr, _title, _color, _exclude in [
            (_sw_ctr, f"Top-{_top_n} stopwords", C_STOPWORD, None),
            (_tok_ctr, f"Top-{_top_n} content words", C_CONTENT, spacy_sw_all),
        ]:
            # Rows carry their rank ("1. the"): a token spelling an expression keyword ("if")
            # is never a bare category value in the chart spec.
            _rows = [{"row": f"{_i}. {t}", "value": c}
                     for _i, (t, c) in enumerate(
                         ((t, c) for t, c in _ctr.most_common()
                          if c >= _min_f and (_exclude is None or t not in _exclude)), start=1)
                     if _i <= _top_n]
            if _rows:
                _tok_charts.append(show(hu.ranked_chart(
                    pl.DataFrame(_rows), title=_title, x_title="Occurrences", colour=_color, dark=dark_mode.value)))

        # ── tokens per ticket stats (no chart - shown in overview) ───────────────
        _s = pl.Series(_per_ticket)
        _stats_md = (f"| metric | value |\n|---|---|\n"
                     f"| Mean | **{float(_s.mean()):.1f}** |\n"
                     f"| Median | **{float(_s.median()):.1f}** |\n"
                     f"| p95 | **{float(_s.quantile(0.95)):.0f}** |\n"
                     f"| p99 | **{float(_s.quantile(0.99)):.0f}** |\n")

        _lang_section = []
        if _lang_rows3:
            _lpd3 = pl.DataFrame(_lang_rows3)
            _lang_section = [mo.hstack([
                show(hu.ranked_chart(
                    _lpd3.sort(_rate, descending=True).select(pl.col("language").alias("row"), pl.col(_rate).alias("value")),
                    title=_title, x_title=_x_title, colour=_color, dark=dark_mode.value, share=True))
                for _rate, _title, _x_title, _color in [
                    ("sw_token_rate", "SW token rate by language", "Share of tokens that are stopwords", C_STOPWORD),
                    ("sw_vocab_rate", "SW vocab rate by language", "Share of word types that are stopwords", C_CONTENT),
                ]
            ], gap="1rem")]

        _corpus_tabs[_corpus] = mo.vstack([
            _summary_callout,
            mo.hstack(_tok_charts + [mo.md(_stats_md)], gap="1rem") if _tok_charts else mo.md(_stats_md),
            *_lang_section,
        ], gap="1rem")

    mo.vstack([mo.md("## 📝 TF-IDF — vocabulary & token lengths"), mo.ui.tabs(_corpus_tabs)], gap="1rem")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 🔤 Subword Fragmentation — mBERT & XLM-R

    OOV in subword models manifests as **fragmentation**: unknown words split into
    smaller pieces, some uninformative.  ByT5 sidesteps this entirely.

    | metric | meaning |
    |---|---|
    | **Split rate** | fraction of whitespace words producing > 1 subword piece |
    | **Mean pieces / word** | severity, not just incidence |
    """)
    return


@app.cell
def _(OOV_STATS, dfs: "dict[str, pl.DataFrame]"):
    """
    Per-word subword fragmentation stats (split rate, mean pieces/word, a
    pre-sorted [token, count] list of the most-fragmented tokens) for
    mBERT/XLM-R, overall and per language: one entry per currently-loaded corpus. Sourced from
    eda/_eda_precomputed_tok_stats.py, same reasoning as tok_counts_df_by_corpus
    above: `transformers` can't be declared as a WASM dependency at all.
    `frag` is a plain list (not a `Counter`), pre-sorted descending by the
    precompute step, so the fragmentation chart below only ever slices it,
    no Counter needed downstream.
    """
    oov_stats_by_corpus: dict = {_corpus: OOV_STATS.get(_corpus, {}) for _corpus in sorted(dfs.keys())}
    return (oov_stats_by_corpus,)


@app.cell
def _(C_MBERT, C_XLMR, dark_mode, enriched_by_corpus, hu, mo, oov_stats_by_corpus, oov_top_n, pl, show):
    """Fragmentation summary: one tab per corpus."""
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _oov_stats = oov_stats_by_corpus.get(_corpus, {})
        if not _oov_stats:
            _corpus_tabs[_corpus] = mo.md("")
            continue

        # Summary table
        _rows_md = "| tokeniser | words | split words | mean pieces/word |\n|---|---|---|---|\n"
        for _mn, _slices in _oov_stats.items():
            _s = _slices["overall"]
            _rows_md += (f"| **{_mn}** | {_s['total']:,} | "
                         f"{_s['split']:,} ({_s['split'] / max(_s['total'], 1):.1%}) | "
                         f"{_s['pieces'] / max(_s['total'], 1):.2f} |\n")

        # Ranked count bars, the same form as every other ranked count in this file; rows carry
        # their rank, as in the stopword charts.
        _frag_charts = []
        for _mn, _color in [("mBERT (WordPiece)", C_MBERT), ("XLM-R (SentencePiece)", C_XLMR)]:
            _key = "mBERT" if "mBERT" in _mn else "XLM-R"
            _rows = [{"row": f"{_i}. {t}", "value": c}
                     for _i, (t, c) in enumerate(_oov_stats[_key]["overall"]["frag"][:oov_top_n.value], start=1)]
            if _rows:
                _frag_charts.append(show(hu.ranked_chart(
                    pl.DataFrame(_rows), title=f"{_mn} · top-{oov_top_n.value} most-fragmented tokens",
                    x_title="Occurrences", colour=_color, dark=dark_mode.value)))

        _corpus_tabs[_corpus] = mo.vstack([
            mo.callout(mo.md(f"### Fragmentation (n={len(_enriched):,})\n\n{_rows_md}"),
                       kind="info"),
            mo.hstack(_frag_charts, gap="1rem") if _frag_charts else mo.md(""),
        ], gap="1rem")

    mo.ui.tabs(_corpus_tabs)
    return


@app.cell
def _(dark_mode, enriched_by_corpus, hu, mo, oov_stats_by_corpus, show):
    """Per-language subword split rate and mean pieces/word, one matrix (language by
    tokeniser): one tab per corpus."""
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _oov_stats = oov_stats_by_corpus.get(_corpus, {})
        if not _oov_stats:
            _corpus_tabs[_corpus] = mo.md("")
            continue

        _rows_l = []
        for _lc, _mn in [(lc, m)
                         for lc in sorted(k for k in next(iter(_oov_stats.values())) if k != "overall")
                         for m in ["mBERT", "XLM-R"]]:
            _s = _oov_stats[_mn][_lc]
            _rows_l.append({"language": _lc, "model": _mn, "n": _s["total"],
                            "split_rate": round(_s["split"] / max(_s["total"], 1), 4),
                            "mean_pieces": round(_s["pieces"] / max(_s["total"], 1), 3)})
        if not _rows_l:
            _corpus_tabs[_corpus] = mo.md("*(Single-language dataset — per-language breakdown skipped.)*")
            continue

        _corpus_tabs[_corpus] = show(hu.fragmentation_chart(_rows_l, dark_mode.value))

    mo.ui.tabs(_corpus_tabs)
    return


@app.cell
def _(mo):
    mo.md(r"""
    # 5 · Data Quality

    Two checks for training-set contamination:

    1. **Near-duplicate detection** — tickets so similar they risk inflating test scores
       if they straddle the train/test split.
    2. **Stopword-dominated tickets** — near-empty or boilerplate submissions that carry
       no discriminative signal and may mislead the classifier.
    """)
    return


@app.cell
def _(mo):
    """Data quality controls."""
    nd_threshold = mo.ui.slider(start=0.5, stop=0.95, step=0.05, value=0.8,
                                label="Jaccard threshold (pair accordion)", show_value=True)
    nd_dist_threshold = mo.ui.slider(start=0.1, stop=0.5, step=0.05, value=0.3,
                                     label="Jaccard lower bound (distribution scan)", show_value=True)
    nd_sample_size = mo.ui.slider(start=200, stop=52_500, step=500, value=2_000,
                                  label="Max rows for near-dup detection", show_value=True)
    nd_num_perm = mo.ui.dropdown(
        options={"64 (fast)": 64, "128 (balanced)": 128, "256 (accurate)": 256},
        value="128 (balanced)", label="MinHash permutations")
    nd_top_n = mo.ui.slider(start=5, stop=30, step=5, value=10,
                            label="Top-N duplicate pairs to display", show_value=True)
    dq_sw_threshold = mo.ui.slider(start=0.5, stop=0.95, step=0.05, value=0.7,
                                   label="Stopword rate threshold for outlier audit", show_value=True)
    mo.vstack([
        mo.md("### Data quality controls"),
        mo.hstack([nd_sample_size, nd_num_perm]),
        mo.hstack([nd_dist_threshold, nd_threshold]),
        mo.hstack([nd_top_n, dq_sw_threshold]),
    ])
    return (
        dq_sw_threshold,
        nd_dist_threshold,
        nd_num_perm,
        nd_sample_size,
        nd_threshold,
        nd_top_n,
    )


@app.cell
def _(
    C_NEAR_DUP,
    dark_mode,
    enriched_by_corpus,
    has_body_by_corpus,
    has_data,
    has_lang_by_corpus,
    has_subj_by_corpus,
    hu,
    mo,
    nd_dist_threshold,
    nd_num_perm,
    nd_sample_size,
    nd_threshold,
    nd_top_n,
    pl,
    show,
    sys,
):
    """
    MinHash LSH near-duplicate detection: one outer tab per corpus.

    Candidate-pair generation (`_all_pairs`, this cell's expensive half) is cached per corpus
    and only ever runs where `datasketch` is actually installed: it has no WASM wheel.
    `nd_dist_threshold`/`nd_sample_size`/`nd_num_perm` feed the cache key, same as
    `--execute`-time pickers elsewhere in this plan: export with them at generous defaults so no
    in-browser slider touch can miss the cache. Every currently-loaded corpus is computed eagerly
    (not gated behind a single active_dataset picker), so the one-time cost of populating this
    cache is paid once per corpus rather than repeatedly on every switch. `nd_threshold`/
    `nd_top_n` (the accordion's display half, below) only ever filter the cached `_all_pairs`
    list (plain floats/strings, no MinHash object crosses the cache boundary) so those two stay
    freely interactive. X-axis starts at 0.0 so the cluster position within [0,1] is readable.

    Jaccard guide: >= 0.9 near-identical · >= 0.7 very similar · >= 0.5 related
    """
    _dist_thresh = nd_dist_threshold.value
    _thresh = nd_threshold.value
    _n_perm = nd_num_perm.value
    _PAIR_CAP = nd_top_n.value * 20
    _K = 5

    _corpus_tabs = {}
    near_dup_summary_by_corpus: dict = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _has_lang = has_lang_by_corpus[_corpus]
        _has_subj = has_subj_by_corpus[_corpus]
        _has_body = has_body_by_corpus[_corpus]

        if not has_data(_enriched, "_text"):
            _corpus_tabs[_corpus] = mo.callout(mo.md("No `_text` column found."), kind="warn")
            continue

        # Hoisted outside the cache (like _work in the stopword-audit cell above) so the
        # display step below can look full text back up by _row_idx without it ever
        # crossing the cache boundary. Sampling is cheap (Polars slice), so recomputing it
        # on every reactive run costs nothing -- only the MinHash/LSH pass below is expensive.
        _nd_input = (
            _enriched if len(_enriched) <= nd_sample_size.value
            else _enriched.sample(nd_sample_size.value, seed=42)
        ).with_row_index("_row_idx")

        @mo.persistent_cache
        def _compute_near_dup_pairs() -> tuple[list, int]:
            # Uses the @mo.persistent_cache DECORATOR form -- see the
            # spaCy-stopwords cell above for why `with mo.persistent_cache():`
            # isn't used. `_dist_thresh`/`nd_sample_size.value`/`_n_perm`/`_nd_input` are
            # closed over, so a slider touch or a different corpus's `_enriched` here still
            # invalidates correctly (verified directly) even with no explicit function arguments.
            #
            # Returns idx_a/idx_b/jaccard/lang_a/lang_b only -- NOT the pair's subject/body/text,
            # which a prior version embedded for every pair found (not just the displayed
            # top-N) and which was large enough, pickled for @mo.persistent_cache's storage,
            # to fail a ~393MB allocation and crash Pyodide's WASM heap outright (confirmed via
            # a real browser run: the fatal error's own traceback pointed at
            # polars.DataFrame.__getstate__ -- the actual crash was in the stopword-audit
            # cell's frame-shaped equivalent of this same mistake, but the fix is identical:
            # cache only what the summary/distribution chart needs, look the rest up from the
            # uncached _nd_input for just the small top-N slice that's ever displayed). This
            # is the "candidate-pairs table, plain floats, no MinHash object crosses the cache
            # boundary" shape this cell's own docstring already called for -- row_a/row_b/
            # jaccard, not also two full ticket bodies per pair.
            if sys.platform == "emscripten":
                return [], 0
            import re as _re

            from datasketch import MinHash, MinHashLSH

            _lsh = MinHashLSH(threshold=_dist_thresh, num_perm=_n_perm)
            _minhashes: dict = {}
            _langs: dict = {}

            for _row in _nd_input.iter_rows(named=True):
                _idx = _row["_row_idx"]
                _text = _row.get("_text")
                if not isinstance(_text, str) or not _text.strip(): continue
                _t = _re.sub(r"\s+", " ", _text.lower()).strip()
                _sh = {_t[_i:_i + _K] for _i in range(max(0, len(_t) - _K + 1))}
                if len(_sh) < 3: continue
                _m = MinHash(num_perm=_n_perm)
                for _s in _sh: _m.update(_s.encode())
                _lsh.insert(str(_idx), _m)
                _minhashes[_idx] = _m
                _langs[_idx] = (_row.get("_language") if _has_lang else "?") or "?"

            _pairs_out: list = []
            _seen = set()
            for _idx, _m in _minhashes.items():
                for _nkey in _lsh.query(_m):
                    _nidx = int(_nkey)
                    if _nidx == _idx: continue
                    _pid = (_idx, _nidx) if _idx < _nidx else (_nidx, _idx)
                    if _pid in _seen: continue
                    _seen.add(_pid)
                    if _nidx not in _minhashes: continue
                    _pairs_out.append({
                        "idx_a": _idx, "idx_b": _nidx,
                        "jaccard": round(_minhashes[_idx].jaccard(_minhashes[_nidx]), 3),
                        "lang_a": _langs.get(_idx, "?"), "lang_b": _langs.get(_nidx, "?"),
                    })
            _pairs_out.sort(key=lambda p: p["jaccard"], reverse=True)
            return _pairs_out, len(_minhashes)

        _all_pairs, _n_sample = _compute_near_dup_pairs()
        _pairs = [p for p in _all_pairs if p["jaccard"] >= _thresh][:_PAIR_CAP]
        _n_all = len(_all_pairs)
        _n_pairs = len(_pairs)

        _severity = ("success" if _n_pairs == 0 else "warn" if _n_pairs < _n_sample * 0.05 else "danger")
        _items_nd = [mo.callout(mo.md(
            f"### Near-duplicate summary — n={len(_enriched):,}\n\n"
            f"| metric | value |\n|---|---|\n"
            f"| Tickets indexed | **{_n_sample:,}** |\n"
            f"| Pairs >= {_dist_thresh:.2f} (distribution) | **{_n_all:,}** |\n"
            f"| Pairs >= {_thresh:.2f} (accordion) | **{_n_pairs:,}** ({_n_pairs / max(_n_sample, 1):.1%}) |\n"
            f"| MinHash permutations | **{_n_perm}** |\n"
            + (f"| Pair cap hit | yes — showing best {_PAIR_CAP} |\n" if len(_pairs) >= _PAIR_CAP else "")
        ), kind=_severity)]

        if _all_pairs:
            # Bins of the slider step from the scan's lower bound, so the accordion threshold
            # always falls on a bin edge; the title counts the pairs at or above it.
            _jaccard = pl.Series([p["jaccard"] for p in _all_pairs])
            _j_edges = hu.even_edges(_dist_thresh, 1.0, max(1, round((1.0 - _dist_thresh) / 0.05)), decimals=2)
            _items_nd.append(show(hu.histogram_chart(
                _jaccard, _j_edges, x_title="Jaccard similarity", colour=C_NEAR_DUP, dark=dark_mode.value,
                title=(f"Jaccard distribution (scanned ≥ {_dist_thresh:.2f}; {int((_jaccard >= _thresh).sum()):,} "
                       f"pairs ≥ {_thresh:.2f}, the accordion threshold)"),
                over=False, decimals=2, stat_format=".2f")))
        if _pairs:
            # Full ticket text was never part of the cached pairs (see the cache function's
            # own docstring) -- looked up here by _row_idx from the uncached _nd_input,
            # for only the small top-N slice actually rendered as cards, not every pair found.
            _cards_nd = {}
            _shown = _pairs[:nd_top_n.value]
            _wanted_idx = {p["idx_a"] for p in _shown} | {p["idx_b"] for p in _shown}
            _text_by_idx = {
                _r["_row_idx"]: _r
                for _r in _nd_input.filter(pl.col("_row_idx").is_in(list(_wanted_idx))).iter_rows(named=True)
            }

            def _fmt(row: dict | None) -> str:
                if row is None:
                    return "*(text unavailable)*"
                subj = (row.get("_subject") or "").strip() if _has_subj else ""
                body = (row.get("_body") or "").strip() if _has_body else ""
                if subj or body:
                    return ((f"**Subject:** {subj}\n\n" if subj else "*(no subject)*\n\n")
                            + (f"**Body:** {body}" if body else "*(no body)*"))
                text = row.get("_text") or ""
                return text[:300] + ("…" if len(text) > 300 else "")

            for _i, _p in enumerate(_shown):
                _lbl = f"{_i + 1} · {_p['lang_a']}/{_p['lang_b']} · J={_p['jaccard']:.2f}"
                _cards_nd[_lbl] = mo.vstack([
                    mo.md(f"**A**\n" + _fmt(_text_by_idx.get(_p["idx_a"]))),
                    mo.md(f"**B**\n" + _fmt(_text_by_idx.get(_p["idx_b"]))),
                ], gap="0.5rem")
            _items_nd.append(mo.accordion(_cards_nd))
        else:
            _items_nd.append(mo.md(f"No pairs found with Jaccard >= {_thresh:.2f}."))

        _corpus_tabs[_corpus] = mo.vstack(_items_nd, gap="1rem")
        # Exposed (rather than left cell-local) so the closing interpretation section
        # can cite these exact figures instead of restating/recomputing them.
        near_dup_summary_by_corpus[_corpus] = {
            "n_sample": _n_sample,
            "n_pairs": _n_pairs,
            "n_all": _n_all,
            "thresh": _thresh,
            "dist_thresh": _dist_thresh,
        }

    mo.ui.tabs(_corpus_tabs)
    return (near_dup_summary_by_corpus,)


@app.cell
def _(
    C_STOPWORD,
    dark_mode,
    dq_sw_threshold,
    enriched_by_corpus,
    has_body_by_corpus,
    has_data,
    has_lang_by_corpus,
    has_subj_by_corpus,
    hu,
    mo,
    pl,
    show,
    spacy_sw_all: set[str],
    spacy_sw_sets: dict[str, set[str]],
    sw_top_n,
):
    """
    Stopword-dominated ticket audit: one tab per corpus.

    Tickets above the configurable threshold are typically boilerplate greetings,
    near-empty submissions, or formulaic messages with no discriminative signal. The per-ticket
    rate computation (Python-level, map_elements-shaped) is @mo.persistent_cache'd per corpus for
    the same reason as the TF-IDF vocabulary cell above: every loaded corpus is computed eagerly
    now, not just one active_dataset selection.
    """
    _thresh_sw = dq_sw_threshold.value

    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _has_lang = has_lang_by_corpus[_corpus]
        _has_subj = has_subj_by_corpus[_corpus]
        _has_body = has_body_by_corpus[_corpus]

        if not has_data(_enriched, "_text"):
            _corpus_tabs[_corpus] = mo.md("")
            continue

        # _row_idx is a stable join key back to _work (full ticket text, never cached) --
        # the cached function below returns only sw_rate/n_tokens per row, not the text
        # columns, since caching the full per-ticket text for every loaded corpus (tens of
        # thousands of rows) is what previously made the pickled cache entry large enough
        # to fail a ~393MB allocation and crash Pyodide's WASM heap outright (confirmed via
        # a real browser run: the fatal error's own traceback pointed at
        # polars.DataFrame.__getstate__/serialize, i.e. @mo.persistent_cache pickling this
        # function's return value for storage -- not anything WASM-bundling-related).
        _keep = ["_text"] + (["_language"] if _has_lang else []) + \
                (["_subject"] if _has_subj else []) + (["_body"] if _has_body else [])
        _work = _enriched.select(_keep).filter(
            pl.col("_text").is_not_null() & (pl.col("_text").str.len_chars() > 0)
        ).with_row_index("_row_idx")

        @mo.persistent_cache
        def _compute_sw_rates() -> pl.DataFrame:
            # Compute per-ticket stopword rate using the same whitespace tokenisation
            # as TF-IDF. map_elements is unavoidable here because stopword sets are
            # language-dependent Python sets, not expressible as Polars expressions.
            def _rate(text: str, lang: str | None) -> float | None:
                _sw = spacy_sw_sets.get(lang, spacy_sw_all) if lang else spacy_sw_all
                _ws = [w.strip(".,!?;:\"'()[]{}") for w in text.lower().split()
                       if w.strip(".,!?;:\"'()[]{}")]
                return round(sum(1 for w in _ws if w in _sw) / len(_ws), 3) if _ws else None

            _langs = _work["_language"].to_list() if _has_lang else [None] * len(_work)
            return _work.select(["_row_idx"]).with_columns([
                pl.Series("sw_rate", [_rate(t, l) for t, l in zip(_work["_text"], _langs)]),
                pl.Series("n_tokens", [len([w for w in t.lower().split()
                                            if w.strip(".,!?;:\"'()[]{}")]) for t in _work["_text"]]),
            ]).filter(pl.col("sw_rate").is_not_null())

        _rdf = _compute_sw_rates()

        # Bins of the threshold slider's step, so the audit threshold falls on a bin edge.
        _chart_rendered = show(hu.histogram_chart(
            _rdf["sw_rate"], hu.even_edges(0.0, 1.0, 20, decimals=2), title="Per-ticket stopword rate",
            x_title="Stopword share of a ticket's tokens", colour=C_STOPWORD, dark=dark_mode.value, over=False,
            decimals=2, stat_format=".2f"))

        # Only the (small, top-N-bounded) exceeding-threshold slice ever needs the actual
        # ticket text back -- joined from the uncached _work, not re-fetched from a cache.
        _exc = _rdf.filter(pl.col("sw_rate") >= _thresh_sw).sort("sw_rate", descending=True)
        _n_exc = len(_exc)
        _exc = _exc.head(sw_top_n.value).join(_work, on="_row_idx", how="left")

        _items5 = [
            _chart_rendered,
            mo.md(f"**{_n_exc:,} tickets** ({_n_exc / max(len(_rdf), 1):.1%}) "
                  f"have ≥ {_thresh_sw:.0%} stopword tokens."
                  + (" Review the cards below." if _n_exc else "")),
        ]
        if _n_exc > 0:
            _cards5 = {}
            for _i, _r in enumerate(_exc.iter_rows(named=True)):
                _subj = (_r.get("_subject") or "").strip()
                _body = (_r.get("_body") or "").strip()
                _lang = (_r.get("_language") or "?")
                _content = ((f"**Subject:** {_subj}\n\n" if _subj else "*(no subject)*\n\n")
                            + (f"**Body:**\n\n{_body}" if _body else "*(no body)*")
                            ) if (_subj or _body) else _r["_text"]
                _cards5[f"#{_i + 1} · {_r['sw_rate']:.0%} SW · {_r['n_tokens']} tokens · {_lang}"] = mo.md(_content)
            _items5.append(mo.accordion(_cards5))
        else:
            _items5.append(mo.callout(mo.md(f"✅ No tickets exceed the {_thresh_sw:.0%} threshold."), kind="success"))

        _corpus_tabs[_corpus] = mo.vstack(_items5, gap="1rem")

    mo.ui.tabs(_corpus_tabs)
    return


@app.cell
def _(mo):
    mo.md("""
    # 6 · Interpretation and Implications for Modelling

    The sections above chart what each corpus looks like; the three cells below state what
    that shape implies for training and evaluating a classifier on it. Each figure cited is
    read directly off the currently selected dataset and controls above, not recomputed
    separately, so it updates if the dataset or a threshold above is changed.
    """)
    return


@app.cell
def _(COL_LBL, enriched_by_corpus, hier_by_corpus, mo):
    """Label imbalance: one tab per corpus."""
    _corpus_tabs = {}
    for _corpus in sorted(enriched_by_corpus.keys()):
        _enriched = enriched_by_corpus[_corpus]
        _hier = hier_by_corpus[_corpus]
        _label_col = "_label_l1" if _hier and "_label_l1" in _enriched.columns else COL_LBL
        if _label_col not in _enriched.columns:
            _corpus_tabs[_corpus] = mo.md("")
            continue
        _counts = (
            _enriched.select(_label_col).drop_nulls()
            .group_by(_label_col).len().sort("len", descending=True)
        )
        if _counts.is_empty():
            _corpus_tabs[_corpus] = mo.md("")
            continue

        _total = _counts["len"].sum()
        _n_classes = len(_counts)
        _max_n = _counts["len"].max()
        _min_n = _counts["len"].min()
        _imbalance_ratio = _max_n / _min_n if _min_n else float("inf")
        _minority_class_pct = _min_n / _total
        _head_class, _head_n = _counts.row(0)
        _head_share = _head_n / _total

        _corpus_tabs[_corpus] = mo.md(f"""
        The {_n_classes} observed classes of `{_label_col}` split
        {_total:,} tickets with an imbalance ratio (largest class over smallest — the same
        definition `eda/data_statistics.py` uses) of **{_imbalance_ratio:.1f}** and a
        minority-class share of **{_minority_class_pct:.1%}**. The largest class, `{_head_class}`,
        accounts for **{_head_share:.1%}** of all tickets.

        A classifier that always predicted `{_head_class}` would reach {_head_share:.1%} accuracy
        on this split without learning anything about the other classes, which is part of why this
        project reports macro-averaged F1 rather than raw accuracy: macro-averaging weights every
        class equally regardless of its size, so a model that ignores the minority classes is
        penalised for it. A ratio this large also means those minority classes contribute few
        training examples per class, which stratified sampling can preserve proportionally but
        cannot turn into more examples.
        """)

    mo.vstack([mo.md("### Label imbalance"), mo.ui.tabs(_corpus_tabs)], gap="0.5rem")
    return


@app.cell
def _(mo, oov_stats_by_corpus):
    """Subword fragmentation: one tab per corpus."""
    _corpus_tabs = {}
    for _corpus in sorted(oov_stats_by_corpus.keys()):
        _oov_stats = oov_stats_by_corpus[_corpus]
        if not _oov_stats:
            _corpus_tabs[_corpus] = mo.md("")
            continue

        _rows_b = sorted(
            ((_mn, _s["overall"]) for _mn, _s in _oov_stats.items()),
            key=lambda item: item[1]["split"] / max(item[1]["total"], 1),
            reverse=True,
        )
        _worst_model, _worst_stats = _rows_b[0]
        _worst_rate = _worst_stats["split"] / max(_worst_stats["total"], 1)
        _worst_pieces = _worst_stats["pieces"] / max(_worst_stats["total"], 1)

        _corpus_tabs[_corpus] = mo.md(f"""
        {_worst_model} splits **{_worst_rate:.1%}** of whitespace
        words into more than one subword piece, averaging **{_worst_pieces:.2f}** pieces per word.
        ByT5 does not face this particular failure mode: it tokenises at the byte level, so it
        cannot produce an out-of-vocabulary word by construction, at the cost of longer sequences
        per ticket.

        Splitting a word into several subword pieces spreads the encoder's evidence about that word
        across several tokens instead of one. Frequent, heavy fragmentation concentrated on
        domain-specific terms or a particular language is a plausible contributor to any per-language
        or per-domain-term performance gap visible in the per-head results elsewhere in this project,
        though the comparison in this cell does not by itself establish that link — it would need to
        be checked against which tokens are actually driving misclassifications.
        """)

    mo.vstack([mo.md("### Subword fragmentation"), mo.ui.tabs(_corpus_tabs)], gap="0.5rem")
    return


@app.cell
def _(mo, near_dup_summary_by_corpus):
    """Near-duplicate contamination: one tab per corpus."""
    _corpus_tabs = {}
    for _corpus in sorted(near_dup_summary_by_corpus.keys()):
        _s = near_dup_summary_by_corpus[_corpus]
        _pct = _s["n_pairs"] / max(_s["n_sample"], 1)

        _corpus_tabs[_corpus] = mo.md(f"""
        Scanning **{_s['n_sample']:,}** tickets at a
        Jaccard threshold of **{_s['thresh']:.2f}** finds
        **{_s['n_pairs']:,}** near-duplicate pairs (**{_pct:.1%}** of the sample).

        A near-duplicate pair that straddles the train/test split lets the model see the test
        ticket's near-twin during training, which can inflate the reported test score without a
        matching gain on genuinely unseen tickets. The figure above is a lower bound at this
        notebook's sampling size and permutation count — MinHash LSH search is
        probability-approximate, not exhaustive — and it counts pairs within a random sample, not
        pairs that actually land on opposite sides of the trained models' real train/test split;
        stating a contamination rate for the trained models themselves would need that split
        assignment checked directly, which this notebook does not do.
        """)

    mo.vstack([mo.md("### Near-duplicate contamination"), mo.ui.tabs(_corpus_tabs)], gap="0.5rem")
    return


if __name__ == "__main__":
    app.run()
