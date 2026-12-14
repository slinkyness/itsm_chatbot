"""eda/data_statistics.py's chart/data helpers: the descriptive-statistics charts and
tables only that notebook draws (language shares per split and per class, input-length
coverage, the markdown table renderer), plus re-exports so the notebook reaches everything
through one `hu` alias.

Every chart is one of the five forms of eda/_chart_forms.py. The class-share and histogram
composites are eda/_eda_helpers.py's, re-exported here, so a class distribution and a length
distribution read the same in both notebooks.

A same-directory sibling of data_statistics.py (`_filename.py`), bundled by marimo's WASM
export as its own wheel. Shared chart primitives live once in eda/_chart_helpers.py and
eda/_chart_forms.py, the WASM-safe file read once in eda/_data_source.py, corpus constants in
src/config/etl.py.

`df_to_md_table` exists because `mo.ui.table`'s summary/search panels call back into the
kernel on mount, which a `--mode run` WASM export cannot answer (see its docstring).

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair, marimo (via _data_source), polars; first-party eda/_chart_forms.py,
eda/_chart_helpers.py, eda/_eda_helpers.py, eda/_data_source.py, src/config/etl.py
(+ src/schema/corpus.py).
"""

from __future__ import annotations

import altair as alt
import polars as pl
import _chart_forms as cf
from _chart_helpers import CATEGORICAL, theme_switch  # noqa: F401 - re-exported for hu.* call sites
from _data_source import read_text_any  # noqa: F401 - re-exported, same reason
from _eda_helpers import (  # noqa: F401 - re-exported, same reason
    class_share_chart,
    histogram_chart,
    ink_on,
    log_edges,
)

from src.config.etl import (  # noqa: F401 - re-exported, same reason
    ABSENT_LABEL,
    HIERARCHICAL_CONCATENATION,
)

# _chart_forms.stacked_panel prints a segment's share inside it from this share up; the
# narrower segments' shares are printed beside the bar instead.
_PRINTED_INSIDE = cf.PRINTED_INSIDE


# --------------------------------------------------------------------------------------
# Data/chart helpers
# --------------------------------------------------------------------------------------


def has_real_data(df: pl.DataFrame, col: str, absent_label) -> bool:
    """True if `col` exists and holds at least one value other than the absent label."""
    return col in df.columns and df[col].max() is not None and df[col].max() != absent_label


def decode(df: pl.DataFrame, col: str, vocab: dict[int, str]) -> pl.Series:
    """`col`'s encoded ids mapped back to label names via `vocab` (unknown ids -> null)."""
    return df[col].replace_strict(vocab, default=None)


def classes_for_coverage(df: pl.DataFrame, col: str, threshold: float = 0.8) -> tuple[int, float]:
    """(number of most-frequent classes covering `threshold` of rows, the share they cover)."""
    total = len(df)
    counts = (df.group_by(col).agg(pl.len().alias("n")).sort("n", descending=True)
              .with_columns((pl.col("n").cum_sum() / total).alias("cum_share"),
                            pl.int_range(1, pl.len() + 1).alias("rank")))
    _hit = counts.filter(pl.col("cum_share") >= threshold)
    if _hit.height == 0:
        return counts.height, float(counts["cum_share"][-1])
    return int(_hit["rank"][0]), float(_hit["cum_share"][0])


def _language_bars(rows: list[dict], *, title: str, lang_domain: list[str], lang_range: list[str], dark: bool,
                   x_title: str, width: int, step: int):
    """`rows` ({row, n, parts: [(language, count), ...]}) as 0-to-1 bars split by language,
    each language's share printed inside its segment; beside the bar the row's ticket count and
    the shares of the segments too narrow to print theirs."""
    present = {name for r in rows for name, _ in r["parts"]}
    names = [lang for lang in lang_domain if lang in present]
    fills = [lang_range[lang_domain.index(lang)] for lang in names]
    order = [r["row"] for r in rows]
    segments = cf.stacked_shares(rows)
    bars = cf.stacked_panel(segments, order=order, names=names, fills=fills,
                            inks=[ink_on(f) for f in fills], x_title=x_title, width=width, step=step)
    narrow = {r: ", ".join(f"{s['segment']} {s['text']}" for s in segments.filter(
        (pl.col("row") == r) & (pl.col("share") < _PRINTED_INSIDE)).iter_rows(named=True)) for r in order}
    counts = pl.DataFrame([{"row": r["row"], "text": f"{r['n']:,}" + (f"  ({narrow[r['row']]})" if narrow[r["row"]] else "")}
                           for r in rows])
    return cf.row([bars.properties(title=alt.TitleParams(title, anchor="start")),
                   cf.text_column(counts, order=order, title="Tickets (narrow shares)", dark=dark, width=230,
                                  step=step)], dark)


def language_split_chart(df: pl.DataFrame, lang_col: str, split_col: str, title: str,
                         lang_domain: list[str], lang_range: list[str], dark: bool):
    """Each split's tickets (train, then test) as one bar of language shares, languages in the
    order and colours of `lang_domain`/`lang_range`, which name every language `df` holds.
    None when `df` holds no split."""
    rows = []
    for split in ("train", "test"):
        part = df.filter(pl.col(split_col) == split)
        if part.is_empty():
            continue
        counts = dict(part.group_by(lang_col).agg(pl.len().alias("n")).iter_rows())
        rows.append({"row": split, "n": part.height,
                     "parts": [(lang, counts[lang]) for lang in lang_domain if lang in counts]})
    if not rows:
        return None
    return _language_bars(rows, title=title, lang_domain=lang_domain, lang_range=lang_range, dark=dark,
                          x_title="Share of the split's tickets", width=420, step=44)


def class_language_chart(df: pl.DataFrame, col: str, lang_col: str, title: str,
                         lang_domain: list[str], lang_range: list[str], dark: bool, max_classes: int = 20):
    """Each of the `max_classes` most frequent classes of `col` (ties by name, as
    `head_language_reading` counts them) as one bar of language shares, its ticket count
    beside it. None when `df` holds no class."""
    rows_df = df.drop_nulls([col, lang_col])
    if rows_df.is_empty():
        return None
    totals = (rows_df.group_by(col).agg(pl.len().alias("n")).sort(["n", col], descending=[True, False]))
    shown = totals.head(max_classes) if max_classes > 0 else totals
    per_language = rows_df.group_by([col, lang_col]).agg(pl.len().alias("n"))
    rows = []
    for r in shown.iter_rows(named=True):
        parts = per_language.filter(pl.col(col) == r[col])
        rows.append({"row": str(r[col]), "n": r["n"],
                     "parts": [(str(lang), int(parts.filter(pl.col(lang_col) == lang)["n"].sum()))
                               for lang in lang_domain if lang in set(parts[lang_col].to_list())]})
    cut = f"  ·  top {shown.height} of {totals.height} classes" if shown.height < totals.height else ""
    return _language_bars(rows, title=title + cut, lang_domain=lang_domain, lang_range=lang_range, dark=dark,
                          x_title="Share of the class's tickets", width=360, step=30)


def coverage_lines_chart(curve: pl.DataFrame, corpus: str, families: dict[str, str], dark: bool, limit: int = 256):
    """Share of tickets fully covered against max_seq_length for one corpus (`curve` columns
    corpus, family, max_seq_length, covered), one line per family in `families` ({label:
    colour}), the share at `limit` marked on each line; beside it each family's share at
    `limit` in its colour. None without rows for `corpus`."""
    rows = curve.filter(pl.col("corpus") == corpus)
    if rows.is_empty():
        return None
    frame = rows.select(pl.col("max_seq_length").alias("x"), pl.col("covered").alias("y"),
                        pl.col("family").alias("series"))
    at_limit = {r["series"]: r["y"] for r in frame.filter(pl.col("x") == limit).iter_rows(named=True)}
    names = [f for f in families if f in set(frame["series"].to_list())]
    marks = [{"x": limit, "y": at_limit[f], "shape": "circle", "size": 90, "filled": False, "colour": families[f]}
             for f in names if f in at_limit]
    lines = cf.lines_panel(
        frame, series={f: (families[f], []) for f in names},
        x_scale=alt.Scale(domain=[0, float(frame["x"].max())], nice=False), y_scale=alt.Scale(domain=[0, 1]),
        x_title="max_seq_length (tokens or bytes)", y_title="Share of tickets fully covered",
        x_axis=alt.Axis(values=list(range(0, int(frame["x"].max()) + 1, limit))),
        y_axis=alt.Axis(format=".1f", tickCount=5), dark=dark, marks=marks, title=corpus,
        subtitle=f"circles: share covered at {limit}", width=360, height=240,
        tooltip=[alt.Tooltip("series:N", title="Family"), alt.Tooltip("x:Q", title="max_seq_length"),
                 alt.Tooltip("y:Q", title="Covered", format=".3f")])
    legend = pl.DataFrame([{"row": f, "text": f"{f}: {cf.num(at_limit[f])}" if f in at_limit else f,
                            "colour": families[f]} for f in names])
    return cf.row([lines, cf.text_column(legend, order=names, title=f"Covered at {limit}", dark=dark, width=170,
                                         step=24)], dark)


def _extremes(values: dict[str, float]) -> tuple[str, float, str, float]:
    """(name of the highest, its value, name of the lowest, its value) of a non-empty map; names
    that share a value are joined, so a tie is never reported as one winner."""
    high, low = max(values.values()), min(values.values())
    return (
        " and ".join(n for n, v in values.items() if v == high), high,
        " and ".join(n for n, v in values.items() if v == low), low,
    )


def head_language_reading(df: pl.DataFrame, col: str, split_col: str, lang_col: str,
                          max_classes: int = 20) -> str:
    """Reading of one head's per-language breakdown (`class_language_chart` per split): the most
    frequent language overall and the range of its share inside the classes each chart draws."""
    if df.is_empty() or not {col, split_col, lang_col} <= set(df.columns):
        return ""
    rows = df.drop_nulls([col, lang_col])
    if rows.is_empty():
        return ""
    language = (rows.group_by(lang_col).agg(pl.len().alias("n"))
                .sort(["n", lang_col], descending=[True, False])[lang_col][0])
    parts = []
    for split in ("train", "test"):
        part = rows.filter(pl.col(split_col) == split)
        if part.is_empty():
            continue
        classes = (part.group_by(col)
                   .agg(pl.len().alias("n"), (pl.col(lang_col) == language).mean().alias("share"))
                   .sort(["n", col], descending=[True, False]).head(max_classes))
        low, high = float(classes["share"].min()), float(classes["share"].max())
        if classes.height == 1:
            parts.append(f"{high:.1%} of the single class in {split}")
        else:
            parts.append(f"{low:.1%} to {high:.1%} across the {classes.height} classes shown in {split}")
    if not parts:
        return ""
    return f"`{language}` is the most frequent language label; its share of a class is {', and '.join(parts)}."


def language_reading(frames: dict[str, pl.DataFrame], lang_col: str = "language",
                     split_col: str = "_split") -> str:
    """One sentence per corpus with more than one language: the most frequent language label, its
    share of each split and how far it leads the next one."""
    sentences = []
    for corpus, df in frames.items():
        if df.is_empty() or lang_col not in df.columns:
            continue
        counts = (df.drop_nulls(lang_col).group_by(lang_col).agg(pl.len().alias("n"))
                  .sort(["n", lang_col], descending=[True, False]))
        if counts.height < 2:
            continue
        top, second = counts[lang_col][0], counts[lang_col][1]
        shares = []
        for split in ("train", "test"):
            part = df.filter(pl.col(split_col) == split)
            if not part.is_empty():
                shares.append(f"{part.filter(pl.col(lang_col) == top).height / part.height:.1%} of {split}")
        detail = f" ({', '.join(shares)})" if shares else ""
        sentences.append(
            f"In **{corpus}**, `{top}` is the most frequent language label{detail}, with "
            f"{counts['n'][0] / counts['n'][1]:.1f} times as many tickets as the next one, `{second}`."
        )
    return " ".join(sentences)


def length_reading(frames: dict[str, pl.DataFrame]) -> str:
    """Reading of the text-length histograms: median full-text bytes and the share of tickets the
    input cap shortened, compared across the corpora shown. `frames` hold `full` and `truncated`."""
    medians, rates = {}, {}
    for corpus, df in frames.items():
        if df.is_empty() or not {"full", "truncated"} <= set(df.columns):
            continue
        median = df["full"].str.len_bytes().median()
        if median is None:
            continue
        medians[corpus] = float(median)
        rates[corpus] = df.filter(pl.col("full") != pl.col("truncated")).height / df.height
    if not medians:
        return ""
    if len(medians) == 1:
        corpus = next(iter(medians))
        return (f"The median full text in **{corpus}** is {medians[corpus]:,.0f} bytes, and the input cap "
                f"shortens {rates[corpus]:.1%} of its tickets.")
    long_name, long_value, short_name, short_value = _extremes(medians)
    if long_value == short_value:
        first = f"The median full text is {long_value:,.0f} bytes in every corpus."
    else:
        times = f" ({long_value / short_value:.1f} times as long)" if short_value else ""
        first = (f"The median full text is longest in **{long_name}** at {long_value:,.0f} bytes, against "
                 f"{short_value:,.0f} bytes in **{short_name}**{times}.")
    high_name, high, low_name, low = _extremes(rates)
    if high == low:
        return f"{first} The input cap shortens {high:.1%} of tickets in every corpus."
    return (f"{first} The input cap shortens a larger share of tickets in **{high_name}** ({high:.1%}) than in "
            f"**{low_name}** ({low:.1%}).")


def coverage_reading(table: pl.DataFrame, limit: int = 256) -> str:
    """One sentence per corpus of the coverage table: which model families fit the most and the
    fewest tickets whole at `limit` positions (the table's percentage strings)."""
    column = f"covered_{limit}"
    if table.is_empty() or not {"corpus", "family", column} <= set(table.columns):
        return ""
    sentences = []
    for corpus in table["corpus"].unique(maintain_order=True):
        rows = table.filter((pl.col("corpus") == corpus) & pl.col(column).is_not_null())
        if rows.is_empty():
            continue
        shares = {r["family"]: float(r[column].rstrip("%")) for r in rows.iter_rows(named=True)}
        high_name, high, low_name, low = _extremes(shares)
        if high == low:
            sentences.append(f"In **{corpus}**, {high:.1f}% of tickets fit whole into {limit} positions for "
                             "every family.")
        else:
            sentences.append(f"In **{corpus}**, the share of tickets that fit whole into {limit} positions is "
                             f"highest for {high_name}, {high:.1f}%, and lowest for {low_name}, {low:.1f}%.")
    return " ".join(sentences)


def sizing_reading(table: pl.DataFrame) -> str:
    """Reading of the §6 summary tables: the corpus with the most tickets and the one with the
    longest median full text."""
    needed = {"corpus", "n_total", "median_bytes_full"}
    if table.is_empty() or not needed <= set(table.columns):
        return ""
    sizes = {r["corpus"]: r["n_total"] for r in table.iter_rows(named=True)}
    medians = {r["corpus"]: r["median_bytes_full"] for r in table.iter_rows(named=True)
               if r["median_bytes_full"] is not None}
    if len(sizes) == 1:
        corpus = next(iter(sizes))
        return f"**{corpus}** holds {sizes[corpus]:,} tickets."
    big_name, big, small_name, small = _extremes(sizes)
    if big == small:
        first = f"Every corpus holds {big:,} tickets."
    else:
        times = f", {big / small:.1f} times as many as **{small_name}** ({small:,})" if small else ""
        first = f"**{big_name}** has the most tickets ({big:,}){times}."
    if len(medians) < 2:
        return first
    long_name, long_value, _, short_value = _extremes(medians)
    if long_value == short_value:
        return f"{first} The median full text is {long_value:,.0f} bytes in every corpus."
    return f"{first} The median full text is longest in **{long_name}** ({long_value:,.0f} bytes)."


def imbalance_reading(table: pl.DataFrame) -> str:
    """Reading of the label-distribution table: the highest and lowest pooled imbalance ratio."""
    needed = {"corpus", "label_column", "split", "imbalance_ratio"}
    if table.is_empty() or not needed <= set(table.columns):
        return ""
    pooled = table.filter((pl.col("split") == "pooled") & pl.col("imbalance_ratio").is_not_null())
    if pooled.is_empty():
        return ""
    ratios = {f"`{r['label_column']}` in **{r['corpus']}**": r["imbalance_ratio"]
              for r in pooled.iter_rows(named=True)}
    high_name, high, low_name, low = _extremes(ratios)
    if len(ratios) == 1 or high == low:
        return (f"Pooled over train and test, the largest class of {high_name} holds {high:.1f} times as many "
                "tickets as its smallest.")
    return (f"Pooled over train and test, the imbalance ratio is highest for {high_name} ({high:.1f}x) and lowest "
            f"for {low_name} ({low:.1f}x).")


def df_to_md_table(df: pl.DataFrame) -> str:
    """Small Polars DataFrame -> a markdown table string, for display via
    mo.md(...) instead of mo.ui.table(...). mo.ui.table's default column-summary/search panels each
    call back into the kernel on mount (get_column_summaries / search RPCs),
    and in a --mode run WASM export those RPCs have nothing live to answer them
    with on initial load (confirmed directly via a real browser run:
    CellNotInitializedError, one per table). The underscore-prefixed
    `_internal_lazy=True` constructor arg does silence it, but at a real cost --
    every table then shows a "Preview data" button instead of its contents
    until clicked, which defeats the point for the handful-of-rows summary
    tables this notebook uses mo.ui.table for (no sort/filter/selection value
    at this size anyway). A markdown table has no RPC dependency at all and
    renders immediately, matching every other small summary table already
    shown this way elsewhere in this notebook.
    """
    cols = df.columns
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    rows = []
    for row in df.iter_rows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:.4g}")
            elif v is None:
                cells.append("")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])
