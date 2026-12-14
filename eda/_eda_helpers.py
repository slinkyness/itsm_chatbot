"""eda/eda.py's chart/data helpers: the corpus-EDA charts, drawn with the five forms of
eda/_chart_forms.py (ranked bars from zero, annotated matrices, binned counts and strips for
distributions), the ticket-column parser, the section readings, and re-exports of the shared
primitives so eda.py reaches everything through one `hu` alias.

The class-share chart below is also drawn by eda/data_statistics.py (through
eda/_data_statistics_helpers.py); the ranked bars and histograms are the shared module's, so
every notebook shows a class distribution and a length distribution the same way.

A same-directory sibling of eda.py (`_filename.py`), the project's convention for notebook
helpers: marimo's WASM export bundles it as its own wheel. The shared chart primitives and
palette live once in eda/_chart_helpers.py and eda/_chart_forms.py; corpus constants come from
src/config/etl.py (stdlib-only closure), so nothing here is a mirror of code elsewhere.
scripts/precompute_eda_tok_stats.py imports `parse_ticket_columns` from here, so the frozen
tokenizer numbers are computed on exactly the text this notebook shows.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair, polars; first-party eda/_chart_forms.py, eda/_chart_helpers.py,
src/config/etl.py (+ the src/schema/corpus.py it imports).
"""

from __future__ import annotations

import math

import altair as alt
import polars as pl
import _chart_forms as cf
from _chart_helpers import (  # noqa: F401 - re-exported for eda.py's hu.* call sites
    CATEGORICAL,
    STATUS_COLORS,
    hex_to_rgb01,
    palette,
    register_altair_theme,
    theme_switch,
)

from src.config.etl import HIERARCHICAL_CONCATENATION  # noqa: F401 - re-exported, same reason

# A class distribution marks the classes that together hold these shares of the tickets.
COVERAGE_TARGETS = (0.8, 0.95)
# Up to this many rows a ranked bar chart keeps the forms' row height; above it, a tighter one.
_DENSE_ROWS = 30
_DENSE_STEP = 20
# Pixels per column of a binned count chart (the form draws each column 34 px wide).
_BIN_WIDTH = 40
FEASIBILITY_STATUS = {"absent from test": "danger", "thin for CV": "warn", "ok": "ok"}


# --------------------------------------------------------------------------------------
# Data helpers
# --------------------------------------------------------------------------------------

def has_data(df: pl.DataFrame, col: str) -> bool:
    """True if `col` exists and has at least one non-null value."""
    return col in df.columns and df[col].null_count() < len(df)


def parse_ticket_columns(df: pl.DataFrame, raw_col: str) -> pl.DataFrame:
    """Split eda/eda.py's raw `<language> text [JOIN] subject` encoding (`raw_col`) into
    `_language`/`_text`/`_subject`/`_body` plus char/byte length columns. No-op when
    `raw_col` isn't present."""
    if raw_col not in df.columns:
        return df
    _raw = pl.col(raw_col).cast(pl.Utf8)
    return (
        df.with_columns(_raw.str.split_exact(">", 1).alias("_outer"))
        .with_columns(
            pl.col("_outer").struct.field("field_0").str.strip_chars("<").alias("_language"),
            pl.col("_outer").struct.field("field_1").str.strip_chars().alias("_text"),
        )
        .drop("_outer")
        .with_columns(pl.col("_text").str.split_exact("[JOIN]", 1).alias("_inner"))
        .with_columns(
            pl.col("_inner").struct.field("field_0").str.strip_chars().alias("_subject"),
            pl.col("_inner").struct.field("field_1").str.strip_chars().fill_null("").alias("_body"),
        )
        .drop("_inner")
        .with_columns(
            pl.col("_text").str.len_chars().alias("_text_len"),
            pl.col("_text").str.len_bytes().alias("_text_bytes"),
            pl.col("_subject").str.len_chars().alias("_subject_len"),
            pl.col("_subject").str.len_bytes().alias("_subject_bytes"),
            pl.col("_body").str.len_chars().alias("_body_len"),
            pl.col("_body").str.len_bytes().alias("_body_bytes"),
        )
        .with_columns(
            (pl.col("_subject_len") / pl.col("_text_len").replace(0, 1)).alias("_subject_ratio"),
        )
    )


def feasibility_counts(df: pl.DataFrame, col: str, frac: float, folds: int) -> pl.DataFrame:
    """Returns a frame with a `_status` column in {"absent from test", "thin for CV", "ok"}."""
    return (
        df.group_by(col).agg(pl.len().alias("n")).sort("n", descending=True)
        .with_columns((pl.col("n") * frac).floor().cast(pl.Int64).alias("n_test"))
        .with_columns((pl.col("n") - pl.col("n_test")).alias("n_trainval"))
        .with_columns(
            pl.when(pl.col("n_test") < 1).then(pl.lit("absent from test"))
            .when(pl.col("n_trainval") < folds).then(pl.lit("thin for CV"))
            .otherwise(pl.lit("ok")).alias("_status")
        )
    )


def class_counts(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Tickets per class of `col` (nulls a class of their own), most frequent first with ties by
    name, with each class's share, cumulative share and rank."""
    total = df.height
    return (df.group_by(col).agg(pl.len().alias("n"))
            .sort(["n", col], descending=[True, False], nulls_last=True)
            .with_columns((pl.col("n") / total).alias("share"),
                          (pl.col("n").cum_sum() / total).alias("cum_share"),
                          pl.int_range(1, pl.len() + 1).alias("rank")))


def top_and_bottom(frame: pl.DataFrame, max_rows: int) -> pl.DataFrame:
    """The first and last halves of `max_rows` rows of a ranked `frame` (all of it when shorter)."""
    if max_rows <= 0 or frame.height <= max_rows:
        return frame
    top = -(-max_rows // 2)
    return pl.concat([frame.head(top), frame.tail(max_rows - top)])


def for_each_language(df: pl.DataFrame, lang_col: str, fn) -> dict:
    """Calls fn(lc, sub_df) per language slice; {} if `lang_col` has no data."""
    if not has_data(df, lang_col):
        return {}
    return {
        lc: fn(lc, df.filter(pl.col(lang_col) == lc))
        for lc in sorted(df[lang_col].drop_nulls().unique().to_list())
    }


def _name(value) -> str:
    return "(missing)" if value is None else str(value)


def ink_on(fill: str) -> str:
    """Dark text on a light fill, white text on a dark one."""
    r, g, b = hex_to_rgb01(fill)
    return "#1A1A1A" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else "#FFFFFF"


# --------------------------------------------------------------------------------------
# Composites of the shared forms
# --------------------------------------------------------------------------------------

def _share_ceiling(top: float) -> float:
    """Upper end of a share axis: the largest share plus room for its printed value, in steps of
    0.2 from 0.4, so the axis ticks fall on tenths."""
    return min(1.0, max(0.4, round(math.ceil((top + 0.15) / 0.2) * 0.2, 1)))


def _step(rows: int) -> int:
    return cf.ROW_STEP if rows <= _DENSE_ROWS else _DENSE_STEP


def ranked_chart(frame: pl.DataFrame, *, title: str, x_title: str, colour: str, dark: bool,
                 share: bool = False, width: int = 300, tooltip=()):
    """`_chart_forms.ranked_bars`, dense rows drawn closer together."""
    return cf.ranked_bars(frame, title=title, x_title=x_title, colour=colour, dark=dark, share=share, width=width,
                          step=_step(frame.height), tooltip=tooltip)


def class_share_chart(df: pl.DataFrame, col: str, label: str, colour: str, dark: bool, *,
                      min_n: int = 0, max_classes: int = 40, width: int = 300):
    """Share of tickets per class of `col`, ranked, as bars from zero with each class's count and
    share printed; beside them the cumulative share, in blue up to the classes that hold the
    first of COVERAGE_TARGETS of the tickets, plain up to the second, dim in the long tail. With
    `min_n`, the count of a class below it is printed in vermillion. With more than
    `max_classes` classes, the top and bottom halves of that many are drawn. None when `col`
    holds nothing."""
    if df.is_empty() or col not in df.columns:
        return None
    p = palette(dark)
    counts = class_counts(df, col).with_columns(pl.col("cum_share").shift(1, fill_value=0.0).alias("before"))
    smallest, largest = int(counts["n"].min()), int(counts["n"].max())
    ratio = largest / max(smallest, 1)
    shape = "balanced" if ratio < 3 else ("mild" if ratio < 10 else "severe")
    shown = top_and_bottom(counts, max_classes)
    bars, cumulative = [], []
    for r in shown.iter_rows(named=True):
        name = _name(r[col])
        bars.append({"row": name, "value": r["share"], "n": r["n"], "colour": colour, "alarm": r["n"] < min_n,
                     "text": f"{r['n']:,}  ({cf.num(r['share'])})"})
        ink = (cf.BETTER_TEXT[dark] if r["before"] < COVERAGE_TARGETS[0]
               else p.ink if r["before"] < COVERAGE_TARGETS[1] else cf.DIM)
        cumulative.append({"row": name, "text": cf.num(r["cum_share"]), "colour": ink})
    cut = ""
    if shown.height < counts.height:
        top = -(-max_classes // 2)
        cut = f"  ·  top {top} and bottom {max_classes - top} shown"
    title = (f"{label}  ·  {counts.height} classes  ·  IR {ratio:.1f}x ({shape})  ·  "
             f"MCP {smallest / df.height:.1%}{cut}")
    order = [b["row"] for b in bars]
    step = _step(len(bars))
    tips = [alt.Tooltip("row:N", title=label), alt.Tooltip("n:Q", title="Tickets", format=","),
            alt.Tooltip("value:Q", title="Share", format=".3f")]
    panel = cf.bar_panel(pl.DataFrame(bars), order=order, x_title="Share of tickets", dark=dark,
                         domain=(0, _share_ceiling(float(shown["share"].max()))), title=title, width=width,
                         step=step, tooltip=tips)
    column = cf.text_column(pl.DataFrame(cumulative), order=order, title="Cumulative share", dark=dark,
                            width=110, step=step)
    return cf.row([panel, column], dark)


# The binning lives in the shared module, so every notebook bins the same way.
log_edges, even_edges, binned_counts = cf.log_edges, cf.even_edges, cf.binned_counts


def histogram_chart(values: pl.Series, edges: list[float], **kwargs):
    """`_chart_forms.histogram` at this notebook's bin width."""
    return cf.histogram(values, edges, bin_width=_BIN_WIDTH, **kwargs)


def group_strip_chart(df: pl.DataFrame, group_col: str, val_col: str, order: list, *, title: str, y_title: str,
                      colour: str, dark: bool, log: bool = False, value_format: str = ".2f",
                      domain: tuple[float, float] | None = None):
    """The spread of `val_col` per value of `group_col` (groups in `order`, then any others): a
    tick per ticket, the mean as a bold tick, and the group's median and ticket count above it.
    With `log`, a logarithmic axis on which a value below one (an empty subject or body) is drawn
    at one, else `domain` when given. None without values."""
    data = df.select(pl.col(group_col).cast(pl.Utf8).alias("category"),
                     pl.col(val_col).cast(pl.Float64).alias("value")).drop_nulls()
    if data.is_empty():
        return None
    present = set(data["category"].to_list())
    names = [str(o) for o in order if str(o) in present]
    names += sorted(present - set(names))
    stats = data.group_by("category").agg(pl.col("value").mean().alias("mean"),
                                          pl.col("value").median().alias("median"), pl.len().alias("n"))
    floor = 1.0 if log else -math.inf
    means = pl.DataFrame([{"category": r["category"], "mean": max(r["mean"], floor),
                           "text": f"median {format(r['median'], value_format)}\nn={r['n']:,}"}
                          for r in stats.iter_rows(named=True)])
    values = data.with_columns(pl.col("value").clip(lower_bound=floor) if log else pl.col("value"),
                               pl.lit(colour).alias("colour"))
    panel = cf.strip_panel(values, means, order=names, y_title=y_title,
                           dark=dark, domain=None if log else domain,
                           title=title, width=max(220, 76 * len(names)), height=260,
                           tooltip=[alt.Tooltip("category:N", title=" "),
                                    alt.Tooltip("value:Q", title=y_title, format=value_format)],
                           log=log, y_format=",.0f" if log else ".2f",
                           label_angle=-30 if any(len(n) > 9 for n in names) else 0)
    return cf.grid([panel], dark)


def cooc_chart(df: pl.DataFrame, col_a: str, col_b: str, label_a: str, label_b: str, title: str, dark: bool):
    """Share of tickets per value pair of two label columns as an annotated matrix on the 0 to 1
    ramp, the column with fewer classes across the top and both ranked by ticket count; a pair
    that never occurs stays blank. None when either column holds nothing."""
    if not (has_data(df, col_a) and has_data(df, col_b)):
        return None
    (x_col, x_label), (y_col, y_label) = sorted(
        [(col_a, label_a), (col_b, label_b)], key=lambda c: df[c[0]].n_unique())
    total = df.height
    cells = [{"x": _name(r[x_col]).replace(" ", "|"), "x_name": _name(r[x_col]), "y": _name(r[y_col]),
              "n": r["n"], "value": r["n"] / total, "text": cf.num(r["n"] / total)}
             for r in df.group_by([x_col, y_col]).agg(pl.len().alias("n")).iter_rows(named=True)]
    x_order = [_name(v).replace(" ", "|") for v in class_counts(df, x_col)[x_col].to_list()]
    y_order = [_name(v) for v in class_counts(df, y_col)[y_col].to_list()]
    return cf.grid([cf.matrix_panel(
        pl.DataFrame(cells), x_order=x_order, y_order=y_order, dark=dark, legend="Share of tickets", title=title,
        subtitle="cell = share of all tickets shown", x_title=x_label, y_title=y_label, step=76,
        height_step=30, tooltip=[alt.Tooltip("y:N", title=y_label), alt.Tooltip("x_name:N", title=x_label),
                                 alt.Tooltip("n:Q", title="Tickets", format=","),
                                 alt.Tooltip("value:Q", title="Share", format=".3f")])], dark)


def feasibility_chart(counts: pl.DataFrame, col: str, label: str, dark: bool, max_bars: int = 40):
    """Tickets per class (`feasibility_counts`) as ranked bars in the status colour, the top and
    bottom halves of `max_bars` classes; a class at risk prints its status and the tickets it
    keeps for test and for the CV folds, in vermillion."""
    p = palette(dark)
    rows = []
    for r in top_and_bottom(counts, max_bars).iter_rows(named=True):
        status = r["_status"]
        detail = "" if status == "ok" else f"  ·  {status} (test {r['n_test']:,}, train {r['n_trainval']:,})"
        rows.append({"row": _name(r[col]), "value": r["n"], "colour": p.status_colors[FEASIBILITY_STATUS[status]],
                     "text": f"{r['n']:,}{detail}", "alarm": status != "ok"})
    cut = f"  ·  top and bottom of {counts.height} classes" if counts.height > max_bars else ""
    return ranked_chart(pl.DataFrame(rows), title=f"{label}{cut}", x_title="Tickets", colour="", dark=dark)


def fragmentation_chart(rows: list[dict], dark: bool):
    """Subword split rate per language (rows) and tokeniser (columns) on the 0 to 1 ramp, each
    cell also printing the mean pieces per word. `rows` hold language, model, n, split_rate and
    mean_pieces."""
    if not rows:
        return None
    frame = pl.DataFrame([{"x": r["model"], "y": r["language"], "value": r["split_rate"], "n": r["n"],
                           "pieces": r["mean_pieces"],
                           "text": f"{cf.num(r['split_rate'])} split\n{cf.num(r['mean_pieces'])} pieces"}
                          for r in rows])
    return cf.grid([cf.matrix_panel(
        frame, x_order=list(dict.fromkeys(frame["x"].to_list())), y_order=sorted(set(frame["y"].to_list())),
        dark=dark, legend="Split rate", title="Subword split rate and mean pieces per word",
        subtitle="fill = share of whitespace words split into more than one piece", x_top=True, step=120,
        height_step=44, tooltip=[alt.Tooltip("y:N", title="Language"), alt.Tooltip("x:N", title="Tokeniser"),
                                 alt.Tooltip("value:Q", title="Split rate", format=".3f"),
                                 alt.Tooltip("pieces:Q", title="Mean pieces per word", format=".2f"),
                                 alt.Tooltip("n:Q", title="Words", format=",")])], dark)


# --------------------------------------------------------------------------------------
# Section readings: one or two sentences on what a section shows, computed from the frame it
# charts; "" when that frame has nothing to describe.
# --------------------------------------------------------------------------------------


def _value_name(value) -> str:
    return "(missing)" if value is None else f"`{value}`"


def _ranked_counts(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Row counts per value of `cols`, most frequent first (ties by value, so readings are stable)."""
    return (df.group_by(cols).agg(pl.len().alias("n"))
            .sort(["n", *cols], descending=[True] + [False] * len(cols), nulls_last=True))


def distribution_reading(df: pl.DataFrame, col: str, label: str, coverage: float = 0.8) -> str:
    """The most frequent class of `col`, how far it leads the next, and how many of the most
    frequent classes reach `coverage` of the tickets. Nulls count as a class, as in the charts."""
    if not has_data(df, col):
        return ""
    counts = _ranked_counts(df, [col])
    total = df.height
    top, top_n = counts[col][0], counts["n"][0]
    if counts.height == 1:
        return f"All {total:,} tickets shown have the same {label}, {_value_name(top)}."
    times = top_n / counts["n"][1]
    lead = "about as many tickets" if times < 1.05 else f"{times:.1f} times as many tickets"
    first = (f"{_value_name(top)} is the most frequent {label} ({top_n / total:.1%} of the {total:,} tickets shown), "
             f"with {lead} as the next one, {_value_name(counts[col][1])}.")
    needed = counts.filter(pl.col("n").cum_sum().shift(1, fill_value=0) < coverage * total).height
    covered = int(counts["n"].head(needed).sum()) / total
    return (f"{first} The {needed} most frequent of {counts.height} classes hold {covered:.1%} of them "
            f"(target {coverage:.0%}).")


def text_length_reading(df: pl.DataFrame) -> str:
    """Median text length, and where subject and body columns exist their medians and the median
    subject share, from `parse_ticket_columns`'s columns."""
    def _median(col: str) -> float | None:
        return float(df[col].median()) if has_data(df, col) else None

    text, subject, body, share = (_median(c) for c in ("_text_len", "_subject_len", "_body_len", "_subject_ratio"))
    if text is None:
        return ""
    first = f"The median ticket text is {text:,.0f} characters long."
    if subject is None or body is None:
        return first
    times = f" ({body / subject:.1f} times the subject)" if subject else ""
    tail = f", and the subject makes up a median {share:.1%} of the text" if share is not None else ""
    return (f"{first} The median subject is {subject:,.0f} characters and the median body {body:,.0f}{times}"
            f"{tail}.")


def ratio_by_group_reading(df: pl.DataFrame, group_col: str, group_label: str,
                           ratio_col: str = "_subject_ratio") -> str:
    """The groups with the highest and lowest median subject share, with their ticket counts."""
    if not (has_data(df, group_col) and has_data(df, ratio_col)):
        return ""
    groups = (df.select(group_col, ratio_col).drop_nulls()
              .group_by(group_col).agg(pl.col(ratio_col).median().alias("med"), pl.len().alias("n"))
              .sort(["med", group_col], descending=[True, False]))
    if groups.is_empty():
        return ""
    high, low = groups.row(0, named=True), groups.row(-1, named=True)
    lead = f"By {group_label}, the median subject share of the ticket text is"
    if groups.height == 1:
        return f"{lead} {high['med']:.1%} for the single group, {_value_name(high[group_col])} (n={high['n']:,})."
    if high["med"] == low["med"]:
        return f"{lead} {high['med']:.1%} in all {groups.height} groups."
    return (f"{lead} highest for {_value_name(high[group_col])} ({high['med']:.1%}, n={high['n']:,}) and lowest "
            f"for {_value_name(low[group_col])} ({low['med']:.1%}, n={low['n']:,}).")


def cooccurrence_reading(df: pl.DataFrame, col_a: str, col_b: str, label_a: str, label_b: str) -> str:
    """The most frequent value pair of two label columns and how many of the possible pairs occur."""
    if not (has_data(df, col_a) and has_data(df, col_b)):
        return ""
    pairs = _ranked_counts(df, [col_a, col_b])
    top = pairs.row(0, named=True)
    possible = df[col_a].n_unique() * df[col_b].n_unique()
    return (f"The most frequent {label_a} and {label_b} pair is {_value_name(top[col_a])} with "
            f"{_value_name(top[col_b])} ({top['n'] / df.height:.1%} of tickets); {pairs.height} of the "
            f"{possible} possible pairs occur.")


def feasibility_reading(counts: list[tuple[str, int, int, int]]) -> str:
    """Reading of a split-feasibility summary table. `counts` holds (dimension, n_ok, n_thin,
    n_missing) per row; dimensions without classes are left out."""
    rows = [(name, ok + thin + miss, thin, miss) for name, ok, thin, miss in counts if ok + thin + miss]
    if not rows:
        return ""
    total = sum(r[1] for r in rows)
    thin, miss = sum(r[2] for r in rows), sum(r[3] for r in rows)
    names = ", ".join(r[0] for r in rows)
    if not thin + miss:
        return (f"All {total} classes across {names} get at least one test ticket and enough remaining tickets "
                "for the CV folds.")
    worst = max(r[2] + r[3] for r in rows)
    worst_rows = " and ".join(f"{r[0]} ({r[2] + r[3]} of {r[1]})" for r in rows if r[2] + r[3] == worst)
    return (f"Of {total} classes across {names}, {miss} would be absent from test and {thin} thin for CV. "
            f"The most such classes are in {worst_rows}.")


def over_cap_reading(entries: list[tuple[str, pl.Series, int, str]]) -> str:
    """Share of tickets longer than each model's input cap. `entries` holds (model, lengths, cap,
    unit); a model without lengths is left out."""
    shares = []
    for model, lengths, cap, unit in entries:
        values = lengths.drop_nulls()
        if len(values):
            shares.append((float((values > cap).sum()) / len(values), model, f"{cap:,} {unit}"))
    if not shares:
        return ""
    if not any(s[0] for s in shares):
        return "No ticket is longer than the input cap of " + ", ".join(f"{m} ({c})" for _, m, c in shares) + "."
    shares.sort(key=lambda s: s[0], reverse=True)
    listed = ", ".join(f"{m} {share:.1%} (over {cap})" for share, m, cap in shares)
    if len(shares) == 1 or shares[0][0] == shares[1][0]:
        return f"Share of tickets longer than the input cap: {listed}."
    return f"The share of tickets longer than the input cap is largest for {shares[0][1]}: {listed}."
