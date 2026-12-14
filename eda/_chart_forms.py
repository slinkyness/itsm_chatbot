"""The five chart forms the eda/ notebooks present results with, so every page reads the same way.

1. `interval_panel`: one value per row with its 95 % interval. Dot = mean, bar = interval, thin
   ticks = single runs or seed copies, hollow dot = no interval; optional bold tick (a one-sided
   bound), reference rules, a shaded zone and a printed value column.
2. `matrix_panel`: cells with a printed value, filled on a fixed 0 to 1 ramp (a share or a score)
   or by verdict (blue with a glyph = row higher, vermillion = row lower, outline only = no
   difference shown); dashed, greyed cells are shown but not interpreted.
3. `bar_panel`: bars from zero, ranked (one per row, value printed at its end) or stacked shares
   (each segment's share printed inside it).
4. `strip_panel`: the spread of single values per category, each a tick, with the mean as a bold
   tick, optionally joined across an ordered axis, and a text above each category; or
   `count_panel`: counts of an integer quantity as columns.
5. `lines_panel`: series over a quantity, with marked points tagged in place.

Conventions: one colour per model family (src/schema/display_names.py), verdicts in Okabe-Ito blue
and vermillion and always with a glyph, values printed beside the marks so nothing needs
hovering. A panel is returned unthemed; `grid` lays panels out and applies the one theme
(_chart_helpers.apply_chart_theme), background included.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair, polars; first-party eda/_chart_helpers.py.
"""

from __future__ import annotations

import json
import math
from typing import Sequence

import altair as alt
import polars as pl
from _chart_helpers import BACKGROUND, apply_chart_theme, palette

# Okabe-Ito blue / vermillion: readable with red-green colour blindness. Blue text on the dark
# background needs the lighter sky blue.
BETTER, WORSE = "#0072B2", "#D55E00"
BETTER_TEXT = {False: "#0072B2", True: "#56B4E9"}
DIM = "#8A9099"
# Sequential fill, light to dark on the light theme and dark to light on the dark one, so the
# larger value is always the more salient cell.
RAMP = {False: ["#EAF2FB", "#08519C"], True: ["#1E2F45", "#9ECAE1"]}
# The fill of a neutral part of a whole (a question asked, a label the customer could confirm).
NEUTRAL_FILL = {False: "#C9CED6", True: "#4A4F57"}
VERDICTS = ("row scores higher", "no difference shown", "row scores lower")
GLYPHS = {"row scores higher": "▲ ", "row scores lower": "▼ ", "no difference shown": ""}
ROW_STEP = 28
# A stacked segment narrower than this share has no room for its printed value.
PRINTED_INSIDE = 0.06


def num(value: float | None, signed: bool = False) -> str:
    """Two decimals, three when two would round a non-zero value to zero; a true minus sign."""
    if value is None:
        return ""
    decimals = 3 if value != 0 and abs(value) < 0.005 else 2
    text = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
    return text.replace("-", "−")


def interval_text(mean: float, lo: float | None, hi: float | None, signed: bool = False) -> str:
    """'0.85  [0.84, 0.86]', or '0.85  (no interval)'."""
    if lo is None or hi is None:
        return f"{num(mean, signed)}  (no interval)"
    return f"{num(mean, signed)}  [{num(lo, signed)}, {num(hi, signed)}]"


def equal_spans(values: dict[str, list[float]], step: float = 0.05, pad: float = 0.01,
                ceiling: float | None = 1.0) -> dict[str, tuple[float, float]]:
    """One (low, high) per panel, all of the same width, each starting where its own values lie,
    so a gap looks the same size in every panel. A panel whose span would cross `ceiling` is
    anchored at it."""
    raw = {}
    for key, vals in values.items():
        vals = [v for v in vals if v is not None]
        lo, hi = (min(vals) - pad, max(vals) + pad) if vals else (0.0, step)
        raw[key] = (math.floor(lo / step) * step, math.ceil(hi / step) * step)
    span = max((hi - lo for lo, hi in raw.values()), default=step)
    out = {}
    for key, (lo, _) in raw.items():
        if ceiling is not None:
            lo = min(lo, ceiling - span)
        out[key] = (lo, lo + span)
    return out


def _ticks(lo: float, hi: float) -> list[float]:
    step = 0.10 if hi - lo > 0.25 else 0.05 if hi - lo > 0.06 else 0.01
    first = math.ceil(round(lo / step, 6)) * step
    return [round(first + step * i, 3) for i in range(int((hi - first) / step + 1e-9) + 1)]


def _label_colour(dimmed: list[str], ink: str) -> alt.ExprRef:
    """Axis labels in `ink`, dimmed for the rows named in `dimmed` (not run yet)."""
    return alt.ExprRef(expr=f"indexof({json.dumps(dimmed)}, datum.label) >= 0 ? '{DIM}' : '{ink}'")


# ----------------------------------------------------------------------------------------------
# 1. Interval dots
# ----------------------------------------------------------------------------------------------


def interval_panel(
    frame: pl.DataFrame, *, order: list[str], domain: tuple[float, float], x_title: str, dark: bool,
    ticks: pl.DataFrame | None = None, bound: str | None = None, rules: Sequence[dict] = (),
    zone: tuple[float, float, str] | None = None, title: str = "", y_labels: bool = True,
    signed: bool = False, value_column: bool = True, width: int = 250, step: int = ROW_STEP,
    tooltip: Sequence = (),
):
    """Rows of `frame` (columns row, mean, lo, hi, colour; optional label, ink, lane): the
    interval as a bar, the mean as a dot (hollow where there is no interval), `ticks` (row,
    value, colour) as thin ticks, `bound` as a bold tick, `rules` as labelled vertical lines
    ({x, label, colour, dash}), `zone` (from, to, colour) shaded. Rows of `order` without data
    read "not run yet". The x scale extends past `domain` by half its width for the value
    column."""
    p = palette(dark)
    lo, hi = domain
    span = hi - lo
    x_scale = alt.Scale(domain=[lo, hi + (span * 0.5 if value_column else 0.0)], nice=False)
    present = set(frame["row"].to_list()) if not frame.is_empty() else set()
    missing = [r for r in order if r not in present]
    y = alt.Y("row:N", sort=order, title=None, scale=alt.Scale(domain=order),
              axis=alt.Axis(labelLimit=220, labelColor=_label_colour(missing, p.axis_label)) if y_labels
              else alt.Axis(labels=False, ticks=False, domain=False))
    offset = {"yOffset": alt.YOffset("lane:Q", scale=None)} if "lane" in frame.columns else {}
    axis = alt.Axis(values=_ticks(lo, hi), format="+.2f" if signed else ".2f", domain=False,
                    labelExpr="datum.value == 0 ? '0' : datum.label" if signed else "datum.label")
    colour = alt.Color("colour:N", scale=None)
    tips = list(tooltip) or [alt.Tooltip("row:N", title=" "), alt.Tooltip("mean:Q", title="Value", format=".3f"),
                             alt.Tooltip("lo:Q", title="95 % interval from", format=".3f"),
                             alt.Tooltip("hi:Q", title="95 % interval to", format=".3f")]
    layers = []
    if zone is not None:
        layers.append(alt.Chart(pl.DataFrame({"x": [zone[0]], "x2": [zone[1]]})).mark_rect(
            color=zone[2], opacity=0.12).encode(x=alt.X("x:Q", scale=x_scale), x2="x2:Q"))
    for k, rule in enumerate(rules):
        line = alt.Chart(pl.DataFrame({"x": [rule["x"]], "label": [rule.get("label", "")]}))
        layers.append(line.mark_rule(color=rule.get("colour", p.axis_label), strokeDash=rule.get("dash", []),
                                     strokeWidth=rule.get("width", 1.5)).encode(x=alt.X("x:Q", scale=x_scale)))
        if rule.get("label"):
            layers.append(line.mark_text(fontSize=10, baseline="bottom", dy=-2 - 12 * k,
                                         color=rule.get("colour", p.axis_label)).encode(
                x=alt.X("x:Q", scale=x_scale), y=alt.value(0), text="label:N"))
    with_interval = frame.filter(pl.col("lo").is_not_null() & pl.col("hi").is_not_null()) if not frame.is_empty() else frame
    layers.append(alt.Chart(with_interval).mark_rule(strokeWidth=7, opacity=0.4, strokeCap="butt").encode(
        x=alt.X("lo:Q", scale=x_scale, axis=axis, title=x_title), x2="hi:Q", y=y, color=colour, **offset))
    if ticks is not None and not ticks.is_empty():
        layers.append(alt.Chart(ticks).mark_tick(orient="vertical", thickness=1.5, size=16).encode(
            x=alt.X("value:Q", scale=x_scale), y=y, color=alt.Color("colour:N", scale=None),
            tooltip=[alt.Tooltip("row:N", title=" "), alt.Tooltip("value:Q", title="Single run", format=".3f")]))
    if bound is not None:
        layers.append(alt.Chart(frame).mark_tick(thickness=3, size=22, color=p.ink).encode(
            x=alt.X(f"{bound}:Q", scale=x_scale), y=y))
    # A dot without an interval is hollow, its ring in the row's colour.
    layers.append(alt.Chart(frame).mark_point(size=60, strokeWidth=1.5, opacity=1).encode(
        x=alt.X("mean:Q", scale=x_scale), y=y, tooltip=tips,
        stroke=alt.condition("datum.lo != null", alt.value(p.ink), alt.Color("colour:N", scale=None)),
        fill=alt.condition("datum.lo != null", alt.Color("colour:N", scale=None), alt.value(BACKGROUND[bool(dark)])),
        **offset))
    if value_column and not frame.is_empty():
        labelled = frame.with_columns(pl.lit(hi + span * 0.04).alias("label_x"))
        if "label" not in labelled.columns:
            labelled = labelled.with_columns(pl.struct("mean", "lo", "hi").map_elements(
                lambda r: interval_text(r["mean"], r["lo"], r["hi"], signed), return_dtype=pl.Utf8).alias("label"))
        ink = alt.Color("ink:N", scale=None) if "ink" in labelled.columns else alt.value(p.ink)
        layers.append(alt.Chart(labelled).mark_text(align="left", fontSize=11).encode(
            x=alt.X("label_x:Q", scale=x_scale), y=y, text="label:N", color=ink, **offset))
    if missing and value_column:
        layers.append(alt.Chart(pl.DataFrame({"row": missing, "x": [hi + span * 0.04] * len(missing)})).mark_text(
            align="left", fontSize=11, fontStyle="italic", color=DIM).encode(
            x=alt.X("x:Q", scale=x_scale), y=y, text=alt.value("not run yet")))
    return alt.layer(*layers).properties(
        width=width, height=alt.Step(step),
        title=alt.TitleParams(title, anchor="start", offset=12 + 12 * len([r for r in rules if r.get("label")])))


# ----------------------------------------------------------------------------------------------
# 2. Annotated matrix
# ----------------------------------------------------------------------------------------------


def verdict_of(diff: float, shown: bool) -> str:
    return ("row scores higher" if diff > 0 else "row scores lower") if shown else "no difference shown"


def matrix_panel(
    frame: pl.DataFrame, *, x_order: list[str], y_order: list[str], dark: bool, fill: str = "value",
    legend: str = "", title: str = "", subtitle: str = "", x_title: str | None = None,
    y_title: str | None = None, step: int = 46, height_step: int | None = None, x_top: bool = False,
    tooltip: Sequence = (),
):
    """Cells of `frame` (columns x, y, text; `fill` = "value" for a 0 to 1 ramp or "verdict" for
    the verdict colours; optional faint (shown, not interpreted) and outline (drawn boxed, the
    diagonal of a confusion matrix)). A "|" in an x label breaks it over lines."""
    p = palette(dark)
    x = alt.X("x:N", sort=x_order, title=x_title,
              axis=alt.Axis(orient="top" if x_top else "bottom", labelAngle=0, labelExpr="split(datum.label, '|')",
                            ticks=False, domain=False, labelLimit=140, labelPadding=6, labelLineHeight=13))
    y = alt.Y("y:N", sort=y_order, title=y_title, axis=alt.Axis(labelLimit=220, ticks=False, domain=False, labelPadding=8))
    frame = frame.with_columns(
        *([] if "faint" in frame.columns else [pl.lit(False).alias("faint")]),
        *([] if "outline" in frame.columns else [pl.lit(False).alias("outline")]),
    )
    if fill == "verdict":
        frame = frame.with_columns(pl.col("verdict").replace_strict(
            {"row scores higher": "#FFFFFF", "row scores lower": "#1A1A1A", "no difference shown": p.ink}).alias("ink"))
        colour = alt.Color("verdict:N", legend=alt.Legend(title=None, orient="bottom", symbolType="square"),
                           scale=alt.Scale(domain=list(VERDICTS), range=[BETTER, "rgba(0,0,0,0)", WORSE]))
        cells = alt.Chart(frame).mark_rect(cornerRadius=4, stroke=DIM, strokeWidth=1).encode(
            x=x, y=y, color=colour, **({"tooltip": list(tooltip)} if tooltip else {}))
        layers = [cells]
    else:
        light = (pl.col("value") > 0.55) if not dark else (pl.col("value") <= 0.75)
        frame = frame.with_columns(
            pl.when(pl.col("faint")).then(pl.lit(DIM)).when(pl.col("value").is_null()).then(pl.lit(p.ink))
            .when(light).then(pl.lit("#FFFFFF"))
            .otherwise(pl.lit("#1C1D21")).alias("ink"))
        shaded, faint = frame.filter(~pl.col("faint") & pl.col("value").is_not_null()), frame.filter(pl.col("faint"))
        layers = [
            alt.Chart(frame).mark_rect(fill=None, stroke=p.axis_grid, strokeWidth=0.5).encode(x=x, y=y),
            alt.Chart(shaded).mark_rect(stroke=p.axis_grid, strokeWidth=1).encode(
                x=x, y=y, color=alt.Color("value:Q", scale=alt.Scale(range=RAMP[dark], domain=[0, 1]),
                                          legend=alt.Legend(title=legend, format=".1f")),
                **({"tooltip": list(tooltip)} if tooltip else {})),
            alt.Chart(faint).mark_rect(fill=None, stroke=p.axis_grid, strokeDash=[3, 3]).encode(x=x, y=y),
            alt.Chart(frame.filter(pl.col("outline"))).mark_rect(fill=None, stroke=p.ink, strokeWidth=2).encode(x=x, y=y),
        ]
    # One text layer per ink: a colour field next to the fill's scale would merge into it.
    written = frame.filter(pl.col("text") != "")
    for ink in written["ink"].unique().to_list():
        layers.append(alt.Chart(written.filter(pl.col("ink") == ink)).mark_text(
            fontSize=11 if step >= 40 else 10, lineBreak="\n", color=ink).encode(x=x, y=y, text="text:N"))
    return alt.layer(*layers).properties(
        width=alt.Step(step), height=alt.Step(height_step or step),
        title=alt.TitleParams(title, subtitle=subtitle, anchor="start", subtitleColor=p.axis_label, fontSize=13))


# ----------------------------------------------------------------------------------------------
# 3. Bars from zero
# ----------------------------------------------------------------------------------------------


def bar_panel(frame: pl.DataFrame, *, order: list[str], x_title: str, dark: bool, domain: tuple[float, float] = (0, 1),
              title: str = "", width: int = 300, step: int = ROW_STEP, tooltip: Sequence = (),
              axis_format: str = ".1f"):
    """Ranked bars (columns row, value, colour, text): one bar per row from zero, its text at the
    end, in vermillion where the column `alarm` is true; `axis_format` formats the axis (",.0f"
    for counts and hours)."""
    p = palette(dark)
    if "alarm" not in frame.columns:
        frame = frame.with_columns(pl.lit(False).alias("alarm"))
    y = alt.Y("row:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False))
    x = alt.X("value:Q", scale=alt.Scale(domain=list(domain), nice=False), title=x_title,
              axis=alt.Axis(format=axis_format, tickCount=5, grid=True))
    return alt.layer(
        alt.Chart(frame).mark_bar(size=14, cornerRadiusEnd=2).encode(
            x=x, y=y, color=alt.Color("colour:N", scale=None), **({"tooltip": list(tooltip)} if tooltip else {})),
        alt.Chart(frame).mark_text(align="left", dx=6, fontSize=11).encode(
            x=x, y=y, text="text:N", color=alt.condition("datum.alarm", alt.value(WORSE), alt.value(p.ink))),
    ).properties(width=width, height=alt.Step(step), title=alt.TitleParams(title, anchor="start"))


def stacked_shares(rows: list[dict]) -> pl.DataFrame:
    """Rows {row, n, parts: [(segment, count), ...]} as end-to-end segments: start, end, middle,
    share and its printed text."""
    out = []
    for r in rows:
        start = 0.0
        for name, count in r["parts"]:
            share = count / r["n"] if r["n"] else 0.0
            out.append({"row": r["row"], "segment": name, "count": count, "share": share,
                        "start": start, "end": start + share, "mid": start + share / 2, "text": num(share)})
            start += share
    return pl.DataFrame(out)


def stacked_panel(segments: pl.DataFrame, *, order: list[str], names: list[str], fills: list[str], inks: list[str],
                  x_title: str, width: int = 420, step: int = 44):
    """Rows of 0-to-1 bars split into `stacked_shares` segments, a segment's share printed inside
    when it is wide enough."""
    y = alt.Y("row:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False, labelPadding=8))
    x = alt.X("start:Q", scale=alt.Scale(domain=[0, 1], nice=False), title=x_title,
              axis=alt.Axis(format=".1f", tickCount=5, grid=False))
    bars = alt.Chart(segments).mark_bar(height=26).encode(
        x=x, x2="end:Q", y=y,
        color=alt.Color("segment:N", scale=alt.Scale(domain=names, range=fills),
                        legend=alt.Legend(orient="top", title=None, direction="horizontal", columns=len(names),
                                          labelLimit=280)),
        tooltip=[alt.Tooltip("row:N", title=" "), alt.Tooltip("segment:N", title="Part"),
                 alt.Tooltip("count:Q", title="Count", format=","), alt.Tooltip("share:Q", title="Share", format=".3f")])
    inked = segments.filter(pl.col("share") >= PRINTED_INSIDE).with_columns(
        pl.col("segment").replace_strict(dict(zip(names, inks))).alias("ink"))
    text = alt.Chart(inked).mark_text(fontSize=12, fontWeight="bold").encode(
        x="mid:Q", y=y, text="text:N", color=alt.Color("ink:N", scale=None))
    return alt.layer(bars, text).properties(width=width, height=alt.Step(step))


def text_column(frame: pl.DataFrame, *, order: list[str], title: str, dark: bool, width: int = 180, step: int = 44):
    """Text beside a chart, one line per row (columns row, text; optional colour; bold, for the
    whole column), pinned to the column's left edge."""
    colour = alt.Color("colour:N", scale=None) if "colour" in frame.columns else alt.value(palette(dark).ink)
    bold = bool(frame["bold"].any()) if "bold" in frame.columns else False
    return alt.Chart(frame).mark_text(align="left", fontSize=12, lineBreak="\n", fontWeight="bold" if bold else "normal").encode(
        x=alt.value(0), y=alt.Y("row:N", sort=order, axis=None), text="text:N", color=colour,
    ).properties(width=width, height=alt.Step(step), title=alt.TitleParams(title, fontSize=11, anchor="start"))


# ----------------------------------------------------------------------------------------------
# 4. Distributions
# ----------------------------------------------------------------------------------------------


def strip_panel(values: pl.DataFrame, means: pl.DataFrame, *, order: list[str], y_title: str, dark: bool,
                domain: tuple[float, float] | None = None, joined: bool = False, title: str = "",
                x_title: str | None = None, width: int = 220, height: int = 230, tooltip: Sequence = (),
                centre: str = "Mean", y_format: str = ".2f", log: bool = False, label_angle: int = 0):
    """Single values (columns category, value; optional colour) as thin ticks per category, the
    category's centre (means: category, mean; optional text, text_colour, kept; `centre` names it,
    a mean by default, a median where the caller passes one) as a bold tick, joined
    across the categories when `joined`, and each category's text above the plot. `log` draws the
    value axis on a log scale (`domain` is then ignored), `label_angle` slants long category names."""
    p = palette(dark)
    scale = (alt.Scale(type="log") if log else alt.Scale(domain=list(domain), nice=False, zero=False) if domain
             else alt.Scale(zero=False))
    x = alt.X("category:N", sort=order, scale=alt.Scale(domain=order), title=x_title,
              axis=alt.Axis(labelAngle=label_angle, labelLimit=140))
    y = alt.Y("value:Q", scale=scale, title=y_title, axis=alt.Axis(format=y_format, tickCount=5))
    colour = alt.Color("colour:N", scale=None) if "colour" in values.columns else alt.value(p.axis_label)
    if "kept" not in means.columns:
        means = means.with_columns(pl.lit(False).alias("kept"))
    layers = []
    if joined:
        layers.append(alt.Chart(means).mark_line(color=p.axis_label, strokeWidth=1.5, opacity=0.6).encode(
            x=x, y=alt.Y("mean:Q", scale=scale)))
    layers += [
        alt.Chart(values).mark_tick(orient="horizontal", thickness=1.5, size=14, opacity=0.8).encode(
            x=x, y=y, color=colour, **({"tooltip": list(tooltip)} if tooltip else {})),
        alt.Chart(means).mark_tick(orient="horizontal", thickness=3, size=30).encode(
            x=x, y=alt.Y("mean:Q", scale=scale),
            color=alt.condition("datum.kept", alt.value(p.ink), alt.value(BETTER_TEXT[dark])),
            tooltip=[alt.Tooltip("category:N", title=" "), alt.Tooltip("mean:Q", title=centre, format=".3f")]),
    ]
    if "text" in means.columns:
        ink = alt.Color("text_colour:N", scale=None) if "text_colour" in means.columns else alt.value(p.ink)
        layers.append(alt.Chart(means).mark_text(fontSize=10, baseline="bottom", dy=-4, lineBreak="\n").encode(
            x=x, y=alt.value(0), text="text:N", color=ink))
    return alt.layer(*layers).properties(width=width, height=height,
                                         title=alt.TitleParams(title, anchor="start", offset=32 if "text" in means.columns else 8))


def count_panel(frame: pl.DataFrame, *, x_title: str, colour: str, dark: bool, title: str = "", top: int | None = None,
                width: int = 240, height: int = 150, labels: Sequence[str] = ()):
    """Counts of an integer quantity (columns x, n) as columns from zero, each count printed above;
    `labels` names the columns in x order (bins), so they keep their order."""
    p = palette(dark)
    top = top or max([1, *frame["n"].to_list()])
    expr = f"{json.dumps(list(labels), ensure_ascii=False)}[datum.value]" if labels else "datum.label"
    x = alt.X("x:O", title=x_title, axis=alt.Axis(labelAngle=0, ticks=False, labelExpr=expr))
    y = alt.Y("n:Q", title=None, scale=alt.Scale(domain=[0, top * 1.15]), axis=None)
    return alt.layer(
        alt.Chart(frame).mark_bar(color=colour, width=34, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(x=x, y=y),
        alt.Chart(frame.filter(pl.col("n") > 0)).mark_text(dy=-8, fontSize=12, color=p.ink).encode(x=x, y=y, text="n:Q"),
    ).properties(width=width, height=height, title=alt.TitleParams(title, fontSize=12, anchor="start"))


def ranked_bars(frame: pl.DataFrame, *, title: str, x_title: str, colour: str, dark: bool, share: bool = False,
                width: int = 300, step: int = ROW_STEP, tooltip: Sequence = ()):
    """Bars from zero, one per row of `frame` in its order (columns row, value; optional colour,
    text, alarm): shares on a 0 to 1 axis with the share printed, or counts with the count
    printed. None when `frame` is empty."""
    if frame.is_empty():
        return None
    if "colour" not in frame.columns:
        frame = frame.with_columns(pl.lit(colour).alias("colour"))
    if "text" not in frame.columns:
        frame = frame.with_columns(pl.Series("text", [num(v) if share else f"{v:,.0f}" for v in frame["value"]],
                                             dtype=pl.Utf8))
    top = float(frame["value"].max() or 0)
    panel = bar_panel(frame, order=frame["row"].to_list(), x_title=x_title, dark=dark,
                      domain=(0, 1) if share else (0, max(top, 1.0) * 1.3), title=title, width=width, step=step,
                      tooltip=tooltip, axis_format=".1f" if share else ",.0f")
    return grid([panel], dark)


def log_edges(lo: float, hi: float) -> list[float]:
    """Bin edges on the 1-2-5 sequence, from the largest such value at or below `lo` (at least 1)
    to the smallest at or above `hi`."""
    lo = max(lo, 1.0)
    hi = max(hi, lo * 2)
    candidates = [m * 10 ** e for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
                  for m in (1, 2, 5)]
    start, end = max(c for c in candidates if c <= lo), min(c for c in candidates if c >= hi)
    return [float(c) for c in candidates if start <= c <= end]


def even_edges(start: float, stop: float, bins: int, decimals: int = 6) -> list[float]:
    """`bins` equal-width bin upper edges above `start`, the last one `stop`."""
    return [round(start + (stop - start) * i / bins, decimals) for i in range(1, bins + 1)]


def edge_text(value: float, decimals: int | None = None) -> str:
    """A bin edge as printed: fixed decimals, or whole numbers with thousands as 'k'."""
    if decimals is not None:
        return f"{value:.{decimals}f}"
    return f"{value / 1000:g}k" if value >= 1000 and value % 1000 == 0 else f"{value:,.0f}"


def binned_counts(values: pl.Series, edges: list[float], over: bool = True, decimals: int | None = None) -> pl.DataFrame:
    """Values counted into bins (columns x = bin index, n = count, label): bin i holds the values
    above edges[i - 1] up to edges[i], the first everything up to edges[0]; with `over`, a last
    bin holds the values above edges[-1], else they join the last bin."""
    bins = len(edges) + (1 if over else 0)
    index = (pl.Series(edges, dtype=pl.Float64).search_sorted(values.drop_nulls().cast(pl.Float64), side="left")
             .clip(upper_bound=bins - 1))
    counts = dict(pl.DataFrame({"x": index}).group_by("x").len().iter_rows())
    labels = [f"≤{edge_text(e, decimals)}" for e in edges] + ([f">{edge_text(edges[-1], decimals)}"] if over else [])
    return pl.DataFrame({"x": list(range(bins)), "n": [int(counts.get(i, 0)) for i in range(bins)], "label": labels})


def histogram(values: pl.Series, edges: list[float], *, title: str, x_title: str, colour: str, dark: bool,
              unit: str = "", over: bool = True, cap: bool = False, decimals: int | None = None,
              stat_format: str = ",.0f", bin_width: int = 34):
    """A per-item quantity counted into the bins of `edges` (`binned_counts`) as columns, each
    count printed; the title states the median and mean, and with `cap` the share above the last
    edge (an input cap), so no reference line is needed. None without values."""
    values = values.drop_nulls()
    if values.is_empty():
        return None
    frame = binned_counts(values, edges, over, decimals)
    stats = f"median {format(float(values.median()), stat_format)}, mean {format(float(values.mean()), stat_format)}"
    stats += f" {unit}" if unit else ""
    if cap:
        stats += f", {float((values > edges[-1]).mean()):.1%} above {edge_text(edges[-1], decimals)}"
    return grid([count_panel(frame.select("x", "n"), x_title=x_title, colour=colour, dark=dark, title=f"{title}: {stats}",
                             width=bin_width * frame.height, labels=frame["label"].to_list())], dark)


# ----------------------------------------------------------------------------------------------
# 5. Lines
# ----------------------------------------------------------------------------------------------


def lines_panel(frame: pl.DataFrame, *, series: dict[str, tuple[str, list[int]]], x_scale: alt.Scale, y_scale: alt.Scale,
                x_title: str, y_title: str | None, x_axis: alt.Axis, y_axis: alt.Axis, dark: bool,
                marks: Sequence[dict] = (), title: str = "", subtitle: str = "", width: int = 180, height: int = 220,
                tooltip: Sequence = ()):
    """Series of `frame` (columns x, y, series) as lines with small points, styled by `series`
    ({name: (colour, dash)}); `marks` are points drawn and tagged in place ({x, y, shape, size,
    filled, colour, tag, dx, dy, bold})."""
    p = palette(dark)
    x = alt.X("x:Q", scale=x_scale, title=x_title, axis=x_axis)
    y = alt.Y("y:Q", scale=y_scale, title=y_title, axis=y_axis)
    layers = []
    for name, (colour, dash) in series.items():
        part = frame.filter(pl.col("series") == name)
        layers.append(alt.Chart(part).mark_line(color=colour, strokeDash=dash, strokeWidth=2).encode(x=x, y=y))
        if not dash:
            layers.append(alt.Chart(part).mark_point(filled=True, size=26, color=colour).encode(
                x=x, y=y, **({"tooltip": list(tooltip)} if tooltip else {})))
    for m in marks:
        at = pl.DataFrame({"x": [m["x"]], "y": [m["y"]], "tag": [m.get("tag", "")]})
        layers.append(alt.Chart(at).mark_point(shape=m.get("shape", "circle"), size=m.get("size", 170),
                                               filled=m.get("filled", True), strokeWidth=m.get("stroke", 1.6),
                                               color=m.get("colour", p.ink)).encode(x=x, y=y))
        if m.get("tag"):
            layers.append(alt.Chart(at).mark_text(
                align="left" if m.get("dx", 10) > 0 else "right", dx=m.get("dx", 10), dy=m.get("dy", 0), fontSize=11,
                color=m.get("colour", p.ink), fontWeight="bold" if m.get("bold") else "normal").encode(
                x=x, y=y, text="tag:N"))
    return alt.layer(*layers).properties(width=width, height=height, title=alt.TitleParams(
        title, fontSize=13, anchor="start", subtitle=subtitle or " ", subtitleFontSize=10, subtitleColor=p.axis_label))


# ----------------------------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------------------------


def grid(panels: list, dark: bool, columns: int = 2, spacing: int = 22, title: str = "", shared_colour: bool = False):
    """Panels laid out `columns` to a row and themed once; None when there is nothing to draw."""
    panels = [p for p in panels if p is not None]
    if not panels:
        return None
    chart = panels[0] if len(panels) == 1 else alt.concat(*panels, columns=columns, spacing=spacing)
    if len(panels) > 1:
        # A family colour (no scale) beside a value ramp cannot share one colour scale.
        chart = chart.resolve_scale(color="shared" if shared_colour else "independent")
    if title:
        chart = chart.properties(title=alt.TitleParams(title, anchor="start", fontSize=13, offset=10))
    return apply_chart_theme(chart, dark)


def row(panels: list, dark: bool, spacing: int = 12):
    """Panels side by side (a chart and its text columns), themed once."""
    panels = [p for p in panels if p is not None]
    if not panels:
        return None
    return apply_chart_theme(alt.hconcat(*panels, spacing=spacing).resolve_scale(color="independent"), dark)
