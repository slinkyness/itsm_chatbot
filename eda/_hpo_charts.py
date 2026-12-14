"""Charts of eda/hpo_advisor.py and eda/tfidf_hpo_advisor.py, drawn with the five shared forms of
eda/_chart_forms.py, so the HPO pages read like every other eda/ page:

- `interval_panel`: cross-head agreement (signed difference, hollow = no interval), the
  hyperparameter correlations (signed rho) and the stable-winner check (one panel per axis pair);
- `matrix_panel`: declared-space coverage per axis and cell, the axis-by-axis interaction
  strength and the two-hyperparameter exploration map (binned mean F1 on the 0 to 1 ramp);
- `bar_panel` / `stacked_panel`: the per-head configuration winner, the learning-rate buckets
  (mean F1 and share stopped early, bars from zero) and the solver roll-up (shares of heads);
- `strip_panel`: the score of every trial per level of a swept axis (a continuous axis is cut
  into log-spaced or equal-width bins, the bin means joined);
- `lines_panel`: stage progression, the GP posterior curve, the loss curves (median over runs
  with the middle half of runs as a band) and batch loss above the batch learning rate.

The forms take no extra layers, so a band, a trial point cloud, a shaded range or a legend is
spliced into a form's layer list (`_with_layers`), with the panel's own scale, axis and title, and
named where it is built. Every function returns one themed chart (`cf.grid` / `cf.row`), or None
when there is nothing to draw; the five Reporter-frame renderers raise on an empty frame instead,
so a caller's missing guard shows.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair, numpy, polars; first-party eda/_chart_forms.py, eda/_chart_helpers.py,
eda/_hpo_helpers.py, src/schema/{display_names,hp_registry}.py.
"""

from __future__ import annotations

import math
from typing import Sequence

import altair as alt
import numpy as np
import polars as pl
import _chart_forms as cf
from _chart_helpers import CATEGORICAL, palette
from _hpo_helpers import coverage_cells, param_kind

from src.schema.display_names import FAMILY_COLOURS, FAMILY_LABELS
from src.schema.hp_registry import is_continuous, is_log_scale

# Above this many trials an axis strip draws a reproducible sample of single trials; its means
# always come from every trial.
MAX_STRIP_POINTS = 2000
# Bins a continuous axis is cut into for its strip (the binned trend it replaces used eight).
AXIS_BINS = 8
# Batch-step bins the per-batch loss is summarised over (runs are thinned to about 500 points).
BATCH_BINS = 100
# A series this dense draws as a plain line: lines_panel puts points only on undashed series.
_PLAIN = [1, 0]

# Reporter states: (palette status key, printed word).
_TIE_STATES = {"SETTLE": ("ok", "SETTLED"), "TIED": ("warn", "TIED"), "UNRESOLVED": ("danger", "NOT YET SETTLED")}
_AGREEMENT_STATES = {
    "agree": ("ok", "agrees"), "tied_with_global": ("warn", "tied within the margin"),
    "disagrees": ("danger", "disagrees"),
}
SOLVER_SEGMENTS = ("won outright", "tied for best", "dominated")
_SEGMENT_STATUS = ("ok", "warn", "danger")
# Text on a solver segment's fill: the light theme's green and red take white, its amber black;
# every dark-theme fill is light enough for black.
_SEGMENT_INKS = {False: ["#FFFFFF", "#1A1A1A", "#FFFFFF"], True: ["#1A1A1A", "#1A1A1A", "#1A1A1A"]}
_COLUMN_TITLES = {"model_family": "Model family", "model_name": "Classifier", "corpus": "Corpus"}


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def f3(value: float | None, signed: bool = False) -> str:
    """Three decimals (HPO differences sit in the third), a true minus sign, '' for a missing value."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return (f"{value:+.3f}" if signed else f"{value:.3f}").replace("-", "−")


def family_colour(name: str | None) -> str:
    """The family's colour (src/schema/display_names.py), an uncatalogued name in the dim grey."""
    return FAMILY_COLOURS.get(str(name).removesuffix("-ensemble"), cf.DIM)


def family_label(name: str | None) -> str:
    key = str(name).removesuffix("-ensemble")
    return FAMILY_LABELS.get(key, str(name))


def _status(dark: bool, key: str) -> str:
    return palette(dark).status_colors[key]


def _log_ticks(lo: float, hi: float) -> list[float]:
    """1x/3x-per-decade tick values, so a log axis looks logarithmic."""
    if lo <= 0 or hi <= 0:
        return []
    ticks: list[float] = []
    p, hi_p = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    while p <= hi_p:
        ticks += [m * 10**p for m in (1, 3) if lo * 0.9 <= m * 10**p <= hi * 1.1]
        p += 1
    return sorted(set(ticks))


def _with_layers(panel, below: Sequence = (), above: Sequence = ()):
    """A form's layered panel with extra layers spliced below or above its own (a band, a point
    cloud, a shaded range): the forms take no extra layers. Keeps the panel's size and title."""
    return alt.layer(*below, *panel.layer, *above).properties(
        width=panel.width, height=panel.height, title=panel.title)


def _encoders(x_scale, y_scale, x_axis, y_axis, x_title, y_title):
    """X / Y encoders that repeat a lines_panel's scale, axis and title exactly, so a spliced
    layer merges into the panel's axes instead of adding a title or ticks of its own."""
    def x(field: str):
        return alt.X(f"{field}:Q", scale=x_scale, axis=x_axis, title=x_title)

    def y(field: str):
        return alt.Y(f"{field}:Q", scale=y_scale, axis=y_axis, title=y_title)
    return x, y


def _edge_label(value: float, log: bool) -> str:
    if log:
        mantissa, exponent = f"{value:.1e}".split("e")
        return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"
    return f"{value:.3g}"


def _axis_bins(x: np.ndarray, log: bool, n_bins: int) -> tuple[np.ndarray, list[str]]:
    """Bin index per value and the bins' labels ('1e-5–1.6e-5'), log-spaced when `log` (and every
    value is positive), else of equal width; one bin when every value is the same."""
    lo, hi = float(x.min()), float(x.max())
    if lo == hi:
        return np.zeros(len(x), dtype=int), [_edge_label(lo, log)]
    log = log and lo > 0
    edges = np.geomspace(lo, hi, n_bins + 1) if log else np.linspace(lo, hi, n_bins + 1)
    # Right-closed bins, (a, b], as polars' `cut` drew the binned trend this replaces.
    index = np.clip(np.searchsorted(edges[1:-1], x, side="left"), 0, n_bins - 1)
    labels = [f"{_edge_label(edges[i], log)}–{_edge_label(edges[i + 1], log)}" for i in range(n_bins)]
    if len(set(labels)) < n_bins:  # rounded edges collided: number the bins instead
        labels = [f"{i + 1}: {label}" for i, label in enumerate(labels)]
    return index, labels


# --------------------------------------------------------------------------------------
# Coverage and progression
# --------------------------------------------------------------------------------------


def coverage_chart(df: pl.DataFrame, dark: bool = False):
    """Declared-space coverage (`space_coverage` rows tagged with family, stage and corpus) as
    a matrix: one row per axis, one column per loaded cell, filled by the share of declared
    values seen, the status printed under the share where it is not ok. An axis this corpus
    can never log (N/A) is drawn dashed and not interpreted. Rows are worst-covered first;
    `off_space` stays in the tooltip, a prompt to read the detail table."""
    if df.is_empty():
        raise ValueError("coverage_chart needs at least one row")
    d = df.filter(pl.col("coverage").str.contains("%", literal=True))
    if d.is_empty():
        raise ValueError("coverage_chart needs at least one choice-kind (percentage) row")
    d = d.with_columns(
        (pl.col("coverage").str.strip_chars_end("%").cast(pl.Float64) / 100).alias("value"),
        pl.concat_str([pl.col("family").map_elements(family_label, return_dtype=pl.Utf8), pl.lit(" · "), "stage",
                       pl.lit("|"), "corpus"]).alias("x"),
        pl.col("axis").alias("y"),
        (pl.col("status") == "N/A").alias("faint"),
        pl.when(pl.col("status") == "ok").then(pl.col("coverage"))
        .otherwise(pl.concat_str(["coverage", "status"], separator="\n")).alias("text"),
    )
    y_order = d.group_by("y").agg(pl.col("value").mean()).sort(["value", "y"])["y"].to_list()
    tips = [alt.Tooltip("x:N", title="Cell"), alt.Tooltip("y:N", title="Axis"), alt.Tooltip("status:N", title="Status"),
            alt.Tooltip("coverage:N", title="Coverage"), alt.Tooltip("declared:Q", title="Declared values"),
            alt.Tooltip("observed:Q", title="Declared values seen"), alt.Tooltip("off_space:N", title="Off-space values")]
    keep = ["x", "y", "value", "text", "faint", "status", "coverage", "declared", "observed", "off_space"]
    panel = cf.matrix_panel(
        d.select([c for c in keep if c in d.columns]), x_order=sorted(d["x"].unique().to_list()), y_order=y_order,
        dark=dark, legend="Share seen", title="Declared values seen, per axis and loaded cell",
        subtitle="dashed: the axis has no meaning on this corpus", step=110, height_step=40, tooltip=tips)
    return cf.grid([panel], dark)


def plot_progression(df: pl.DataFrame, color_col: str, style_col: str, phase_col: str = "phase", dark: bool = False):
    """Stage progression: one panel per `style_col` value (the corpus), one line per `color_col`
    value over the phases (best trial's F1, printed above the dot), each series' trial-level p25
    to p75 as a bar where those columns exist. Series sit side by side within a phase, so one
    loaded phase does not stack them on one x. Spliced: the spread bars, the printed values and
    a legend layer (the only colour encoding in the panel, so no scale-less colour meets it)."""
    p = palette(dark)
    raw = sorted(df[color_col].drop_nulls().unique().to_list())
    families = color_col == "model_family"
    # One series per label: a family's uh2/uh3 "-ensemble" spelling continues its own line.
    labels = {n: family_label(n) if families else str(n) for n in raw}
    names = list(dict.fromkeys(labels[n] for n in raw))
    colours = {lab: family_colour(next(n for n in raw if labels[n] == lab)) if families
               else CATEGORICAL[i % len(CATEGORICAL)] for i, lab in enumerate(names)}
    phases = sorted(int(v) for v in df[phase_col].drop_nulls().unique().to_list())
    if not names or not phases:
        return None
    width_step = 0.6 / len(names)
    offsets = {n: (names.index(labels[n]) - (len(names) - 1) / 2) * width_step for n in raw}
    spread = "p25_f1" in df.columns and "p75_f1" in df.columns
    x_scale = alt.Scale(domain=[phases[0] - 0.5, phases[-1] + 0.5], nice=False)
    y_scale = alt.Scale(domain=[0, 1], nice=False)
    x_axis = alt.Axis(values=phases, format="d", grid=False, labelAngle=0)
    y_axis = alt.Axis(format=".1f", tickCount=5)
    panels = []
    for i, value in enumerate(sorted(df[style_col].drop_nulls().unique().to_list())):
        y_title = "F1 (best trial)" if i == 0 else None
        xe, ye = _encoders(x_scale, y_scale, x_axis, y_axis, "Phase", y_title)
        sub = df.filter(pl.col(style_col) == value).with_columns(
            (pl.col(phase_col).cast(pl.Float64) + pl.col(color_col).replace_strict(offsets, default=0.0)).alias("x"),
            pl.col("best_f1").alias("y"),
            pl.col(color_col).replace_strict(labels, default="").alias("series"),
            pl.col("best_f1").map_elements(cf.num, return_dtype=pl.Utf8).alias("text"),
        )
        present = [n for n in names if n in set(sub["series"].to_list())]
        below = []
        if spread:
            below = [alt.Chart(sub.filter(pl.col("series") == n)).mark_rule(
                color=colours[n], strokeWidth=3, opacity=0.45).encode(x=xe("x"), y=ye("p25_f1"), y2="p75_f1:Q")
                for n in present]
        above = [
            alt.Chart(sub).mark_text(dy=-10, fontSize=10, color=p.ink).encode(x=xe("x"), y=ye("y"), text="text:N"),
            alt.Chart(sub).mark_point(opacity=0).encode(
                x=xe("x"), y=ye("y"),
                color=alt.Color("series:N", scale=alt.Scale(domain=names,
                                                            range=[colours[n] for n in names]),
                                legend=alt.Legend(title=None, orient="bottom", symbolOpacity=1, symbolType="circle"))),
        ]
        panel = cf.lines_panel(
            sub.select("x", "y", "series", pl.col(phase_col).alias("phase"), "n_trials" if "n_trials" in sub.columns
                       else pl.lit(None).alias("n_trials")),
            series={n: (colours[n], []) for n in present}, x_scale=x_scale, y_scale=y_scale,
            x_title="Phase", y_title=y_title, x_axis=x_axis, y_axis=y_axis, dark=dark,
            title=f"{_COLUMN_TITLES.get(style_col, style_col)}: {value}",
            subtitle="dot: best trial" + ("; bar: middle half of the trials (p25 to p75)" if spread else ""),
            width=max(220, 150 * len(phases)), height=240,
            tooltip=[alt.Tooltip("series:N", title=_COLUMN_TITLES.get(color_col, color_col)),
                     alt.Tooltip("phase:O", title="Phase"), alt.Tooltip("y:Q", title="F1 (best trial)", format=".4f"),
                     alt.Tooltip("n_trials:Q", title="Trials")])
        panels.append(_with_layers(panel, below=below, above=above))
    return cf.grid(panels, dark, columns=2, spacing=30)


# --------------------------------------------------------------------------------------
# Learning-rate evidence
# --------------------------------------------------------------------------------------


def lr_bucket_chart(buckets: pl.DataFrame, suggested_peak: float | None, title: str, dark: bool = False,
                    family: str | None = None):
    """One `lr_bucketed_stats` table as two bar panels on the same bucket rows, both from zero:
    the bucket's mean F1 (in the family's colour, its trial count printed) and the share of its
    trials that stopped early. The bucket whose upper edge is the suggested peak says so."""
    if buckets.is_empty():
        return None
    colour = family_colour(family or title.split(" / ")[0])
    f1_rows, stop_rows = [], []
    for r in buckets.sort("bucket_lo").iter_rows(named=True):
        label = f"{r['bucket_lo']:.1e} to {r['bucket_hi']:.1e}"
        peak = suggested_peak is not None and math.isclose(r["bucket_hi"], suggested_peak, rel_tol=1e-9)
        f1_rows.append({"row": label, "value": r["mean_f1"] if r["mean_f1"] is not None else 0.0, "colour": colour,
                        "text": (f"{f3(r['mean_f1'])}  ({r['n']} trials)" if r["mean_f1"] is not None
                                 else f"no F1  ({r['n']} trials)") + ("  ◀ suggested peak" if peak else "")})
        share = r["mean_early_stopped"]
        stop_rows.append({"row": label, "value": share if share is not None else 0.0,
                          "colour": cf.NEUTRAL_FILL[bool(dark)], "text": cf.num(share) if share is not None else "not logged"})
    order = [r["row"] for r in f1_rows]
    return cf.grid([
        cf.bar_panel(pl.DataFrame(f1_rows), order=order, x_title="Mean F1 of the bucket's trials", dark=dark,
                     title="Mean F1", width=260),
        cf.bar_panel(pl.DataFrame(stop_rows), order=order, x_title="Share of the bucket's trials stopped early",
                     dark=dark, title="Stopped early", width=200),
    ], dark, columns=2, spacing=40, title=title)


# --------------------------------------------------------------------------------------
# Trials per axis level
# --------------------------------------------------------------------------------------


def axis_effect_panel(df: pl.DataFrame, axis: str, target_col: str, kind: str | None = None, dark: bool = False,
                      width: int | None = None):
    """The target of every trial per level of one swept axis (`param_{axis}` in `df`), unthemed:
    a choice axis per level, a continuous axis per bin (log-spaced for a log-uniform axis), the
    bin means joined. Each level's mean is a bold tick with the mean and trial count printed above;
    a bin with under three trials shows its count but no mean, as the binned trend it replaces
    did. Above `MAX_STRIP_POINTS` trials the ticks are a reproducible sample, the means never.
    None when the column is absent or empty."""
    col = f"param_{axis}"
    if col not in df.columns:
        return None
    d = df.select(pl.col(col).alias("x"), pl.col(target_col).cast(pl.Float64).alias("value")).drop_nulls()
    if d.is_empty():
        return None
    continuous = is_continuous(kind or param_kind(axis, d["x"]))
    if continuous:
        log = is_log_scale(kind or param_kind(axis, d["x"]))
        index, order = _axis_bins(d["x"].cast(pl.Float64).to_numpy(), log, AXIS_BINS)
        d = d.with_columns(pl.Series("category", [order[i] for i in index], dtype=pl.Utf8))
        x_title = f"{axis} ({'log-spaced' if log else 'equal-width'} bins)"
    else:
        order = [str(v) for v in d["x"].unique().sort().to_list()]
        # str() of each value, as the order list holds it (a Boolean cast would read "true").
        d = d.with_columns((pl.col("x") if d.schema["x"] == pl.Utf8 else
                            pl.col("x").map_elements(str, return_dtype=pl.Utf8)).alias("category"))
        x_title = axis
    stats = d.group_by("category").agg(pl.col("value").mean().alias("mean"), pl.len().alias("n"))
    min_n = 3 if continuous else 1
    rows = []
    for r in pl.DataFrame({"category": order}).join(stats, on="category", how="left").iter_rows(named=True):
        n = r["n"] or 0
        mean = r["mean"] if n >= min_n else None
        rows.append({"category": r["category"], "mean": mean, "kept": True,
                     "text": f"mean {f3(mean)}\nn {n}" if mean is not None else f"n {n}"})
    means = pl.DataFrame(rows, schema={"category": pl.Utf8, "mean": pl.Float64, "kept": pl.Boolean, "text": pl.Utf8})
    shown = d if d.height <= MAX_STRIP_POINTS else d.sample(n=MAX_STRIP_POINTS, seed=0)
    return cf.strip_panel(
        shown.select("category", "value", "x"), means, order=order, y_title=target_col, dark=dark, joined=continuous,
        title=axis, x_title=x_title, width=width or max(220, 72 * len(order)), height=200,
        tooltip=[alt.Tooltip("x", title=axis), alt.Tooltip("value:Q", title=target_col, format=".4f")])


def axis_effect_strip(df: pl.DataFrame, axis: str, target_col: str, kind: str | None = None, dark: bool = False):
    """`axis_effect_panel`, themed; None when there is nothing to draw."""
    panel = axis_effect_panel(df, axis, target_col, kind=kind, dark=dark)
    return cf.grid([panel], dark) if panel is not None else None


def axis_effect_grid(df: pl.DataFrame, axes: list[str], target_col: str, dark: bool = False, columns: int = 2):
    """One `axis_effect_panel` per axis, laid out `columns` to a row and themed once."""
    return cf.grid([axis_effect_panel(df, a, target_col, dark=dark) for a in axes], dark, columns=columns, spacing=36)


def continuous_optimum_chart(
    points: pl.DataFrame, curve: pl.DataFrame, argmax_x: float, argmax_y: float,
    declared_range: tuple[float, float], proposed_range: tuple[float, float] | None,
    axis: str, target_col: str, log_x: bool = True, dark: bool = False,
):
    """The GP posterior mean over one continuous axis as a line, its plus or minus one standard
    deviation as a band, the trials as dots, the declared range (and a proposed one, where the
    caller has it) shaded, and the optimum tagged with its location and value. Purely a renderer:
    every value is the caller's. An unidentified optimum (NaN) draws no tag claiming a location.
    `points`: columns x, y. `curve`: columns x, mean, std. Spliced: the band, the dots, the
    shaded ranges and their labels."""
    p = palette(dark)
    line = cf.BETTER_TEXT[bool(dark)]
    curve = curve.with_columns((pl.col("mean") - pl.col("std")).alias("lo"), (pl.col("mean") + pl.col("std")).alias("hi"),
                               pl.col("mean").alias("y"), pl.lit("GP posterior mean").alias("series"))
    xs = [float(v) for v in [*points["x"].to_list(), *curve["x"].to_list(), *declared_range] if v is not None]
    lo_x, hi_x = min(xs), max(xs)
    x_scale = alt.Scale(type="log" if log_x else "linear", zero=False, nice=False, domain=[lo_x, hi_x])
    x_axis = alt.Axis(values=_log_ticks(lo_x, hi_x), format=".0e", grid=False) if log_x else alt.Axis(grid=False)
    y_scale, y_axis = alt.Scale(zero=False), alt.Axis(format=".3f", tickCount=5)
    xe, ye = _encoders(x_scale, y_scale, x_axis, y_axis, axis, target_col)
    ranges = [(declared_range, "declared range", p.ink, 0.06, 3)]
    if proposed_range is not None:
        ranges.append((proposed_range, "proposed range", cf.BETTER, 0.16, 17))
    below = []
    for (lo, hi), label, colour, opacity, dy in ranges:
        span = pl.DataFrame({"lo": [float(lo)], "hi": [float(hi)], "label": [label]})
        below += [alt.Chart(span).mark_rect(color=colour, opacity=opacity).encode(x=xe("lo"), x2="hi:Q"),
                  alt.Chart(span).mark_text(align="left", baseline="top", dx=3, dy=dy, fontSize=10, color=p.axis_label)
                  .encode(x=xe("lo"), y=alt.value(0), text="label:N")]
    below += [
        alt.Chart(curve).mark_area(color=line, opacity=0.18).encode(x=xe("x"), y=ye("lo"), y2="hi:Q"),
        alt.Chart(points).mark_circle(size=34, opacity=0.5, color=p.point_cloud).encode(
            x=xe("x"), y=ye("y"), tooltip=[alt.Tooltip("x:Q", title=axis, format=".2e"),
                                           alt.Tooltip("y:Q", title=target_col, format=".4f")]),
    ]
    identified = argmax_x == argmax_x and argmax_y == argmax_y  # NaN when the GP placed no optimum
    marks = []
    if identified:
        position = ((math.log10(argmax_x) - math.log10(lo_x)) / (math.log10(hi_x) - math.log10(lo_x))
                    if log_x and lo_x > 0 and argmax_x > 0 and hi_x > lo_x
                    else (argmax_x - lo_x) / (hi_x - lo_x) if hi_x > lo_x else 0.5)
        marks = [{"x": argmax_x, "y": argmax_y, "shape": "diamond", "size": 160, "colour": p.ink, "bold": True,
                  "tag": f"optimum {argmax_x:.2e}, {target_col} {f3(argmax_y)}", "dx": -12 if position > 0.6 else 12,
                  "dy": -14}]
    panel = cf.lines_panel(
        curve.select("x", "y", "series"), series={"GP posterior mean": (line, _PLAIN)}, x_scale=x_scale,
        y_scale=y_scale, x_title=axis, y_title=target_col, x_axis=x_axis, y_axis=y_axis, dark=dark, marks=marks,
        title=f"{axis} against {target_col}: GP posterior " + ("optimum" if identified else "curve (optimum not identified)"),
        subtitle="line: posterior mean; band: plus or minus one standard deviation; dots: trials", width=480, height=300)
    return cf.grid([_with_layers(panel, below=below)], dark)


# --------------------------------------------------------------------------------------
# Reporter-result renderers (typed frame -> chart; the frame itself is Reporter's)
# --------------------------------------------------------------------------------------


def tie_state(row: dict) -> str:
    """SETTLE / TIED / UNRESOLVED of one `config_winner()` row."""
    return "SETTLE" if row["settle"] else ("TIED" if row["tied"] else "UNRESOLVED")


def config_tie_chart(config_winner_df: pl.DataFrame, dark: bool = False):
    """Per-head whole-config winner (`config_winner()` rows stacked): one bar per head from
    zero to the best configuration's adjusted mean, filled by its state (settled, tied, not yet
    settled) in the palette's ok / warn / danger colour, the state, best and runner-up means and
    the size of a tied set printed at the bar end. Expects columns head, best_point_id, best_mean,
    runner_up_mean, winner_set_size, settle, tied, reason."""
    if config_winner_df is None or config_winner_df.is_empty():
        raise ValueError("config_tie_chart got an empty frame, guard before calling")
    rows = []
    for r in config_winner_df.fill_nan(None).sort("head").iter_rows(named=True):
        state = tie_state(r)
        key, word = _TIE_STATES[state]
        parts = [word, f"best {f3(r['best_mean'])}"]
        if r.get("runner_up_mean") is not None:
            parts.append(f"runner-up {f3(r['runner_up_mean'])}")
        if (r.get("winner_set_size") or 0) > 1:
            parts.append(f"{r['winner_set_size']} tied")
        rows.append({"row": r["head"], "value": r["best_mean"] if r["best_mean"] is not None else 0.0,
                     "colour": _status(dark, key), "text": " · ".join(parts), "alarm": state == "UNRESOLVED",
                     "state": state, "best_point_id": str(r.get("best_point_id") or ""), "reason": str(r.get("reason") or "")})
    frame = pl.DataFrame(rows)
    tips = [alt.Tooltip("row:N", title="Head"), alt.Tooltip("state:N", title="State"),
            alt.Tooltip("best_point_id:N", title="Best config"), alt.Tooltip("reason:N", title="Reason")]
    return cf.grid([cf.bar_panel(
        frame, order=frame["row"].to_list(), x_title="Adjusted mean F1 of the best configuration", dark=dark,
        title="Per-head configuration winner: settled, tied or not yet settled", width=300, tooltip=tips)], dark)


def agreement_state(delta: float | None, agree: bool, margin: float) -> str:
    if agree:
        return "agree"
    return "tied_with_global" if delta is not None and abs(delta) <= margin else "disagrees"


def head_agreement_chart(head_config_df: pl.DataFrame, margin: float | None = None, dark: bool = False):
    """Does the config that wins on average across heads also win, or within `margin` tie, each
    head (`head_config_agreement()` rows)? One row per head: the head's own best minus the global
    winner as a hollow dot (a difference with no interval), coloured by state, the state and the
    signed difference printed; the zero line and the margin are rules. Expects columns head,
    global_best_point_id, head_best_point_id, agree, delta."""
    if head_config_df is None or head_config_df.is_empty():
        raise ValueError("head_agreement_chart got an empty frame, guard before calling")
    p = palette(dark)
    m = margin if margin is not None else 0.0
    rows = []
    for r in head_config_df.fill_nan(None).iter_rows(named=True):
        state = agreement_state(r["delta"], r["agree"], m)
        key, word = _AGREEMENT_STATES[state]
        rows.append({"row": r["head"], "mean": r["delta"], "lo": None, "hi": None, "colour": _status(dark, key),
                     "label": f"{word}  {f3(r['delta'], signed=True)}", "state": state,
                     "global_best_point_id": str(r.get("global_best_point_id") or ""),
                     "head_best_point_id": str(r.get("head_best_point_id") or "")})
    frame = pl.DataFrame(rows, schema_overrides={"mean": pl.Float64, "lo": pl.Float64, "hi": pl.Float64})
    order = frame.sort("mean", descending=True, nulls_last=True)["row"].to_list()
    span = max([abs(v) for v in frame["mean"].drop_nulls().to_list()] + [m, 0.005]) * 1.3
    rules = [{"x": 0.0, "colour": p.ink, "width": 1}]
    if m > 0:
        rules += [{"x": m, "label": "margin", "dash": [4, 3]}, {"x": -m, "dash": [4, 3]}]
    tips = [alt.Tooltip("row:N", title="Head"), alt.Tooltip("state:N", title="State"),
            alt.Tooltip("mean:Q", title="Own best minus global winner", format="+.4f"),
            alt.Tooltip("global_best_point_id:N", title="Global winner"),
            alt.Tooltip("head_best_point_id:N", title="Head's own best")]
    return cf.grid([cf.interval_panel(
        frame, order=order, domain=(-span, span), x_title="Head's own best minus the global winner (F1)", dark=dark,
        rules=rules, title="Cross-head agreement with the global winner", signed=True, width=260, tooltip=tips)], dark)


def interaction_matrix_chart(interactions_df: pl.DataFrame, dark: bool = False):
    """Axis-by-axis interaction strength (`interactions()` rows, axis partners only) as a
    matrix: one row per axis, one column per partner axis, filled by the pair's partial omega
    squared on the 0 to 1 ramp, with 'interacts' printed under the value where the pair clears
    the interaction threshold. Expects columns axis_a, axis_b, partner_kind, f, p,
    omega2_partial, interacts."""
    if interactions_df is None or interactions_df.is_empty():
        raise ValueError("interaction_matrix_chart got an empty frame, guard before calling")
    d = interactions_df.filter(pl.col("partner_kind") == "axis")
    if d.is_empty():
        raise ValueError("interaction_matrix_chart got no axis-axis pairs, guard before calling")
    d = d.fill_nan(None).with_columns(
        pl.col("axis_b").alias("x"), pl.col("axis_a").alias("y"),
        pl.col("omega2_partial").clip(0.0, 1.0).alias("value"),
        pl.struct("omega2_partial", "interacts").map_elements(
            lambda r: cf.num(r["omega2_partial"]) + ("\ninteracts" if r["interacts"] else ""),
            return_dtype=pl.Utf8).alias("text"),
    )
    y_order = d.group_by("y").agg(pl.col("value").max()).sort("value", descending=True, nulls_last=True)["y"].to_list()
    tips = [alt.Tooltip("y:N", title="Axis"), alt.Tooltip("x:N", title="Partner axis"),
            alt.Tooltip("omega2_partial:Q", title="Partial ω²", format=".3f"), alt.Tooltip("f:Q", title="F", format=".2f"),
            alt.Tooltip("p:Q", title="p", format=".4f"), alt.Tooltip("interacts:N", title="Interacts")]
    return cf.grid([cf.matrix_panel(
        d.select("x", "y", "value", "text", "omega2_partial", "f", "p", "interacts"),
        x_order=sorted(d["x"].unique().to_list()), y_order=y_order, dark=dark, legend="Partial ω²",
        title="Interaction strength per axis pair",
        subtitle="cell: partial ω² of the pair; 'interacts': the pair clears the interaction threshold",
        step=96, height_step=40, x_top=True, tooltip=tips)], dark)


def param_importance_chart(corr_df: pl.DataFrame, dark: bool = False):
    """Spearman rho between each hyperparameter and the target, one panel per correlation
    `target`: params ranked by |rho|, rho as a hollow dot (no interval) in blue when positive and
    vermillion when negative, rho, its stars (* p < 0.05, ** p < 0.01) and p printed beside it.
    Expects columns param, target, rho, p."""
    if corr_df is None or corr_df.is_empty():
        raise ValueError("param_importance_chart got an empty frame, guard before calling")
    p = palette(dark)
    df = corr_df.fill_nan(None).with_columns(pl.col("rho").abs().alias("abs_rho"))
    panels = []
    for target in sorted(df["target"].unique().to_list()):
        rows = []
        for r in df.filter(pl.col("target") == target).sort("abs_rho", descending=True, nulls_last=True).iter_rows(named=True):
            rho, pv = r["rho"], r["p"]
            stars = "" if pv is None else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
            p_text = "" if pv is None else "p < 0.001" if pv < 0.001 else f"p {pv:.3f}"
            rows.append({"row": r["param"], "mean": rho, "lo": None, "hi": None, "p": pv,
                         "colour": cf.DIM if rho is None else cf.BETTER if rho >= 0 else cf.WORSE,
                         "label": f"{cf.num(rho, signed=True)}{stars}  {p_text}".strip()})
        frame = pl.DataFrame(rows, schema_overrides={"mean": pl.Float64, "lo": pl.Float64, "hi": pl.Float64,
                                                     "p": pl.Float64})
        panels.append(cf.interval_panel(
            frame, order=frame["row"].to_list(), domain=(-1.0, 1.0), x_title="Spearman ρ with the target", dark=dark,
            rules=[{"x": 0.0, "colour": p.ink, "width": 1}], title=target, signed=True, width=220,
            tooltip=[alt.Tooltip("row:N", title="Param"), alt.Tooltip("mean:Q", title="ρ", format="+.2f"),
                     alt.Tooltip("p:Q", title="p", format=".4f")]))
    return cf.grid(panels, dark, columns=2, spacing=40, title="Hyperparameter to target correlation")


def stable_winner_chart(stable_df: pl.DataFrame, dark: bool = False):
    """For each (axis, partner) pair (`stable_winners()` rows), one panel over the partner's
    levels: the best adjusted mean of the axis at that level as a hollow dot (no interval), in
    the ok colour where the overall winner still wins there and the danger colour where it flips,
    the overall winner's own mean at that level as a thin tick, and the verdict printed. Expects
    columns axis, partner, partner_level, global_winner, local_winner, winner_holds,
    local_best_mean, global_winner_mean_here."""
    if stable_df is None or stable_df.is_empty():
        raise ValueError("stable_winner_chart got an empty frame, guard before calling")
    p = palette(dark)
    df = stable_df.fill_nan(None).with_columns(
        pl.concat_str([pl.col("axis"), pl.col("partner")], separator=" | ").alias("pair"),
        pl.col("partner_level").cast(pl.Utf8).fill_null("None").alias("row"),
    )
    pairs = sorted(df["pair"].unique().to_list())
    spans = cf.equal_spans({
        pair: [v for r in df.filter(pl.col("pair") == pair).iter_rows(named=True)
               for v in (r["local_best_mean"], r["global_winner_mean_here"]) if v is not None]
        for pair in pairs}, step=0.01, pad=0.005)
    panels = []
    for pair in pairs:
        sub = df.filter(pl.col("pair") == pair)
        rows = []
        for r in sub.iter_rows(named=True):
            holds = bool(r["winner_holds"])
            label = (f"holds ({r['global_winner']})  {f3(r['local_best_mean'])}" if holds
                     else f"flips to {r['local_winner']}  {f3(r['local_best_mean'])} vs {f3(r['global_winner_mean_here'])}")
            rows.append({"row": r["row"], "mean": r["local_best_mean"], "lo": None, "hi": None,
                         "colour": _status(dark, "ok" if holds else "danger"), "label": label,
                         "winner_holds": holds, "global_winner": str(r["global_winner"]),
                         "local_winner": str(r["local_winner"]), "global_here": r["global_winner_mean_here"]})
        frame = pl.DataFrame(rows, schema_overrides={"mean": pl.Float64, "lo": pl.Float64, "hi": pl.Float64,
                                                     "global_here": pl.Float64})
        ticks = frame.select("row", pl.col("global_here").alias("value"), pl.lit(p.ink).alias("colour")).drop_nulls("value")
        axis, partner = pair.split(" | ", 1)
        panels.append(cf.interval_panel(
            frame, order=sorted(frame["row"].unique().to_list()), domain=spans[pair], x_title="Adjusted mean F1",
            dark=dark, ticks=ticks, title=f"{axis} given {partner}", width=300,
            tooltip=[alt.Tooltip("row:N", title=f"{partner} level"), alt.Tooltip("winner_holds:N", title="Winner holds"),
                     alt.Tooltip("global_winner:N", title="Overall winner level"),
                     alt.Tooltip("local_winner:N", title="Winner at this level"),
                     alt.Tooltip("mean:Q", title="Best mean here", format=".4f"),
                     alt.Tooltip("global_here:Q", title="Overall winner's mean here", format=".4f")]))
    return cf.grid(panels, dark, columns=1, spacing=26,
                   title="Dot: the axis's best level here; thin tick: the overall winner's mean at this partner level")


def solver_selection_chart(solver_df: pl.DataFrame, dark: bool = False):
    """Cross-solver roll-up for TF-IDF (`solver_selection()` rows): one bar per solver of the
    heads it was compared on, split into the shares it won outright, tied for best within the
    margin, or was dominated in (fixed ok / warn / danger fills, each share printed inside), and
    beside it the recommendation, the mean score and the heads won. Solvers alphabetical, so every
    (stage, corpus) tab lists them in the same rows. Expects columns solver, n_heads,
    n_heads_won, n_heads_in_winner_set, n_heads_dominated, mean_score, recommendation."""
    if solver_df is None or solver_df.is_empty():
        raise ValueError("solver_selection_chart got an empty frame, guard before calling")
    df = solver_df.fill_nan(None).sort("solver")
    rows, notes = [], []
    for r in df.iter_rows(named=True):
        won, in_set, dominated = r["n_heads_won"], r["n_heads_in_winner_set"], r["n_heads_dominated"]
        rows.append({"row": r["solver"], "n": r["n_heads"],
                     "parts": list(zip(SOLVER_SEGMENTS, (won, in_set - won, dominated)))})
        notes.append({"row": r["solver"], "text": f"{r['recommendation']} · mean {f3(r['mean_score'])}\n"
                                                  f"won {won} of {r['n_heads']} heads"})
    order = df["solver"].to_list()
    bars = cf.stacked_panel(cf.stacked_shares(rows), order=order, names=list(SOLVER_SEGMENTS),
                            fills=[_status(dark, k) for k in _SEGMENT_STATUS], inks=_SEGMENT_INKS[bool(dark)],
                            x_title="Share of the heads (label targets) the solver was compared on", width=360)
    return cf.row([bars, cf.text_column(pl.DataFrame(notes), order=order, title="Recommendation", dark=dark, width=200)],
                  dark)


# --------------------------------------------------------------------------------------
# Exploration map and loss curves
# --------------------------------------------------------------------------------------


def exploration_chart(df: pl.DataFrame, x_col: str, y_col: str, target_col: str, dark: bool = False, n_bins: int = 4):
    """Two hyperparameters binned into the `coverage_grid` cells (quantile bins on a continuous
    axis, the exact values on a choice axis) as a matrix: each cell filled by its mean target on
    the 0 to 1 ramp with the mean and the trial count printed; a cell under three trials is
    dashed and greyed (shown, not interpreted). None when there are no trials to bin."""
    cells, x_order, y_order = coverage_cells(df, x_col, y_col, target_col, n_bins)
    if not cells:
        return None
    # A bin label breaks after its comma ("[lo,|hi]"): matrix_panel splits x labels on "|".
    x_order = [x.replace(", ", ",|") for x in x_order]
    frame = pl.DataFrame(cells).unique(subset=["x", "y"], keep="first", maintain_order=True).with_columns(
        pl.col("x").str.replace(", ", ",|", literal=True),
        pl.col("mean_f1").alias("value"), pl.col("under_explored").alias("faint"),
        pl.struct("mean_f1", "n_trials").map_elements(
            lambda r: f"{f3(r['mean_f1'])}\nn {r['n_trials']}" if r["mean_f1"] is not None else f"n {r['n_trials']}",
            return_dtype=pl.Utf8).alias("text"),
    )
    x_name, y_name = x_col.removeprefix("param_"), y_col.removeprefix("param_")
    tips = [alt.Tooltip("x:N", title=x_name), alt.Tooltip("y:N", title=y_name),
            alt.Tooltip("value:Q", title=f"Mean {target_col}", format=".4f"), alt.Tooltip("n_trials:Q", title="Trials")]
    return cf.grid([cf.matrix_panel(
        frame.select("x", "y", "value", "text", "faint", "n_trials"), x_order=list(dict.fromkeys(x_order)),
        y_order=list(dict.fromkeys(y_order)), dark=dark, legend=f"Mean {target_col}", x_title=x_name, y_title=y_name,
        title=f"{x_name} by {y_name}: mean {target_col} per cell",
        subtitle="dashed and grey: under three trials, shown but not interpreted", step=104, height_step=44,
        tooltip=tips)], dark)


def _quartile_frame(d: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Median, p25 and p75 of `value` over runs per `by` group (columns y, lo, hi, runs)."""
    return d.group_by(by).agg(
        pl.col("value").median().alias("y"), pl.col("value").quantile(0.25).alias("lo"),
        pl.col("value").quantile(0.75).alias("hi"), pl.col("run_id").n_unique().alias("runs"),
    ).sort(by)


def _loss_panel(frame: pl.DataFrame, series: dict[str, tuple[str, list[int]]], x_title: str, title: str,
                subtitle: str, dark: bool, epochs: bool):
    """Median-over-runs loss lines with the middle half of runs as a band per series (spliced),
    each series tagged at its last point."""
    if frame.is_empty():
        return None
    series = {k: v for k, v in series.items() if k in set(frame["series"].to_list())}
    lo_x, hi_x = float(frame["x"].min()), float(frame["x"].max())
    if lo_x == hi_x:
        lo_x, hi_x = lo_x - 0.5, hi_x + 0.5
    x_scale, y_scale = alt.Scale(domain=[lo_x, hi_x], nice=False), alt.Scale(zero=False)
    x_axis = alt.Axis(format="d", tickMinStep=1, grid=False) if epochs else alt.Axis(format="~s", grid=False)
    y_axis = alt.Axis(format=".2f", tickCount=5)
    xe, ye = _encoders(x_scale, y_scale, x_axis, y_axis, x_title, "Loss")
    below = [alt.Chart(frame.filter(pl.col("series") == name)).mark_area(color=colour, opacity=0.16 if not dash else 0.09)
             .encode(x=xe("x"), y=ye("lo"), y2="hi:Q") for name, (colour, dash) in series.items()]
    ends = {name: frame.filter(pl.col("series") == name).sort("x").tail(1).row(0, named=True) for name in series}
    marks = []
    for name, end in ends.items():
        higher = all(end["y"] >= other["y"] for other_name, other in ends.items() if other_name != name)
        marks.append({"x": end["x"], "y": end["y"], "size": 1, "colour": series[name][0], "tag": name, "dx": 6,
                      "dy": -8 if higher and len(ends) > 1 else 8 if len(ends) > 1 else 0})
    panel = cf.lines_panel(
        frame.select("x", "y", "series", "runs"), series=series, x_scale=x_scale, y_scale=y_scale, x_title=x_title,
        y_title="Loss", x_axis=x_axis, y_axis=y_axis, dark=dark, marks=marks, title=title, subtitle=subtitle,
        width=300, height=200,
        tooltip=[alt.Tooltip("series:N", title="Series"), alt.Tooltip("x:Q", title=x_title, format=",.0f"),
                 alt.Tooltip("y:Q", title="Median loss", format=".4f"), alt.Tooltip("runs:Q", title="Runs")])
    return _with_layers(panel, below=below)


def loss_trajectory_chart(loss_df: pl.DataFrame, family_by_run: dict[str, str], dark: bool = False):
    """Loss curves per model family, two panels each: per-epoch train (solid) and validation
    (dashed) loss, and the per-batch train loss on its own axes (a different, far noisier
    scale). Each line is the median over the family's runs, the band the middle half of the
    runs (p25 to p75); batch steps are pooled into `BATCH_BINS` bins first, since each run is
    thinned at its own steps. None when nothing is logged."""
    if loss_df.is_empty():
        return None
    d = loss_df.with_columns(
        pl.col("run_id").replace_strict(family_by_run, default=None, return_dtype=pl.Utf8).fill_null("(unknown)")
        .alias("family"))
    panels = []
    for fam in sorted(d["family"].unique().to_list()):
        fd = d.filter(pl.col("family") == fam)
        colour, label, n_runs = family_colour(fam), family_label(fam), fd["run_id"].n_unique()
        subtitle = f"{n_runs} runs; line: median over runs; band: middle half of the runs"
        epoch = fd.filter(pl.col("key").is_in(["loss__train_loss", "loss__val_loss"])).with_columns(
            pl.when(pl.col("key") == "loss__train_loss").then(pl.lit("train")).otherwise(pl.lit("validation"))
            .alias("series"), pl.col("step").cast(pl.Float64).alias("x"))
        panels.append(_loss_panel(_quartile_frame(epoch, ["series", "x"]) if not epoch.is_empty() else epoch,
                                  {"train": (colour, []), "validation": (colour, [5, 3])}, "Epoch",
                                  f"{label}: loss per epoch", subtitle, dark, epochs=True))
        batch = fd.filter(pl.col("key") == "loss__batch_train_loss")
        if not batch.is_empty():
            width = max(float(batch["step"].max()) / BATCH_BINS, 1.0)
            batch = batch.with_columns(((pl.col("step") // width + 0.5) * width).alias("x"),
                                       pl.lit("train, per batch").alias("series"))
            panels.append(_loss_panel(_quartile_frame(batch, ["series", "x"]), {"train, per batch": (colour, _PLAIN)},
                                      "Batch step", f"{label}: loss per batch", subtitle, dark, epochs=False))
    return cf.grid(panels, dark, columns=2, spacing=40)


def batch_loss_lr_chart(loss_df: pl.DataFrame, run_ids: list[str], dark: bool = False):
    """Per run, `loss__batch_train_loss` above `loss__batch_lr`, two line panels on the same
    batch-step axis (the scheduler's warmup, decay and plateau drops line up with the loss at the
    same step), the last loss and the peak learning rate tagged. A run without a learning-rate
    series gets the loss panel alone, saying so. None when no picked run has batch data."""
    available = set(loss_df["run_id"].unique().to_list()) if not loss_df.is_empty() else set()
    runs = [r for r in run_ids if r in available]
    if not runs:
        return None
    p = palette(dark)
    loss_colour, lr_colour = CATEGORICAL[4], CATEGORICAL[6]
    panels = []
    for rid in runs:
        rdf = loss_df.filter(pl.col("run_id") == rid)
        loss = rdf.filter(pl.col("key") == "loss__batch_train_loss").sort("step").select(
            pl.col("step").cast(pl.Float64).alias("x"), pl.col("value").alias("y"), pl.lit("loss").alias("series"))
        lr = rdf.filter(pl.col("key") == "loss__batch_lr").sort("step").select(
            pl.col("step").cast(pl.Float64).alias("x"), pl.col("value").alias("y"), pl.lit("lr").alias("series"))
        steps = pl.concat([loss["x"], lr["x"]]).drop_nulls()
        if steps.is_empty():
            continue
        lo_x, hi_x = float(steps.min()), float(steps.max())
        x_scale = alt.Scale(domain=[lo_x, hi_x if hi_x > lo_x else lo_x + 1], nice=False)
        x_axis = alt.Axis(format="~s", grid=False)
        loss_marks = ([{"x": loss["x"][-1], "y": loss["y"][-1], "size": 40, "colour": p.ink, "dx": -8, "dy": -10,
                        "tag": f"last {f3(loss['y'][-1])}"}] if not loss.is_empty() else [])
        panels.append(cf.lines_panel(
            loss, series={"loss": (loss_colour, _PLAIN)}, x_scale=x_scale, y_scale=alt.Scale(zero=False),
            x_title="Batch step" if lr.is_empty() else None, y_title="Batch train loss", x_axis=x_axis,
            y_axis=alt.Axis(format=".2f", tickCount=4), dark=dark, marks=loss_marks, title=rid,
            subtitle="" if not lr.is_empty() else "no loss__batch_lr logged for this run", width=520, height=150))
        if not lr.is_empty():
            peak = lr.sort("y", descending=True).row(0, named=True)
            panels.append(cf.lines_panel(
                lr, series={"lr": (lr_colour, _PLAIN)}, x_scale=x_scale, y_scale=alt.Scale(zero=True),
                x_title="Batch step", y_title="Batch learning rate", x_axis=x_axis,
                y_axis=alt.Axis(format=".0e", tickCount=4), dark=dark,
                marks=[{"x": peak["x"], "y": peak["y"], "size": 40, "colour": p.ink, "dx": 8, "dy": -8,
                        "tag": f"peak {peak['y']:.1e}"}], width=520, height=110))
    return cf.grid(panels, dark, columns=1, spacing=12) if panels else None
