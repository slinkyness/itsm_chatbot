"""eda/findings.py's charts: the tables src/evaluation/findings_phase4.py and findings_probes.py stage,
drawn with the five forms of _chart_forms.py (interval dots, annotated matrices, bars from zero,
distributions, lines). Each function takes staged rows and returns one themed chart, or None when
its rows are not staged.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair, polars; first-party eda/_chart_forms.py, eda/_chart_helpers.py,
src/schema/{display_names,staged_columns}.py, src/evaluation/agent_thresholds.py.
"""

from __future__ import annotations

import altair as alt
import polars as pl
import _chart_forms as cf
from _chart_helpers import palette

from src.evaluation.agent_thresholds import HEADS
from src.schema.display_names import (
    ARCH_STAGE, EXPECTED_DESIGNS, FAMILY_COLOURS, FAMILY_LABELS, HEAD_NAMES, KPI_LEVELS, LANGUAGE_NAMES as _LANGUAGES,
    MARGIN, SHARED_TFIDF_DESIGNS, STAGE_LABELS,
)
from src.schema.staged_columns import gpu_label

MEASURE_NAMES = {"f1": "Macro F1", "accuracy": "Accuracy"}
LANGUAGES = ("en", "de", "es", "fr", "pt")
GERMAN_SPLIT = ("labelled de, detected en", "labelled de, detected de or other")
LANGUAGE_NAMES = {**_LANGUAGES, GERMAN_SPLIT[0]: "Detected|English", GERMAN_SPLIT[1]: "Detected German|or other"}
# Groups smaller than this are shown with their counts but not interpreted (thesis Section 5.6).
MIN_GROUP = 30
# Up to this many classes a target is drawn class by class; above it, as a spread per design.
MAX_BARS = 20
MIX_GROUP = "partner mix"
LEVEL_NAMES = {"knows": "Knows every answer", "partial": "Knows type and priority", "none": "Knows nothing"}
LEVEL_SHORT = {"knows": "Every answer", "partial": "Type, priority", "none": "Nothing"}
VARIANT_NAMES = {"all": "All three pooled (as in Table 10)", "complete": "Whole text in the first message",
                 "terse": "Short opening sentence", "drip": "Text spread over several messages"}
# (column, legend name, fill, text colour on the fill): outcomes, not model families.
OUTCOMES = (("completed_unasked", "Completed, no question needed", "#009E73", "#FFFFFF"),
            ("completed_asked", "Completed after a question", "#0072B2", "#FFFFFF"),
            ("manual", "Submitted manually by the customer", "#E69F00", "#000000"))
KPI_HEAD_NAMES = {"type": "Type", "priority": "Priority", "queue": "Queue", "all": "All three correct"}
TICKET_OUTCOMES = ("Clears every check, all three labels right", "Clears every check, a label wrong",
                   "A question on at least one target")
VERDICT_TEXT = {"ADOPT": "✓ adopted", "WORSE": "✗ worse", "EQUIVALENT": "≈ equivalent", "NOT_SHOWN": "not shown",
                "MIXED": "not comparable"}
DEPTH_ORDER = ("0", "1", "2", "3", "6")
CONDITIONING_FAMILIES = ("mbert", "xlmr", "byt5")


def design_label(family: str, stage: str) -> str:
    """'XLM-R · shared encoder'."""
    return f"{FAMILY_LABELS.get(family, family)} · {STAGE_LABELS.get(stage, stage)}"


def design_of_key(key: str) -> tuple[str, str]:
    """significance's design key 'shared/xlmr' (or 'shared/xlmr@sh4') as (family, stage)."""
    arch, family = key.split("@")[0].split("/", 1)
    return family, ARCH_STAGE.get(arch, arch)


DESIGN_ORDER = [design_label(f, s) for f, s in EXPECTED_DESIGNS]


def with_design(df: pl.DataFrame) -> pl.DataFrame:
    """The rows with their design label and family colour."""
    return df.with_columns(
        pl.struct("family", "stage").map_elements(lambda r: design_label(r["family"], r["stage"]),
                                                  return_dtype=pl.Utf8).alias("design"),
        pl.col("family").replace_strict(FAMILY_COLOURS, default=cf.DIM).alias("colour"),
    )


def present_order(frame: pl.DataFrame) -> list[str]:
    present = set(frame["design"].to_list()) if not frame.is_empty() else set()
    return [d for d in DESIGN_ORDER if d in present]


def _intervals(frame: pl.DataFrame, row: str = "design", mean: str = "mean", lo: str = "ci_low", hi: str = "ci_high"):
    return frame.select(pl.col(row).alias("row"), pl.col(mean).alias("mean"), pl.col(lo).alias("lo"),
                        pl.col(hi).alias("hi"), "colour")


# ----------------------------------------------------------------------------------------------
# Sections 3 and 4: scores, who beats whom
# ----------------------------------------------------------------------------------------------


def scores_chart(cells, copies, corpus: str, measure: str, heads: list[str], dark: bool = False):
    """One panel per target: each design's seed copies, mean and 95 % interval, every panel the
    same width of the scale; the dashed line is the TF-IDF pipeline."""
    staged = set(zip(cells["family"].to_list(), cells["stage"].to_list())) if not cells.is_empty() else set()
    designs = EXPECTED_DESIGNS[:1] + tuple(d for d in SHARED_TFIDF_DESIGNS if d in staged) + EXPECTED_DESIGNS[1:]
    order = [design_label(f, s) for f, s in designs]
    pick = (pl.col("corpus") == corpus) & (pl.col("measure") == measure)
    c, k = with_design(cells.filter(pick)), with_design(copies.filter(pick))
    if c.is_empty():
        return None
    spans = cf.equal_spans({h: [v for col in ("ci_low", "ci_high", "mean") for v in c.filter(pl.col("head") == h)[col]]
                               + k.filter(pl.col("head") == h)["value"].to_list() for h in heads})
    panels = []
    for i, head in enumerate(heads):
        here = c.filter(pl.col("head") == head)
        base = here.filter((pl.col("family") == "tfidf") & (pl.col("stage") == "tf4"))
        rules = [{"x": base["mean"][0], "label": "TF-IDF", "dash": [4, 3]}] if not base.is_empty() else []
        panels.append(cf.interval_panel(
            _intervals(here), order=order, domain=spans[head], x_title=f"{MEASURE_NAMES[measure]} on the test split",
            dark=dark, ticks=k.filter(pl.col("head") == head).select(pl.col("design").alias("row"), "value", "colour"),
            rules=rules, title=HEAD_NAMES.get(head, head), y_labels=i % 2 == 0))
    return cf.grid(panels, dark)


def triangle(pairs: pl.DataFrame) -> pl.DataFrame:
    """Each compared pair once, the earlier design in the page's order as the row, with the row's
    verdict at Holm-corrected p < 0.05 and its two-line label."""
    rows = []
    for r in pairs.iter_rows(named=True):
        a, b = design_label(*design_of_key(r["design_a"])), design_label(*design_of_key(r["design_b"]))
        d, lo, hi = r["diff"], r["ci_low"], r["ci_high"]
        if DESIGN_ORDER.index(a) > DESIGN_ORDER.index(b):
            a, b, d, lo, hi = b, a, -d, -hi, -lo
        verdict = cf.verdict_of(d, r["p_holm"] is not None and r["p_holm"] < 0.05)
        rows.append({"head": r["head"], "row": a, "col": b, "diff": d, "ci_low": lo, "ci_high": hi,
                     "p_holm": r["p_holm"], "verdict": verdict,
                     "label": f"{cf.GLYPHS[verdict]}{cf.num(d, True)}\n[{cf.num(lo, True)}, {cf.num(hi, True)}]"})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def _verdict_grid(frame: pl.DataFrame, heads: list[str], subtitle: str, dark: bool, tooltip=()):
    panels = []
    for head in heads:
        h = frame.filter(pl.col("head") == head)
        if h.is_empty():
            continue
        cols = [d for d in DESIGN_ORDER if d in set(h["col"].to_list())]
        panels.append(cf.matrix_panel(
            h.select(pl.col("col").str.replace(" · ", "|").alias("x"), pl.col("row").alias("y"),
                     pl.col("label").alias("text"), "verdict", *[c for c in ("diff", "ci_low", "ci_high", "p_holm")
                                                                 if c in h.columns]),
            x_order=[c.replace(" · ", "|") for c in cols], y_order=[d for d in DESIGN_ORDER if d in set(h["row"].to_list())],
            dark=dark, fill="verdict", title=HEAD_NAMES.get(head, head), subtitle=subtitle, step=118, height_step=50,
            x_top=True, tooltip=tooltip))
    widest = max((frame.filter(pl.col("head") == h)["col"].n_unique() for h in heads), default=0)
    return cf.grid(panels, dark, columns=2 if widest <= 2 else 1, spacing=34)


def pairs_matrix(pairs: pl.DataFrame, corpus: str, heads: list[str], dark: bool = False):
    """Macro F1 of the row design minus the column design with its 95 % interval, filled where the
    paired bootstrap shows a difference (Holm within the target)."""
    tri = triangle(pairs.filter(pl.col("corpus") == corpus)) if not pairs.is_empty() else pl.DataFrame()
    if tri.is_empty():
        return None
    tips = [alt.Tooltip("y:N", title="Row"), alt.Tooltip("x:N", title="Against"),
            alt.Tooltip("diff:Q", title="Row minus column", format="+.3f"),
            alt.Tooltip("p_holm:Q", title="p (Holm)", format=".3f")]
    return _verdict_grid(tri, heads, "cell = row minus column", dark, tips)


def mcnemar_matrix(mcnemar: pl.DataFrame, corpus: str, heads: list[str], dark: bool = False):
    """Accuracy: in how many seeds McNemar's exact test (Holm within the seed) shows the row
    design more or less accurate; a verdict needs every seed to agree."""
    m = mcnemar.filter((pl.col("corpus") == corpus) & ~pl.col("misaligned")) if not mcnemar.is_empty() else mcnemar
    rows = []
    for r in m.iter_rows(named=True):
        a, b = design_label(*design_of_key(r["label_a"])), design_label(*design_of_key(r["label_b"]))
        a_better = r["acc_a"] > r["acc_b"]
        if DESIGN_ORDER.index(a) > DESIGN_ORDER.index(b):
            a, b, a_better = b, a, not a_better
        shown = r["p_holm"] is not None and r["p_holm"] < 0.05
        rows.append({"head": r["head"], "row": a, "col": b, "better": int(shown and a_better),
                     "worse": int(shown and not a_better)})
    if not rows:
        return None
    agg = pl.DataFrame(rows).group_by("head", "row", "col").agg(
        pl.col("better").sum(), pl.col("worse").sum(), pl.len().alias("seeds"))
    agg = agg.with_columns(
        pl.when(pl.col("better") == pl.col("seeds")).then(pl.lit(cf.VERDICTS[0]))
        .when(pl.col("worse") == pl.col("seeds")).then(pl.lit(cf.VERDICTS[2])).otherwise(pl.lit(cf.VERDICTS[1]))
        .alias("verdict"))
    agg = agg.with_columns(pl.format("{}better in {} of {}\nworse in {} of {}",
                                     pl.col("verdict").replace_strict(cf.GLYPHS), "better", "seeds", "worse",
                                     "seeds").alias("label"))
    return _verdict_grid(agg, heads, "seeds agreeing, row against column", dark)


# ----------------------------------------------------------------------------------------------
# Section 6: ByT5 against the better subword encoder
# ----------------------------------------------------------------------------------------------


def noninferiority_frame(noninf: pl.DataFrame, margin: float) -> pl.DataFrame:
    """One row per target and design: the difference, its intervals, and the verdict at `margin`
    (from the staged grid of Holm-corrected p) beside the thesis verdict."""
    rows = []
    for r in noninf.iter_rows(named=True):
        grid = r["margin_grid"]
        here = r["p_holm_at_margin"][min(range(len(grid)), key=lambda i: abs(grid[i] - margin))] < 0.05
        thesis = bool(r["noninferior_holm"])
        rows.append({
            "row": f"{HEAD_NAMES.get(r['head'], r['head'])} · {STAGE_LABELS[ARCH_STAGE[r['arch']]]}",
            "subword": FAMILY_LABELS.get(r["subword"], r["subword"]), "diff": r["diff"], "ci_low": r["ci_low"],
            "ci_high": r["ci_high"], "lower": r["lower_one_sided"],
            "thesis": "✓ meets the margin" if thesis else "misses the\nmargin",
            "here": ("✓ meets the margin" if here else "misses the\nmargin") + ("\n(differs)" if here != thesis else ""),
            "thesis_ok": thesis, "here_ok": here, "copies": f"{r['n_copies_a']} / {r['n_copies_b']}",
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def margin_text(margin: float) -> str:
    """0.02 -> '0.02', 0.0025 -> '0.0025'."""
    return f"{margin:.4f}".rstrip("0").rstrip(".") if margin else "0"


def noninferiority_chart(frame: pl.DataFrame, margin: float, thesis_margin: float, dark: bool = False):
    """ByT5 minus the better subword encoder per target: the dot and its two-sided interval, the
    bold one-sided lower bound the test reads, the zone below minus the margin shaded; the thesis
    verdict and the verdict at the chosen margin beside it."""
    if frame.is_empty():
        return None
    p = palette(dark)
    lo = min(frame["ci_low"].min(), -margin, -thesis_margin) - 0.02
    hi = max(frame["ci_high"].max(), 0.0) + 0.03
    order = frame["row"].to_list()
    plot = cf.interval_panel(
        frame.select("row", pl.col("diff").alias("mean"), pl.col("ci_low").alias("lo"), pl.col("ci_high").alias("hi"),
                     "lower", pl.lit(FAMILY_COLOURS["byt5"]).alias("colour")),
        order=order, domain=(lo, hi), x_title="Macro F1: ByT5 minus the better subword encoder", dark=dark,
        bound="lower", signed=True, value_column=False, width=320, step=44, zone=(lo, -margin, cf.WORSE),
        rules=[{"x": 0.0, "label": "0", "width": 1}, {"x": -thesis_margin, "label": f"thesis {margin_text(thesis_margin)}",
                                                     "dash": [5, 4], "colour": p.ink},
               {"x": -margin, "label": f"your margin {margin_text(margin)}", "colour": cf.WORSE, "width": 2}])

    def verdicts(field: str, ok: str, title: str, bold: bool):
        data = frame.select("row", pl.col(field).alias("text"), pl.when(pl.col(ok)).then(pl.lit(cf.BETTER_TEXT[dark]))
                            .otherwise(pl.lit(p.axis_label)).alias("colour"), pl.lit(bold).alias("bold"))
        return cf.text_column(data, order=order, title=title, dark=dark, width=125)

    return cf.row([plot, verdicts("thesis", "thesis_ok", f"Thesis verdict (margin {margin_text(thesis_margin)})", True),
                   verdicts("here", "here_ok", f"If the margin were {margin_text(margin)}", False)], dark)


# ----------------------------------------------------------------------------------------------
# Section 1: the assistant
# ----------------------------------------------------------------------------------------------


def outcomes_chart(outcomes: pl.DataFrame, variant: str, dark: bool = False):
    """KPI 1: per level of what the customer knows, how the conversations ended; the line above
    each bar spans the completed part, whose value is printed at the right."""
    p = palette(dark)
    here = {r["level"]: r for r in outcomes.filter(pl.col("variant") == variant).iter_rows(named=True)}
    levels = [lv for lv in KPI_LEVELS if lv in here]
    if not levels:
        return None
    order = [LEVEL_NAMES[lv] for lv in levels]
    segments = cf.stacked_shares([{"row": LEVEL_NAMES[lv], "n": here[lv]["n"],
                                   "parts": [(name, here[lv][key]) for key, name, _, _ in OUTCOMES]} for lv in levels])
    done = {lv: here[lv]["completed_unasked"] + here[lv]["completed_asked"] for lv in levels}
    kpi = pl.DataFrame([{"row": LEVEL_NAMES[lv], "start": 0.0, "end": done[lv] / here[lv]["n"],
                         "text": f"{cf.num(done[lv] / here[lv]['n'])} completed ({done[lv]} of {here[lv]['n']})"}
                        for lv in levels])
    y = alt.Y("row:N", sort=order, title=None)
    bracket = alt.Chart(kpi)
    plot = alt.layer(
        cf.stacked_panel(segments, order=order, names=[o[1] for o in OUTCOMES], fills=[o[2] for o in OUTCOMES],
                         inks=[o[3] for o in OUTCOMES], x_title="Share of conversations"),
        bracket.mark_rule(strokeWidth=2, color=p.ink).encode(x="start:Q", x2="end:Q", y=y, yOffset=alt.value(2)),
        bracket.mark_tick(orient="vertical", size=8, thickness=2, color=p.ink).encode(x="end:Q", y=y, yOffset=alt.value(2)),
        bracket.mark_text(align="left", dx=5, fontSize=9, color=p.ink).encode(x="end:Q", y=y, yOffset=alt.value(2),
                                                                              text=alt.value("KPI 1")),
    ).properties(width=420, height=alt.Step(44))
    return cf.row([plot, cf.text_column(kpi, order=order, title="KPI 1: completed by the assistant", dark=dark)], dark)


def coverage_chart(coverage: pl.DataFrame, variant: str, dark: bool = False):
    """For the customer who knows every answer: per target, the questions whose correct label was
    among the three options offered, and those where it was not (vermillion)."""
    here = coverage.filter((pl.col("level") == KPI_LEVELS[0]) & (pl.col("variant") == variant))
    if here.is_empty():
        return None
    order = [KPI_HEAD_NAMES[h] for h in HEADS if h in set(here["head"].to_list())]
    names = ["Correct label among the three options", "Correct label not offered"]
    rows = [{"row": KPI_HEAD_NAMES[r["head"]], "n": r["asked"],
             "parts": [(names[0], r["confirmed"]), (names[1], r["asked"] - r["confirmed"])]} for r in here.iter_rows(named=True)]
    text = pl.DataFrame([{"row": KPI_HEAD_NAMES[r["head"]], "text": f"{r['asked'] - r['confirmed']} of {r['asked']} questions unsettled"}
                         for r in here.iter_rows(named=True)])
    bars = cf.stacked_panel(cf.stacked_shares(rows), order=order, names=names,
                            fills=[cf.NEUTRAL_FILL[dark], cf.WORSE], inks=[palette(dark).ink, "#FFFFFF"],
                            x_title="Share of questions asked of a customer who knows every answer")
    return cf.row([bars, cf.text_column(text, order=order, title="Could not be settled", dark=dark)], dark)


def labels_chart(labels: pl.DataFrame, variant: str, dark: bool = False):
    """KPI 3: macro precision and accuracy of the final labels per target (rows) and level of what
    the customer knows (columns), shaded on the 0 to 1 ramp, values printed (no interval: the
    thesis reports none)."""
    here = labels.filter(pl.col("variant") == variant)
    if here.is_empty():
        return None
    panels = []
    for measure, title, heads in (("macro_precision", "Macro precision (KPI 3)", list(HEADS)),
                                  ("accuracy", "Accuracy", ["type", "priority", "queue", "all"])):
        data = here.filter(pl.col("head").is_in(heads) & pl.col(measure).is_not_null()).select(
            pl.col("level").replace_strict({lv: LEVEL_SHORT[lv].replace(", ", ",|") for lv in KPI_LEVELS}).alias("x"),
            pl.col("head").replace_strict(KPI_HEAD_NAMES).alias("y"), pl.col(measure).alias("value"),
            pl.col(measure).map_elements(cf.num, return_dtype=pl.Utf8).alias("text"))
        panels.append(cf.matrix_panel(data, x_order=[LEVEL_SHORT[lv].replace(", ", ",|") for lv in KPI_LEVELS],
                                      y_order=[KPI_HEAD_NAMES[h] for h in heads], dark=dark, legend="Share", title=title,
                                      step=92, height_step=36, x_top=True))
    return cf.grid(panels, dark, spacing=40, shared_colour=True)


def turns_chart(turns: pl.DataFrame, level: str, variant: str, dark: bool = False):
    """KPI 2: completed conversations by the turns they took, apart for those without and with a
    question; each panel's title gives its median."""
    here = turns.filter((pl.col("level") == level) & (pl.col("variant") == variant))
    if here.is_empty():
        return None
    max_turns, top = max([4, *here["turns"].to_list()]), max([1, *here["n"].to_list()])
    panels = []
    for asked, name, colour in ((False, "No question needed", OUTCOMES[0][2]), (True, "After a question", OUTCOMES[1][2])):
        counts = dict(zip(*here.filter(pl.col("asked") == asked).select("turns", "n").to_dict(as_series=False).values()))
        expanded = sorted(t for t, n in counts.items() for _ in range(n))
        total = len(expanded)
        median = (expanded[total // 2] if total % 2 else (expanded[total // 2 - 1] + expanded[total // 2]) / 2) if total else 0
        title = f"{name}: {total} conversations, median {median:g} turn{'s' if median != 1 else ''}" if total else f"{name}: none"
        frame = pl.DataFrame({"x": list(range(1, max_turns + 1)), "n": [counts.get(t, 0) for t in range(1, max_turns + 1)]})
        panels.append(cf.count_panel(frame, x_title="Turns until the ticket was created", colour=colour, dark=dark,
                                     title=title, top=top))
    return cf.grid(panels, dark, columns=2, spacing=40)


def tradeoff_chart(curves: pl.DataFrame, source: dict, chosen: dict[str, float], dark: bool = False):
    """Per target: the share of labels accepted without a question against the macro precision
    (solid) and accuracy (dashed) of those labels, one point per threshold; the threshold in use
    (diamond), the knee of the precision curve (open circle) and the reader's (vermillion ring)."""
    p = palette(dark)
    heads = [h for h in HEADS if h in set(curves["head"].to_list())]
    if not heads:
        return None
    spans = cf.equal_spans({h: curves.filter(pl.col("head") == h)["share_accepted"].to_list() for h in heads},
                           step=0.05, pad=0.05, ceiling=1.0)
    y_lo = int(min(curves["macro_precision"].min(), curves["accuracy"].drop_nans().drop_nulls().min()) * 20 - 0.2) / 20
    y_scale = alt.Scale(domain=[y_lo, 1.0], nice=False)
    panels = []
    for i, head in enumerate(heads):
        c = curves.filter(pl.col("head") == head).sort("threshold")
        long = pl.concat([c.select(pl.col("share_accepted").alias("x"), pl.col(m).alias("y"), "threshold",
                                   pl.lit(name).alias("series"))
                          for m, name in (("macro_precision", "precision"), ("accuracy", "accuracy"))])
        lo, hi = spans[head]

        def at(t: float, **mark):
            row = c.filter(pl.col("threshold").round(2) == round(t, 2))
            if row.is_empty():
                return None
            x, y = row["share_accepted"][0], row["macro_precision"][0]
            flip = (x - lo) / (hi - lo) > 0.62
            return {"x": x, "y": y, **mark, "dx": -mark.get("dx", 10) if flip else mark.get("dx", 10)}

        marks = [at(source["knees"][head], shape="circle", size=230, filled=False, tag=f"{source['knees'][head]:.2f} knee", dy=-14),
                 at(source["thresholds_in_use"][head], shape="diamond", tag=f"{source['thresholds_in_use'][head]:.2f} in use", dy=18),
                 at(chosen[head], shape="circle", size=520, filled=False, stroke=3, colour=cf.WORSE,
                    tag=f"{chosen[head]:.2f} yours", dx=22, dy=-4, bold=True)]
        panels.append(cf.lines_panel(
            long, series={"precision": (cf.BETTER_TEXT[dark], []), "accuracy": (p.axis_label, [4, 3])},
            x_scale=alt.Scale(domain=[lo, hi], nice=False), y_scale=y_scale, x_title="Share accepted without a question",
            y_title="Precision / accuracy of accepted labels" if i == 0 else None,
            x_axis=alt.Axis(format=".0%", values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], labelOverlap=True),
            y_axis=alt.Axis(format=".2f", labels=i == 0, ticks=i == 0), dark=dark, marks=[m for m in marks if m],
            title=HEAD_NAMES[head], subtitle="solid: macro precision · dashed: accuracy" if i == 0 else "",
            tooltip=[alt.Tooltip("threshold:Q", title="Threshold t", format=".2f"),
                     alt.Tooltip("x:Q", title="Accepted without a question", format=".3f"),
                     alt.Tooltip("y:Q", title="Macro precision", format=".3f")]))
    return cf.grid(panels, dark, columns=3, spacing=14)


def thresholds_text(thresholds: dict[str, float]) -> str:
    """'type 0.60 · priority 0.60 · queue 0.50'."""
    return " · ".join(f"{h} {thresholds[h]:.2f}" for h in HEADS if h in thresholds)


def ticket_outcomes(rows: list[dict], thresholds: dict[str, float], is_accepted) -> dict[str, int]:
    """Development tickets at their first classification under `thresholds`: accepted on every
    target (all three right, or a label wrong) or with a question. `is_accepted` is
    threshold_tradeoff.is_accepted, passed in so this module stays light."""
    counts = dict.fromkeys(TICKET_OUTCOMES, 0)
    for r in rows:
        if all(is_accepted(r["pred"][h], thresholds[h]) for h in thresholds):
            counts[TICKET_OUTCOMES[0 if all(r["pred"][h]["label"] == r["gold"][h] for h in thresholds) else 1]] += 1
        else:
            counts[TICKET_OUTCOMES[2]] += 1
    return counts


def ticket_outcome_chart(sets: list[tuple[str, dict[str, int]]], dark: bool = False):
    """One bar per set of thresholds: the development tickets cleared with every label right
    (blue), cleared with a label wrong (vermillion) and those with a question (neutral)."""
    p = palette(dark)
    order = [name for name, _ in sets]
    segments = cf.stacked_shares([{"row": name, "n": sum(c.values()), "parts": [(o, c[o]) for o in TICKET_OUTCOMES]}
                                  for name, c in sets])
    text = pl.DataFrame([{"row": name, "text": f"{c[TICKET_OUTCOMES[0]] + c[TICKET_OUTCOMES[1]]:,} of {sum(c.values()):,} clear;"
                                               f"\n{c[TICKET_OUTCOMES[1]]:,} go out mislabelled"} for name, c in sets])
    bars = cf.stacked_panel(segments, order=order, names=list(TICKET_OUTCOMES),
                            fills=[cf.BETTER, cf.WORSE, cf.NEUTRAL_FILL[dark]], inks=["#FFFFFF", "#FFFFFF", p.ink],
                            x_title="Share of development tickets at their first classification")
    return cf.row([bars, cf.text_column(text, order=order, title="Tickets", dark=dark, width=200)], dark)


# ----------------------------------------------------------------------------------------------
# Section 3 (languages) and A (uncleaned text)
# ----------------------------------------------------------------------------------------------


def raw_chart(raw: pl.DataFrame, raw_copies: pl.DataFrame, corpus: str, heads: list[str], dark: bool = False):
    """Uncleaned minus cleaned test macro F1 per target and design: seed copies, mean and paired
    95 % interval on one symmetric scale; ▲ / ▼ where an unadjusted interval excludes zero."""
    pick = (pl.col("corpus") == corpus) & (pl.col("measure") == "f1")
    here, ticks = with_design(raw.filter(pick)), with_design(raw_copies.filter(pick))
    if here.is_empty():
        return None
    p = palette(dark)
    values = [abs(v) for v in [*here["ci_low"].drop_nulls(), *here["ci_high"].drop_nulls(), *here["mean"], *ticks["value"]]]
    reach = max(0.01, round(max(values) * 1.15 + 0.0049, 2))
    order = present_order(here)
    here = here.with_columns(
        pl.when(pl.col("ci_low") > 0).then(pl.lit("▲ ")).when(pl.col("ci_high") < 0).then(pl.lit("▼ ")).otherwise(pl.lit(""))
        .alias("glyph"),
        pl.when(pl.col("ci_low") > 0).then(pl.lit(cf.BETTER_TEXT[dark])).when(pl.col("ci_high") < 0).then(pl.lit(cf.WORSE))
        .otherwise(pl.lit(p.ink)).alias("ink"))
    panels = []
    for i, head in enumerate(heads):
        h = here.filter(pl.col("head") == head)
        frame = _intervals(h).with_columns(h["ink"], pl.Series("label", [
            g + cf.interval_text(m, lo, hi, signed=True) for g, m, lo, hi in h.select("glyph", "mean", "ci_low", "ci_high").iter_rows()],
            dtype=pl.Utf8))
        panels.append(cf.interval_panel(
            frame, order=order, domain=(-reach, reach), x_title="Macro F1: uncleaned minus cleaned text", dark=dark,
            ticks=ticks.filter(pl.col("head") == head).select(pl.col("design").alias("row"), "value", "colour"),
            rules=[{"x": 0.0, "width": 1}], signed=True, title=HEAD_NAMES.get(head, head), y_labels=i % 2 == 0))
    largest, widest = max(abs(v) for v in here["mean"]), max([0.0, *[abs(v) for v in [*here["ci_low"].drop_nulls(),
                                                                                       *here["ci_high"].drop_nulls()]]])
    return cf.grid(panels, dark, title=f"Every mean difference lies within ±{largest:.3f}, every interval within ±{widest:.3f}")


def language_chart(languages: pl.DataFrame, corpus: str, head: str, basis: str, dark: bool = False):
    """Macro F1 per language (columns, with their test tickets) and design (rows) on a fixed 0 to
    1 ramp; groups under MIN_GROUP tickets dashed and greyed. By detection the tickets labelled
    German are split again in a block below."""
    here = with_design(languages.filter((pl.col("corpus") == corpus) & (pl.col("head") == head)
                                        & (pl.col("basis") == basis) & pl.col("f1").is_not_null()))
    if here.is_empty():
        return None
    order, present = present_order(here), set(here["group"].to_list())

    def block(groups: list[str], title: str):
        header = {g: f"{LANGUAGE_NAMES[g]}|{n:,} tickets" for g, n in here.unique("group").select("group", "n").iter_rows()}
        rows = here.filter(pl.col("group").is_in(groups)).select(
            pl.col("group").replace_strict(header).alias("x"), pl.col("design").alias("y"), pl.col("f1").alias("value"),
            pl.col("f1").map_elements(cf.num, return_dtype=pl.Utf8).alias("text"), (pl.col("n") < MIN_GROUP).alias("faint"))
        return cf.matrix_panel(rows, x_order=[header[g] for g in groups], y_order=order, dark=dark, legend="Macro F1",
                               title=title, step=92, height_step=30)

    main = block([g for g in LANGUAGES if g in present], "By the language label" if basis == "label" else "By the detected language")
    split = [g for g in GERMAN_SPLIT if g in present]
    return cf.grid([main, block(split, "The tickets labelled German, again, split by detection") if split else None],
                   dark, columns=1, spacing=24, shared_colour=True)


LANGUAGE_MEASURES = {"accuracy": ("accuracy", "acc_low", "acc_high"), "f1": ("f1", "f1_low", "f1_high")}


def language_interval_chart(languages: pl.DataFrame, corpus: str, head: str, measure: str, mix_name: str = "",
                            dark: bool = False):
    """Macro F1 or accuracy per detected language and design with its 95 % interval, one panel per
    group (the language-mix panel first, accuracy only), three to a row on one scale."""
    value, low, high = LANGUAGE_MEASURES[measure]
    if languages.is_empty() or low not in languages.columns:
        return None
    panels_order = (MIX_GROUP, "de", "fr", "en", "es", "pt")
    here = with_design(languages.filter(
        (pl.col("corpus") == corpus) & (pl.col("head") == head) & pl.col("basis").is_in(["detected", "partner_mix"])
        & pl.col("group").is_in(panels_order) & pl.col(value).is_not_null() & pl.col(low).is_not_null()))
    if here.is_empty():
        return None
    order = present_order(here)
    lo = max(0.0, int((here[low].min() - 0.02) * 10) / 10)
    panels = []
    for i, group in enumerate(g for g in panels_order if g in set(here["group"].to_list())):
        g = here.filter(pl.col("group") == group)
        name = f"Language mix ({mix_name} re-weighted)" if group == MIX_GROUP else LANGUAGE_NAMES[group]
        panels.append(cf.interval_panel(_intervals(g, mean=value, lo=low, hi=high), order=order, domain=(lo, 1.0),
                                        x_title=MEASURE_NAMES[measure], dark=dark, title=f"{name} · {int(g['n'].max()):,} tickets",
                                        y_labels=i % 3 == 0, width=185, step=26))
    return cf.grid(panels, dark, columns=3, spacing=14)


# ----------------------------------------------------------------------------------------------
# Section B: which classes are hard
# ----------------------------------------------------------------------------------------------


def _one_head(frame: pl.DataFrame, corpus: str, head: str) -> pl.DataFrame:
    return with_design(frame.filter((pl.col("corpus") == corpus) & (pl.col("head") == head))) if not frame.is_empty() else frame


def class_chart(per_class: pl.DataFrame, corpus: str, head: str, dark: bool = False):
    """Per-class F1 of every design for one target. Up to MAX_BARS classes, a matrix of class
    (rows, largest first, with its test tickets) by design; above it, the spread of the classes'
    F1 per design (a tick per class, the bold tick their mean, the macro F1)."""
    here = _one_head(per_class, corpus, head)
    if here.is_empty():
        return None
    designs = present_order(here)
    support = here.group_by("class").agg(pl.col("support").max()).sort("support", descending=True)
    if support.height <= MAX_BARS:
        classes = [c.replace("[CONCAT]", " / ") for c in support["class"]]
        cells = here.select(pl.col("design").str.replace(" · ", "|").alias("x"),
                            pl.col("class").str.replace_all(r"\[CONCAT\]", " / ").alias("y"),
                            pl.col("f1").alias("value"), pl.col("f1").map_elements(cf.num, return_dtype=pl.Utf8).alias("text"))
        tickets = support.select(pl.lit("Test|tickets").alias("x"), pl.col("class").str.replace_all(r"\[CONCAT\]", " / ").alias("y"),
                                 pl.lit(None, dtype=pl.Float64).alias("value"),
                                 pl.col("support").map_elements(lambda v: f"{v:,}", return_dtype=pl.Utf8).alias("text"))
        return cf.grid([cf.matrix_panel(pl.concat([tickets, cells]), x_order=["Test|tickets", *[d.replace(" · ", "|") for d in designs]],
                                        y_order=classes, dark=dark, legend="F1", step=86, height_step=26,
                                        title=f"{HEAD_NAMES.get(head, head)}: F1 per class and design")], dark)
    values = here.select(pl.col("design").alias("category"), pl.col("f1").alias("value"), "colour", "class")
    means = here.group_by("design").agg(pl.col("f1").mean().alias("mean"), (pl.col("f1") == 0).sum().alias("zero")).select(
        pl.col("design").alias("category"), "mean",
        pl.format("macro F1 {}\nF1 0: {}", pl.col("mean").round(2), "zero").alias("text"))
    return cf.grid([cf.strip_panel(values, means, order=designs, y_title="F1 of a class", dark=dark, domain=(0, 1),
                                   title=f"{HEAD_NAMES.get(head, head)}: F1 of each of {support.height} classes, per design",
                                   width=640, tooltip=[alt.Tooltip("class:N", title="Class"),
                                                       alt.Tooltip("value:Q", title="F1", format=".3f")])], dark)


def confusion_chart(confusion: pl.DataFrame, corpus: str, head: str, design: str, order: list[str], dark: bool = False):
    """Row-normalised confusion matrix of one design: each true class's row sums to 1, the boxed
    diagonal is its recall, a class never predicted right shows a vermillion 0. None for a target
    with more classes than MAX_BARS."""
    here = _one_head(confusion, corpus, head)
    here = here.filter(pl.col("design") == design) if not here.is_empty() else here
    classes = [c for c in order if not here.is_empty() and c in set(here["true"].to_list())]
    if here.is_empty() or len(classes) > MAX_BARS:
        return None
    here = here.with_columns((pl.col("count") / pl.col("count").sum().over("true")).fill_nan(0.0).alias("share"))
    frame = here.select(pl.col("pred").alias("x"), pl.col("true").alias("y"), pl.col("share").alias("value"),
                        pl.when((pl.col("share") >= 0.005) | (pl.col("true") == pl.col("pred")))
                        .then(pl.col("share").map_elements(cf.num, return_dtype=pl.Utf8)).otherwise(pl.lit("")).alias("text"),
                        (pl.col("true") == pl.col("pred")).alias("outline"))
    step = 46 if len(classes) <= 6 else 40 if len(classes) <= 12 else 29
    return cf.grid([cf.matrix_panel(frame, x_order=classes, y_order=classes, dark=dark, legend="Share of the row",
                                    title=f"{HEAD_NAMES.get(head, head)} · {design}: where each true class goes",
                                    x_title="Predicted class", y_title="True class", step=step, x_top=True)], dark)


def class_language_chart(per_class: pl.DataFrame, per_class_language: pl.DataFrame, corpus: str, head: str,
                         design: str, basis: str, dark: bool = False):
    """Per-class F1 of one design in each language (columns, with their test tickets) next to the
    whole split; a class with fewer than MIN_GROUP tickets in a language dashed and greyed."""
    by_lang = _one_head(per_class_language, corpus, head)
    if by_lang.is_empty():
        return None
    by_lang = by_lang.filter((pl.col("design") == design) & (pl.col("basis") == basis))
    whole = _one_head(per_class, corpus, head).filter(pl.col("design") == design)
    if by_lang.is_empty() or whole.is_empty():
        return None
    order = whole.sort("support", descending=True)["class"].head(MAX_BARS).to_list()
    langs = [g for g in LANGUAGES if g in set(by_lang["language"].to_list())]
    header = {"all": f"All|{int(whole['support'].sum()):,} tickets",
              **{g: f"{LANGUAGE_NAMES[g]}|{n:,} tickets" for g, n in by_lang.unique("language").select("language", "n").iter_rows()}}
    frame = pl.concat([whole.select(pl.lit("all").alias("language"), "class", "f1", "support"),
                       by_lang.select("language", "class", "f1", "support")], how="vertical_relaxed").filter(
        pl.col("class").is_in(order) & pl.col("language").is_in(["all", *langs]))
    cells = frame.select(pl.col("language").replace_strict(header).alias("x"),
                         pl.col("class").str.replace_all(r"\[CONCAT\]", " / ").alias("y"), pl.col("f1").alias("value"),
                         pl.col("f1").map_elements(cf.num, return_dtype=pl.Utf8).alias("text"),
                         (pl.col("support") < MIN_GROUP).alias("faint"))
    return cf.grid([cf.matrix_panel(cells, x_order=[header[g] for g in ["all", *langs]], y_order=[c.replace("[CONCAT]", " / ") for c in order],
                                    dark=dark, legend="F1", step=92, height_step=28,
                                    title=f"{HEAD_NAMES.get(head, head)} · {design}: F1 per class and "
                                          f"{'detected language' if basis == 'detected' else 'language label'}")], dark)


# ----------------------------------------------------------------------------------------------
# Sections 5 and C: the validation probes
# ----------------------------------------------------------------------------------------------


def _probes(frame: pl.DataFrame, section: str) -> pl.DataFrame:
    return frame.filter(pl.col("section") == section) if not frame.is_empty() and "section" in frame.columns else pl.DataFrame()


def conditioning_frame(probes: pl.DataFrame) -> pl.DataFrame:
    """One row per backbone and strategy in Table 7's order, with its verdict text."""
    c = _probes(probes, "conditioning")
    rows = [{"family": f, "arm": r["arm"], "row": f"{FAMILY_LABELS.get(f, f)} · {r['arm']}", "diff": r["diff"],
             "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "ref_mean": r["ref_mean"], "trials": f"{r['n']} / {r['ref_n']}",
             "verdict": VERDICT_TEXT.get(r["verdict"], r["verdict"]) + ("" if r["in_thesis"] else "\n(provisional)"),
             "code": r["verdict"], "in_thesis": bool(r["in_thesis"]), "cost_ratio": r["cost_ratio"]}
            for f in CONDITIONING_FAMILIES if not c.is_empty() for r in c.filter(pl.col("family") == f).iter_rows(named=True)]
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def conditioning_chart(probes: pl.DataFrame, trials: pl.DataFrame, dark: bool = False):
    """Each strategy minus independent heads (validation macro F1): its single runs as ticks
    measured from the independent heads' mean, the mean difference with its Dunnett T3 interval,
    the equivalence band shaded; runs and verdict beside."""
    frame = conditioning_frame(probes)
    if frame.is_empty():
        return None
    p = palette(dark)
    order = frame["row"].to_list()
    runs = _probes(trials, "conditioning").filter(pl.col("arm") != "reference").join(
        frame.select("family", "arm", "row", "ref_mean"), on=["family", "arm"], how="inner").select(
        "row", (pl.col("y") - pl.col("ref_mean")).alias("value"),
        pl.col("family").replace_strict(FAMILY_COLOURS).alias("colour"))
    values = [*frame["ci_lo"], *frame["ci_hi"], *runs["value"], -MARGIN, MARGIN]
    plot = cf.interval_panel(
        frame.select("row", pl.col("diff").alias("mean"), pl.col("ci_lo").alias("lo"), pl.col("ci_hi").alias("hi"),
                     pl.col("family").replace_strict(FAMILY_COLOURS).alias("colour")),
        order=order, domain=(min(values) - 0.01, max(values) + 0.01), dark=dark, ticks=runs, signed=True,
        x_title="Validation macro F1: strategy minus independent heads", value_column=False, width=330, step=40,
        zone=(-MARGIN, MARGIN, p.axis_label), rules=[{"x": 0.0, "label": f"within ±{MARGIN:.2f}: equivalent", "width": 1}])
    ink = pl.when(pl.col("in_thesis")).then(pl.lit(p.ink)).otherwise(pl.lit(p.axis_label)).alias("colour")
    return cf.row([plot, cf.text_column(frame.select("row", pl.col("trials").alias("text"), ink), order=order, title="Runs",
                                        dark=dark, width=50, step=40),
                   cf.text_column(frame.select("row", pl.col("verdict").alias("text"), ink, pl.lit(True).alias("bold")),
                                  order=order, title="Verdict", dark=dark, width=110, step=40)], dark, spacing=8)


def depth_frames(probes: pl.DataFrame, trials: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(each run with its number of trainable blocks and GPU, one row per target and depth with its
    mean and verdict against the kept depth)."""
    p, t = _probes(probes, "depth"), _probes(trials, "depth")
    if p.is_empty() or t.is_empty():
        return pl.DataFrame(), pl.DataFrame()
    kept = p["reference_value"][0]
    t = t.with_columns(pl.when(pl.col("arm") == "reference").then(pl.lit(kept)).otherwise(pl.col("arm")).alias("blocks"),
                       pl.col("device").map_elements(gpu_label, return_dtype=pl.Utf8).alias("device_name"))
    means = t.group_by("head", "blocks").agg(pl.col("y").mean().alias("mean"), pl.len().alias("n")).join(
        p.select("head", pl.col("arm").alias("blocks"), "verdict", "diff", "ci_lo", "ci_hi", "n_needed"),
        on=["head", "blocks"], how="left").with_columns((pl.col("blocks") == kept).alias("kept"))
    return t, means


def depth_chart(probes: pl.DataFrame, trials: pl.DataFrame, dark: bool = False):
    """Per target: validation macro F1 of every run at each number of trainable blocks, the mean
    as a bold tick joined across depths, and above each depth its verdict against the kept one."""
    t, means = depth_frames(probes, trials)
    if t.is_empty():
        return None
    p = palette(dark)
    short = {"ADOPT": "✓\nadopted", "WORSE": "✗\nworse", "EQUIVALENT": "≈\nequiv.", "NOT_SHOWN": "not\nshown", "MIXED": "not\ncomp."}
    panels = []
    for i, head in enumerate(h for h in HEADS if h in set(t["head"].to_list())):
        th, mh = t.filter(pl.col("head") == head), means.filter(pl.col("head") == head).sort("blocks")
        lo, hi = th["y"].min(), th["y"].max()
        pad = max(0.01, (hi - lo) * 0.12)
        mh = mh.select(pl.col("blocks").alias("category"), "mean", "kept",
                       pl.when(pl.col("kept")).then(pl.lit("kept")).otherwise(pl.col("verdict").replace_strict(short, default="")).alias("text"),
                       pl.when(pl.col("verdict") == "WORSE").then(pl.lit(cf.WORSE)).when(pl.col("kept"))
                       .then(pl.lit(cf.BETTER_TEXT[dark])).otherwise(pl.lit(p.axis_label)).alias("text_colour"))
        panels.append(cf.strip_panel(
            th.select(pl.col("blocks").alias("category"), pl.col("y").alias("value"), "device_name"), mh,
            order=list(DEPTH_ORDER), y_title="Validation macro F1" if i == 0 else None, dark=dark, joined=True,
            domain=(lo - pad, hi + 2.2 * pad), x_title="Trainable blocks", title=HEAD_NAMES.get(head, head), width=205,
            tooltip=[alt.Tooltip("value:Q", title="Validation macro F1", format=".3f"), alt.Tooltip("device_name:N", title="GPU")]))
    return cf.grid(panels, dark, columns=3, spacing=16)
