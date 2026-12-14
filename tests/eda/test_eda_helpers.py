"""eda/_eda_helpers.py: the section readings of eda/eda.py name what the charted frame holds and
stay silent, without raising, when it holds nothing; the chart composites bin and mark what
they claim and build a spec, or nothing for an empty frame."""

from __future__ import annotations

import math

import _chart_forms as cf
import _eda_helpers as hu
import polars as pl
from tests.conftest import checked


def _tickets() -> pl.DataFrame:
    return pl.DataFrame({
        "label": ["net"] * 6 + ["disk"] * 3 + ["mail"],
        "type": ["bug"] * 5 + ["task"] * 5,
        "_text_len": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        "_subject_len": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "_body_len": [90, 180, 270, 360, 450, 540, 630, 720, 810, 900],
        "_subject_ratio": [0.5] * 6 + [0.2] * 3 + [0.1],
    })


def test_distribution_reading():
    violations: list[str] = []
    df = _tickets()
    counts = df.group_by("label").len().sort("len", descending=True)
    top, second = counts["label"][0], counts["label"][1]

    with checked(violations, "top_class_and_lead"):
        out = hu.distribution_reading(df, "label", "label")
        expected = (f"`{top}`", f"{counts['len'][0] / df.height:.1%}",
                    f"{counts['len'][0] / counts['len'][1]:.1f} times", f"`{second}`")
        if not all(part in out for part in expected):
            violations.append(f"top_class_and_lead: must name the top two classes and their ratio, got {out!r}")

    with checked(violations, "classes_up_to_coverage"):
        out = hu.distribution_reading(df, "label", "label")
        share = (counts["len"][0] + counts["len"][1]) / df.height
        if f"The 2 most frequent of {counts.height} classes hold {share:.1%}" not in out:
            violations.append(f"classes_up_to_coverage: two classes reach the target, got {out!r}")

    with checked(violations, "near_tie_reads_as_about_as_many"):
        tied = pl.DataFrame({"label": [top, second] * counts["len"][0]})
        out = hu.distribution_reading(tied, "label", "label")
        if "about as many" not in out or "1.0 times" in out:
            violations.append(f"near_tie_reads_as_about_as_many: equal leaders get no ratio, got {out!r}")

    with checked(violations, "single_class"):
        only = df.filter(pl.col("label") == top)
        out = hu.distribution_reading(only, "label", "label")
        if f"`{top}`" not in out or "times" in out:
            violations.append(f"single_class: no ratio against a missing second class, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [hu.distribution_reading(df.head(0), "label", "label"),
                hu.distribution_reading(df, "absent", "label")]
        if any(outs):
            violations.append(f"nothing_to_describe: empty frame or column gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def distribution_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_text_length_reading():
    violations: list[str] = []
    df = _tickets()

    with checked(violations, "medians_of_all_parts"):
        out = hu.text_length_reading(df)
        expected = [f"{df[c].median():,.0f}" for c in ("_text_len", "_subject_len", "_body_len")]
        expected.append(f"{df['_subject_ratio'].median():.1%}")
        if not all(part in out for part in expected):
            violations.append(f"medians_of_all_parts: every median must appear, got {out!r}")

    with checked(violations, "text_only"):
        out = hu.text_length_reading(df.select("_text_len"))
        if f"{df['_text_len'].median():,.0f}" not in out or "subject" in out:
            violations.append(f"text_only: no subject claim without subject columns, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        out = hu.text_length_reading(df.head(0))
        if out:
            violations.append(f"nothing_to_describe: an empty frame gives no reading, got {out!r}")

    if violations:
        raise AssertionError(
            f"Validation def text_length_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_ratio_by_group_reading():
    violations: list[str] = []
    df = _tickets()
    groups = df.group_by("label").agg(pl.col("_subject_ratio").median(), pl.len().alias("n")).sort("_subject_ratio")

    with checked(violations, "extreme_groups"):
        out = hu.ratio_by_group_reading(df, "label", "Label")
        high, low = groups.row(-1, named=True), groups.row(0, named=True)
        if not (out.index(f"`{high['label']}`") < out.index(f"`{low['label']}`") and f"n={low['n']}" in out):
            violations.append(f"extreme_groups: highest group first, then the lowest with its n, got {out!r}")

    with checked(violations, "equal_medians"):
        out = hu.ratio_by_group_reading(df.with_columns(pl.lit(0.3).alias("_subject_ratio")), "label", "Label")
        if f"all {groups.height} groups" not in out or "highest" in out:
            violations.append(f"equal_medians: a tie names no highest group, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        out = hu.ratio_by_group_reading(df.head(0), "label", "Label")
        if out:
            violations.append(f"nothing_to_describe: an empty frame gives no reading, got {out!r}")

    if violations:
        raise AssertionError(
            f"Validation def ratio_by_group_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_cooccurrence_reading():
    violations: list[str] = []
    df = _tickets()
    pairs = df.group_by("label", "type").len().sort("len", descending=True)

    with checked(violations, "top_pair_and_occupancy"):
        out = hu.cooccurrence_reading(df, "label", "type", "Label", "Type")
        top = pairs.row(0, named=True)
        expected = (f"`{top['label']}`", f"`{top['type']}`", f"{top['len'] / df.height:.1%}",
                    f"{pairs.height} of the {df['label'].n_unique() * df['type'].n_unique()}")
        if not all(part in out for part in expected):
            violations.append(f"top_pair_and_occupancy: must name the pair and the pair count, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        out = hu.cooccurrence_reading(df.head(0), "label", "type", "Label", "Type")
        if out:
            violations.append(f"nothing_to_describe: an empty frame gives no reading, got {out!r}")

    if violations:
        raise AssertionError(
            f"Validation def cooccurrence_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_feasibility_reading():
    violations: list[str] = []
    clean = [("Label", 4, 0, 0), ("Type", 2, 0, 0)]
    gaps = [("Label", 4, 2, 1), ("Type", 2, 0, 0)]

    with checked(violations, "all_feasible"):
        out = hu.feasibility_reading(clean)
        if f"All {sum(sum(r[1:]) for r in clean)} classes" not in out:
            violations.append(f"all_feasible: must count every class as feasible, got {out!r}")

    with checked(violations, "gaps_counted_and_located"):
        out = hu.feasibility_reading(gaps)
        _, ok, thin, miss = gaps[0]
        expected = (f"{miss} would be absent", f"{thin} thin", f"{gaps[0][0]} ({thin + miss} of {ok + thin + miss})")
        if not all(part in out for part in expected):
            violations.append(f"gaps_counted_and_located: counts and the worst dimension, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [hu.feasibility_reading([]), hu.feasibility_reading([("Label", 0, 0, 0)])]
        if any(outs):
            violations.append(f"nothing_to_describe: no classes gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def feasibility_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_binned_counts_and_edges():
    violations: list[str] = []
    values = pl.Series([0, 1, 2, 3, 10, 11, 250])
    edges = [2.0, 10.0]

    with checked(violations, "bins_hold_values_up_to_their_edge"):
        frame = hu.binned_counts(values, edges)
        bounds = [-float("inf"), *edges, float("inf")]
        expected = [sum(1 for v in values if lo < v <= hi) for lo, hi in zip(bounds, bounds[1:])]
        if frame["n"].to_list() != expected or frame["label"][-1] != f">{edges[-1]:g}":
            violations.append(f"bins_hold_values_up_to_their_edge: expected {expected}, got {frame.to_dicts()}")

    with checked(violations, "without_over_bin_nothing_is_lost"):
        frame = hu.binned_counts(values, edges, over=False)
        if frame.height != len(edges) or frame["n"].sum() != len(values):
            violations.append(f"without_over_bin_nothing_is_lost: {frame.to_dicts()}")

    with checked(violations, "log_edges_cover_the_range_on_one_two_five"):
        lo, hi = 7.0, 1234.0
        out = hu.log_edges(lo, hi)
        mantissas = {round(e / 10 ** math.floor(math.log10(e)), 6) for e in out}
        if not (out[0] <= lo and out[-1] >= hi and out == sorted(out) and mantissas <= {1, 2, 5}):
            violations.append(f"log_edges_cover_the_range_on_one_two_five: got {out}")

    if violations:
        raise AssertionError(
            f"Validation def binned_counts/log_edges failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_charts_build_or_stay_silent():
    violations: list[str] = []
    df = _tickets()
    edges = hu.log_edges(float(df["_text_len"].min()), float(df["_text_len"].max()))
    builders = {
        "class_share_chart": lambda d: hu.class_share_chart(d, "label", "Label", "#009E73", False, min_n=2, max_classes=2),
        "histogram_chart": lambda d: hu.histogram_chart(d["_text_len"], edges, title="t", x_title="x", colour="#56B4E9",
                                                        dark=True, cap=True),
        "group_strip_chart": lambda d: hu.group_strip_chart(d, "label", "_body_len", ["net"], title="t", y_title="y",
                                                            colour="#E69F00", dark=False, log=True, value_format=",.0f"),
        "cooc_chart": lambda d: hu.cooc_chart(d, "label", "type", "Label", "Type", "t", True),
        "feasibility_chart": lambda d: hu.feasibility_chart(hu.feasibility_counts(d, "label", 0.2, 5), "label", "Label",
                                                            False),
    }

    for name, build in builders.items():
        with checked(violations, name):
            chart = build(df)
            if chart is None:
                violations.append(f"{name}: no chart for a frame with data")
            else:
                chart.to_dict()

    with checked(violations, "nothing_to_draw"):
        empty = {name: build(df.head(0)) for name, build in builders.items()
                 if name != "feasibility_chart"}
        if any(chart is not None for chart in empty.values()):
            violations.append(f"nothing_to_draw: an empty frame draws nothing, got {sorted(k for k, v in empty.items() if v)}")

    with checked(violations, "cumulative_share_marks_the_coverage_target"):
        counts = hu.class_counts(df, "label")
        needed = counts.filter(pl.col("cum_share").shift(1, fill_value=0.0) < hu.COVERAGE_TARGETS[0]).height
        spec = hu.class_share_chart(df, "label", "Label", "#009E73", False).to_dict()
        column = next(c for c in spec["hconcat"] if c.get("title", {}).get("text") == "Cumulative share")
        rows = spec["datasets"][column["data"]["name"]]
        blue = [r["row"] for r in rows if r["colour"] == cf.BETTER_TEXT[False]]
        if blue != counts["label"].head(needed).to_list():
            violations.append(f"cumulative_share_marks_the_coverage_target: blue rows {blue}, expected the first {needed}")

    if violations:
        raise AssertionError(
            f"Validation def chart builders failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_over_cap_reading():
    violations: list[str] = []
    short, long = pl.Series([1, 2, 3, 4]), pl.Series([1, 20, 30, 40])
    cap = short.max()

    with checked(violations, "largest_share_first"):
        out = hu.over_cap_reading([("A", short, cap, "tokens"), ("B", long, cap, "bytes")])
        if not ("largest for B" in out and f"B {(long > cap).sum() / len(long):.1%}" in out):
            violations.append(f"largest_share_first: B has the larger share over the cap, got {out!r}")

    with checked(violations, "none_over"):
        out = hu.over_cap_reading([("A", short, cap, "tokens")])
        if not out.startswith("No ticket"):
            violations.append(f"none_over: nothing exceeds the cap, got {out!r}")

    with checked(violations, "models_without_lengths"):
        outs = [hu.over_cap_reading([("A", pl.Series([]), cap, "tokens")]), hu.over_cap_reading([])]
        if any(outs):
            violations.append(f"models_without_lengths: empty series are left out, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def over_cap_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
