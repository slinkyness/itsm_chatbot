"""eda/_findings_charts.py on small staged tables: every chart builds, and the frames behind the
verdicts read the right rows (eda/_chart_forms.py's forms underneath)."""

import importlib.util
import json

import _chart_forms as cf
import _findings_charts as fx
import polars as pl
import pytest

from tests.conftest import checked

HAS_VEGA_COMPILER = importlib.util.find_spec("vl_convert") is not None


def _cells(measure: str = "f1") -> tuple[pl.DataFrame, pl.DataFrame]:
    designs = fx.EXPECTED_DESIGNS[:3]
    cells = pl.DataFrame([{"corpus": "multi_lang", "head": h, "family": f, "stage": s, "measure": measure,
                           "mean": 0.5 + 0.1 * i, "ci_low": 0.45 + 0.1 * i, "ci_high": 0.55 + 0.1 * i, "n_copies": 3}
                          for h in ("type", "queue") for i, (f, s) in enumerate(designs)])
    copies = pl.DataFrame([{"corpus": "multi_lang", "head": r["head"], "family": r["family"], "stage": r["stage"],
                            "measure": measure, "copy": k, "value": r["mean"] + 0.01 * k}
                           for r in cells.iter_rows(named=True) for k in range(3)])
    return cells, copies


def test_charts_build_from_staged_rows():
    violations: list[str] = []
    cells, copies = _cells()
    pairs = pl.DataFrame([{"corpus": "multi_lang", "head": "type", "design_a": "shared/mbert", "design_b": "tfidf/tfidf",
                           "diff": -0.05, "ci_low": -0.07, "ci_high": -0.03, "p_holm": 0.001}])
    outcomes = pl.DataFrame([{"level": lv, "variant": "all", "n": 10, "completed_unasked": 3, "completed_asked": 4, "manual": 3}
                             for lv in fx.KPI_LEVELS])
    labels = pl.DataFrame([{"level": lv, "variant": "all", "head": h, "macro_precision": 0.8, "accuracy": 0.7}
                           for lv in fx.KPI_LEVELS for h in ("type", "queue")])
    charts = {
        "scores": fx.scores_chart(cells, copies, "multi_lang", "f1", ["type", "queue"], dark=False),
        "pairs": fx.pairs_matrix(pairs, "multi_lang", ["type"], dark=True),
        "outcomes": fx.outcomes_chart(outcomes, "all", dark=False),
        "tickets": fx.ticket_outcome_chart([("In use", dict.fromkeys(fx.TICKET_OUTCOMES, 5))], dark=True),
        # interval dots beside a value matrix: their colours must not share one scale
        "labels": fx.labels_chart(labels, "all", dark=False),
    }
    for name, chart in charts.items():
        with checked(violations, f"{name}_builds"):
            if chart is None:
                violations.append(f"{name}_builds: no chart")
                continue
            spec = chart.to_dict()
            if HAS_VEGA_COMPILER:
                # Vega-Lite's own compiler: a spec Altair accepts can still fail in the browser.
                import vl_convert  # pylint: disable=import-outside-toplevel

                vl_convert.vegalite_to_vega(json.dumps(spec))
    with checked(violations, "nothing_staged_gives_none"):
        if fx.scores_chart(cells.clear(), copies.clear(), "multi_lang", "f1", ["type"]) is not None:
            violations.append("nothing_staged_gives_none: a chart for an empty table")

    assert not violations, "\n".join(violations)


def test_triangle_puts_the_earlier_design_in_the_row():
    violations: list[str] = []
    pairs = pl.DataFrame([{"head": "type", "design_a": "shared/mbert", "design_b": "tfidf/tfidf", "diff": -0.05,
                           "ci_low": -0.07, "ci_high": -0.03, "p_holm": 0.001},
                          {"head": "queue", "design_a": "tfidf/tfidf", "design_b": "shared/mbert", "diff": 0.01,
                           "ci_low": -0.01, "ci_high": 0.03, "p_holm": 0.4}])
    tri = {r["head"]: r for r in fx.triangle(pairs).iter_rows(named=True)}

    with checked(violations, "flipped_into_page_order"):
        if tri["type"]["row"] != fx.DESIGN_ORDER[0] or tri["type"]["diff"] != pytest.approx(0.05):
            violations.append(f"flipped_into_page_order: {tri['type']}")
    with checked(violations, "verdict_needs_holm"):
        if (tri["type"]["verdict"], tri["queue"]["verdict"]) != (cf.VERDICTS[0], cf.VERDICTS[1]):
            violations.append(f"verdict_needs_holm: {tri['type']['verdict']}, {tri['queue']['verdict']}")
    with checked(violations, "glyph_with_the_verdict"):
        if not tri["type"]["label"].startswith("▲") or tri["queue"]["label"].startswith(("▲", "▼")):
            violations.append(f"glyph_with_the_verdict: {tri['type']['label']!r} {tri['queue']['label']!r}")

    assert not violations, "\n".join(violations)


def test_equal_spans_share_one_width():
    violations: list[str] = []
    spans = cf.equal_spans({"a": [0.10, 0.20], "b": [0.80, 0.99]})
    widths = {k: round(hi - lo, 6) for k, (lo, hi) in spans.items()}

    with checked(violations, "one_width"):
        if len(set(widths.values())) != 1:
            violations.append(f"one_width: {widths}")
    with checked(violations, "never_past_the_ceiling"):
        if spans["b"][1] > 1.0 + 1e-9:
            violations.append(f"never_past_the_ceiling: {spans['b']}")

    assert not violations, "\n".join(violations)
