"""The findings page's prose: no typed number outside the run-fact registry, and the generated
readings (eda/findings.py, eda/_findings_claims.py)."""

import ast
import re
from pathlib import Path

import _findings_claims as fc
import polars as pl
import pytest

from tests.conftest import checked

EDA = Path(__file__).resolve().parents[2] / "eda"
# A digit not inside an identifier, a placeholder or a reference: thesis sections, tables and
# questions ("Section 5.6", "Table A8", "Tables F7 and F8", "KPI 3", "SQ1", "H2"), the page's own
# section numbers and anchors ("3 · SQ1", "#3-sq1"), a cited year, the interval level, the
# p-value floor, the batch sizes in the latency columns and a class "F1 0".
_NUMBER = re.compile(r"(?<![\w.{])\d")
_ALLOWED = re.compile(r"\b(?:[Ss]ections?|Tables?|Figure|Appendix|KPI|and)\s+[A-Z]?\d+(?:\.\d+)?|\b(?:MQ|SQ|H)\d\b"
                      r"|\b95 %|\b\d+ · |#\d+-|\(\d{4}\)|< 0\.001|\bLatency \d+|\bF1 0\b")
# Inline CSS of the answer card: sizes, not numbers a reader reads.
_CSS = re.compile(r"\d(?:px|rem)\b|style=")


def _prose(path: Path) -> list[tuple[int, str]]:
    """(line, text) of every string literal with a space in it, outside docstrings, f-string format
    specs and the FACTS registry."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant):
            skip.add(id(node.body[0].value))
        if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            skip.update(id(n) for n in ast.walk(node.format_spec))
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FACTS" for t in node.targets):
            skip.update(id(n) for n in ast.walk(node.value))
    return [(node.lineno, node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and " " in node.value and id(node) not in skip
            and not _CSS.search(node.value)]


@pytest.mark.parametrize("name", ["findings.py", "_findings_claims.py"])
def test_no_typed_number_in_the_prose(name):
    found = [(line, text) for line, text in _prose(EDA / name) if _NUMBER.search(_ALLOWED.sub("", text))]
    assert not found, f"{name}: typed numbers in prose (generate them, or name the run fact in FACTS): {found[:5]}"


def test_generated_readings():
    violations: list[str] = []
    probes = pl.DataFrame([
        {"family": f, "arm": a, "code": c} for f, a, c in (("mbert", "H2 soft", "NOT_SHOWN"), ("xlmr", "H2 soft", "EQUIVALENT"))])
    means = pl.DataFrame([
        {"head": "type", "blocks": b, "kept": b == "3", "verdict": v, "ci_lo": lo, "ci_hi": hi, "n_needed": n}
        for b, v, lo, hi, n in (("0", "WORSE", -0.08, -0.04, 2), ("3", None, None, None, None),
                                ("6", "NOT_SHOWN", -0.05, 0.06, 20))])
    noninf = pl.DataFrame([{"corpus": c, "noninferior_holm": ok} for c, ok in
                           (("linux_bugs", True), ("linux_bugs", True), ("multi_lang", False))])

    with checked(violations, "conditioning_names_every_backbone"):
        text = fc.conditioning_reading(probes)
        if "No strategy is adopted" not in text or "mBERT" not in text or "XLM-R" not in text:
            violations.append(f"conditioning_names_every_backbone: {text!r}")
    with checked(violations, "depth_reads_lower_and_open_depths"):
        text = fc.depth_reading(means)
        if "0 blocks score lower" not in text or "about 20 runs per side" not in text or "±0.06" not in text:
            violations.append(f"depth_reads_lower_and_open_depths: {text!r}")
    with checked(violations, "context_needs_every_target_of_both_corpora"):
        text = fc.context_reading(noninf)
        if "not viable" not in text or "2 of 2" not in text or "0 of 1" not in text:
            violations.append(f"context_needs_every_target_of_both_corpora: {text!r}")
    with checked(violations, "method_lines_fill_their_placeholders"):
        text = fc.method_markdown("3", {"n_boot": 10000, "alpha": 0.05, "margin": 0.02})
        if "{" in text or "10,000" not in text or str(fc.FACTS["planned_copies"]) not in text:
            violations.append(f"method_lines_fill_their_placeholders: {text!r}")

    assert not violations, "\n".join(violations)
