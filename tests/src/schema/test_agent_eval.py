"""
tests/src/schema/test_agent_eval.py
───────────────────────────────────
src/schema/agent_eval.py's per-corpus KPI targets (kpi_heads, kpi_group_head)
against the corpus registry (src/config/model.py::heads_for_corpus).
"""

from src.config.model import heads_for_corpus
from src.schema.agent_eval import PAIR_SEPARATOR, KPI_HEADS, kpi_group_head, kpi_group_heads, kpi_group_label, kpi_heads
from tests.conftest import checked

# The bug-report corpus's derived pair head: the assistant drops it, so KPI 3 does not score it.
_DERIVED_HEADS = {"flattened"}


def test_kpi_heads_are_each_corpus_heads_without_the_derived_one():
    violations: list[str] = []
    for corpus in ("multi_lang", "linux_bugs"):
        with checked(violations, corpus):
            expected = set(heads_for_corpus(corpus)) - _DERIVED_HEADS
            heads = kpi_heads(corpus)
            if set(heads) != expected or len(heads) != len(expected):
                violations.append(f"{corpus}: KPI targets must be {sorted(expected)}, got {heads}")
            if not set(kpi_group_heads(corpus)) <= set(heads):
                violations.append(f"{corpus}: the group targets {kpi_group_heads(corpus)} must be KPI targets")
    with checked(violations, "helpdesk_default"):
        if kpi_heads("multi_lang") != KPI_HEADS or kpi_group_head("multi_lang") != "queue":
            violations.append("helpdesk_default: multi_lang must keep KPI_HEADS and its queue breakdown")
        if kpi_group_label("multi_lang", {"queue": "IT Support", "type": "Incident"}) != "IT Support":
            violations.append("helpdesk_default: the helpdesk group value must be the queue label itself")
    with checked(violations, "bug_report_pair"):
        labels = {"l1": "ACPI", "l2": "EC", "priority": "P3"}
        want = PAIR_SEPARATOR.join((labels["l1"], labels["l2"]))
        if kpi_group_head("linux_bugs") != "pair" or kpi_group_label("linux_bugs", labels) != want:
            violations.append(f"bug_report_pair: the bug reports must group by the pair {want!r}, got "
                              f"{kpi_group_head('linux_bugs')!r} / {kpi_group_label('linux_bugs', labels)!r}")

    if violations:
        raise AssertionError(
            f"Validation def kpi_heads_are_each_corpus_heads_without_the_derived_one failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unknown_corpus_raises():
    violations: list[str] = []
    for accessor in (kpi_heads, kpi_group_head, kpi_group_heads):
        with checked(violations, accessor.__name__):
            try:
                accessor("no_such_corpus")
            except ValueError:
                continue
            violations.append(f"{accessor.__name__}: an unknown corpus must raise ValueError")

    if violations:
        raise AssertionError(
            f"Validation def unknown_corpus_raises failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
