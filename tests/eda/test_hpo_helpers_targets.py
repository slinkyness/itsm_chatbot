"""eda/_hpo_helpers.py's wide-frame target adapters over src.schema.mlflow_naming:
`resolve_target` must only ever return the canonical global or the named head's column.
"""

from __future__ import annotations

import polars as pl

import _hpo_helpers as hu
from tests.conftest import checked


# ── target adapters ───────────────────────────────────────────────────────────────────────────


def test_the_dropped_lenient_fallback_would_have_mislabelled_a_head_column():
    """Why the notebook no longer carries its own resolve_target.

    Its fallback was `{metric}__*__all__m` minus a head test hardcoded to `^f1__(\\w+)...`.
    For metric="f1" that test flags every reachable candidate as a head, so the branch was
    dead. For any other metric nothing matches, the test returns False, and a per-head
    column is returned as the global objective.
    """
    violations: list[str] = []
    accuracy_heads = pl.DataFrame({"accuracy__priority__all__m": [0.4]})
    with checked(violations, "old_fallback_returned_accuracy_priority"):
        if not (hu.resolve_target(accuracy_heads, metric="accuracy") is None):
            violations.append("old_fallback_returned_accuracy_priority: the old fallback returned accuracy__priority__all__m here, silently ranking every "
                "configuration on one head while labelling it the global objective")

    legacy = pl.DataFrame({"f1__macro__all__m": [0.3], "f1__priority__all__m": [0.4]})
    with checked(violations, "fallback_never_rescued_this_case_either"):
        if not (hu.resolve_target(legacy) is None):
            violations.append("fallback_never_rescued_this_case_either: the fallback never rescued this case either -- its own head test skipped it")

    if violations:
        raise AssertionError(
            f"Validation def the_dropped_lenient_fallback_would_have_mislabelled_a_head_column failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_target_never_promotes_a_head_column_to_global():
    """The guard the lenient fallback exists around: a head metric mislabelled as the
    global objective would silently rank every configuration on one head."""
    violations: list[str] = []
    heads_only = pl.DataFrame({"f1__priority__all__m": [0.4], "f1__type__all__m": [0.5]})
    with checked(violations, "head_column_never_promoted_global"):
        if not (hu.resolve_target(heads_only) is None):
            violations.append("head_column_never_promoted_global: a head column must never be promoted to the global objective")

    with checked(violations, "head_pick_that_head_column"):
        if not (hu.resolve_target(heads_only, head="priority") == "f1__priority__all__m"):
            violations.append("head_pick_that_head_column: head= must pick that head's column")
    with checked(violations, "absent_head_resolve_none"):
        if not (hu.resolve_target(heads_only, head="absent") is None):
            violations.append("absent_head_resolve_none: an absent head must resolve to None")

    if violations:
        raise AssertionError(
            f"Validation def resolve_target_never_promotes_a_head_column_to_global failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_target_prefers_the_canonical_spelling_when_both_exist():
    both = pl.DataFrame({"f1__global__all__m": [0.5], "f1__macro__all__m": [0.3]})
    assert hu.resolve_target(both) == "f1__global__all__m", (
        "the canonical spelling must win when both exist"
    )


def test_resolve_target_is_none_on_an_empty_frame():
    assert hu.resolve_target(pl.DataFrame({"f1__global__all__m": []}, schema={"f1__global__all__m": pl.Float64})) is None, (
        "an empty frame has no target"
    )

