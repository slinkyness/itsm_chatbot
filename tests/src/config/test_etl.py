"""src/config/etl.py's CORPUS_SPECS registry entries.

The class counts and head lists are spelled out on purpose: they pin the registry
contract (what a trained checkpoint's heads must match), so a registry edit has to
be made here too, deliberately.
"""

from src.config.etl import CORPUS_SPECS
from tests.conftest import checked


def _check_spec_fields(violations: list[str], spec, expected: dict) -> None:
    for label, (get, want, invariant) in expected.items():
        with checked(violations, label):
            got = get(spec)
            if got != want:
                violations.append(f"{label}: {invariant}, expected {want!r}, got {got!r}")


def test_corpus_specs_linux_bugs():
    violations: list[str] = []
    _check_spec_fields(
        violations,
        CORPUS_SPECS["linux_bugs"],
        {
            "is_hierarchical": (
                lambda s: s.is_hierarchical,
                True,
                "linux_bugs is a hierarchical corpus and must report itself as such",
            ),
            "priority_classes": (
                lambda s: s.head_classes["priority"], 5, "linux_bugs priority head must have 5 classes"
            ),
            "l1_classes": (lambda s: s.head_classes["l1"], 17, "linux_bugs l1 head must have 17 classes"),
            "l2_classes": (lambda s: s.head_classes["l2"], 73, "linux_bugs l2 head must have 73 classes"),
            "flattened_classes": (
                lambda s: s.head_classes["flattened"],
                83,
                "linux_bugs flattened (L1[CONCAT]L2) head must have 83 classes",
            ),
            "l2_cascades_from_l1": (lambda s: s.cascade.get("l2"), "l1", "l2 must cascade from l1 in the hierarchy"),
            "flattened_cascades_from_l1": (
                lambda s: s.cascade.get("flattened"),
                "l1",
                "flattened must also cascade from l1 -- l2 and flattened are parallel children of l1, "
                "not a 3-deep chain",
            ),
            "levels": (
                lambda s: s.levels,
                ["l1", "l2", "flattened"],
                "linux_bugs hierarchical levels must be l1, l2, then flattened -- flattened joined the "
                "cascade as a level (a child of l1) rather than staying a disconnected flat head",
            ),
            "no_type_col": (
                lambda s: s.type_col, None, "linux_bugs has no type head, so type_col must be None"
            ),
            "defines_hierarchical_cols": (
                lambda s: s.hierarchical_cols is not None,
                True,
                "a hierarchical corpus must define hierarchical_cols",
            ),
        },
    )

    if violations:
        raise AssertionError(
            f"Validation def CORPUS_SPECS['linux_bugs'] failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_corpus_specs_linux_bugs_label_encoded_cols_includes_flattened():
    spec = CORPUS_SPECS["linux_bugs"]
    assert "label_encoded" in spec.label_encoded_cols, (
        "linux_bugs must include the pre-split flattened label_encoded column so its "
        "'flattened' head gets a real label at training time"
    )


def test_head_names_derives_flattened_for_linux_bugs():
    violations: list[str] = []
    spec = CORPUS_SPECS["linux_bugs"]
    names = dict(zip(spec.label_encoded_cols, spec.head_names))
    cases = [
        (
            "label_encoded",
            "flattened",
            "the pre-split L1[CONCAT]L2 column must derive head name 'flattened', not the generic "
            "prefix/suffix strip's 'encoded'",
        ),
        ("label_l1_encoded", "l1", "existing per-level derivation must be unaffected"),
        ("label_l2_encoded", "l2", "existing per-level derivation must be unaffected"),
        ("priority_encoded", "priority", "existing non-label-prefixed derivation must be unaffected"),
    ]
    for col, want, invariant in cases:
        with checked(violations, col):
            got = names[col]
            if got != want:
                violations.append(f"{col}: {invariant}, expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def CorpusSpec.head_names (linux_bugs) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_head_names_multi_lang_unaffected():
    spec = CORPUS_SPECS["multi_lang"]
    names = dict(zip(spec.label_encoded_cols, spec.head_names))
    assert names["label_encoded"] == "queue", (
        "multi_lang's flat 'queue' head must still derive from label_encoded via the "
        "non-hierarchical branch, unaffected by linux_bugs' special case"
    )


def test_corpus_specs_multi_lang():
    violations: list[str] = []
    _check_spec_fields(
        violations,
        CORPUS_SPECS["multi_lang"],
        {
            "not_hierarchical": (
                lambda s: s.is_hierarchical,
                False,
                "multi_lang is a flat corpus and must not report itself as hierarchical",
            ),
            "priority_classes": (
                lambda s: s.head_classes["priority"], 3, "multi_lang priority head must have 3 classes"
            ),
            "type_classes": (lambda s: s.head_classes["type"], 4, "multi_lang type head must have 4 classes"),
            "queue_classes": (lambda s: s.head_classes["queue"], 10, "multi_lang queue head must have 10 classes"),
            "empty_cascade": (
                lambda s: s.cascade, {}, "a non-hierarchical corpus must have an empty cascade mapping"
            ),
            "no_levels": (lambda s: s.levels, [], "a non-hierarchical corpus must have no hierarchical levels"),
            "type_col": (lambda s: s.type_col, "type", "multi_lang must expose its type head via type_col"),
            "no_hierarchical_cols": (
                lambda s: s.hierarchical_cols,
                None,
                "a non-hierarchical corpus must not define hierarchical_cols",
            ),
        },
    )

    if violations:
        raise AssertionError(
            f"Validation def CORPUS_SPECS['multi_lang'] failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
