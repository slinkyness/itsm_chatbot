"""Tests for src/schema/corpus.py's CorpusSpec: the single source of truth for a
corpus's ETL/model/training config shape.

Cross-checks head_names/is_hierarchical against the real CORPUS_SPECS registry
entries (src.config.etl) so a registry change in either direction (a new head, a
renamed *_encoded column) surfaces here instead of only being caught indirectly
downstream. The expected head lists are therefore spelled out on purpose: they are
the registry contract this file pins, not a restatement of a production constant.
"""

from __future__ import annotations

from src.config.etl import CORPUS_SPECS
from src.schema.corpus import CorpusSpec
from tests.conftest import checked


def test_is_hierarchical():
    violations: list[str] = []

    with checked(violations, "true_when_hierarchical_cols_present"):
        got = CORPUS_SPECS["linux_bugs"].is_hierarchical
        if got is not True:
            violations.append(
                f"true_when_hierarchical_cols_present: linux_bugs declares hierarchical_cols, "
                f"so it must be hierarchical, got {got!r}"
            )

    with checked(violations, "false_when_hierarchical_cols_is_none"):
        got = CORPUS_SPECS["multi_lang"].is_hierarchical
        if got is not False:
            violations.append(
                f"false_when_hierarchical_cols_is_none: multi_lang has no hierarchical_cols, "
                f"so it must be flat, got {got!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def CorpusSpec.is_hierarchical failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_head_names():
    violations: list[str] = []

    with checked(violations, "flat_corpus_maps_label_to_queue"):
        got = CORPUS_SPECS["multi_lang"].head_names
        if got != ["queue", "priority", "type"]:
            violations.append(
                f"flat_corpus_maps_label_to_queue: a flat corpus's 'label_encoded' column must map "
                f"to the head name 'queue', and every other '<name>_encoded' column to '<name>', "
                f"in label_encoded_cols order, got {got!r}"
            )

    with checked(violations, "hierarchical_corpus_maps_label_encoded_to_flattened"):
        got = CORPUS_SPECS["linux_bugs"].head_names
        if got != ["l1", "l2", "priority", "flattened"]:
            violations.append(
                f"hierarchical_corpus_maps_label_encoded_to_flattened: a hierarchical corpus's bare "
                f"'label_encoded' column (the pre-split L1[CONCAT]L2 column) must map to "
                f"'flattened', not 'queue' or 'label' -- only flat corpora get the queue "
                f"special-case, got {got!r}"
            )

    with checked(violations, "hierarchical_strips_label_prefix_and_encoded_suffix"):
        spec = CorpusSpec(
            type_col=None,
            hierarchical_cols=["label_l1"],
            label_encoded_cols=["label_l1_encoded"],
        )
        if spec.head_names != ["l1"]:
            violations.append(
                f"hierarchical_strips_label_prefix_and_encoded_suffix: 'label_<level>_encoded' must "
                f"strip both the 'label_' prefix and the '_encoded' suffix to yield the bare level "
                f"name, got {spec.head_names!r}"
            )

    with checked(violations, "empty_when_no_label_encoded_cols"):
        spec = CorpusSpec(type_col="type", hierarchical_cols=None)
        if spec.head_names != []:
            violations.append(
                f"empty_when_no_label_encoded_cols: a spec with no label_encoded_cols must yield no "
                f"head names, got {spec.head_names!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def CorpusSpec.head_names failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
