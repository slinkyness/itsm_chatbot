"""src/schema/display_names.py: every family and design shown has a label, a colour and a place."""

import pytest

from src.schema import display_names as dn
from tests.conftest import checked


def test_families_and_designs_are_fully_named():
    violations: list[str] = []
    designs = (*dn.EXPECTED_DESIGNS, *dn.SHARED_TFIDF_DESIGNS)

    with checked(violations, "every_family_has_label_and_colour"):
        if not set(dn.FAMILY_ORDER) == set(dn.FAMILY_LABELS) == set(dn.FAMILY_COLOURS):
            violations.append("every_family_has_label_and_colour: the three maps name different families")

    with checked(violations, "family_colours_differ"):
        if len({c.upper() for c in dn.FAMILY_COLOURS.values()}) != len(dn.FAMILY_COLOURS):
            violations.append(f"family_colours_differ: {dn.FAMILY_COLOURS}")

    with checked(violations, "every_design_is_named"):
        unnamed = [d for d in designs if d[0] not in dn.FAMILY_LABELS or d[1] not in dn.STAGE_LABELS]
        if unnamed:
            violations.append(f"every_design_is_named: {unnamed}")

    with checked(violations, "arches_map_to_labelled_stages"):
        missing = [s for s in dn.ARCH_STAGE.values() if s not in dn.STAGE_LABELS]
        if missing:
            violations.append(f"arches_map_to_labelled_stages: {missing}")

    if violations:
        pytest.fail("\n".join(violations))


def test_head_label_renames_only_where_a_corpus_says_so():
    """head_label falls back to HEAD_NAMES, applies HEAD_NAMES_BY_CORPUS on its corpus only, and
    renames only heads HEAD_NAMES knows (the ids stay the keys)."""
    violations: list[str] = []
    renamed = {(c, h) for c, names in dn.HEAD_NAMES_BY_CORPUS.items() for h in names}

    with checked(violations, "override_applies_on_its_corpus"):
        wrong = [(c, h) for c, h in renamed if dn.head_label(h, c) != dn.HEAD_NAMES_BY_CORPUS[c][h]]
        if wrong:
            violations.append(f"override_applies_on_its_corpus: {wrong}")

    with checked(violations, "other_corpora_and_no_corpus_keep_head_names"):
        corpora = [*dn.CORPUS_NAMES, None]
        wrong = [(c, h) for c in corpora for h in dn.HEAD_NAMES
                 if (c, h) not in renamed and dn.head_label(h, c) != dn.HEAD_NAMES[h]]
        if wrong:
            violations.append(f"other_corpora_and_no_corpus_keep_head_names: {wrong}")

    with checked(violations, "overrides_name_known_heads_and_corpora"):
        unknown = [(c, h) for c, h in renamed if h not in dn.HEAD_NAMES or c not in dn.CORPUS_NAMES]
        if unknown:
            violations.append(f"overrides_name_known_heads_and_corpora: {unknown}")

    with checked(violations, "unknown_head_returned_as_is"):
        if dn.head_label("no_such_head", "linux_bugs") != "no_such_head":
            violations.append("unknown_head_returned_as_is: an unknown head must come back unchanged")

    if violations:
        pytest.fail("\n".join(violations))
