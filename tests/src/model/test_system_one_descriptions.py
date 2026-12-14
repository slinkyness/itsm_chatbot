"""
tests/src/model/test_system_one_descriptions.py
─────────────────────────────────────────────────
src/model/system_one_descriptions.py: which training rows may serve as an
example, how examples are drawn and cut, and the file they are written to.

Everything runs on hand-built rows; no corpus file is read and nothing is
written outside tmp_path.
"""

import hashlib
import json

import numpy as np

from src.model.system_one_descriptions import (
    EXAMPLES_FIELD,
    FORMAT_VERSION,
    build_descriptions,
    cut_example,
    example_pool,
    load_descriptions,
    write_descriptions,
)
from tests.conftest import checked

# Ten train rows. Rows 2 and 7 form the validation slice; row 4 repeats row
# 2's text, row 5 is a test ticket's text, row 6 is blank, row 9 repeats row 0.
_TEXTS = [
    "printer does not print",
    "invoice shows the wrong amount",
    "vpn drops every hour",
    "cannot reset my password",
    "vpn drops every hour",
    "screen stays black after update",
    "   ",
    "refund has not arrived",
    "laptop fan is very loud",
    "printer does not print",
]
_VALIDATION = [2, 7]
_TEST_TEXTS = ["screen stays black after update", "a ticket that is only in test"]
_LABELS = {"queue": np.array([0, 1, 0, 0, 0, 0, 1, 1, 0, 0])}


def test_example_pool_leaves_out_everything_held_out():
    violations: list[str] = []
    pool = example_pool(_TEXTS, _VALIDATION, _TEST_TEXTS).tolist()

    cases = {
        "validation_rows": ([2, 7], "a row of the validation slice must not be shown"),
        "validation_text_elsewhere": ([4], "a train row with a validation row's text"),
        "test_text": ([5], "a train row whose text also occurs in the test split"),
        "blank": ([6], "a blank ticket"),
        "repeated_text": ([9], "the second row of a repeated text"),
    }
    for label, (rows, what) in cases.items():
        with checked(violations, label):
            kept = [row for row in rows if row in pool]
            if kept:
                violations.append(f"{label}: {what} must be left out, got rows {kept!r} in the pool")

    with checked(violations, "the_rest"):
        if pool != [0, 1, 3, 8]:
            violations.append(f"the_rest: every other row stays, ascending, got {pool!r}")

    if violations:
        raise AssertionError(
            f"Validation def example_pool failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_descriptions_draws_from_the_pool_and_repeats_for_a_seed():
    violations: list[str] = []
    pool = example_pool(_TEXTS, _VALIDATION, _TEST_TEXTS)
    settings = dict(examples_per_label=2, example_chars=200, seed=3)
    heads, row_ids = build_descriptions(_TEXTS, _LABELS, pool, {"queue": [0, 1, 2]}, **settings)

    with checked(violations, "rows_carry_the_class"):
        for class_id, rows in row_ids["queue"].items():
            outside = [row for row in rows if row not in pool.tolist()]
            wrong = [row for row in rows if _LABELS["queue"][row] != class_id]
            if outside or wrong:
                violations.append(
                    f"rows_carry_the_class: class {class_id} must draw its own rows from the "
                    f"pool, got {outside!r} outside the pool and {wrong!r} of another class"
                )

    with checked(violations, "counts"):
        counts = {class_id: len(rows) for class_id, rows in row_ids["queue"].items()}
        # Class 0 has three rows in the pool, class 1 one, class 2 none.
        if counts != {0: 2, 1: 1}:
            violations.append(
                "counts: at most examples_per_label rows per class, fewer when the pool has "
                f"fewer, and no entry for a class with none, got {counts!r}"
            )

    with checked(violations, "texts"):
        for class_id, rows in row_ids["queue"].items():
            shown = heads["queue"][class_id][EXAMPLES_FIELD]
            if shown != [_TEXTS[row] for row in rows]:
                violations.append(
                    f"texts: class {class_id} must show the texts of its rows, got {shown!r}"
                )

    with checked(violations, "same_seed"):
        again = build_descriptions(_TEXTS, _LABELS, pool, {"queue": [0, 1, 2]}, **settings)
        if again != (heads, row_ids):
            violations.append("same_seed: the same inputs and seed must give the same draw")

    with checked(violations, "another_head_changes_nothing"):
        labels = {**_LABELS, "type": np.zeros(len(_TEXTS), dtype=np.int64)}
        both, _ = build_descriptions(
            _TEXTS, labels, pool, {"type": [0], "queue": [0, 1, 2]}, **settings
        )
        if both["queue"] != heads["queue"]:
            violations.append(
                "another_head_changes_nothing: a head's draw must not depend on which other "
                "heads are built"
            )

    with checked(violations, "no_examples"):
        empty = build_descriptions(
            _TEXTS, _LABELS, pool, {"queue": [0, 1]}, examples_per_label=0, example_chars=200
        )
        if empty != ({}, {}):
            violations.append(f"no_examples: zero examples per label gives no entry, got {empty!r}")

    if violations:
        raise AssertionError(
            f"Validation def build_descriptions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_cut_example():
    violations: list[str] = []
    cases = {
        "short_stays": ("printer  does\nnot print", 40, "printer does not print"),
        "cut_at_a_word": ("printer does not print at all", 14, "printer does …"),
        "no_space_in_reach": ("x" * 30, 10, "x" * 10 + " …"),
    }
    for label, (text, limit, expected) in cases.items():
        with checked(violations, label):
            if cut_example(text, limit) != expected:
                violations.append(f"{label}: expected {expected!r}, got {cut_example(text, limit)!r}")

    if violations:
        raise AssertionError(
            f"Validation def cut_example failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_written_file_loads_back(tmp_path):
    violations: list[str] = []
    heads = {"queue": {0: {EXAMPLES_FIELD: ["printer does not print"]}}}
    path = write_descriptions(
        tmp_path / "multi_lang" / "k1.json",
        corpus="multi_lang",
        name="k1",
        heads=heads,
        example_row_ids={"queue": {0: [0]}},
        source={"seed": 3, "examples_per_label": 1},
    )
    loaded = load_descriptions(path)

    with checked(violations, "content"):
        got = (loaded.corpus, loaded.name, dict(loaded.heads), dict(loaded.source))
        if got != ("multi_lang", "k1", heads, {"seed": 3, "examples_per_label": 1}):
            violations.append(f"content: the file must load back with integer class ids, got {got!r}")

    with checked(violations, "hash"):
        if loaded.sha256 != hashlib.sha256(path.read_bytes()).hexdigest():
            violations.append("hash: sha256 must be of the file's bytes")

    with checked(violations, "row_ids_are_not_part_of_the_description"):
        if "example_row_ids" in json.dumps(dict(loaded.heads)):
            violations.append(
                "row_ids_are_not_part_of_the_description: provenance must stay out of `heads`"
            )

    with checked(violations, "another_format"):
        document = json.loads(path.read_text(encoding="utf-8"))
        document["format_version"] = FORMAT_VERSION + 1
        other = tmp_path / "other.json"
        other.write_text(json.dumps(document), encoding="utf-8")
        try:
            load_descriptions(other)
        except ValueError:
            pass
        else:
            violations.append("another_format: an unknown format_version must be refused")

    if violations:
        raise AssertionError(
            f"Validation def load_descriptions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
