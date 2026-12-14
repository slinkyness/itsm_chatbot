"""
src/model/system_one_descriptions.py
──────────────────────────────────────
What src/model/system_one_classifier.py may show a System One model next to a
label's name: example tickets of the class. The vendor's guidance is that an
option's description should separate it from the others and may carry example
inputs (docs.typesafe.ai, "Choice"); it publishes no measured gain, so whether
examples help here is settled on the validation slice, like every other
setting of the classifier.

A run that uses a descriptions file is no longer label-free: it shows the
model labelled tickets. It is reported as its own arm, next to the names-only
one and never in place of it.

Where the examples come from
────────────────────────────
The training split only, without the rows of the fixed validation slice
(src/evaluation/scoring.py::validation_row_ids): settings are chosen on that
slice, so its rows must not be shown, and without any ticket whose text also
occurs in the validation slice or in the test split. Test labels are never
read: only test texts, to drop a duplicate.

The file
────────
One JSON document, written by `scripts/build_eval_data.py system-one-descriptions`:

  format_version, corpus, name
  source            how it was built (split, exclusions, seed, settings)
  heads             head -> class id -> {field: value}; everything in here is
                    sent to the model as part of the option's description
  example_row_ids   head -> class id -> the train-split row of each example;
                    provenance only, never sent

`heads` may be edited by hand to add further fields (`what`, `not_for`): the
classifier passes every field through. A run records the file's name and the
SHA-256 of its bytes, so an edited file is a different run.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

FORMAT_VERSION = 1
EXAMPLES_FIELD = "examples"
# Appended to an example that was cut short.
_CUT_MARK = " …"


@dataclass(frozen=True)
class LabelDescriptions:
    """A loaded descriptions file. `sha256` is of the file's bytes."""

    corpus: str
    name: str
    sha256: str
    heads: Mapping[str, Mapping[int, Mapping[str, Any]]]
    source: Mapping[str, Any]


def cut_example(text: str, max_chars: int) -> str:
    """`text` on one line, cut at the last word boundary within `max_chars`."""
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    head = flat[:max_chars]
    # A text with no space in reach is cut where it stands.
    cut = head.rsplit(" ", 1)[0] if " " in head else head
    return cut + _CUT_MARK


def example_pool(
    train_texts: Sequence[str],
    validation_ids: Iterable[int],
    held_out_texts: Iterable[str],
) -> np.ndarray:
    """Train-split rows an example may be taken from, ascending: not in the
    validation slice, not empty, not a text that also occurs in the
    validation slice or in `held_out_texts` (the test split's texts), and the
    first row only of any text that occurs more than once."""
    validation = {int(i) for i in validation_ids}
    excluded = set(held_out_texts) | {train_texts[i] for i in validation}
    seen: set[str] = set()
    pool: list[int] = []
    for row, text in enumerate(train_texts):
        if row in validation or not text.strip() or text in excluded or text in seen:
            continue
        seen.add(text)
        pool.append(row)
    return np.asarray(pool, dtype=np.int64)


def build_descriptions(
    texts: Sequence[str],
    labels: Mapping[str, np.ndarray],
    pool: np.ndarray,
    classes: Mapping[str, Iterable[int]],
    *,
    examples_per_label: int,
    example_chars: int,
    seed: int = 0,
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, dict[int, list[int]]]]:
    """(`heads`, `example_row_ids`) of a descriptions file: for every class in
    `classes[head]`, up to `examples_per_label` rows of `pool` that carry the
    class, each cut to `example_chars`. A class with no row in the pool gets
    no entry.

    The draw for one class depends on `seed`, the head's name and the class
    id only, so adding a head or a class leaves every other draw as it was.

    `texts` are the training split's ticket texts and `labels` {head: int class-id array}
    aligned with them; `pool` holds the row indices eligible as examples (int64);
    `classes` {head: class ids to describe}. `heads` is {head: {class id:
    {EXAMPLES_FIELD: [example text, ...]}}}, `example_row_ids` the rows drawn."""
    if examples_per_label < 0 or example_chars < 1:
        raise ValueError("examples_per_label must be >= 0 and example_chars >= 1")
    heads: dict[str, dict[int, dict[str, Any]]] = {}
    row_ids: dict[str, dict[int, list[int]]] = {}
    for head, class_ids in classes.items():
        pool_labels = np.asarray(labels[head])[pool]
        for class_id in sorted(int(c) for c in class_ids):
            candidates = pool[pool_labels == class_id]
            count = min(examples_per_label, len(candidates))
            if count == 0:
                continue
            rng = np.random.default_rng([seed, zlib.crc32(head.encode("utf-8")), class_id])
            chosen = sorted(int(row) for row in rng.choice(candidates, size=count, replace=False))
            heads.setdefault(head, {})[class_id] = {
                EXAMPLES_FIELD: [cut_example(texts[row], example_chars) for row in chosen]
            }
            row_ids.setdefault(head, {})[class_id] = chosen
    return heads, row_ids


def write_descriptions(
    path: Path,
    *,
    corpus: str,
    name: str,
    heads: Mapping[str, Mapping[int, Mapping[str, Any]]],
    example_row_ids: Mapping[str, Mapping[int, Sequence[int]]],
    source: Mapping[str, Any],
) -> Path:
    """Write a descriptions file (JSON, format FORMAT_VERSION) and return `path`.

    `heads` and `example_row_ids` are build_descriptions' two results (class ids become
    string keys in JSON); `name` labels the arm, `source` records how it was built (split,
    seed, sizes). load_descriptions reads it back."""
    document = {
        "format_version": FORMAT_VERSION,
        "corpus": corpus,
        "name": name,
        "source": dict(source),
        "heads": {
            head: {str(class_id): dict(fields) for class_id, fields in by_class.items()}
            for head, by_class in heads.items()
        },
        "example_row_ids": {
            head: {str(class_id): list(rows) for class_id, rows in by_class.items()}
            for head, by_class in example_row_ids.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_descriptions(path: Path) -> LabelDescriptions:
    """Read a descriptions file. Raises ValueError for a file of another
    format version or one whose `heads` is not head -> class id -> fields."""
    raw = path.read_bytes()
    document = json.loads(raw.decode("utf-8"))
    if document.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{path}: format_version must be {FORMAT_VERSION}, "
            f"got {document.get('format_version')!r}"
        )
    heads: dict[str, dict[int, dict[str, Any]]] = {}
    for head, by_class in document.get("heads", {}).items():
        if not isinstance(by_class, dict):
            raise ValueError(f"{path}: heads[{head!r}] must map class ids to fields")
        heads[head] = {}
        for class_id, fields in by_class.items():
            if not isinstance(fields, dict):
                raise ValueError(f"{path}: heads[{head!r}][{class_id!r}] must be an object")
            heads[head][int(class_id)] = fields
    return LabelDescriptions(
        corpus=str(document["corpus"]),
        name=str(document["name"]),
        sha256=hashlib.sha256(raw).hexdigest(),
        heads=heads,
        source=document.get("source", {}),
    )
