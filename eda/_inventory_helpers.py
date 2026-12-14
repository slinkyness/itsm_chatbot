"""The "What data exists" section shared by the advisors and the phase summary.

`public/precomputed/inventory/<target>/inventory.parquet` (scripts/precompute_hpo_cache.py
`stage_inventory`) holds one row per (experiment, stage, corpus, family, target): the runs in the
database by outcome, how many of them the trimmed trial snapshot carries, and the newest start
date. Only leaf runs count: a sweep's parent run is not a trial. The experiments listed are the
ones in `EXPERIMENTS`; any other experiment in the database is left out.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party polars; first-party src/schema/{display_names,mlflow_naming}.py,
src/tracking/mlflow_logging.py.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from src.schema import mlflow_naming as names
from src.schema.display_names import CORPUS_NAMES, FAMILY_LABELS, FAMILY_ORDER
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY

INVENTORY_SCHEMA: dict[str, Any] = {
    "experiment": pl.Utf8,
    "stage": pl.Utf8,
    "corpus": pl.Utf8,
    "family": pl.Utf8,
    "target": pl.Utf8,
    "n_finished": pl.Int64,
    "n_failed": pl.Int64,
    "n_other": pl.Int64,
    "n_snapshot": pl.Int64,
    "newest": pl.Utf8,
}

_SEARCH = "search"
# experiment name -> (group, what it holds). The search experiments are one per model family.
EXPERIMENTS: dict[str, tuple[str, str]] = {
    **{exp: (_SEARCH, f"Search and test runs, {FAMILY_LABELS[family]}")
       for family, exp in EXPERIMENT_BY_FAMILY.items() if family in FAMILY_LABELS},
    names.BYT5_CONTEXT_EXPERIMENT: ("variant", "ByT5 at 1,024 bytes"),
    names.TFIDF_SHARED_EXPERIMENT: ("variant", "TF-IDF with one shared vectorizer"),
    names.TFIDF_CHAR_EXPERIMENT: ("variant", "TF-IDF on character n-grams"),
    names.COMBINER_HEADS_EXPERIMENT: ("variant", "Combiner trained per target"),
    names.TEACHER_FORCING_EXPERIMENT: ("variant", "True first level fed to the second level"),
    names.RAW_TEST_EXPERIMENT: ("evaluation", "Test split without text cleaning"),
    names.AGENT_EVAL_EXPERIMENT: ("evaluation", "Assistant evaluation"),
    names.COMPUTE_COST_EXPERIMENT: ("evaluation", "Compute cost measurements"),
    names.SYSTEM_ONE_EXPERIMENT: ("evaluation", "System One benchmark"),
}

# (family, stage prefix, design name) in the order every matrix lists them.
_DESIGNS: tuple[tuple[str, str, str], ...] = tuple(
    (family, prefix, f"{FAMILY_LABELS[family]} {kind}")
    for family in FAMILY_ORDER
    for prefix, kind in ((("tf", "pipeline"),) if family == "tfidf"
                         else (("sh", "shared encoder"), ("uh", "specialists")))
)
# TF-IDF, mBERT, XLM-R and ByT5 search in three phases and score the test split in a fourth.
PHASE_COLUMNS: tuple[str, ...] = ("Phase 1", "Phase 2", "Phase 3", "Phase 4 (test)")
NONE_TEXT = "none"


def empty_inventory() -> pl.DataFrame:
    return pl.DataFrame(schema=INVENTORY_SCHEMA)


def read_inventory(precomputed, target: str = "production") -> pl.DataFrame:
    """The staged inventory, or an empty frame when it is not staged (the section says so)."""
    try:
        return pl.read_parquet(str(precomputed / "inventory" / target / "inventory.parquet"))
    except Exception:  # noqa: BLE001 - not staged: the section shows how to stage it
        return empty_inventory()


def _cell_text(rows: pl.DataFrame) -> str:
    """"1,234", with failed runs and a snapshot shortfall named; "none" without runs."""
    if rows.is_empty():
        return NONE_TEXT
    finished, failed, other, snapshot = (
        int(rows[c].sum()) for c in ("n_finished", "n_failed", "n_other", "n_snapshot")
    )
    total = finished + failed + other
    text = f"{finished:,}"
    if failed:
        text += f" · {failed:,} failed"
    if other:
        text += f" · {other:,} unfinished"
    if snapshot == 0:
        text += " · not in this snapshot"
    elif snapshot < total:
        text += f" · {snapshot:,} in this snapshot"
    return text


def phase_matrix(inventory: pl.DataFrame) -> list[dict[str, str]]:
    """One row per corpus and design, one column per phase: the runs of the search experiments."""
    search = inventory.filter(pl.col("experiment").is_in(list(EXPERIMENT_BY_FAMILY.values())))
    rows = []
    for corpus, corpus_name in CORPUS_NAMES.items():
        for family, prefix, design in _DESIGNS:
            here = search.filter((pl.col("corpus") == corpus) & (pl.col("family") == family))
            row = {"Corpus": corpus_name, "Design": design}
            for k, column in enumerate(PHASE_COLUMNS, start=1):
                row[column] = _cell_text(here.filter(pl.col("stage") == f"{prefix}{k}"))
            rows.append(row)
    return rows


def other_experiments(inventory: pl.DataFrame) -> list[dict[str, str]]:
    """One row per experiment outside the family searches and corpus: its runs and newest date."""
    rows = []
    for experiment, (group, what) in EXPERIMENTS.items():
        if group == _SEARCH:
            continue
        here = inventory.filter(pl.col("experiment") == experiment)
        if here.is_empty():
            rows.append({"Experiment": what, "Kind": group, "Corpus": "", "Runs": NONE_TEXT, "Newest run": ""})
            continue
        for (corpus,), group_rows in here.sort("corpus").group_by(["corpus"], maintain_order=True):
            rows.append({
                "Experiment": what,
                "Kind": group,
                "Corpus": CORPUS_NAMES.get(corpus, corpus or ""),
                "Runs": _cell_text(group_rows),
                "Newest run": group_rows["newest"].max() or "",
            })
    return rows


def reading(inventory: pl.DataFrame) -> str:
    """The section's answer, from the counts alone."""
    matrix = phase_matrix(inventory)
    cells = [row[column] for row in matrix for column in PHASE_COLUMNS]
    empty = sum(cell == NONE_TEXT for cell in cells)
    search = inventory.filter(pl.col("experiment").is_in(list(EXPERIMENT_BY_FAMILY.values())))
    total = int(search.select(pl.sum_horizontal("n_finished", "n_failed", "n_other").sum()).item())
    missing = int(
        search.select(pl.sum_horizontal("n_finished", "n_failed", "n_other").sum()).item()
        - search["n_snapshot"].sum()
    )
    text = (
        f"The search experiments hold {total:,} runs; the newest started on {inventory['newest'].max()}. "
        f"{len(cells) - empty} of {len(cells)} design and phase cells have runs"
        + (f", {empty} have none." if empty else ".")
    )
    if missing > 0:
        text += f" {missing:,} of these runs are newer than the trial snapshot the charts read."
    return text


def section(mo, inventory: pl.DataFrame):
    """The "What data exists" block every reader of the trials opens with."""
    if inventory.is_empty():
        return mo.md(
            "## What data exists\n\n_No inventory staged. Stage it with "
            "`python -m scripts.precompute_hpo_cache --only mlflow_trim inventory`._"
        )
    return mo.vstack([
        mo.md(f"## What data exists\n\n**{reading(inventory)}**"),
        mo.ui.table(phase_matrix(inventory), selection=None, page_size=14, show_column_summaries=False,
                    label="Runs per design and phase"),
        mo.accordion({"Experiments outside the searches": mo.ui.table(
            other_experiments(inventory), selection=None, page_size=20, show_column_summaries=False,
        )}),
    ])
