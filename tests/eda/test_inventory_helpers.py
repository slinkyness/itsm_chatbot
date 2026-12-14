"""eda/_inventory_helpers.py: the "What data exists" matrix and reading."""

import _inventory_helpers as inv
import polars as pl
import pytest

from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from tests.conftest import checked


def _row(experiment, stage, family, finished, failed=0, snapshot=None, corpus="multi_lang", target="all"):
    return {
        "experiment": experiment, "stage": stage, "corpus": corpus, "family": family, "target": target,
        "n_finished": finished, "n_failed": failed, "n_other": 0,
        "n_snapshot": finished + failed if snapshot is None else snapshot, "newest": "2026-01-02",
    }


def _inventory():
    mbert = EXPERIMENT_BY_FAMILY["mbert"]
    variant = next(e for e, (group, _) in inv.EXPERIMENTS.items() if group == "variant")
    rows = [
        _row(mbert, "sh1", "mbert", 1200, failed=3),
        _row(mbert, "sh2", "mbert", 40, snapshot=30),
        _row(mbert, "sh3", "mbert", 5, snapshot=0),
        _row(variant, "sh4", "byt5", 7, snapshot=0),
    ]
    return pl.DataFrame(rows, schema=inv.INVENTORY_SCHEMA), variant


def test_phase_matrix_counts_and_names_what_the_snapshot_lacks():
    violations: list[str] = []
    inventory, _ = _inventory()
    rows = {(r["Corpus"], r["Design"]): r for r in inv.phase_matrix(inventory)}
    shared = rows[("Helpdesk tickets", "mBERT shared encoder")]
    total = inventory.filter(pl.col("stage") == "sh1")

    with checked(violations, "failed_runs_are_named"):
        expected = f"{total['n_finished'][0]:,} · {total['n_failed'][0]:,} failed"
        if shared["Phase 1"] != expected:
            violations.append(f"failed_runs_are_named: {shared['Phase 1']!r}")
    with checked(violations, "partial_snapshot"):
        if "30 in this snapshot" not in shared["Phase 2"]:
            violations.append(f"partial_snapshot: {shared['Phase 2']!r}")
    with checked(violations, "absent_from_snapshot"):
        if "not in this snapshot" not in shared["Phase 3"]:
            violations.append(f"absent_from_snapshot: {shared['Phase 3']!r}")
    with checked(violations, "no_runs"):
        if shared["Phase 4 (test)"] != inv.NONE_TEXT:
            violations.append(f"no_runs: {shared['Phase 4 (test)']!r}")
    with checked(violations, "variants_stay_out_of_the_searches"):
        byt5 = rows[("Helpdesk tickets", "ByT5 shared encoder")]
        if byt5["Phase 4 (test)"] != inv.NONE_TEXT:
            violations.append(f"variants_stay_out_of_the_searches: {byt5['Phase 4 (test)']!r}")

    if violations:
        pytest.fail("\n".join(violations))


def test_other_experiments_and_reading():
    violations: list[str] = []
    inventory, variant = _inventory()

    with checked(violations, "every_other_experiment_is_listed"):
        listed = {r["Experiment"] for r in inv.other_experiments(inventory)}
        expected = {what for group, what in inv.EXPERIMENTS.values() if group != "search"}
        if listed != expected:
            violations.append(f"every_other_experiment_is_listed: missing {sorted(expected - listed)}")
    with checked(violations, "variant_runs_are_counted"):
        row = next(r for r in inv.other_experiments(inventory) if r["Experiment"] == inv.EXPERIMENTS[variant][1])
        if not row["Runs"].startswith("7"):
            violations.append(f"variant_runs_are_counted: {row}")
    with checked(violations, "reading_totals_the_search_runs"):
        search = inventory.filter(pl.col("experiment") != variant)
        total = int(search["n_finished"].sum() + search["n_failed"].sum())
        text = inv.reading(inventory)
        if f"{total:,} runs" not in text or "newer than the trial snapshot" not in text:
            violations.append(f"reading_totals_the_search_runs: {text}")

    if violations:
        pytest.fail("\n".join(violations))
