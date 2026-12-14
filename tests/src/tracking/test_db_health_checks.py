"""src/tracking/db_health_checks.py: the parts that need no database (the migration log reader,
the compute_cost reader-key rows, the LIKE pattern)."""

from src.evaluation import model_cost_bench as ccb
from src.tracking import db_health_checks as dh
from tests.conftest import checked

_PASS = [
    "2026-11-17 10:00:00,000 - INFO - Model: Target DB: localhost:5432/mlflow (MLFLOW_PG_ENV='production')",
    "2026-11-17 10:00:05,000 - INFO - Model: Fetched: 1000 runs  |  10 tags  |  10 params  |  10 metrics",
    "2026-11-17 10:01:00,000 - INFO - Model: runs:retire_childless_parents                     12 rows",
    "2026-11-17 10:01:00,100 - INFO - Model: tags:rename_init                                  0 rows",
    "2026-11-17 10:01:01,000 - INFO - Training - INFO - unrelated line 99 rows",
    "2026-11-17 10:02:00,000 - INFO - Model: old params: 4 rows deleted",
]


def test_newest_pass_and_its_steps(tmp_path):
    violations: list[str] = []
    log = tmp_path / "model_pipeline.log"
    older = [line.replace("2026-11-17", "2026-11-10").replace("12 rows", "7 rows") for line in _PASS]
    log.write_text("\n".join(["noise"] * 50 + older + ["noise"] * 50 + _PASS) + "\n", encoding="utf-8")
    lines = dh.newest_pass_lines(log)
    meta, rows = dh.migration_rows(lines)
    steps = {r["item"]: r["value"] for r in rows}

    with checked(violations, "newest_pass_only"):
        if meta["log_pass_at"] != "2026-11-17 10:00:05,000" or steps.get("runs:retire_childless_parents") != 12:
            violations.append(f"newest_pass_only: got {meta} {steps}")

    with checked(violations, "zero_row_steps_left_out"):
        if "tags:rename_init" in steps:
            violations.append(f"zero_row_steps_left_out: got {steps}")

    with checked(violations, "old_params_counted"):
        if steps.get("old params") != 4:
            violations.append(f"old_params_counted: got {steps}")

    with checked(violations, "real_pass_not_dry"):
        if meta["dry_run"] is not False or meta["runs_fetched"] != 1000:
            violations.append(f"real_pass_not_dry: got {meta}")

    with checked(violations, "no_log_no_pass"):
        if dh.newest_pass_lines(tmp_path / "absent.log") or dh.migration_rows([])[1]:
            violations.append("no_log_no_pass: got rows")

    assert not violations, "\n".join(violations)


def test_compute_cost_rows_count_cells_missing_reader_keys():
    violations: list[str] = []
    full = {"kind": ccb.KIND_CELL, **{k: 1 for k in ccb.CELL_REQUIRED_KEYS}}
    broken = {k: v for k, v in full.items() if k != "batch_size"}
    note = {"kind": "note", "device_label": "home"}
    rows = {(r["item"], r["status"]): r["value"] for r in dh.compute_cost_rows([full, broken, note])}

    with checked(violations, "cells_counted_notes_left_out"):
        if rows.get(("cell runs", "all")) != 2 or rows.get(("cell runs", "complete")) != 1:
            violations.append(f"cells_counted_notes_left_out: got {rows}")

    with checked(violations, "missing_key_named"):
        if rows.get(("batch_size", "missing")) != 1:
            violations.append(f"missing_key_named: got {rows}")

    assert not violations, "\n".join(violations)


def test_like_suffix_escapes_the_underscore_wildcard():
    assert dh.like_suffix("__source") == "%\\_\\_source", (
        "`_` is LIKE's one-character wildcard and must be escaped, or keys such as 'resource' match"
    )
