"""The cohort gate's SQL against a real Postgres: the part a fake cursor cannot vouch for.

Needs the disposable test database (`docker/test_db`, localhost:55432) selected with
`ITSM_ENV_FILE`; skipped otherwise, and skipped whenever the configured target is the production
database. Nothing persistent is written: the MLflow tables the loader reads are created as TEMP
tables on the test's own connection (they shadow `public.*` for that session and vanish with it),
so it also runs, harmlessly, against a database that already holds a restored snapshot.
"""

from __future__ import annotations

import pytest

from src.tracking.trial_frames import load_trial_pair_raw
from tests.conftest import checked

pytestmark = pytest.mark.requires_postgres

# `seeded` (the TEMP tables on the test database) comes from tests/src/tracking/conftest.py.


def test_orphans_and_failed_trials_are_excluded_by_the_database(seeded):
    frames = load_trial_pair_raw(lambda: seeded, "exp", {"stage": "sh3"})
    assert sorted(frames.runs["run_id"].to_list()) == ["c_off", "c_ok"], (
        "the database must exclude orphans and failed trials, got "
        f"{sorted(frames.runs['run_id'].to_list())}"
    )


def test_with_the_gate_off_every_finished_child_comes_back(seeded):
    frames = load_trial_pair_raw(lambda: seeded, "exp", {"stage": "sh3"}, cohort_gate=False)
    assert sorted(frames.runs["run_id"].to_list()) == ["c_failed", "c_off", "c_ok", "c_orphan"], (
        "with the gate off every finished child must come back, got "
        f"{sorted(frames.runs['run_id'].to_list())}"
    )


def test_the_applied_peak_comes_from_the_history_not_the_last_epoch(seeded):
    violations: list[str] = []
    frames = load_trial_pair_raw(lambda: seeded, "exp", {"stage": "sh3"})
    got = dict(zip(frames.runs["run_id"].to_list(), frames.runs["lr_peak_history"].to_list()))
    with checked(violations, "max_history_not_final_3e_5_latest"):
        if not (got["c_ok"] == pytest.approx(5e-5)):
            violations.append("max_history_not_final_3e_5_latest: max of the history, not the final 3e-5 in latest_metrics")
    with checked(violations, "scheduler_off_trial_has_no_applied_peak"):
        if not (got["c_off"] is None):
            violations.append(f"scheduler_off_trial_has_no_applied_peak: a scheduler-off trial has no applied peak, got {got['c_off']!r}")

    if violations:
        raise AssertionError(
            f"Validation def the_applied_peak_comes_from_the_history_not_the_last_epoch failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
