"""Unit tests for eda/_worker_admin_helpers.py's DB-integrity audit queries
(run_naming_audit, orphan_runs_audit, stale_runs_audit). The Postgres cursor/connection is
faked so these run without a live tracking DB.

The three audits share one underlying round trip (`scoped_run_audit`), so the fake
rows here are shaped like `scoped_run_audit`'s raw scope columns
(run_id, run_name, status, start_time, end_time, experiment, exp_lifecycle,
parent_id, parent_exists) rather than each audit's old bespoke SQL projection.
"""

from __future__ import annotations

from _worker_admin_helpers import (
    orphan_runs_audit,
    run_naming_audit,
    scoped_run_audit,
    stale_runs_audit,
)
from tests.conftest import checked


class _FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.seen = []

    def execute(self, sql, params=None):
        self.seen.append((sql, params))

    def fetchall(self):
        return self.rows

    def close(self):
        pass


class _FakeConn:
    def __init__(self, rows):
        self.cursor_obj = _FakeCursor(rows)

    def cursor(self):
        return self.cursor_obj

    def close(self):
        pass


def test_run_naming_audit_classifies_parent_and_child_names():
    violations: list[str] = []
    rows = [
        # ok parent (current stage vocabulary)
        ("r_p1", "hpo__multi_lang__sh1_2026-01-01 00:00:00", "FINISHED", 0, None,
         "exp_a", "active", None, None),
        # bad parent: the retired s1 stage code (db_migrate rebuilds these names)
        ("r_p0", "hpo__multi_lang__s1_2026-01-01 00:00:00", "FINISHED", 0, None,
         "exp_a", "active", None, None),
        # ok child
        ("r_c1", "trial__001", "FINISHED", 0, None, "exp_a", "active", "r_p1", True),
        # ok tfidf child
        ("r_c2", "trial__eval", "FINISHED", 0, None, "exp_a", "active", "r_p1", True),
        # ok failed transformer child
        ("r_c4", "trial__002_FAILED", "FINISHED", 0, None, "exp_a", "active", "r_p1", True),
        # bad parent
        ("r_p2", "garbage-name", "FINISHED", 0, None, "exp_a", "active", None, None),
        # bad child
        ("r_c3", "also-garbage", "FINISHED", 0, None, "exp_a", "active", "r_p1", True),
    ]
    df = run_naming_audit(lambda: _FakeConn(rows), ["exp_a"])
    counts = {
        (r["level"], r["naming"]): r["len"]
        for r in df.iter_rows(named=True)
    }
    with checked(violations, "one_conforming_parent_name"):
        if not (counts[("parent", "ok")] == 1):
            violations.append(f"one_conforming_parent_name: one conforming parent name is expected, got {counts!r}")
    with checked(violations, "two_non_conforming_parent_names"):
        if not (counts[("parent", "bad")] == 2):
            violations.append(f"two_non_conforming_parent_names: two non-conforming parent names are expected, got {counts!r}")
    with checked(violations, "three_conforming_child_names"):
        if not (counts[("child", "ok")] == 3):
            violations.append(f"three_conforming_child_names: three conforming child names are expected, got {counts!r}")
    with checked(violations, "one_non_conforming_child_name"):
        if not (counts[("child", "bad")] == 1):
            violations.append(f"one_non_conforming_child_name: one non-conforming child name is expected, got {counts!r}")

    if violations:
        raise AssertionError(
            f"Validation def run_naming_audit_classifies_parent_and_child_names failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_run_naming_audit_empty_result_returns_empty_frame_with_schema():
    violations: list[str] = []
    df = run_naming_audit(lambda: _FakeConn([]), ["exp_a"])
    with checked(violations, "no_rows_give_empty_frame"):
        if not (df.is_empty()):
            violations.append("no_rows_give_empty_frame: no rows must give an empty frame")
    with checked(violations, "empty_result_still_carry_schema"):
        if not (set(df.columns) == {"experiment", "level", "naming", "len"}):
            violations.append(f"empty_result_still_carry_schema: an empty result must still carry the schema, got {df.columns}")

    if violations:
        raise AssertionError(
            f"Validation def run_naming_audit_empty_result_returns_empty_frame_with_schema failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_orphan_runs_audit_returns_configured_schema():
    violations: list[str] = []
    rows = [
        # run_gc's parent (run_mid) is itself a child -> grandchild
        ("run_gc", "trial__001", "FINISHED", 0, None, "exp_a", "active", "run_mid", True),
        # run_mid is a child of an out-of-scope but existing parent -> not orphaned
        ("run_mid", "trial__mid", "FINISHED", 0, None, "exp_a", "active", "parent1", True),
    ]
    df = orphan_runs_audit(lambda: _FakeConn(rows), ["exp_a"])
    with checked(violations, "orphan_audit_keep_configured_schema"):
        if not (df.columns == ["run_id", "run_name", "experiment", "status", "parent_id", "reason"]):
            violations.append(f"orphan_audit_keep_configured_schema: the orphan audit must keep its configured schema, got {df.columns}")
    with checked(violations, "orphan_reason_reported"):
        if not (df["reason"].to_list() == ["grandchild"]):
            violations.append(f"orphan_reason_reported: the orphan reason must be reported, got {df['reason'].to_list()}")

    if violations:
        raise AssertionError(
            f"Validation def orphan_runs_audit_returns_configured_schema failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_orphan_runs_audit_empty_result_has_schema_not_bare_empty_frame():
    violations: list[str] = []
    df = orphan_runs_audit(lambda: _FakeConn([]), ["exp_a"])
    with checked(violations, "no_rows_give_empty_frame"):
        if not (df.is_empty()):
            violations.append("no_rows_give_empty_frame: no rows must give an empty frame")
    with checked(violations, "orphan_audit_keep_configured_schema"):
        if not (df.columns == ["run_id", "run_name", "experiment", "status", "parent_id", "reason"]):
            violations.append(f"orphan_audit_keep_configured_schema: the orphan audit must keep its configured schema, got {df.columns}")

    if violations:
        raise AssertionError(
            f"Validation def orphan_runs_audit_empty_result_has_schema_not_bare_empty_frame failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_stale_runs_audit_returns_configured_schema():
    violations: list[str] = []
    rows = [
        ("run1", "trial__001", "FAILED", 0, None, "exp_a", "active", None, None),
    ]
    df = stale_runs_audit(lambda: _FakeConn(rows), ["exp_a"])
    with checked(violations, "stale_runs_audit_keep_configured_schema"):
        if not (df.columns == ["experiment", "run_name", "status", "issue", "started"]):
            violations.append(f"stale_runs_audit_keep_configured_schema: the stale-runs audit must keep its configured schema, got {df.columns}")
    with checked(violations, "stale_issue_reported"):
        if not (df["issue"].to_list() == ["failed/killed"]):
            violations.append(f"stale_issue_reported: the stale issue must be reported, got {df['issue'].to_list()}")

    if violations:
        raise AssertionError(
            f"Validation def stale_runs_audit_returns_configured_schema failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_stale_runs_audit_empty_result_has_schema_not_bare_empty_frame():
    violations: list[str] = []
    df = stale_runs_audit(lambda: _FakeConn([]), ["exp_a"])
    with checked(violations, "no_rows_give_empty_frame"):
        if not (df.is_empty()):
            violations.append("no_rows_give_empty_frame: no rows must give an empty frame")
    with checked(violations, "stale_runs_audit_keep_configured_schema"):
        if not (df.columns == ["experiment", "run_name", "status", "issue", "started"]):
            violations.append(f"stale_runs_audit_keep_configured_schema: the stale-runs audit must keep its configured schema, got {df.columns}")

    if violations:
        raise AssertionError(
            f"Validation def stale_runs_audit_empty_result_has_schema_not_bare_empty_frame failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_all_three_audits_share_one_round_trip_via_shared_scope():
    """Fetching `scoped_run_audit` once and passing it to all three audits via
    their `scope=` parameter costs exactly one query total, versus three before
    the three audits were merged onto one shared scope."""
    conn = _FakeConn([])
    get_conn = lambda: conn  # noqa: E731 - shared identity matters here, not style

    scope = scoped_run_audit(get_conn, ["exp_a"])
    run_naming_audit(get_conn, ["exp_a"], scope=scope)
    orphan_runs_audit(get_conn, ["exp_a"], scope=scope)
    stale_runs_audit(get_conn, ["exp_a"], scope=scope)

    assert len(conn.cursor_obj.seen) == 1, (
        f"all three audits must share one round trip, got {len(conn.cursor_obj.seen)}"
    )
