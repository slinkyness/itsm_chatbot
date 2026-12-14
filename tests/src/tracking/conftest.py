"""Fixtures shared by the tests/src/tracking modules."""

from __future__ import annotations

import socket

import pytest

from src.tracking import mlflow_db

_DDL = """
CREATE TEMP TABLE experiments (experiment_id int, name text);
CREATE TEMP TABLE runs (run_uuid text, name text, status text, start_time bigint,
                        artifact_uri text, lifecycle_stage text, experiment_id int);
CREATE TEMP TABLE tags (key text, value text, run_uuid text);
CREATE TEMP TABLE params (key text, value text, run_uuid text);
CREATE TEMP TABLE metrics (key text, value double precision, timestamp bigint, run_uuid text,
                           step bigint, is_nan boolean);
CREATE TEMP TABLE latest_metrics (key text, value double precision, timestamp bigint, step bigint,
                                  is_nan boolean, run_uuid text);
"""


class _KeepOpen:
    """The loader closes the connection after each query batch; the temp tables live on it."""

    def __init__(self, conn):
        self._conn = conn

    def cursor(self):
        return self._conn.cursor()

    def close(self):  # deliberately a no-op
        pass


@pytest.fixture
def seeded():
    """The cohort gate's rows as TEMP tables on a connection to the disposable test database
    (test_trial_frames_postgres.py, and the mirror parity test in test_trial_frames.py).
    Skipped against the production database or when no test database is reachable."""
    if mlflow_db.is_production_db():
        pytest.skip("configured target is the production database")
    # a closed port must be a quick skip, not psycopg2's default (very long) connect wait
    host, port = mlflow_db.describe_pg_target().split("/")[0].rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=2).close()
        conn = mlflow_db.get_pg_connection()
    except Exception as exc:  # noqa: BLE001 - no reachable test database is a skip, not a failure
        pytest.skip(f"no reachable test Postgres at {host}:{port}: {exc}")

    cur = conn.cursor()
    cur.execute(_DDL)
    cur.execute("INSERT INTO experiments VALUES (1, 'exp')")
    runs = [
        ("P_ok", "hpo__mbert__s3", "FINISHED", "active"),
        ("P_gone", "hpo__mbert__s3_old", "FINISHED", "deleted"),
        ("c_ok", "trial__001", "FINISHED", "active"),
        ("c_off", "trial__002", "FINISHED", "active"),
        ("c_orphan", "trial__003", "FINISHED", "active"),  # its parent was soft-deleted
        ("c_failed", "trial__004_FAILED", "FINISHED", "active"),  # exits normally, so FINISHED
    ]
    cur.executemany(
        "INSERT INTO runs VALUES (%s, %s, %s, 1, NULL, %s, 1)", [(r, n, s, lc) for r, n, s, lc in runs]
    )
    parent_of = {"c_ok": "P_ok", "c_off": "P_ok", "c_failed": "P_ok", "c_orphan": "P_gone"}
    tags = [("mlflow.parentRunId", p, c) for c, p in parent_of.items()]
    for c in parent_of:
        tags += [("stage", "sh3", c), ("model_family", "mbert", c), ("model_name", "mbert", c),
                 ("corpus", "multi_lang", c)]
    cur.executemany("INSERT INTO tags VALUES (%s, %s, %s)", tags)
    cur.executemany(
        "INSERT INTO params VALUES (%s, %s, %s)",
        [("train__lr_sched", "on", "c_ok"), ("train__lr_sched", "off", "c_off"),
         ("sample_abs", "6000", "P_ok")],
    )
    # c_ok never logged its peak param: the history table (not latest_metrics) must supply it
    cur.executemany(
        "INSERT INTO metrics VALUES ('loss__lr', %s, %s, 'c_ok', %s, false)",
        [(1e-6, 1, 0), (5e-5, 2, 1), (3e-5, 3, 2)],
    )
    cur.execute("INSERT INTO latest_metrics VALUES ('loss__lr', 3e-5, 3, 2, false, 'c_ok')")
    try:
        yield _KeepOpen(conn)
    finally:
        conn.rollback()
        conn.close()
