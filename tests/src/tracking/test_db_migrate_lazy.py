"""Pins the lazy (streamed, spooled) evaluation of src/tracking/db_migrate.py to the
eager implementation it replaced.

db_migrate used to hold the whole ~9.77M-row metric history plus several full-size
derivatives in memory and was OOM-killed under WSL. These tests check that the
rewrite changed how the frames are evaluated, never what they contain:

  * the metric-history derivations equal the retired eager code (kept below as
    reference implementations);
  * every transform still runs eager-in/eager-out and stays lazy for lazy input;
  * the whole apply_migrations pipeline reproduces, step for step, the frozen change
    log on the same synthetic tables (_db_migrate_frozen_steps.json, regenerated
    after the 2026-11-05 retirement), in dry-run and in write mode (mocked cursor);
  * the spool lives on disk and is removed afterwards.
"""

import itertools
import json
import re
import uuid
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
import pytest

from src.tracking import db_migrate
from src.tracking import db_migrate_transforms
from src.tracking import db_migrate_log_backfills
from tests.conftest import checked
from tests.src.tracking import _db_migrate_synthetic as synthetic

_FROZEN = json.loads((Path(__file__).parent / "_db_migrate_frozen_steps.json").read_text())


@pytest.fixture(autouse=True)
def _isolated_module_state(monkeypatch, tmp_path):
    """Fake the on-disk vocab (see test_db_migrate_transforms._mock_lang_vocab) and give
    each test its own change log and spool dir."""
    monkeypatch.setattr(db_migrate_transforms, "load_all_vocabs", lambda directory: {"language_encoded": {0: "en", 1: "de"}})
    # The deletion guard reads checkpoint manifests; never the real checkpoints/ tree.
    monkeypatch.setattr(db_migrate, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(db_migrate, "_CHANGE_LOG", [])
    monkeypatch.setattr(db_migrate, "_PENDING_COUNTS", [])
    monkeypatch.setenv("DB_MIGRATE_SPOOL_DIR", str(tmp_path / "spool"))
    db_migrate_transforms._int_lang_map.cache_clear()
    yield
    db_migrate._close_spool()
    db_migrate_transforms._int_lang_map.cache_clear()


# ── eager reference implementations, as they were before the lazy rewrite ──────


def _eager_latest(raw: pl.DataFrame) -> pl.DataFrame:
    return (
        raw.sort(["step", "timestamp"])
        .group_by(["run_id", "key"], maintain_order=True)
        .agg(pl.col("value").last())
        .select("run_id", "key", "value")
    )


def _same_rows(a: pl.DataFrame, b: pl.DataFrame) -> bool:
    cols = sorted(a.columns)
    if cols != sorted(b.columns):
        return False
    return a.select(cols).sort(cols).equals(b.select(cols).sort(cols))


def test_latest_metrics_matches_eager_reference():
    """_latest_metrics runs as a grouped, streamed aggregation instead of a global sort;
    its output must not change."""
    _, _, _, raw = synthetic.build(30)
    # Hand-made ties on top of the synthetic history: equal step (timestamp decides).
    raw = pl.concat(
        [
            raw,
            pl.DataFrame(
                {
                    "run_id": ["t1"] * 3,
                    "key": ["f1"] * 3,
                    "value": [1.0, 2.0, 3.0],
                    "step": [1, 2, 2],
                    "timestamp": [100, 50, 200],
                },
                schema=synthetic.RAW_SCHEMA,
            ),
        ]
    )
    violations: list[str] = []
    new = db_migrate._latest_metrics
    with checked(violations, "latest_metrics"):
        got_eager, got_lazy, want = new(raw), new(raw.lazy()).collect(), _eager_latest(raw)
        if not isinstance(new(raw.lazy()), pl.LazyFrame):
            violations.append("latest_metrics: lazy input must stay lazy")
        if not (_same_rows(got_eager, want) and _same_rows(got_lazy, want)):
            violations.append(f"latest_metrics: differs from the eager reference ({len(got_eager)} vs {len(want)} rows)")
    if violations:
        raise AssertionError(
            f"Validation def _latest_metrics failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_bucketed_checkpoint_matches_whole_frame():
    """_checkpoint_by_run splits a frame (or a tuple of frames) by run_id hash so per-run
    group-bys and joins fit in memory; with the spool open it must return the rows of the
    one-pass result."""
    runs, tags, _, raw = synthetic.build(30)
    latest = db_migrate._latest_metrics(raw)
    spool = db_migrate._open_spool()
    violations: list[str] = []
    for label, fn, frames in (
        ("latest_metrics", db_migrate._latest_metrics, (raw,)),
        ("metrics_to_drop", db_migrate_transforms._drop_metrics, (runs, tags, latest)),
    ):
        with checked(violations, label):
            got = db_migrate._checkpoint_by_run(
                fn, tuple(f.lazy() for f in frames), label
            ).collect()
            want = fn(*frames)
            if not _same_rows(got, want):
                violations.append(f"{label}: bucketed result differs from the whole-frame one ({len(got)} vs {len(want)} rows)")
            n_files = len(list(spool.glob(f"{label}_*.parquet")))
            if n_files != db_migrate._RUN_BUCKETS:
                violations.append(f"{label}: expected one spooled file per bucket ({db_migrate._RUN_BUCKETS}), got {n_files}")
    if violations:
        raise AssertionError(
            f"Validation def _checkpoint_by_run failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_lazy_io_preserves_frame_kind():
    """Eager callers (the transform tests, audit scripts) get DataFrames back; the
    migration's own lazy frames never get collected by a transform."""
    runs, tags, _, _ = synthetic.build(10)
    violations: list[str] = []
    with checked(violations, "eager_in_eager_out"):
        out = db_migrate_transforms._extend_transformer_tags(runs, tags)
        if not isinstance(out, pl.DataFrame):
            violations.append(f"eager_in_eager_out: expected DataFrame, got {type(out).__name__}")
    with checked(violations, "lazy_in_lazy_out"):
        out = db_migrate_transforms._extend_transformer_tags(runs.lazy(), tags.lazy())
        if not isinstance(out, pl.LazyFrame):
            violations.append(f"lazy_in_lazy_out: expected LazyFrame, got {type(out).__name__}")
    with checked(violations, "mixed_in_lazy_out_same_rows"):
        mixed = db_migrate_transforms._extend_transformer_tags(runs, tags.lazy())
        if not isinstance(mixed, pl.LazyFrame) or not _same_rows(
            mixed.collect(), db_migrate_transforms._extend_transformer_tags(runs, tags)
        ):
            violations.append("mixed_in_lazy_out_same_rows: any lazy argument must keep the result lazy, rows unchanged")
    with checked(violations, "tuple_results"):
        new, changed = db_migrate_transforms._split_param_upserts(tags, tags.head(3))
        if not (isinstance(new, pl.DataFrame) and isinstance(changed, pl.DataFrame)):
            violations.append("tuple_results: each element of a tuple result must be collected for eager callers")
    if violations:
        raise AssertionError(
            f"Validation def _lazy_io failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def _run_pipeline(tmp_path: Path, mode: str) -> list[list]:
    _run_migrator(tmp_path, mode)
    return [[s["step"], s["n"]] for s in db_migrate._CHANGE_LOG]


def _run_migrator(tmp_path: Path, mode: str) -> db_migrate.MlflowMigrator:
    runs, all_tags, all_params, raw = synthetic.build(20)
    log_path = tmp_path / "model_pipeline.log"
    log_path.write_text(synthetic.LOG_TEXT, encoding="utf-8")
    m = db_migrate.MlflowMigrator(Namespace(dry_run=True, verbose=False))
    m.should_write = mode == "write"
    m.experiments = [
        db_migrate.Experiment(i, name, f"file:///art/{name}", 0, 0, 0, 0, 0)
        for i, name in enumerate(["ticket_cls_tfidf", "ticket_cls_mbert", "ticket_cls_xlmr"], start=1)
    ]
    # prepare() opens the real cursor; the stand-in returns no rows to the read-only lookups
    # (latest_metrics gaps) that also run in a dry run.
    m.cur = MagicMock()
    m.log_scan = db_migrate_log_backfills._scan_model_pipeline_log(log_path)
    db_migrate._open_spool()
    m._stage_frames(runs, all_tags, all_params, raw)
    m.apply_migrations()
    m.validate_and_report()
    return m


@pytest.mark.parametrize("mode", ["dry", "write"])
def test_pipeline_reproduces_the_eager_change_log(tmp_path, monkeypatch, mode):
    """Every step of apply_migrations + validate_and_report, in order, with its frozen
    row count on the synthetic tables. The counts were regenerated after the
    2026-11-05 retirement: on the raw fixture several kept steps see rows the retired
    normalisation steps used to rewrite first. Write mode runs the same steps with
    should_write set, against a mocked cursor with deterministic run ids."""
    if mode == "write":
        counter = itertools.count()
        monkeypatch.setattr(db_migrate.uuid, "uuid4", lambda: uuid.UUID(int=next(counter)))
        monkeypatch.setattr(db_migrate, "execute_batch", MagicMock())
    got = _run_pipeline(tmp_path, mode)
    want = _FROZEN[mode]
    diffs = [f"  step {i}: got {g!r}, want {w!r}" for i, (g, w) in enumerate(zip(got, want)) if g != w]
    if len(got) != len(want):
        diffs.append(f"  {len(got)} steps, want {len(want)}")
    assert not diffs, f"change log diverged from the frozen one ({mode}):\n" + "\n".join(diffs)


# A new parent's run id is the next mocked uuid in whatever order its rows arrive, and its
# name and start time carry the wall clock, so two identical passes already differ there.
_GENERATED = (
    (re.compile(r"0{20,}\d+"), "<new_run_id>"),
    (re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"), "<now>"),
    (re.compile(r"\b\d{13}\b"), "<now_ms>"),
)


def _normalised(row: tuple) -> str:
    text = repr(tuple(row))
    for pattern, placeholder in _GENERATED:
        text = pattern.sub(placeholder, text)
    return text


def _captured_writes(tmp_path: Path, monkeypatch, buckets: int) -> list[tuple[str, list[str]]]:
    """Every execute_batch call of one write-mode pass plus its _inject write, as
    (sql, sorted normalised rows), with `buckets` run_id hash buckets."""
    monkeypatch.setattr(db_migrate, "_RUN_BUCKETS", buckets)
    monkeypatch.setattr(db_migrate, "_CHANGE_LOG", [])
    monkeypatch.setattr(db_migrate, "_PENDING_COUNTS", [])
    counter = itertools.count()
    monkeypatch.setattr(db_migrate.uuid, "uuid4", lambda: uuid.UUID(int=next(counter)))
    batched = MagicMock()
    monkeypatch.setattr(db_migrate, "execute_batch", batched)
    run_dir = tmp_path / f"buckets_{buckets}"
    run_dir.mkdir()
    m = _run_migrator(run_dir, "write")
    m._inject_all()
    db_migrate._close_spool()
    return [(c.args[1], sorted(_normalised(r) for r in c.args[2])) for c in batched.call_args_list]


def test_write_sets_do_not_depend_on_bucketing(tmp_path, monkeypatch):
    """_checkpoint_by_run is exact only for per-run plans: one bucket (the whole frame)
    and the default bucket count must send the same statements with the same rows."""
    default_buckets = db_migrate._RUN_BUCKETS
    whole = _captured_writes(tmp_path, monkeypatch, 1)
    bucketed = _captured_writes(tmp_path, monkeypatch, default_buckets)
    violations: list[str] = []
    with checked(violations, "same_statements"):
        if [sql for sql, _ in whole] != [sql for sql, _ in bucketed]:
            violations.append("same_statements: the write statements differ in kind or order")
    with checked(violations, "same_rows"):
        for (sql, want), (_, got) in zip(whole, bucketed):
            if got != want:
                violations.append(f"same_rows: {' '.join(sql.split()[:4])}: {len(got)} rows vs {len(want)} unbucketed")
    with checked(violations, "writes_something"):
        if not any(rows for _, rows in whole):
            violations.append("writes_something: the synthetic pass wrote no rows, so the comparison is vacuous")
    if violations:
        raise AssertionError(
            f"Validation def bucketed write sets failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


class _PartCopyCursor:
    """copy_expert stand-in: records each COPY and writes the rows of `frame` whose
    row index falls in the statement's hash bucket (Postgres' hashtext is not
    reproduced; a bucket only has to hold a disjoint share of the rows)."""

    def __init__(self, frame: pl.DataFrame, parts: int):
        self.frame, self.parts, self.statements = frame, parts, []

    def copy_expert(self, sql: str, fh) -> None:
        self.statements.append(sql)
        bucket = int(re.search(r"= (\d+)\) TO STDOUT", sql).group(1))
        part = self.frame.with_row_index("i").filter(pl.col("i") % self.parts == bucket)
        fh.write(part.drop("i").write_csv(include_header=False).encode())


def test_spool_query_in_parts_returns_every_row():
    """_spool_query with parts > 1 sends one COPY per hash bucket of run_uuid, each
    bucket exactly once around the original query, converts each part on its own
    and returns the union of the parts, with no CSV left in the spool."""
    _, _, _, raw = synthetic.build(10)
    raw = raw.select(list(db_migrate._RAW_METRIC_SCHEMA))
    parts = db_migrate._METRIC_COPY_PARTS
    cur = _PartCopyCursor(raw, parts)
    query = "SELECT run_uuid, key, value, step, timestamp FROM metrics"
    spool = db_migrate._open_spool()
    violations: list[str] = []
    got = db_migrate._spool_query(
        cur, query, db_migrate._RAW_METRIC_SCHEMA, "probe_metrics", parts=parts
    ).collect()
    with checked(violations, "one_copy_per_bucket"):
        buckets = sorted(int(re.search(r"= (\d+)\) TO STDOUT", s).group(1)) for s in cur.statements)
        if buckets != list(range(parts)):
            violations.append(f"one_copy_per_bucket: expected buckets {list(range(parts))}, got {buckets}")
        if not all(f"({query}) q WHERE" in s for s in cur.statements):
            violations.append("one_copy_per_bucket: every COPY must wrap the original query")
    with checked(violations, "union_is_the_table"):
        if not _same_rows(got, raw):
            violations.append(f"union_is_the_table: the parts must hold every row once ({len(got)} vs {len(raw)} rows)")
    with checked(violations, "no_csv_left"):
        left = list(spool.glob("probe_metrics*.csv"))
        if left:
            violations.append(f"no_csv_left: CSV files survived the conversion: {left}")
    if violations:
        raise AssertionError(
            f"Validation def _spool_query failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_spool_is_disk_backed_and_removed(tmp_path):
    spool = db_migrate._open_spool()
    violations: list[str] = []
    with checked(violations, "checkpoint_writes_parquet_under_spool"):
        lf = db_migrate._checkpoint(pl.LazyFrame({"run_id": ["a", "b"]}), "probe")
        if not (spool / "probe.parquet").exists():
            violations.append("checkpoint_writes_parquet_under_spool: no parquet file under the spool dir")
        if not str(spool).startswith(str(tmp_path)):
            violations.append(f"checkpoint_writes_parquet_under_spool: $DB_MIGRATE_SPOOL_DIR ignored, spool at {spool}")
        if lf.collect()["run_id"].to_list() != ["a", "b"]:
            violations.append("checkpoint_writes_parquet_under_spool: checkpoint must return the same rows")
    with checked(violations, "close_removes_spool"):
        db_migrate._close_spool()
        if spool.exists():
            violations.append("close_removes_spool: spool dir survived _close_spool")
    if violations:
        raise AssertionError(
            f"Validation def spool failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
