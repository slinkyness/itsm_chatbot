"""Tests for src/tracking/trial_frames.py: the cohort gate on a fake cursor, loss curves from
artefacts, and the TrialTables mirror the browser reads. The same SQL on a real Postgres is in
test_trial_frames_postgres.py; the mirror's parity test uses the same `seeded` fixture
(tests/src/tracking/conftest.py).
"""

from __future__ import annotations

import json

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.schema.cohort import FAILED_TRIAL_SUFFIX, LR_HISTORY_METRIC
from src.tracking.trial_frames import (
    TrialTables,
    load_loss_curves_raw,
    load_trial_pair_raw,
    loss_curves_from_artifacts,
)
from tests.conftest import checked


# ── cohort gate (fake cursor) ─────────────────────────────────────────────────────────────────


class _SeqCursor:
    """Returns one canned result set per `execute`, in order, and records what was sent."""

    def __init__(self, results):
        self.results = list(results)
        self.seen: list[tuple[str, tuple | None]] = []
        self._current: list = []

    def execute(self, sql, params=None):
        self.seen.append((sql, params))
        self._current = self.results.pop(0) if self.results else []

    def fetchall(self):
        return self._current

    def close(self):
        pass


class _Conn:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def close(self):
        pass


def _child(run_id, parent="p0"):
    # run_uuid, name, status, start_time, artifact_uri, model_family, stage, corpus, head,
    # model_name, parent_run_id, source_name
    return (run_id, "trial__001", "FINISHED", 1, None, "mbert", "sh3", "multi_lang", None,
            "mbert", parent, "/repo/src/hpo/transformer_hpo.py")


def _load(results, **kw):
    cur = _SeqCursor(results)
    frames = load_trial_pair_raw(lambda: _Conn(cur), "exp", {"stage": "sh3"}, **kw)
    return frames, cur


def test_the_children_query_drops_orphans_and_failed_trials_in_sql():
    violations: list[str] = []
    _, cur = _load([[]])  # no children: only the first query runs
    sql, _ = cur.seen[0]
    # the parent must still be active - a subquery on the runs table, not a Python-side join
    with checked(violations, "children_query_drop_orphans_sql"):
        if not ("IN (SELECT p.run_uuid FROM runs p WHERE p.lifecycle_stage = 'active')" in sql):
            violations.append("children_query_drop_orphans_sql: the children query must drop orphans in SQL")
    # `trial__NNN_FAILED` exits normally, so its MLflow status is FINISHED; only its name gives it away
    with checked(violations, "children_query_drop_failed_trials_sql"):
        if not (f"<> '{FAILED_TRIAL_SUFFIX}'" in sql):
            violations.append("children_query_drop_failed_trials_sql: the children query must drop failed trials in SQL")
    with checked(violations, "literal_parametrised_query_doubled"):
        if not ("%" not in sql.replace("%s", "")):
            violations.append("literal_parametrised_query_doubled: a literal % in a parametrised query must be doubled")

    if violations:
        raise AssertionError(
            f"Validation def the_children_query_drops_orphans_and_failed_trials_in_sql failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_the_gate_can_be_switched_off_for_audits_that_need_every_child():
    _, cur = _load([[]], cohort_gate=False)
    sql, _ = cur.seen[0]
    assert "p.lifecycle_stage" not in sql and FAILED_TRIAL_SUFFIX not in sql, (
        "with the gate off the query must keep every child"
    )


def test_extra_child_tags_are_bound_as_parameters_and_come_back_as_columns():
    violations: list[str] = []
    cur = _SeqCursor([[(*_child("r1"), "GTX 1660 Ti")], [("p0", "multi_lang", "mbert", "6000")], []])
    frames = load_trial_pair_raw(
        lambda: _Conn(cur), "exp", {"stage": "sh3"}, extra_tags=["device_name", "stage"]
    )
    sql, params = cur.seen[0]
    with checked(violations, "key_bound_not_interpolated"):
        if "device_name" in sql or params[0] != "device_name":
            violations.append(
                "key_bound_not_interpolated: the extra tag key must be a bound parameter, not SQL "
                f"text, got params[0]={params[0]!r}"
            )
    with checked(violations, "key_in_the_tag_key_list"):
        if "device_name" not in params[2]:
            violations.append(f"key_in_the_tag_key_list: expected device_name among {params[2]!r}")
    with checked(violations, "column_named_by_key"):
        if frames.runs["device_name"].to_list() != ["GTX 1660 Ti"]:
            violations.append(
                f"column_named_by_key: expected the device column, got columns {frames.runs.columns}"
            )
    with checked(violations, "existing_column_not_repeated"):
        if frames.runs.columns.count("stage") != 1 or len(params) != 4:
            violations.append(
                "existing_column_not_repeated: a tag already returned (stage) must not be selected "
                f"twice, got {len(params)} params"
            )
    if violations:
        raise AssertionError(
            f"Validation def extra_child_tags (database) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _results(params, *, history=None):
    sets = [
        [_child("r1"), _child("r2")],  # children
        [("p0", "multi_lang", "mbert", "6000")],  # parents
        [("p", r, k, v) for r, k, v in params],  # metrics + params (src, run_uuid, key, value)
    ]
    if history is not None:
        sets.append(history)
    return sets


def test_no_extra_round_trip_when_every_scheduler_trial_logged_its_peak():
    violations: list[str] = []
    params = [
        ("r1", "train__lr_sched", "on"), ("r1", "train__lr_sched_peak", "4e-05"),
        ("r2", "train__lr_sched", "off"),
    ]
    frames, cur = _load(_results(params))
    with checked(violations, "no_extra_query_may_run_when_every"):
        if not (len(cur.seen) == 3):
            violations.append(f"no_extra_query_may_run_when_every: no extra query may run when every scheduler trial logged its peak, got {len(cur.seen)}")
    with checked(violations, "runs_frame_carry_lr_peak_history"):
        if not ("lr_peak_history" in frames.runs.columns):
            violations.append("runs_frame_carry_lr_peak_history: the runs frame must carry lr_peak_history")
    with checked(violations, "with_no_history_read_lr_peak_history_all"):
        if not (frames.runs["lr_peak_history"].null_count() == frames.runs.height):
            violations.append("with_no_history_read_lr_peak_history_all: with no history read, lr_peak_history must be all null")

    if violations:
        raise AssertionError(
            f"Validation def no_extra_round_trip_when_every_scheduler_trial_logged_its_peak failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_scheduler_trial_without_a_peak_param_is_read_from_the_loss_lr_history():
    violations: list[str] = []
    params = [
        ("r1", "train__lr_sched", "on"),  # never logged its peak
        ("r2", "train__lr_sched", "on"), ("r2", "train__lr_sched_peak", "4e-05"),
    ]
    frames, cur = _load(_results(params, history=[("r1", 5e-05)]))
    with checked(violations, "trial_without_peak_param_trigger_one"):
        if not (len(cur.seen) == 4):
            violations.append(f"trial_without_peak_param_trigger_one: a trial without a peak param must trigger one history query, got {len(cur.seen)}")
    sql, bound = cur.seen[3]
    with checked(violations, "history_table_not_latest_value_view"):
        if not ("FROM metrics" in sql and "latest_metrics" not in sql):
            violations.append("history_table_not_latest_value_view: the history table, not the latest-value view")
    with checked(violations, "only_trial_that_needs_asked_about"):
        if not (bound == (LR_HISTORY_METRIC, ["r1"])):
            violations.append("only_trial_that_needs_asked_about: only the trial that needs it is asked about")
    got = dict(zip(frames.runs["run_id"].to_list(), frames.runs["lr_peak_history"].to_list()))
    with checked(violations, "peak_read_from_loss_lr_history"):
        if not (got == {"r1": 5e-05, "r2": None}):
            violations.append(f"peak_read_from_loss_lr_history: the peak must be read from the loss__lr history, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def a_scheduler_trial_without_a_peak_param_is_read_from_the_loss_lr_history failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_the_runs_frame_keeps_its_previous_shape_apart_from_the_new_column():
    violations: list[str] = []
    frames, _ = _load(_results([("r1", "train__lr_sched", "off")]))
    with checked(violations, "runs_frame_keep_previous_columns"):
        if not ({"run_id", "stage", "corpus", "model_name", "sample_abs", "trial_order"} <= set(frames.runs.columns)):
            violations.append(f"runs_frame_keep_previous_columns: the runs frame must keep its previous columns, got {frames.runs.columns}")
    with checked(violations, "lr_peak_history_float64"):
        if not (frames.runs.schema["lr_peak_history"] == pl.Float64):
            violations.append(f"lr_peak_history_float64: lr_peak_history must be Float64, got {frames.runs.schema['lr_peak_history']}")

    if violations:
        raise AssertionError(
            f"Validation def the_runs_frame_keeps_its_previous_shape_apart_from_the_new_column failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_the_loader_returns_trial_frames_with_rows():
    """Regression (2026-10-19): moving the loader out of utils dropped its final `return`, so every
    caller (pool promotion, tf2->tf3, the reports) got None and crashed on `.runs`."""
    violations: list[str] = []
    from src.schema.hpo_report import TrialFrames

    frames, _ = _load(_results([("r1", "model__lr", "5e-05"), ("r2", "model__lr", "5e-05")]))
    with checked(violations, "loader_return_trialframes"):
        if not (isinstance(frames, TrialFrames)):
            violations.append(f"loader_return_trialframes: the loader must return TrialFrames, got {type(frames).__name__}")
    with checked(violations, "both_frames_hold_fetched_rows"):
        if not (frames.runs.height == 2 and frames.params.height == 2):
            violations.append(f"both_frames_hold_fetched_rows: both frames must hold the fetched rows, got {frames.runs.height} and "
                f"{frames.params.height}")

    if violations:
        raise AssertionError(
            f"Validation def the_loader_returns_trial_frames_with_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── loss curves from artefacts ────────────────────────────────────────────────────────────────
#
# src/tracking/trial_frames.py's loss_curves_from_artifacts: per-epoch train/val loss read
# from each run's local `loss_curve.json` (runs trained before 2026-09-20, when the artifact was
# replaced by step-indexed DB metrics).


def test_loss_curves_skip_runs_whose_artifacts_are_not_on_this_machine(tmp_path):
    """Colab runs log to a path that does not exist locally; that is normal, not an error."""
    violations: list[str] = []
    present = tmp_path / "run_a"
    present.mkdir()
    (present / "loss_curve.json").write_text(
        json.dumps(
            [
                {"epoch": 0, "train_loss": 1.0, "val_loss": 1.1},
                {"epoch": 1, "train_loss": 0.5, "val_loss": 0.7},
            ]
        ),
        encoding="utf-8",
    )
    df = pl.DataFrame(
        {
            "run_id": ["a", "b"],
            "stage": ["sh2", "sh2"],
            "model_family": ["mbert", "mbert"],
            "artifact_uri": [f"file://{present}", f"file://{tmp_path / 'nope'}"],
        }
    )

    out = loss_curves_from_artifacts(df)
    with checked(violations, "only_runs_with_local_artifacts_may"):
        if not (out["run_id"].to_list() == ["a", "a"]):
            violations.append(f"only_runs_with_local_artifacts_may: only runs with local artifacts may contribute rows, got {out['run_id'].to_list()}")
    with checked(violations, "one_row_per_epoch"):
        if not (out["epoch"].to_list() == [0, 1]):
            violations.append(f"one_row_per_epoch: one row per epoch is expected, got {out['epoch'].to_list()}")

    no_col = loss_curves_from_artifacts(df.drop("artifact_uri"))
    with checked(violations, "no_artifacts_at_all_give_empty_frame"):
        if not (no_col.is_empty() and "train_loss" in no_col.columns):
            violations.append("no_artifacts_at_all_give_empty_frame: no artifacts at all must give an empty frame with the expected columns, got "
                f"{no_col.columns}")

    if violations:
        raise AssertionError(
            f"Validation def loss_curves_skip_runs_whose_artifacts_are_not_on_this_machine failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── TrialTables mirror ────────────────────────────────────────────────────────────────────────
#
# load_trial_pair_raw over a TrialTables mirror (the browser's source) must select what the SQL
# path selects. The rows are the same ones test_trial_frames_postgres.py seeds, so the
# no-DB tests below pin the mirror to the outcomes that file asserts for the SQL, and the parity
# test compares both sources directly when the throwaway test database is reachable.


_PARENT_OF = {"c_ok": "P_ok", "c_off": "P_ok", "c_failed": "P_ok", "c_orphan": "P_gone"}


def _tables() -> TrialTables:
    runs = [
        ("P_ok", "hpo__mbert__s3", "FINISHED", "active"),
        ("P_gone", "hpo__mbert__s3_old", "FINISHED", "deleted"),
        ("c_ok", "trial__001", "FINISHED", "active"),
        ("c_off", "trial__002", "FINISHED", "active"),
        ("c_orphan", "trial__003", "FINISHED", "active"),
        ("c_failed", "trial__004_FAILED", "FINISHED", "active"),
    ]
    tags = [(c, "mlflow.parentRunId", p) for c, p in _PARENT_OF.items()]
    for c in _PARENT_OF:
        tags += [(c, "stage", "sh3"), (c, "model_family", "mbert"), (c, "model_name", "mbert"),
                 (c, "corpus", "multi_lang")]
    return TrialTables(
        experiments=pl.DataFrame({"experiment_id": ["1"], "name": ["exp"]}),
        runs=pl.DataFrame(
            [(r, n, s, 1, lc, "1") for r, n, s, lc in runs],
            schema=["run_uuid", "name", "status", "start_time", "lifecycle_stage", "experiment_id"],
            orient="row",
        ),
        tags=pl.DataFrame(tags, schema=["run_uuid", "key", "value"], orient="row"),
        params=pl.DataFrame(
            [("c_ok", "train__lr_sched", "on"), ("c_off", "train__lr_sched", "off"),
             ("P_ok", "sample_abs", "6000")],
            schema=["run_uuid", "key", "value"],
            orient="row",
        ),
        latest_metrics=pl.DataFrame(
            [("c_ok", "loss__lr", 3e-5)], schema=["run_uuid", "key", "value"], orient="row"
        ),
        metrics=pl.DataFrame(
            [("c_ok", "loss__lr", 0, 1e-6), ("c_ok", "loss__lr", 1, 5e-5), ("c_ok", "loss__lr", 2, 3e-5)],
            schema=["run_uuid", "key", "step", "value"],
            orient="row",
        ),
    )


def test_the_gate_excludes_orphans_and_failed_trials():
    frames = load_trial_pair_raw(_tables(), "exp", {"stage": "sh3"})
    assert sorted(frames.runs["run_id"].to_list()) == ["c_off", "c_ok"]


def test_with_the_gate_off_every_finished_child_comes_back():
    frames = load_trial_pair_raw(_tables(), "exp", {"stage": "sh3"}, cohort_gate=False)
    assert sorted(frames.runs["run_id"].to_list()) == ["c_failed", "c_off", "c_ok", "c_orphan"]


def test_the_applied_peak_comes_from_the_history_and_sample_abs_from_the_parent():
    runs = load_trial_pair_raw(_tables(), "exp", {"stage": "sh3"}).runs
    got = {r["run_id"]: r for r in runs.iter_rows(named=True)}
    assert got["c_ok"]["lr_peak_history"] == pytest.approx(5e-5)
    assert got["c_off"]["lr_peak_history"] is None
    assert got["c_ok"]["sample_abs"] == 6000.0 and got["c_ok"]["corpus"] == "multi_lang"


def test_tag_filters_and_unknown_experiments_select_nothing():
    assert load_trial_pair_raw(_tables(), "exp", {"stage": "sh2"}).runs.is_empty()
    assert load_trial_pair_raw(_tables(), "other", {"stage": "sh3"}).runs.is_empty()


def test_the_mirror_returns_extra_child_tags_as_columns():
    tables = _tables()
    tables.tags = pl.concat(
        [tables.tags, pl.DataFrame([("c_ok", "device_name", "GTX 1660 Ti")], schema=tables.tags.columns, orient="row")]
    )
    runs = load_trial_pair_raw(tables, "exp", {"stage": "sh3"}, extra_tags=["device_name"]).runs
    got = dict(zip(runs["run_id"].to_list(), runs["device_name"].to_list()))
    assert got == {"c_ok": "GTX 1660 Ti", "c_off": None}, (
        f"the tagged child must carry its device and the untagged one null, got {got}"
    )


def test_loss_curves_come_from_the_history_table():
    curves = load_loss_curves_raw(_tables(), ["c_ok", "c_off"])
    assert curves["step"].to_list() == [0, 1, 2] and set(curves["run_id"]) == {"c_ok"}


def test_loss_curves_keys_and_thinning():
    tables = _tables()
    tables.metrics = pl.DataFrame(
        [("c_ok", "loss__batch_train_loss", s, float(s)) for s in range(1000)]
        + [("c_ok", "loss__train_loss", 0, 1.0)],
        schema=["run_uuid", "key", "step", "value"],
        orient="row",
    )
    only_epoch = load_loss_curves_raw(tables, ["c_ok"], keys=["loss__train_loss"])
    assert only_epoch["key"].unique().to_list() == ["loss__train_loss"]
    thinned = load_loss_curves_raw(tables, ["c_ok"], max_points=100)
    batch = thinned.filter(pl.col("key") == "loss__batch_train_loss")
    assert batch.height == 100 and batch["step"][0] == 0
    assert thinned.filter(pl.col("key") == "loss__train_loss").height == 1


def test_stage_partitions_load_only_the_picked_stage_and_keep_its_parents(tmp_path):
    """The exported mirror is split per stage (scripts/precompute_hpo_cache._partition_by_stage);
    reading one stage back must give the same trials as the unsplit tables, parents included."""
    from scripts.precompute_hpo_cache import _partition_by_stage
    from src.tracking import trial_frames as tfr

    violations: list[str] = []
    tables = _tables()
    exp_dir = tmp_path / "1"
    exp_dir.mkdir()
    for name in tfr._EXPERIMENT_TABLES:
        getattr(tables, name).write_parquet(exp_dir / f"{name}.parquet")
    tables.experiments.write_parquet(tmp_path / "experiments.parquet")
    partitions = _partition_by_stage(exp_dir, tfr)
    pl.DataFrame({"experiment_id": ["1"] * len(partitions), "partition": partitions}).write_parquet(
        tmp_path / "partitions.parquet"
    )
    with checked(violations, "partitions_written"):
        if partitions != [tfr.PARENTS_PARTITION, "sh3"]:
            violations.append(f"partitions_written: expected parents + sh3, got {partitions}")
    with checked(violations, "same_trials_as_unsplit"):
        expected = load_trial_pair_raw(tables, "exp", {"stage": "sh3"}).runs.sort("run_id")
        got = load_trial_pair_raw(
            TrialTables.from_dir(tmp_path, "exp", "sh3"), "exp", {"stage": "sh3"}
        ).runs.sort("run_id")
        assert_frame_equal(got, expected, check_column_order=False, check_dtypes=False)
    with checked(violations, "other_stage_reads_no_trials"):
        other = TrialTables.from_dir(tmp_path, "exp", "sh2")
        if load_trial_pair_raw(other, "exp", {"stage": "sh3"}).runs.height != 0:
            violations.append("other_stage_reads_no_trials: sh3 trials loaded although only sh2 was asked for")
    if violations:
        raise AssertionError(
            f"Validation def stage_partitions_load_only_the_picked_stage_and_keep_its_parents failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


@pytest.mark.requires_postgres
@pytest.mark.parametrize("gate", [True, False])
def test_the_mirror_and_the_database_return_the_same_frames(seeded, gate):
    db = load_trial_pair_raw(lambda: seeded, "exp", {"stage": "sh3"}, cohort_gate=gate)
    mirror = load_trial_pair_raw(_tables(), "exp", {"stage": "sh3"}, cohort_gate=gate)
    for name, keys in (("runs", ["run_id"]), ("metrics", ["run_id", "metric"]), ("params", ["run_id", "param"])):
        assert_frame_equal(
            getattr(mirror, name).sort(keys),
            getattr(db, name).sort(keys),
            check_column_order=False,
            check_dtypes=False,
        )
