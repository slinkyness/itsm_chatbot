"""Lightweight smoke tests for src/tracking/db_migrate.py's pure Polars transform
functions (DataFrame-in / DataFrame-out, zero DB/MLflow dependency).

src/tracking/db_migrate.py is a one-shot MLflow/Postgres migration script and is
intentionally excluded from the coverage gate (see pyproject.toml). These
tests exist purely for resilience -- one happy-path smoke test per function
using small hand-built DataFrame fixtures, asserting only that the function
doesn't raise and returns a sane DataFrame. They deliberately do not chase
exhaustive branch coverage of these dense Polars expression chains.

Out of scope (require live Postgres/MLflow): _db_connect, _get_experiments,
_get_parent_runs, _get_child_runs, _get_orphaned_runs, _inject, main().

Also covers: run_name_conforms.
"""

import json
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import polars as pl
import pytest

from src.evaluation import agent_dev_probs as esp, model_cost_bench as ccb
from src.evaluation.scoring import base_scores
from src.evaluation.model_predictions import save_predictions_artifact
from src.evaluation.agent_system_one import MLFLOW_EXPERIMENT
from src.schema.mlflow_naming import (
    AGENT_EVAL_EXPERIMENT,
    ARCH_TFIDF_SHARED,
    COMPUTE_COST_EXPERIMENT,
    TFIDF_SHARED_EXPERIMENT,
    arch_of_stage,
    metric_key,
    test_metric_key as _test_key,
)
from src.tracking import db_migrate, db_migrate_transforms
from src.tracking.mlflow_db import ensure_experiment
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from src.tracking.db_migrate import (
    _NON_HPO_EXPERIMENTS,
    _PARENT_NAME,
    _MetricsDelta,
    _RunLifecycleUpdates,
    Experiment,
    _apply_guessed_backfill,
    _assert_params_run_ids_exist,
    _inject,
    _latest_metrics,
    run_name_conforms,
)
from src.tracking.db_migrate_log_backfills import (
    _ModelLogScan,
    _backfill_pooling_input_from_logs,
    _backfill_tfidf_n_iter_from_logs,
    _backfill_trial_f1_from_logs,
    _scan_model_pipeline_log,
)
from src.tracking.db_migrate_transforms import (
    _authoritative_run_ids,
    _backfill_language_tag,
    _backfill_missing_lang,
    _backfill_tfidf_n_splits,
    _drop_metrics,
    _drop_transformer_only_params_from_tfidf,
    _enforce_required_tags,
    _extend_transformer_tags,
    _final_params_for_required_check,
    _find_childless_parents,
    _parent_shaped_run_ids,
    _rename_child_params,
    _rename_child_runs,
    _rename_metrics,
    _rename_parent_params,
    _rewrite_stage_tags,
    _split_param_upserts,
    _update_ended_parents,
    _update_failed_runs,
    _update_finished_parents,
    _update_stale_children,
    _with_provenance,
)
from tests.conftest import checked


# ── pure transforms ───────────────────────────────────────────────────────────────────────────


_NOW = datetime.now(tz=timezone.utc).replace(microsecond=0)


_FAKE_VOCABS = {"language_encoded": {0: "en", 1: "de"}}


@pytest.fixture(autouse=True)
def _mock_lang_vocab(monkeypatch):
    """src.tracking.db_migrate_transforms._int_lang_map() lazily reads real ETL vocab
    files off disk (utils.logging_setup.load_all_vocabs): a dependency this file's own
    docstring says these tests deliberately have none of. Fake it out so
    _rename_metrics (which calls _int_lang_map() unconditionally while building its
    .replace() expression) does not hit the filesystem, and clear the lru_cache so no
    test's mock leaks into another's."""
    monkeypatch.setattr(db_migrate_transforms, "load_all_vocabs", lambda directory: dict(_FAKE_VOCABS))
    db_migrate_transforms._int_lang_map.cache_clear()
    yield
    db_migrate_transforms._int_lang_map.cache_clear()


def test_latest_metrics():
    """Pins _latest_metrics across two independent scenarios: the retired
    Postgres DISTINCT ON (key) ORDER BY step DESC, timestamp DESC tie-break,
    and empty input."""
    violations: list[str] = []

    with checked(violations, "matches_the_retired_mx_agg_tie_break"):
        # _latest_metrics replaced a Postgres correlated subquery doing
        # `DISTINCT ON (key) ... ORDER BY key, step DESC, timestamp DESC` per run --
        # i.e. per (run_id, key): highest step wins, ties on step broken by highest
        # timestamp. Three rows for the same (run_id, key) exercise both rules:
        # step=1 must lose to step=2 regardless of timestamp, and between the two
        # step=2 rows the higher timestamp must win.
        raw = pl.DataFrame(
            {
                "run_id": ["r1", "r1", "r1", "r2"],
                "key": ["f1", "f1", "f1", "f1"],
                "value": [1.0, 2.0, 3.0, 9.0],
                "step": [1, 2, 2, 0],
                "timestamp": [100, 50, 200, 100],
            }
        )
        out = _latest_metrics(raw)
        r1_val = out.filter(pl.col("run_id") == "r1")["value"].item()
        if r1_val != 3.0:
            violations.append(
                f"matches_the_retired_mx_agg_tie_break: step=2 must beat step=1 regardless "
                f"of timestamp, and among step=2 rows the higher timestamp (200 over 50) "
                f"must win, got {r1_val!r}"
            )
        r2_val = out.filter(pl.col("run_id") == "r2")["value"].item()
        if r2_val != 9.0:
            violations.append(f"matches_the_retired_mx_agg_tie_break: r2's value must be 9.0, got {r2_val!r}")
        if out.height != 2:
            violations.append(f"matches_the_retired_mx_agg_tie_break: one row per distinct (run_id, key), not per raw history row, got height={out.height!r}")

    with checked(violations, "empty_input"):
        empty = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.Float64, "step": pl.Int64, "timestamp": pl.Int64})
        out = _latest_metrics(empty)
        if not out.is_empty():
            violations.append(f"empty_input: must return an empty frame, got height={out.height!r}")
        if out.schema != {"run_id": pl.String, "key": pl.String, "value": pl.Float64}:
            violations.append(f"empty_input: schema must be run_id/key/value, got {out.schema!r}")

    if violations:
        raise AssertionError(
            f"Validation def _latest_metrics failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_parent_name_regex():
    """Pins _PARENT_NAME across two independent scenarios: it accepts every
    known stage token from both lineages, and rejects an unrecognized one.
    s0/se1/se2 were silently excluded while the regex hardcoded s[123]."""
    violations: list[str] = []

    for stage in ("s1", "s2", "s3", "s0", "se1", "se2"):
        with checked(violations, f"covers_stage/{stage}"):
            name = f"hpo__linux_bugs__mbert__{stage}_2026-07-17 12:00:00"
            if not re.match(_PARENT_NAME, name):
                violations.append(f"covers_stage/{stage}: _PARENT_NAME must match a valid {stage!r}-stage parent run name")

    with checked(violations, "rejects_unknown_stage"):
        if re.match(_PARENT_NAME, "hpo__linux_bugs__mbert__s9_2026-07-17 12:00:00"):
            violations.append("rejects_unknown_stage: an unrecognized stage token must not match _PARENT_NAME")

    if violations:
        raise AssertionError(
            f"Validation def _PARENT_NAME failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def _stage_tags_fixture() -> pl.DataFrame:
    """One (stage, model_family) pair per architecture, plus a legacy lineage row."""
    return pl.DataFrame(
        {
            "run_id": ["r1", "r1", "r2", "r2", "r3", "r3", "r3", "r4", "r4"],
            "key": [
                "stage",
                "model_family",
                "stage",
                "model_family",
                "stage",
                "model_family",
                "lineage",
                "stage",
                "model_family",
            ],
            "value": [
                "s2",
                "tfidf",  # tfidf phase 2 → tf2
                "s2",
                "mbert",  # shared phase 2 → sh2
                "se1",
                "mbert-ensemble",
                "independent",  # combiner arch → uh2
                "s0",
                "mbert",  # specialist train → uh1
            ],
        }
    )


def test_rewrite_stage_tags():
    """Pins _rewrite_stage_tags across three independent scenarios: the
    arch-dependent stage rename plus arch backfill, the retired 'lineage' tag
    being dropped, and idempotency on an already-rewritten frame."""
    violations: list[str] = []

    with checked(violations, "arch_dependent_rename_and_arch_backfill"):
        out = _rewrite_stage_tags(_stage_tags_fixture())

        def val(run_id, key):
            m = out.filter((pl.col("run_id") == run_id) & (pl.col("key") == key))
            return None if m.is_empty() else m["value"][0]

        # old s1/s2/s3 → tf* for tfidf, sh* otherwise; s0/se1/se2 → uh* always
        cases = [
            ("r1", ("tf2", "tfidf"), "tfidf phase 2 must rename to tf2/tfidf"),
            ("r2", ("sh2", "shared"), "mbert phase 2 must rename to sh2/shared"),
            ("r3", ("uh2", "independent"), "an ensemble se1 stage must rename to uh2/independent"),
            ("r4", ("uh1", "independent"), "a specialist-train s0 stage must rename to uh1/independent"),
        ]
        for run_id, expected, msg in cases:
            got = (val(run_id, "stage"), val(run_id, "arch"))
            if got != expected:
                violations.append(f"arch_dependent_rename_and_arch_backfill/{run_id}: {msg}, got {got!r}")

    with checked(violations, "drops_retired_lineage_tag"):
        out = _rewrite_stage_tags(_stage_tags_fixture())
        if not out.filter(pl.col("key") == "lineage").is_empty():
            violations.append("drops_retired_lineage_tag: the retired 'lineage' tag must be dropped")

    with checked(violations, "is_idempotent"):
        once = _rewrite_stage_tags(_stage_tags_fixture())
        twice = _rewrite_stage_tags(once)
        if not twice.sort(["run_id", "key"]).equals(once.sort(["run_id", "key"])):
            violations.append("is_idempotent: re-running the rewrite on already-rewritten tags must be a no-op")

    if violations:
        raise AssertionError(
            f"Validation def _rewrite_stage_tags failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def _tiny_runs_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "run_id": ["parent-1", "child-1", "child-2", "grandchild-1"],
            "parent_id": [None, "parent-1", "parent-1", "child-1"],
            "run_type": ["parent", "child", "child", "child"],
            "reason": [None, None, None, "grandchild"],
            "status": ["RUNNING", "FINISHED", "RUNNING", "FINISHED"],
            "ended": [None, _NOW, None, _NOW],
            "started": [_NOW - timedelta(hours=1)] * 4,
            "lc": ["active", "active", "active", "active"],
            "name": ["old_style_run_name", "candidate_0", "trial_failed", "trial__000"],
            "corpus": ["multi_lang", "multi_lang", "multi_lang", "multi_lang"],
        }
    )


def _tiny_tags_df() -> pl.DataFrame:
    # Every SKIP_TAGS/GC_TAGS key ("corpus","head","model_name","model_family","stage")
    # must appear at least once across the table, or pivot(on="key") never creates
    # that column at all (not just leaves it null) and later pl.col(...) references
    # to it raise ColumnNotFoundError -- a real pitfall when hand-building tag
    # fixtures for these pivot-heavy functions.
    return pl.DataFrame(
        {
            "run_id": ["parent-1", "parent-1", "child-1", "child-1", "child-2", "child-2"],
            "key": ["corpus", "model_family", "head", "stage", "model_name", "model_family"],
            "value": ["multi_lang", "tfidf", "priority", "s1", "svm", "tfidf"],
        }
    )


def _no_metrics() -> pl.DataFrame:
    """An empty latest-metrics frame (run_id, key, value)."""
    return pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.Float64})


def _tiny_params_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "run_id": ["child-1", "parent-1"],
            "key": ["clf__estimator__C", "learning_rate"],
            "value": ["1.0", "0.001"],
        }
    )


def _tiny_metrics_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "run_id": ["child-1"],
            "key": ["f1_mean"],
            "value": [0.8],
        }
    )


def test_extend_transformer_tags_smoke():
    violations: list[str] = []
    out = _extend_transformer_tags(_tiny_runs_df(), _tiny_tags_df())
    with checked(violations, "extend_transformer_tags_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("extend_transformer_tags_return_dataframe: _extend_transformer_tags must return a DataFrame")
    with checked(violations, "output_keep_run_id_key_value_schema"):
        if not ({"run_id", "key", "value"} <= set(out.columns)):
            violations.append("output_keep_run_id_key_value_schema: output must keep the run_id/key/value schema")

    if violations:
        raise AssertionError(
            f"Validation def extend_transformer_tags_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_backfill_missing_lang():
    """Pins _backfill_missing_lang across two independent scenarios: every
    non-parent run lacking a lang tag gets backfilled to 'all' with provenance,
    and a run whose only 'lang' value is itself a prior guess stays eligible
    for a later pass to re-propose a value (the standing
    provenance-tagged backfill pattern)."""
    violations: list[str] = []

    with checked(violations, "smoke"):
        out = _backfill_missing_lang(_tiny_runs_df(), _tiny_tags_df())
        if not isinstance(out, pl.DataFrame):
            violations.append(f"smoke: must return a DataFrame, got {type(out).__name__}")
        if not {"run_id", "key", "value"} <= set(out.columns):
            violations.append(f"smoke: output must keep the run_id/key/value schema, got {out.columns!r}")
        value_rows = out.filter(pl.col("key") == "lang")
        # every non-parent run (child-1, child-2, grandchild-1 -- run_type="child"
        # for all three in this fixture) lacks a 'lang' tag, so all three backfill.
        if len(value_rows) != 3:
            violations.append(f"smoke: every non-parent run lacking a lang tag must get a backfilled row (3), got {len(value_rows)!r}")
        if set(value_rows["value"].unique().to_list()) != {"all"}:
            violations.append(f"smoke: backfilled lang values must default to 'all', got {value_rows['value'].unique().to_list()!r}")
        source_rows = out.filter(pl.col("key") == "lang__source")
        if len(source_rows) != 3:
            violations.append(f"smoke: each backfilled lang row must carry its own provenance marker (3), got {len(source_rows)!r}")

    with checked(violations, "re_candidates_a_prior_guess"):
        runs = pl.DataFrame({"run_id": ["c1", "c2"], "run_type": ["child", "child"]})
        tags = pl.DataFrame(
            {
                "run_id": ["c1", "c1", "c2"],
                "key": ["lang", "lang__source", "lang"],
                "value": ["all", "backfill:missing_lang_default", "de"],
            }
        )
        out = _backfill_missing_lang(runs, tags)
        got = out.filter(pl.col("key") == "lang")["run_id"].to_list()
        if got != ["c1"]:
            violations.append(f"re_candidates_a_prior_guess: c1's guessed lang value must remain a candidate; c2's directly-logged 'de' must not, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _backfill_missing_lang failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_update_ended_parents_smoke():
    violations: list[str] = []
    out = _update_ended_parents(_tiny_runs_df())
    with checked(violations, "update_ended_parents_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("update_ended_parents_return_dataframe: _update_ended_parents must return a DataFrame")
    with checked(violations, "filter_transform_never_emit_more_rows"):
        if not (len(out) <= len(_tiny_runs_df())):
            violations.append("filter_transform_never_emit_more_rows: a filter transform must never emit more rows than it received")

    if violations:
        raise AssertionError(
            f"Validation def update_ended_parents_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_update_ended_parents_promotes_only_running_parents():
    ended = datetime(2026, 10, 21, 0, 0, 0)
    runs = pl.DataFrame(
        {
            "run_id": ["running", "failed", "killed", "finished", "running-open", "child"],
            "run_type": ["parent"] * 5 + ["child"],
            "status": ["RUNNING", "FAILED", "KILLED", "FINISHED", "RUNNING", "RUNNING"],
            "ended": [ended, ended, ended, ended, None, ended],
        }
    )
    got = _update_ended_parents(runs).sort("run_id").rows()
    assert got == [("running", "FINISHED", ended)], (
        f"only a RUNNING parent with an end time becomes FINISHED; FAILED and KILLED keep their status, got {got}"
    )


def test_inject_writes_end_time_as_utc_epoch_whatever_the_host_zone(monkeypatch):
    """A naive UTC `ended` (the module's convention) and its UTC-aware twin both reach
    runs.end_time as the same epoch milliseconds under TZ=Europe/Zurich, in summer and winter."""
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is POSIX-only")
    violations: list[str] = []
    batched = MagicMock()
    monkeypatch.setattr(db_migrate, "execute_batch", batched)
    monkeypatch.setenv("TZ", "Europe/Zurich")
    time.tzset()
    try:
        cases = {
            "summer": datetime(2026, 10, 21, 1, 5, 52),
            "winter": datetime(2026, 10, 27, 8, 25, 29),
        }
        want = {k: int(v.replace(tzinfo=timezone.utc).timestamp() * 1000) for k, v in cases.items()}
        for label, naive in cases.items():
            with checked(violations, label):
                for ended in (naive, naive.replace(tzinfo=timezone.utc)):
                    batched.reset_mock()
                    status = pl.DataFrame(
                        {"run_id": [label], "status": ["FINISHED"], "ended": [ended]}
                    )
                    _inject(MagicMock(), lifecycle=_RunLifecycleUpdates(
                        ended=status, stale=status.clear(), finished=status.clear(),
                        failed=_empty({"run_id": pl.String, "lc": pl.String}),
                    ), **_inject_empty_kwargs())
                    rows = [
                        row
                        for c in batched.call_args_list
                        if c.args[1].startswith("UPDATE runs SET status")
                        for row in c.args[2]
                    ]
                    if rows != [("FINISHED", want[label], label)]:
                        violations.append(
                            f"{label}: {ended!r} must be written as {want[label]} ms, got {rows}"
                        )
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()

    if violations:
        raise AssertionError(
            f"Validation def _inject(end_time) failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


_TF3_CRASH = "c0cb76907f13410d9ac088cf33eb7728"  # relabelled, end before start
_TF4_AFTER_START = "9ca4725bee6c4e729a2641b767418047"  # relabelled, end 1 h early but after start


def _stored(rows: list[tuple[str, str, int | None]]) -> pl.DataFrame:
    """A _fetch_stored_run_ends frame: run_id, status, end_ms as the runs table holds them."""
    return pl.DataFrame(
        rows, schema={"run_id": pl.String, "status": pl.String, "end_ms": pl.Int64}, orient="row"
    )


def _ms(ended: datetime) -> int:
    return int(ended.replace(tzinfo=timezone.utc).timestamp() * 1000)


def test_correct_naive_utc_end_times_restores_the_shifted_end_once():
    violations: list[str] = []
    crash = _TF3_CRASH
    winter = "6e079f8c37204522bd9185267648d457"  # shifted, after the 2026-10-25 DST change
    tagged = "b2b8102968d143bcbf36ff0723e25498"  # shifted, already corrected
    fixed = "af9736c53a0a49c58bb6d87fccf09570"  # in the set, but no longer ends before it starts
    after_start = _TF4_AFTER_START
    runs = pl.DataFrame(
        {
            "run_id": [crash, winter, tagged, fixed, after_start, "not-listed"],
            "status": ["FINISHED"] * 6,
            "started": [
                datetime(2026, 10, 20, 23, 5, 51),
                datetime(2026, 10, 27, 9, 1, 57),
                datetime(2026, 9, 19, 12, 38, 8),
                datetime(2026, 9, 19, 17, 59, 47),
                datetime(2026, 10, 27, 7, 57, 0),
                datetime(2026, 10, 1, 7, 0, 0),
            ],
            "ended": [
                datetime(2026, 10, 20, 21, 5, 52),
                datetime(2026, 10, 27, 8, 25, 29),
                datetime(2026, 9, 19, 10, 38, 8),
                datetime(2026, 9, 19, 18, 0, 11),
                datetime(2026, 10, 27, 7, 59, 40),
                datetime(2026, 10, 1, 5, 0, 0),
            ],
        }
    )
    tags = pl.DataFrame(
        {"run_id": [tagged], "key": [db_migrate_transforms._END_TIME_SOURCE_KEY], "value": [db_migrate_transforms._NAIVE_UTC_END_SOURCE]}
    )
    whole_second = _stored([(after_start, "FINISHED", _ms(datetime(2026, 10, 27, 7, 59, 40)))])
    rows, provenance = db_migrate_transforms._correct_naive_utc_end_times(runs, tags, whole_second)
    got = {r["run_id"]: r["ended"] for r in rows.iter_rows(named=True)}

    with checked(violations, "closed_sets_and_gates"):
        want = {crash, winter, after_start}
        if set(got) != want:
            violations.append(
                "closed_sets_and_gates: only listed runs whose shift is still visible and that carry no "
                f"provenance tag, expected {sorted(want)}, got {sorted(got)}"
            )
    with checked(violations, "end_time_only_no_status"):
        if rows.columns != ["run_id", "ended"]:
            violations.append(
                f"end_time_only_no_status: status belongs to runs:restore_relabelled_failed_status, got columns {rows.columns}"
            )
    with checked(violations, "summer_time_end_plus_two_hours"):
        want_end = datetime(2026, 10, 20, 23, 5, 52)
        if got.get(crash) != want_end:
            violations.append(f"summer_time_end_plus_two_hours: expected {want_end}, got {got.get(crash)}")
    with checked(violations, "winter_time_end_plus_one_hour"):
        want_end = datetime(2026, 10, 27, 9, 25, 29)
        if got.get(winter) != want_end:
            violations.append(f"winter_time_end_plus_one_hour: expected {want_end}, got {got.get(winter)}")
    with checked(violations, "after_start_end_plus_one_hour"):
        want_end = datetime(2026, 10, 27, 8, 59, 40)
        if got.get(after_start) != want_end:
            violations.append(f"after_start_end_plus_one_hour: expected {want_end}, got {got.get(after_start)}")
    with checked(violations, "after_start_millisecond_end_is_not_the_migrator"):
        ms_end = _stored([(after_start, "FINISHED", _ms(datetime(2026, 10, 27, 7, 59, 40)) + 237)])
        again, _ = db_migrate_transforms._correct_naive_utc_end_times(runs, tags, ms_end)
        if after_start in again["run_id"].to_list():
            violations.append("after_start_millisecond_end_is_not_the_migrator: a millisecond end was written by MLflow, not shifted")
    with checked(violations, "one_provenance_tag_per_corrected_run"):
        want_tags = sorted((r, db_migrate_transforms._END_TIME_SOURCE_KEY, db_migrate_transforms._NAIVE_UTC_END_SOURCE) for r in (crash, winter, after_start))
        if sorted(provenance.rows()) != want_tags:
            violations.append(f"one_provenance_tag_per_corrected_run: expected {want_tags}, got {sorted(provenance.rows())}")
    with checked(violations, "key_is_the_provenance_convention"):
        if db_migrate_transforms._END_TIME_SOURCE_KEY != "end_time" + db_migrate_transforms._PROVENANCE_SUFFIX:
            violations.append(f"key_is_the_provenance_convention: got {db_migrate_transforms._END_TIME_SOURCE_KEY!r}")
    with checked(violations, "crash_parents_have_their_end_corrected"):
        stray = (
            set(db_migrate_transforms._RELABELLED_FAILED_PARENTS)
            - db_migrate_transforms._NAIVE_UTC_SHIFTED_PARENTS
            - db_migrate_transforms._NAIVE_UTC_SHIFTED_AFTER_START
        )
        if stray:
            violations.append(f"crash_parents_have_their_end_corrected: {sorted(stray)} would keep a shifted end")

    if violations:
        raise AssertionError(
            f"Validation def _correct_naive_utc_end_times failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_restore_relabelled_failed_status_gates_on_set_status_fingerprint_and_tag():
    violations: list[str] = []
    end = _ms(datetime(2026, 10, 20, 21, 5, 52))
    in_set = list(db_migrate_transforms._RELABELLED_FAILED_PARENTS)
    tagged, ms_end, failed_now = in_set[1], in_set[2], in_set[3]
    stored = _stored(
        [
            (_TF3_CRASH, "FINISHED", end),
            (tagged, "FINISHED", end),
            (ms_end, "FINISHED", end + 412),
            (failed_now, "FAILED", end),
            ("outside-the-set", "FINISHED", end),
        ]
    )
    tags = pl.DataFrame(
        {"run_id": [tagged], "key": [db_migrate_transforms._STATUS_SOURCE_KEY], "value": ["correction:earlier"]}
    )
    rows, provenance = db_migrate_transforms._restore_relabelled_failed_status(stored, tags)

    with checked(violations, "only_the_untagged_whole_second_finished_member"):
        if rows.rows() != [(_TF3_CRASH, "FAILED")]:
            violations.append(
                "only_the_untagged_whole_second_finished_member: a tagged run, a millisecond end, a status "
                f"already changed and a run outside the set yield nothing, got {rows.rows()}"
            )
    with checked(violations, "evidence_specific_provenance"):
        want = [(_TF3_CRASH, "status__source", db_migrate_transforms._RELABELLED_FAILED_PARENTS[_TF3_CRASH])]
        if provenance.rows() != want:
            violations.append(f"evidence_specific_provenance: expected {want}, got {provenance.rows()}")
    with checked(violations, "key_is_the_provenance_convention"):
        if db_migrate_transforms._STATUS_SOURCE_KEY != "status" + db_migrate_transforms._PROVENANCE_SUFFIX:
            violations.append(f"key_is_the_provenance_convention: got {db_migrate_transforms._STATUS_SOURCE_KEY!r}")
    with checked(violations, "evidence_is_a_traceback_correction"):
        bad = {r: v for r, v in db_migrate_transforms._RELABELLED_FAILED_PARENTS.items() if not v.startswith("correction:queue_log_traceback_")}
        if bad:
            violations.append(f"evidence_is_a_traceback_correction: {bad}")

    if violations:
        raise AssertionError(
            f"Validation def _restore_relabelled_failed_status failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_merge_run_corrections_gives_one_row_per_run():
    violations: list[str] = []
    stored_end = datetime(2026, 10, 27, 7, 59, 40)
    runs = pl.DataFrame(
        {
            "run_id": ["both", "end-only", "status-only", "untouched"],
            "status": ["FINISHED"] * 4,
            "ended": [stored_end] * 4,
        }
    )
    new_end = datetime(2026, 10, 27, 8, 59, 40)
    end_rows = pl.DataFrame({"run_id": ["both", "end-only"], "ended": [new_end, new_end]})
    status_rows = pl.DataFrame({"run_id": ["both", "status-only"], "status": ["FAILED", "FAILED"]})
    got = {
        r["run_id"]: (r["status"], r["ended"])
        for r in db_migrate_transforms._merge_run_corrections(runs, end_rows, status_rows).iter_rows(named=True)
    }
    want = {
        "both": ("FAILED", new_end),
        "end-only": ("FINISHED", new_end),
        "status-only": ("FAILED", stored_end),
    }
    for run_id, expected in want.items():
        with checked(violations, run_id):
            if got.get(run_id) != expected:
                violations.append(f"{run_id}: expected {expected}, got {got.get(run_id)}")
    with checked(violations, "untouched_run_absent"):
        if "untouched" in got:
            violations.append("untouched_run_absent: a run neither step corrects must not be written")

    if violations:
        raise AssertionError(
            f"Validation def _merge_run_corrections failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_update_finished_parents_closes_a_headless_childless_tfidf_parent_as_killed():
    violations: list[str] = []
    old = db_migrate_transforms._NOW_NAIVE - db_migrate_transforms._LIVE_PARENT_WINDOW - timedelta(days=1)
    parents = ["killed", "scored", "with-child", "transformer", "untagged"]
    runs = pl.DataFrame(
        {
            "run_id": [*parents, "child"],
            "parent_id": [None] * 5 + ["with-child"],
            "run_type": ["parent"] * 5 + ["child"],
            "status": ["RUNNING"] * 5 + ["FINISHED"],
            "started": [old] * 6,
            "ended": [None] * 5 + [old],
        },
        schema_overrides={"parent_id": pl.String, "started": pl.Datetime, "ended": pl.Datetime},
    )
    tag_rows = [
        ("killed", "stage", "tf3"), ("killed", "head", "priority"),
        ("scored", "stage", "tf3"), ("scored", "head", "type"),
        ("with-child", "stage", "tf1"), ("with-child", "head", "queue"),
        ("transformer", "stage", "sh3"), ("transformer", "head", "type"),
    ]  # fmt: skip
    tags = pl.DataFrame(tag_rows, schema=["run_id", "key", "value"], orient="row")
    metrics = pl.DataFrame(
        {
            "run_id": ["scored", "killed"],
            # The killed parent logged a per-language score only, never its head score.
            "key": [metric_key("f1", "type"), metric_key("f1", "priority", "de")],
            "value": [0.7, 0.6],
        }
    )
    finished = _update_finished_parents(runs, tags, metrics)
    got = dict(finished.select("run_id", "status").rows())

    with checked(violations, "statuses"):
        want = {"killed": "KILLED", "scored": "FINISHED", "with-child": "FINISHED", "transformer": "FINISHED", "untagged": "FINISHED"}
        if got != want:
            violations.append(f"statuses: only the tf1-tf3 parent with neither head score nor child is KILLED, expected {want}, got {got}")
    with checked(violations, "killed_gets_status_provenance"):
        prov = db_migrate_transforms._killed_status_provenance(finished).rows()
        want_prov = [("killed", "status__source", db_migrate_transforms._KILLED_PARENT_SOURCE)]
        if prov != want_prov:
            violations.append(f"killed_gets_status_provenance: expected {want_prov}, got {prov}")
    with checked(violations, "head_score_key_is_the_cross_pass_key"):
        key = pl.DataFrame({"head": ["type"]}).select(db_migrate_transforms._head_score_key())[0, 0]
        if key != metric_key("f1", "type"):
            violations.append(f"head_score_key_is_the_cross_pass_key: {key!r} != metric_key('f1', 'type')")

    if violations:
        raise AssertionError(
            f"Validation def _update_finished_parents (KILLED) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_update_stale_children_smoke():
    violations: list[str] = []
    out = _update_stale_children(_tiny_runs_df())
    with checked(violations, "update_stale_children_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("update_stale_children_return_dataframe: _update_stale_children must return a DataFrame")
    with checked(violations, "output_keep_run_id_status_ended_schema"):
        if not ({"run_id", "status", "ended"} <= set(out.columns)):
            violations.append("output_keep_run_id_status_ended_schema: output must keep the run_id/status/ended schema")

    if violations:
        raise AssertionError(
            f"Validation def update_stale_children_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_update_finished_parents_smoke():
    violations: list[str] = []
    out = _update_finished_parents(_tiny_runs_df(), _tiny_tags_df(), _no_metrics())
    with checked(violations, "update_finished_parents_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("update_finished_parents_return_dataframe: _update_finished_parents must return a DataFrame")
    with checked(violations, "output_keep_run_id_status_ended_schema"):
        if not ({"run_id", "status", "ended"} <= set(out.columns)):
            violations.append("output_keep_run_id_status_ended_schema: output must keep the run_id/status/ended schema")

    if violations:
        raise AssertionError(
            f"Validation def update_finished_parents_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_update_failed_runs_smoke():
    violations: list[str] = []
    out = _update_failed_runs(_tiny_runs_df())
    with checked(violations, "update_failed_runs_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("update_failed_runs_return_dataframe: _update_failed_runs must return a DataFrame")
    # "trial_failed" (child-2) matches the _failed suffix and isn't deleted yet
    with checked(violations, "exactly_one_run_matches_failed_name"):
        if not (len(out) == 1):
            violations.append("exactly_one_run_matches_failed_name: exactly one run matches the _failed name suffix in this fixture")
    with checked(violations, "matched_run_one_named_trial_failed"):
        if not (out["run_id"].to_list() == ["child-2"]):
            violations.append("matched_run_one_named_trial_failed: the matched run must be the one named 'trial_failed'")

    if violations:
        raise AssertionError(
            f"Validation def update_failed_runs_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_rename_metrics_smoke():
    violations: list[str] = []
    out = _rename_metrics(_tiny_runs_df(), _tiny_tags_df(), _tiny_metrics_df())
    with checked(violations, "rename_metrics_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("rename_metrics_return_dataframe: _rename_metrics must return a DataFrame")
    with checked(violations, "output_keep_run_id_key_value_schema"):
        if not ({"run_id", "key", "value"} <= set(out.columns)):
            violations.append("output_keep_run_id_key_value_schema: output must keep the run_id/key/value schema")
    # f1_mean on a non-parent run must be renamed to the canonical schema
    # (metric__head__lang__m - "global_all" as one segment was a bug)
    with checked(violations, "f1_mean_renamed_4_segment_canonical"):
        if not ("f1__global__all__m" in out["key"].to_list()):
            violations.append("f1_mean_renamed_4_segment_canonical: f1_mean must be renamed to the 4-segment canonical metric__head__lang__m key")

    if violations:
        raise AssertionError(
            f"Validation def rename_metrics_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_drop_metrics_smoke():
    violations: list[str] = []
    out = _drop_metrics(_tiny_runs_df(), _tiny_tags_df(), _tiny_metrics_df())
    with checked(violations, "drop_metrics_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("drop_metrics_return_dataframe: _drop_metrics must return a DataFrame")
    with checked(violations, "output_keep_run_id_key_schema"):
        if not ({"run_id", "key"} <= set(out.columns)):
            violations.append("output_keep_run_id_key_schema: output must keep the run_id/key schema")

    if violations:
        raise AssertionError(
            f"Validation def drop_metrics_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_rename_child_runs_smoke():
    violations: list[str] = []
    out = _rename_child_runs(_tiny_runs_df(), _tiny_tags_df())
    with checked(violations, "rename_child_runs_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("rename_child_runs_return_dataframe: _rename_child_runs must return a DataFrame")
    with checked(violations, "output_keep_run_id_name_schema"):
        if not ({"run_id", "name"} <= set(out.columns)):
            violations.append("output_keep_run_id_name_schema: output must keep the run_id/name schema")

    if violations:
        raise AssertionError(
            f"Validation def rename_child_runs_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _parent_shaped_run_ids and the two functions that depend on it: a real
#    regression found via a live schema-conformance audit (2026-08-24) - both
#    used to scope to run_type=="parent" only, leaving n_iter/n_splits/
#    val_prc unrenamed and undropped forever on active "unexpected_parent"
#    orphans (parent-shaped runs that never matched _get_parent_runs'
#    active-experiment scoping, but still carry parent-level bookkeeping) ──


def _runs_with_unexpected_parent_orphan() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "run_id": ["p1", "orphan-parent-1"],
            "parent_id": [None, None],
            "run_type": ["parent", "orphan"],
            "reason": [None, "unexpected_parent"],
            "lc": ["active", "active"],
        }
    )


def test_parent_shaped_run_ids_excludes_grandchild_and_missing_parent_orphans():
    """Only 'unexpected_parent' orphans are parent-shaped: a 'grandchild' or
    'missing_parent' orphan is a leaf trial and must not be treated as one."""
    runs = pl.DataFrame(
        {
            "run_id": ["p1", "o-grandchild", "o-missing-parent", "o-unexpected"],
            "parent_id": [None, "c1", "c2", None],
            "run_type": ["parent", "orphan", "orphan", "orphan"],
            "reason": [None, "grandchild", "missing_parent", "unexpected_parent"],
            "lc": ["active"] * 4,
        }
    )
    out = _parent_shaped_run_ids(runs)
    assert set(out["run_id"].to_list()) == {"p1", "o-unexpected"}, (
        "grandchildren and missing-parent orphans must be excluded, got "
        f"{sorted(out['run_id'].to_list())}"
    )


def test_rename_parent_params():
    """Pins _rename_parent_params across two independent scenarios: the basic
    smoke shape, and an 'unexpected_parent' orphan's n_iter renaming the same
    as a true parent's."""
    violations: list[str] = []

    with checked(violations, "smoke"):
        out = _rename_parent_params(_tiny_runs_df(), _tiny_params_df())
        if not isinstance(out, pl.DataFrame):
            violations.append(f"smoke: must return a DataFrame, got {type(out).__name__}")
        if not {"run_id", "key", "value"} <= set(out.columns):
            violations.append(f"smoke: output must keep the run_id/key/value schema, got {out.columns!r}")

    with checked(violations, "covers_unexpected_parent_orphans"):
        runs = _runs_with_unexpected_parent_orphan()
        params = pl.DataFrame({"run_id": ["orphan-parent-1"], "key": ["n_iter"], "value": ["50"]})
        out = _rename_parent_params(runs, params)
        got = out.filter(pl.col("run_id") == "orphan-parent-1")["key"].to_list()
        if got != ["n_trials"]:
            violations.append(f"covers_unexpected_parent_orphans: an unexpected_parent orphan's n_iter must be renamed to n_trials, same as a true parent's, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _rename_parent_params failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_rewrite_stage_tags_preserves_voting_arch():
    """evaluation/voting.py stamps arch="voting" on an ensemble run AFTER create_corpus_run
    stamped the stage's own arch. _rewrite_stage_tags recomputes arch from the stage tag for
    every run, so without the carve-out a migration silently demoted every ensemble to a
    component's arch (no voting run exists in production yet; found by reading the step)."""
    violations: list[str] = []
    tags = pl.DataFrame(
        [
            ("v", "stage", "sh3"),
            ("v", "model_family", "voting"),
            ("v", "arch", "voting"),
            ("x", "stage", "sh3"),
            ("x", "model_family", "xlmr"),
            ("t", "stage", "tf3"),
            ("t", "model_family", "tfidf"),
            ("t", "arch", "shared"),  # stale arch on a tfidf run must still be recomputed
        ],
        schema=["run_id", "key", "value"],
        orient="row",
    )
    out = _rewrite_stage_tags(tags)
    arch = {r["run_id"]: r["value"] for r in out.filter(pl.col("key") == "arch").iter_rows(named=True)}
    expected = {"v": "voting", "x": arch_of_stage("sh3"), "t": arch_of_stage("tf3")}
    with checked(violations, "voting_arch_survives_and_others_are_recomputed"):
        if arch != expected:
            violations.append(
                f"voting_arch_survives_and_others_are_recomputed: expected {expected!r}, got {arch!r}"
            )
    with checked(violations, "no_duplicate_arch_rows"):
        n = len(out.filter(pl.col("key") == "arch"))
        if n != 3:
            violations.append(f"no_duplicate_arch_rows: exactly one arch row per run, got {n}")
    if violations:
        raise AssertionError(
            f"Validation def _rewrite_stage_tags(voting) failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_rewrite_stage_tags_preserves_tfidf_shared_arch():
    """The shared TF-IDF arm keeps the tf3/tf4 stage codes with arch=tfidf_shared, which the
    stage does not imply. Its experiment is out of scope, and this second guard keeps the arch
    should such a run ever sit in an in-scope experiment."""
    violations: list[str] = []
    tags = pl.DataFrame(
        [
            ("s3", "stage", "tf3"),
            ("s3", "model_family", "tfidf"),
            ("s3", "arch", ARCH_TFIDF_SHARED),
            ("s4", "stage", "tf4"),
            ("s4", "model_family", "tfidf"),
            ("s4", "arch", ARCH_TFIDF_SHARED),
            ("t", "stage", "tf4"),
            ("t", "model_family", "tfidf"),
            ("t", "arch", "tfidf"),
        ],
        schema=["run_id", "key", "value"],
        orient="row",
    )
    out = _rewrite_stage_tags(tags)
    arch = {r["run_id"]: r["value"] for r in out.filter(pl.col("key") == "arch").iter_rows(named=True)}
    expected = {"s3": ARCH_TFIDF_SHARED, "s4": ARCH_TFIDF_SHARED, "t": arch_of_stage("tf4")}
    with checked(violations, "tfidf_shared_arch_survives"):
        if arch != expected:
            violations.append(f"tfidf_shared_arch_survives: expected {expected!r}, got {arch!r}")
    with checked(violations, "no_duplicate_arch_rows"):
        n = len(out.filter(pl.col("key") == "arch"))
        if n != 3:
            violations.append(f"no_duplicate_arch_rows: exactly one arch row per run, got {n}")
    if violations:
        raise AssertionError(
            f"Validation def _rewrite_stage_tags(tfidf_shared) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_inject_does_not_delete_parent_seed(monkeypatch):
    """`seed` is a retired CHILD key (-> trial__seed) and a live PARENT key (_P_PARAMS: the sweep
    seed of every tf1/tf2 parent). _inject's step 9 used to delete it from every run: the 60
    tf1/tf2 parents started after the last migration would have lost it. Child-only deletion
    for keys parents still use; every managed run for the rest."""

    monkeypatch.setattr(db_migrate, "execute_batch", MagicMock())
    cur = MagicMock()
    _inject(cur, lifecycle=_empty_lifecycle(), **_inject_empty_kwargs())
    deletes = [
        (str(c.args[0]), c.args[1][0])
        for c in cur.execute.call_args_list
        if c.args and "DELETE FROM params" in str(c.args[0]) and c.args[1:] and isinstance(c.args[1], tuple)
        and isinstance(c.args[1][0], list)
    ]
    violations: list[str] = []
    with checked(violations, "parent_used_keys_are_not_in_the_unscoped_delete"):
        unscoped = [keys for sql, keys in deletes if "mlflow.parentRunId" not in sql]
        scoped = [keys for sql, keys in deletes if "mlflow.parentRunId" in sql]
        if not unscoped or "seed" in unscoped[-1]:
            violations.append(f"parent_used_keys_are_not_in_the_unscoped_delete: 'seed' must not be in the unscoped delete, got {unscoped!r}")
        if not scoped or "seed" not in scoped[-1]:
            violations.append(f"parent_used_keys_are_not_in_the_unscoped_delete: 'seed' must be deleted from children only, got {scoped!r}")
    if violations:
        raise AssertionError(
            f"Validation def _inject(step 9) failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_non_hpo_experiments_are_out_of_migrator_scope():
    """agent_eval holds stage-less KPI runs; _get_experiments needs a live DB, so pin the
    constant it filters on instead (see _NON_HPO_EXPERIMENTS' comment for the incident)."""
    violations: list[str] = []
    with checked(violations, "agent_eval_runs_carry_no_arch_stage"):
        if not (AGENT_EVAL_EXPERIMENT in _NON_HPO_EXPERIMENTS):
            violations.append("agent_eval_runs_carry_no_arch_stage: agent_eval runs carry no arch/stage/corpus tags; in scope they would be soft-deleted by "
                "_find_runs_missing_arch and mangled by the parent/child renamers")
    # Compared against the benchmark's own constant, so renaming the experiment in one
    # place and not the other fails here rather than at the next migration.
    with checked(violations, "system_one_benchmark_runs_experiment"):
        if not (MLFLOW_EXPERIMENT in _NON_HPO_EXPERIMENTS):
            violations.append(f"system_one_benchmark_runs_experiment: System One benchmark runs (experiment {MLFLOW_EXPERIMENT!r}) carry no stage and an "
                "arch outside mlflow_naming.ARCHITECTURES; in scope the migrator would soft-delete them")
    with checked(violations, "tfidf_shared_arm_experiment"):
        if not (TFIDF_SHARED_EXPERIMENT in _NON_HPO_EXPERIMENTS):
            violations.append(f"tfidf_shared_arm_experiment: {TFIDF_SHARED_EXPERIMENT!r} holds tf3/tf4 runs with "
                "arch=tfidf_shared and stage-less raw-test runs; in scope the arch recompute would rewrite them")
    with checked(violations, "compute_cost_experiment"):
        if COMPUTE_COST_EXPERIMENT not in _NON_HPO_EXPERIMENTS:
            violations.append(f"compute_cost_experiment: {COMPUTE_COST_EXPERIMENT!r} holds stage-less benchmark "
                "runs (cells, sessions, notes); in scope the arch check would soft-delete them")

    if violations:
        raise AssertionError(
            f"Validation def non_hpo_experiments_are_out_of_migrator_scope failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_every_raw_inject_statement_is_scoped_to_managed_runs(monkeypatch):
    """A DELETE or UPDATE that _inject sends without fetched run ids must carry the managed-runs scope:
    unscoped, step 9 deleted `batch_size` from the compute_cost cells (6 and 18 Nov). Keyed statements
    go through execute_batch; any raw one a new step adds is checked here."""
    monkeypatch.setattr(db_migrate, "execute_batch", MagicMock())
    cur = MagicMock()
    _inject(cur, lifecycle=_empty_lifecycle(), **_inject_empty_kwargs())
    raw = [c for c in cur.execute.call_args_list
           if c.args and str(c.args[0]).lstrip().split(" ", 1)[0].upper() in {"DELETE", "UPDATE"}]
    unscoped = [str(c.args[0]) for c in raw if not str(c.args[0]).endswith(db_migrate._MANAGED_RUNS_SQL)
                or c.args[1][-1] != sorted(_NON_HPO_EXPERIMENTS)]
    if not raw or unscoped:
        raise AssertionError(f"every raw DELETE/UPDATE in _inject must use _exec_managed: {len(raw)} raw, "
                             f"unscoped {unscoped!r}")


def test_orphan_fetch_excludes_non_hpo_experiments():
    """Every UNION ALL branch of _get_orphaned_runs must skip _NON_HPO_EXPERIMENTS, as
    _get_experiments does. Without it, the "unexpected_parent" branch pulled the agent_eval
    KPI parents back into scope and _find_runs_missing_arch soft-deleted them (2026-10-17).
    The SQL needs a live DB, so pair each %s placeholder with its bound parameter instead."""
    violations: list[str] = []

    cur = MagicMock()
    cur.fetchall.return_value = []
    db_migrate._get_orphaned_runs(cur, [SimpleNamespace(id="parent-1")], [SimpleNamespace(id="child-1")])
    sql, params = cur.execute.call_args.args

    chunks = sql.split("%s")
    with checked(violations, "placeholder_count_match_bound_parameters"):
        if not (len(chunks) - 1 == len(params)):
            violations.append("placeholder_count_match_bound_parameters: placeholder count must match the bound parameters")
    branches = sql.count("UNION ALL") + 1
    excluded = [p for chunk, p in zip(chunks, params) if re.search(r"e\.name\s*<>\s*ALL\($", chunk)]
    with checked(violations, "each"):
        if not (len(excluded) == branches == 3):
            violations.append(f"each: each of the {branches} orphan branches needs its own experiment exclusion, found {len(excluded)}")
    with checked(violations, "all_list_p_sorted_non_hpo_experiments_fo"):
        if not (all(list(p) == sorted(_NON_HPO_EXPERIMENTS) for p in excluded)):
            violations.append("all_list_p_sorted_non_hpo_experiments_fo: " + str(excluded))

    if violations:
        raise AssertionError(
            f"Validation def orphan_fetch_excludes_non_hpo_experiments failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_enforce_required_tags_smoke():
    violations: list[str] = []
    out = _enforce_required_tags(_tiny_runs_df(), _tiny_tags_df())
    with checked(violations, "enforce_required_tags_return_dataframe"):
        if not (isinstance(out, pl.DataFrame)):
            violations.append("enforce_required_tags_return_dataframe: _enforce_required_tags must return a DataFrame")
    with checked(violations, "output_keep_run_id_missing_tags_schema"):
        if not ({"run_id", "missing_tags"} <= set(out.columns)):
            violations.append("output_keep_run_id_missing_tags_schema: output must keep the run_id/missing_tags schema")

    if violations:
        raise AssertionError(
            f"Validation def enforce_required_tags_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_transform_functions_never_exceed_input_row_count_where_filter_only():
    # _update_ended_parents / _update_stale_children / _update_finished_parents /
    # _update_failed_runs are pure filters -- output can never exceed input rows.
    runs = _tiny_runs_df()
    violations: list[str] = []
    for fn in (
        _update_ended_parents,
        _update_stale_children,
        lambda r: _update_finished_parents(r, _tiny_tags_df(), _no_metrics()),
        _update_failed_runs,
    ):
        with checked(violations, fn.__name__):
            n_out = len(fn(runs))
            if n_out > len(runs):
                violations.append(
                    f"{fn.__name__}: a pure filter must never grow the row count, got {n_out} from {len(runs)}"
                )

    if violations:
        raise AssertionError(
            f"Validation def db_migrate filter transforms failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_transform_functions_handle_empty_dataframes_without_raising():
    # Note: _rename_metrics/_drop_metrics are deliberately NOT included here --
    # both pivot the tags table on ("head","corpus","model_family"), and pivoting
    # a genuinely empty (0-row) tags DataFrame can't manufacture those columns at
    # all (not just leave them null), so they raise ColumnNotFoundError on a
    # fully-empty tags table. That's expected Polars pivot behaviour, not a gap
    # worth guarding against here -- in production the tags table is never
    # actually empty when there's metrics data to rename/drop.
    empty_runs = _tiny_runs_df().clear()
    empty_tags = _tiny_tags_df().clear()

    violations: list[str] = []
    cases = [
        ("_update_ended_parents", lambda: _update_ended_parents(empty_runs)),
        ("_update_stale_children", lambda: _update_stale_children(empty_runs)),
        ("_update_finished_parents", lambda: _update_finished_parents(empty_runs, empty_tags, _no_metrics())),
        ("_update_failed_runs", lambda: _update_failed_runs(empty_runs)),
        ("_backfill_missing_lang", lambda: _backfill_missing_lang(empty_runs, empty_tags)),
    ]
    for name, call in cases:
        with checked(violations, name):
            n_out = len(call())
            if n_out != 0:
                violations.append(f"{name}: empty input must give empty output without raising, got {n_out} rows")

    if violations:
        raise AssertionError(
            f"Validation def db_migrate transforms (empty input) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── metric-handling fixes (dump-verified gaps) ────────────────────────────────


def _child_fixture(metric_keys: list[str], corpus: str = "multi_lang"):
    """One child run with head/corpus/model_family tags and the given metric keys."""
    runs = pl.DataFrame(
        {
            "run_id": ["parent-1", "child-1"],
            "parent_id": [None, "parent-1"],
            "run_type": ["parent", "child"],
            "reason": [None, None],
            "status": ["RUNNING", "FINISHED"],
            "ended": [None, _NOW],
            "started": [_NOW - timedelta(hours=1)] * 2,
            "lc": ["active", "active"],
            "name": ["hpo_old", "trial__000"],
            "corpus": [corpus, corpus],
        }
    )
    tags = pl.DataFrame(
        {
            "run_id": ["child-1", "child-1", "child-1", "child-1", "parent-1"],
            "key": ["head", "corpus", "model_family", "stage", "model_name"],
            "value": ["priority", corpus, "tfidf", "s1", "svm"],
        }
    )
    metrics = pl.DataFrame(
        {
            "run_id": ["child-1"] * len(metric_keys),
            "key": metric_keys,
            "value": [0.5] * len(metric_keys),
        }
    )
    return runs, tags, metrics


def test_rename_metrics_and_drop_metrics_dump_verified_gaps():
    """Pins the _rename_metrics/_drop_metrics rename+drop pair across five
    dump-verified gaps: an integer-encoded lang key renamed through
    _INT_LANG_MAP (and its original dropped), a PAT6-renamed key's original
    dropped, a mis-shaped 3-segment key re-renamed to canonical 4-segment form
    (and the mis-shaped original dropped), an already-canonical key never
    re-emitted as a duplicate rename, and parent-scope drop preserving
    current/migrated keys while dropping only known-legacy summaries."""
    violations: list[str] = []

    with checked(violations, "rename_metrics_digit_lang_mapped_through_vocab"):
        # f1_lang0_priority (integer-encoded lang) must be renamed using
        # _INT_LANG_MAP -- previously it matched no pattern and survived forever.
        runs, tags, metrics = _child_fixture(["f1_lang0_priority"])
        out = _rename_metrics(runs, tags, metrics)
        expected_lang = db_migrate_transforms._int_lang_map().get("multi_lang:0", "multi_lang:0")
        got = out["key"].to_list()
        if got != [f"f1__priority__{expected_lang}__m"]:
            violations.append(f"rename_metrics_digit_lang_mapped_through_vocab: an integer-encoded lang metric key must be renamed through _INT_LANG_MAP, got {got!r}")

    with checked(violations, "drop_metrics_includes_digit_lang_original"):
        runs, tags, metrics = _child_fixture(["f1_lang0_priority"])
        dropped = _drop_metrics(runs, tags, metrics)
        if ("child-1", "f1_lang0_priority") not in list(dropped.iter_rows()):
            violations.append("drop_metrics_includes_digit_lang_original: the original integer-encoded lang key must be marked for deletion after renaming")

    with checked(violations, "drop_metrics_includes_pat6_original"):
        # lang_en_macro_f1 is renamed (PAT6) -- its original must be dropped, or
        # old and new keys coexist.
        runs, tags, metrics = _child_fixture(["lang_en_macro_f1"])
        dropped = _drop_metrics(runs, tags, metrics)
        if ("child-1", "lang_en_macro_f1") not in list(dropped.iter_rows()):
            violations.append("drop_metrics_includes_pat6_original: a PAT6-renamed key's original must be marked for deletion, or old/new keys coexist")

    with checked(violations, "rename_metrics_fixes_global_all_segment"):
        # f1__global_all__m (mis-shaped output of an earlier migration run) is
        # re-renamed to the canonical 4-segment f1__global__all__m and dropped.
        runs, tags, metrics = _child_fixture(["f1__global_all__m"])
        out = _rename_metrics(runs, tags, metrics)
        got = out["key"].to_list()
        if got != ["f1__global__all__m"]:
            violations.append(f"rename_metrics_fixes_global_all_segment: a mis-shaped 3-segment key must be re-renamed to the canonical 4-segment form, got {got!r}")
        dropped = _drop_metrics(runs, tags, metrics)
        if ("child-1", "f1__global_all__m") not in list(dropped.iter_rows()):
            violations.append("rename_metrics_fixes_global_all_segment: the mis-shaped original key must be marked for deletion after re-renaming")

    with checked(violations, "rename_metrics_does_not_reinsert_canonical_keys"):
        # Canonical keys hit the PAT7 identity branch; with the call-site dedup
        # (existing_metrics includes the source frame) they must NOT be re-emitted.
        runs, tags, metrics = _child_fixture(["f1__priority__all__m"])
        out = _rename_metrics(runs, tags, metrics, existing_metrics=metrics)
        if len(out) != 0:
            violations.append(f"rename_metrics_does_not_reinsert_canonical_keys: an already-canonical key must not be re-emitted as a duplicate rename, got {len(out)!r} rows")

    with checked(violations, "drop_metrics_parent_scope_preserves_converted_and_current_keys"):
        # Parent metrics that are current-pipeline output or previous-migration
        # output must survive; only known-legacy summaries are dropped.
        keep = ["dist__lang_en", "clipped_params", "dist__tfidf__max_df__lo", "dist__train"]
        drop = [
            "best_f1_mean",
            "final_best_f1_mean",
            "n_failed_trials",
            "p1_score_mean",
            "candidate_f1_macro",
        ]
        runs, tags, _ = _child_fixture(["f1_mean"])
        metrics = pl.DataFrame(
            {
                "run_id": ["parent-1"] * (len(keep) + len(drop)),
                "key": keep + drop,
                "value": [1.0] * (len(keep) + len(drop)),
            }
        )
        dropped_keys = set(_drop_metrics(runs, tags, metrics)["key"].to_list())
        if dropped_keys != set(drop):
            violations.append(f"drop_metrics_parent_scope_preserves_converted_and_current_keys: only known-legacy parent summary keys must be dropped, not current/migrated ones, got {dropped_keys!r}")

    if violations:
        raise AssertionError(
            f"Validation def _rename_metrics/_drop_metrics failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── loss-curve backfill ───────────────────────────────────────────────────────


# ── _inject: latest_metrics stays in sync ─────────────────────────────────────


def _empty(schema: dict) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


_KV = {"run_id": pl.String, "key": pl.String, "value": pl.String}
_M = {"run_id": pl.String, "key": pl.String, "value": pl.Float64}
_STATUS = {"run_id": pl.String, "status": pl.String, "ended": pl.Datetime("us", "UTC")}


def _empty_lifecycle() -> _RunLifecycleUpdates:
    return _RunLifecycleUpdates(
        ended=_empty(_STATUS),
        stale=_empty(_STATUS),
        finished=_empty(_STATUS),
        failed=_empty({"run_id": pl.String, "lc": pl.String}),
    )


def _empty_metrics(**frames: pl.DataFrame) -> _MetricsDelta:
    """A _MetricsDelta with every frame empty except the ones given."""
    return _MetricsDelta(
        renamed=frames.get("renamed", _empty(_M)),
        to_drop=frames.get("to_drop", _empty({"run_id": pl.String, "key": pl.String})),
        backfill=frames.get("backfill", _empty({**_M, "step": pl.Int64})),
    )


def _inject_empty_kwargs(**overrides) -> dict:
    """Every _inject argument after `lifecycle`, empty except `overrides`, for a test that
    checks one write."""
    return {
        "name_updates": _empty({"run_id": pl.String, "name": pl.String}),
        "metrics": _empty_metrics(),
        "params_child": _empty(_KV),
        "params_parent": _empty(_KV),
        "tags": _empty(_KV),
        "db_tags": _empty(_KV),
        "childless_parents": _empty({"run_id": pl.String}),
        "params_value_changes": _empty(_KV),
        "params_to_drop": _empty({"run_id": pl.String, "key": pl.String}),
        **overrides,
    }


def test_inject(monkeypatch):
    """Pins _inject across two independent scenarios: metric writes (rename/
    drop/backfill) are mirrored into latest_metrics, and params_to_drop's
    DELETE runs before the params INSERT in the same transaction (part of
    the atomic backfill design -- otherwise the
    insert silently no-ops against ON CONFLICT DO NOTHING while the stale row
    is still present)."""

    violations: list[str] = []

    with checked(violations, "mirrors_metric_writes_into_latest_metrics"):
        # _exec_many routes through module-level execute_batch (psycopg2.extras)
        # rather than cur.executemany directly - mock that call point instead.
        batched = MagicMock()
        monkeypatch.setattr(db_migrate, "execute_batch", batched)

        renamed = pl.DataFrame({"run_id": ["c1"], "key": ["f1__priority__all__m"], "value": [0.5]})
        to_drop = pl.DataFrame({"run_id": ["c1"], "key": ["f1_priority"]})
        backfill = pl.DataFrame(
            {"run_id": ["c1", "c1"], "key": ["loss__val_loss"] * 2, "value": [2.0, 1.5], "step": [1, 2]}
        )
        _inject(
            MagicMock(),
            lifecycle=_empty_lifecycle(),
            **_inject_empty_kwargs(
                metrics=_empty_metrics(renamed=renamed, to_drop=to_drop, backfill=backfill)
            ),
        )

        sql_rows: dict[str, list] = {}
        for call_args in batched.call_args_list:
            sql = call_args.args[1]
            sql_rows.setdefault(sql, []).extend(list(call_args.args[2]))

        # metrics and latest_metrics both receive the renamed row
        if not any("INSERT INTO metrics" in s for s in sql_rows):
            violations.append("mirrors_metric_writes_into_latest_metrics: _inject must issue an INSERT INTO metrics")
        if not any("INSERT INTO latest_metrics" in s for s in sql_rows):
            violations.append("mirrors_metric_writes_into_latest_metrics: _inject must mirror metric writes into latest_metrics")
        latest_ins = [
            r for s, rows in sql_rows.items() if "INSERT INTO latest_metrics" in s for r in rows
        ]
        if ("c1", "f1__priority__all__m", 0.5) not in latest_ins:
            violations.append(f"mirrors_metric_writes_into_latest_metrics: a renamed metric must be mirrored into latest_metrics, got {latest_ins!r}")
        # backfill: latest_metrics gets only the highest-step row
        if ("c1", "loss__val_loss", 1.5, 2) not in latest_ins:
            violations.append(f"mirrors_metric_writes_into_latest_metrics: latest_metrics must keep only the highest-step row per backfilled metric, got {latest_ins!r}")
        if ("c1", "loss__val_loss", 2.0, 1) in latest_ins:
            violations.append(f"mirrors_metric_writes_into_latest_metrics: a lower-step backfilled row must not appear in latest_metrics, got {latest_ins!r}")
        # deletes mirrored
        del_latest = [
            r for s, rows in sql_rows.items() if "DELETE FROM latest_metrics" in s for r in rows
        ]
        if ("c1", "f1_priority") not in del_latest:
            violations.append(f"mirrors_metric_writes_into_latest_metrics: a dropped metric key must also be deleted from latest_metrics, got {del_latest!r}")

    with checked(violations, "deletes_params_to_drop_before_inserting_params"):
        batched = MagicMock()
        monkeypatch.setattr(db_migrate, "execute_batch", batched)

        _inject(
            MagicMock(),
            lifecycle=_empty_lifecycle(),
            **_inject_empty_kwargs(
                params_parent=pl.DataFrame({"run_id": ["p1"], "key": ["sample_abs"], "value": ["120"]}),
                params_to_drop=pl.DataFrame({"run_id": ["p1"], "key": ["sample_abs"]}),
            ),
        )

        all_calls = batched.call_args_list
        delete_idx = next(
            i for i, c in enumerate(all_calls) if c.args[1].startswith("DELETE FROM params")
        )
        insert_idx = next(
            i for i, c in enumerate(all_calls) if c.args[1].startswith("INSERT INTO params")
        )
        if not delete_idx < insert_idx:
            violations.append(f"deletes_params_to_drop_before_inserting_params: params_to_drop's DELETE must run before the params INSERT in the same _inject transaction, got delete_idx={delete_idx!r} insert_idx={insert_idx!r}")

    if violations:
        raise AssertionError(
            f"Validation def _inject failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _assert_params_run_ids_exist: the diagnostic guard that pinpointed the
#    ForeignKeyViolation this session's duration-IQR fix (above) resolved ──


def test_assert_params_run_ids_exist():
    """Pins _assert_params_run_ids_exist across three independent scenarios: it
    passes silently when every referenced run_id exists, raises naming the FK
    constraint for a stray run_id, and surfaces the offending row's own
    provenance marker in the error (the diagnostic guard that pinpointed the
    ForeignKeyViolation the duration-IQR fix elsewhere in this file resolved)."""

    violations: list[str] = []

    with checked(violations, "passes_when_all_run_ids_present"):
        cur = MagicMock()
        cur.fetchall.return_value = [("run-1",), ("run-2",)]
        params_parent = pl.DataFrame({"run_id": ["run-1"], "key": ["sample_abs"], "value": ["2000"]})
        params_child = pl.DataFrame({"run_id": ["run-2"], "key": ["seed"], "value": ["7"]})
        _assert_params_run_ids_exist(cur, params_parent, params_child)  # must not raise

    with checked(violations, "raises_for_a_stray_run_id"):
        cur = MagicMock()
        cur.fetchall.return_value = [("run-1",)]
        params_parent = pl.DataFrame(
            {"run_id": ["run-1", "ghost-run"], "key": ["sample_abs", "sample_abs"], "value": ["2000", "6000"]}
        )
        params_child = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        try:
            _assert_params_run_ids_exist(cur, params_parent, params_child)
        except RuntimeError as exc:
            if "params_run_uuid_fkey" not in str(exc):
                violations.append(f"raises_for_a_stray_run_id: error must name params_run_uuid_fkey, got {exc!r}")
        else:
            violations.append("raises_for_a_stray_run_id: a stray run_id must raise RuntimeError, but no exception was raised")

    with checked(violations, "surfaces_provenance_marker_in_error"):
        cur = MagicMock()
        cur.fetchall.return_value = []
        params_parent = pl.DataFrame(
            {
                "run_id": ["ghost-run", "ghost-run"],
                "key": ["sample_abs", "sample_abs__source"],
                "value": ["6000", "backfill:tfidf_sample_prc_x_dist"],
            }
        )
        params_child = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        try:
            _assert_params_run_ids_exist(cur, params_parent, params_child)
        except RuntimeError as exc:
            if "backfill:tfidf_sample_prc_x_dist" not in str(exc):
                violations.append(f"surfaces_provenance_marker_in_error: error must surface the row's own provenance marker, got {exc!r}")
        else:
            violations.append("surfaces_provenance_marker_in_error: a stray run_id must raise RuntimeError, but no exception was raised")

    if violations:
        raise AssertionError(
            f"Validation def _assert_params_run_ids_exist failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── Head rename: queue → flattened, linux_bugs only ──────────────────────────
# From the TF-IDF sweep-tightening analysis. The corpus scoping is the
# whole point: multi_lang's "queue" is a DIFFERENT head (10-class label_encoded)
# from linux_bugs' 83-class one, so these tests assert the multi_lang side is
# untouched at least as hard as they assert the linux_bugs side is rewritten.


def _head_rename_runs_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "run_id": ["lb-child", "ml-child", "lb-eval"],
            "parent_id": ["p1", "p1", "p1"],
            "run_type": ["child"] * 3,
            "reason": [None] * 3,
            "status": ["FINISHED"] * 3,
            "ended": [_NOW] * 3,
            "started": [_NOW - timedelta(hours=1)] * 3,
            "lc": ["active"] * 3,
            "name": ["trial__000", "trial__000", "trial__eval"],
            "corpus": ["linux_bugs", "multi_lang", "linux_bugs"],
        }
    )


def _head_rename_tags_df() -> pl.DataFrame:
    """Tags as they stand after the 2026 head rename: linux_bugs' head tag already reads
    "flattened", while its canonical metric keys still embed "queue"."""
    rows = [
        ("lb-child", "corpus", "linux_bugs"),
        ("lb-child", "head", "flattened"),
        ("lb-child", "best_for_head", "flattened"),
        ("lb-child", "model_family", "tfidf"),
        ("lb-child", "model_name", "svm"),
        ("lb-child", "stage", "tf1"),
        ("ml-child", "corpus", "multi_lang"),
        ("ml-child", "head", "queue"),
        ("ml-child", "best_for_head", "queue"),
        ("ml-child", "model_family", "tfidf"),
        ("ml-child", "model_name", "svm"),
        ("ml-child", "stage", "tf1"),
        ("lb-eval", "corpus", "linux_bugs"),
        ("lb-eval", "head", "flattened"),
        ("lb-eval", "model_family", "tfidf"),
        ("lb-eval", "model_name", "svm"),
        ("lb-eval", "stage", "tf3"),
    ]
    return pl.DataFrame(
        {
            "run_id": [r[0] for r in rows],
            "key": [r[1] for r in rows],
            "value": [r[2] for r in rows],
        }
    )


def _head_rename_metrics_df() -> pl.DataFrame:
    rows = [
        ("lb-child", "f1__queue__all__m", 0.50),
        ("lb-child", "f1__queue__all__s", 0.01),
        ("ml-child", "f1__queue__all__m", 0.60),
        ("lb-eval", "f1__queue__all__m", 0.40),
        ("lb-eval", "test__f1__queue__all__m", 0.45),
        ("lb-eval", "test__pr_auc__queue__all__m", 0.55),
    ]
    return pl.DataFrame(
        {
            "run_id": [r[0] for r in rows],
            "key": [r[1] for r in rows],
            "value": [r[2] for r in rows],
        }
    )


def _dropped_pairs(tags: pl.DataFrame) -> set:
    return set(
        _drop_metrics(_head_rename_runs_df(), tags, _head_rename_metrics_df())
        .select("run_id", "key")
        .iter_rows()
    )


def test_rename_metrics_head_rename_chain():
    """Pins _rename_metrics across two independent scenarios once a head
    rename has already run: the head segment of canonical keys is rewritten
    too (canonical keys hit _M_PAT7's identity branch, so the head rename must
    be applied to the chain's output), and no rename branch resurrects a
    leaked test__* key under a new name."""
    violations: list[str] = []

    with checked(violations, "rewrites_the_head_segment_of_canonical_keys"):
        tags = _head_rename_tags_df()
        out = _rename_metrics(_head_rename_runs_df(), tags, _head_rename_metrics_df())
        lb = out.filter(pl.col("run_id") == "lb-child")
        got = set(lb["key"].to_list())
        if got != {"f1__flattened__all__m", "f1__flattened__all__s"}:
            violations.append(
                f"rewrites_the_head_segment_of_canonical_keys: canonical keys embed the head "
                f"name, so _M_PAT7's identity branch passes them through unchanged - the head "
                f"rename has to be applied to the chain's output, got {got!r}"
            )
        if not out.filter(pl.col("run_id") == "ml-child").is_empty():
            violations.append(
                "rewrites_the_head_segment_of_canonical_keys: multi_lang's key is unchanged, "
                "so the anti-join against the source must leave nothing to re-insert for it"
            )

    with checked(violations, "never_resurrects_leaked_test_metrics_under_a_new_name"):
        tags = _head_rename_tags_df()
        out = _rename_metrics(_head_rename_runs_df(), tags, _head_rename_metrics_df())
        leaked = [k for k in out["key"].to_list() if k.startswith("test__")]
        if leaked:
            violations.append(
                f"never_resurrects_leaked_test_metrics_under_a_new_name: no rename branch "
                f"matches test__* keys, which is what stops the head rewrite from re-inserting "
                f"a leaked tf3 test score under test__f1__flattened__all__m while _drop_metrics "
                f"deletes only the queue-named original, got {leaked!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _rename_metrics (head rename chain) failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_drop_metrics_head_rename_chain():
    """Pins _drop_metrics across three independent scenarios once a head
    rename has already run: the queue-named original is superseded and
    deleted only on the scoped corpus, tf3's leaked test__* metrics are purged
    (only tf4 may touch the test split), and evaluation
    stages' (tf4/sh4/uh4) legitimate test__* output is left alone."""
    violations: list[str] = []

    with checked(violations, "supersedes_renamed_head_keys_only_on_the_scoped_corpus"):
        dropped = _dropped_pairs(_head_rename_tags_df())
        if ("lb-child", "f1__queue__all__m") not in dropped:
            violations.append("supersedes_renamed_head_keys_only_on_the_scoped_corpus: the queue-named original is superseded by the flattened insert and must be deleted")
        if ("ml-child", "f1__queue__all__m") in dropped:
            violations.append("supersedes_renamed_head_keys_only_on_the_scoped_corpus: multi_lang's queue metric has no replacement insert - dropping it would destroy data")

    with checked(violations, "purges_leaked_tf3_test_metrics"):
        dropped = _dropped_pairs(_head_rename_tags_df())
        if ("lb-eval", "test__f1__queue__all__m") not in dropped:
            violations.append("purges_leaked_tf3_test_metrics: tf3's historical test-set metrics are a test-split leakage vector and must be purged")
        if ("lb-eval", "test__pr_auc__queue__all__m") not in dropped:
            violations.append("purges_leaked_tf3_test_metrics: every test__* key on a tf3 run is leaked, not just the f1 ones")

    with checked(violations, "leaves_test_metrics_on_evaluation_stages_alone"):
        tags = _head_rename_tags_df().with_columns(
            pl.when((pl.col("run_id") == "lb-eval") & (pl.col("key") == "stage"))
            .then(pl.lit("tf4"))
            .otherwise(pl.col("value"))
            .alias("value")
        )
        dropped = {key for _, key in _dropped_pairs(tags)}
        if "test__f1__queue__all__m" in dropped:
            violations.append("leaves_test_metrics_on_evaluation_stages_alone: tf4/sh4/uh4 are the evaluation stages - their test__* metrics are legitimate output, so the purge must be scoped to tf3")

    if violations:
        raise AssertionError(
            f"Validation def _drop_metrics (head rename chain) failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── byt5-small soft-delete, multi_lang hierarchical-param cleanup, and the
#    layer_aggregation/n_layers + local-precision backfills ──────────────────


def test_rename_child_params():
    """Pins _rename_child_params across two independent scenarios: the basic
    smoke shape, and a bogus multi_lang cascade_mode (soft/hard, which never
    had any effect on a flat corpus) coerced to independent."""
    violations: list[str] = []

    with checked(violations, "smoke"):
        out = _rename_child_params(_tiny_runs_df(), _tiny_tags_df(), _tiny_params_df())
        if not isinstance(out, pl.DataFrame):
            violations.append(f"smoke: must return a DataFrame, got {type(out).__name__}")
        if not {"run_id", "key", "value"} <= set(out.columns):
            violations.append(f"smoke: output must keep the run_id/key/value schema, got {out.columns!r}")

    with checked(violations, "coerces_bogus_multi_lang_cascade_mode"):
        runs = pl.DataFrame({"run_id": ["c1"], "run_type": ["child"]})
        tags = pl.DataFrame({"run_id": ["c1"], "key": ["corpus"], "value": ["multi_lang"]})
        params = pl.DataFrame({"run_id": ["c1"], "key": ["model__cascade_mode"], "value": ["soft"]})
        out = _rename_child_params(runs, tags, params)
        got = out.filter(pl.col("key") == "model__cascade_mode")["value"].to_list()
        if got != ["independent"]:
            violations.append(f"coerces_bogus_multi_lang_cascade_mode: soft/hard never had any effect on a flat corpus and must be coerced to independent, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _rename_child_params failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_split_param_upserts_separates_new_keys_from_value_changes():
    violations: list[str] = []
    before = pl.DataFrame(
        {"run_id": ["c1", "c2"], "key": ["model__cascade_mode", "model__lr"], "value": ["soft", "1e-4"]}
    )
    diff = pl.DataFrame(
        {
            "run_id": ["c1", "c3"],
            "key": ["model__cascade_mode", "model__bs"],
            "value": ["independent", "16"],
        }
    )
    new_rows, value_changes = _split_param_upserts(before, diff)
    with checked(violations, "run_id_key_pair_absent_from_before"):
        if not (new_rows["run_id"].to_list() == ["c3"]):
            violations.append("run_id_key_pair_absent_from_before: a (run_id, key) pair absent from `before` is genuinely new and belongs in the insert bucket")
    with checked(violations, "run_id_key_pair_already_present_before"):
        if not (value_changes["run_id"].to_list() == ["c1"]):
            violations.append("run_id_key_pair_already_present_before: a (run_id, key) pair already present in `before` with a different value needs an UPDATE")

    if violations:
        raise AssertionError(
            f"Validation def split_param_upserts_separates_new_keys_from_value_changes failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── atomic backfill: sample_abs reset ──────────────────────────────────────


# ── atomic backfill: TFIDF n_iter ───────────────────────────────────────────


def test_backfill_tfidf_n_iter_from_logs():
    """Pins _backfill_tfidf_n_iter_from_logs across three independent
    scenarios: a tfidf parent with a matching Pass-start banner is recovered
    under the canonical n_trials key (not the legacy n_iter name the banners
    themselves use -- writing n_iter left backfilled rows unrenamed until a
    follow-up pass, confirmed live 2026-08-30), a banner far outside tolerance
    is left unmatched, and tied candidates whose nearby banners agree are both
    recovered."""
    violations: list[str] = []

    with checked(violations, "recovers_matched_parent"):
        started = _NOW - timedelta(hours=1)
        runs = pl.DataFrame({"run_id": ["p1"], "run_type": ["parent"], "started": [started]})
        tags = pl.DataFrame(
            {
                "run_id": ["p1", "p1", "p1"],
                "key": ["stage", "model_family", "corpus"],
                "value": ["tf1", "tfidf", "multi_lang"],
            }
        )
        params = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        scan = _ModelLogScan(
            pooling_input=[],
            tfidf_pass_starts=[(started, "tf1", "multi_lang", 60)],
        )
        out = _backfill_tfidf_n_iter_from_logs(runs, tags, params, scan)
        got = dict(zip(out["run_id"].to_list(), out["value"].to_list()))
        if got != {"p1": "60"}:
            violations.append(f"recovers_matched_parent: a tfidf parent with a matching Pass-start banner must be recovered, got {got!r}")
        got_keys = out["key"].to_list()
        if got_keys != ["n_trials"]:
            violations.append(f"recovers_matched_parent: must write the canonical n_trials key directly, not the legacy n_iter name, got {got_keys!r}")

    with checked(violations, "leaves_far_away_banner_unmatched"):
        started = _NOW - timedelta(hours=1)
        far_banner = started - timedelta(days=10)
        runs = pl.DataFrame({"run_id": ["p1"], "run_type": ["parent"], "started": [started]})
        tags = pl.DataFrame(
            {
                "run_id": ["p1", "p1", "p1"],
                "key": ["stage", "model_family", "corpus"],
                "value": ["tf1", "tfidf", "multi_lang"],
            }
        )
        params = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        scan = _ModelLogScan(
            pooling_input=[],
            tfidf_pass_starts=[(far_banner, "tf1", "multi_lang", 60)],
        )
        out = _backfill_tfidf_n_iter_from_logs(runs, tags, params, scan)
        if len(out) != 0:
            violations.append(f"leaves_far_away_banner_unmatched: a banner far outside tolerance must not be guessed, got {len(out)!r} rows")

    with checked(violations, "recovers_agreeing_tied_candidates"):
        t0 = _NOW - timedelta(hours=1)
        runs = pl.DataFrame(
            {
                "run_id": ["p1", "p2"],
                "run_type": ["parent", "parent"],
                "started": [t0, t0 + timedelta(seconds=2)],
            }
        )
        tags = pl.DataFrame(
            {
                "run_id": ["p1", "p1", "p1", "p2", "p2", "p2"],
                "key": ["stage", "model_family", "corpus"] * 2,
                "value": ["tf1", "tfidf", "multi_lang"] * 2,
            }
        )
        params = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        scan = _ModelLogScan(
            pooling_input=[],
            tfidf_pass_starts=[
                (t0, "tf1", "multi_lang", 60),
                (t0 + timedelta(seconds=4), "tf1", "multi_lang", 60),
            ],
        )
        out = _backfill_tfidf_n_iter_from_logs(runs, tags, params, scan)
        got = dict(zip(out["run_id"].to_list(), out["value"].to_list()))
        if got != {"p1": "60", "p2": "60"}:
            violations.append(f"recovers_agreeing_tied_candidates: tied candidates whose nearby banners agree must both be recovered, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _backfill_tfidf_n_iter_from_logs failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── atomic backfill: provenance markers ─────────────────────────────────────


def test_authoritative_run_ids_excludes_guessed_only_rows():
    existing = pl.DataFrame(
        {
            "run_id": ["r1", "r2", "r2"],
            "key": ["n_splits", "n_splits", "n_splits__source"],
            "value": ["1", "1", "backfill:tfidf_n_splits_stage_default"],
        }
    )
    out = _authoritative_run_ids(existing, "n_splits")
    assert out["run_id"].to_list() == ["r1"], (
        "a run whose only value for `key` carries a provenance marker is a prior guess, not "
        "ground truth, and must not be treated as authoritative"
    )


def test_with_provenance():
    """Pins _with_provenance across two independent scenarios: a multi-key
    backfill gets one provenance marker per distinct key, and empty input
    produces no marker rows."""
    violations: list[str] = []

    with checked(violations, "emits_one_marker_per_key"):
        rows = pl.DataFrame(
            {
                "run_id": ["c1", "c1"],
                "key": ["model__layer_agg", "model__n_layers"],
                "value": ["last", "1"],
            }
        )
        out = _with_provenance(rows, "backfill:layer_agg_pre_f1b50cc_default")
        markers = out.filter(pl.col("key").str.ends_with("__source"))
        got_keys = set(markers["key"].to_list())
        if got_keys != {"model__layer_agg__source", "model__n_layers__source"}:
            violations.append(f"emits_one_marker_per_key: a multi-key backfill must get one provenance marker per distinct key, got {got_keys!r}")
        got_values = set(markers["value"].unique().to_list())
        if got_values != {"backfill:layer_agg_pre_f1b50cc_default"}:
            violations.append(f"emits_one_marker_per_key: every marker must carry the given provenance string, got {got_values!r}")

    with checked(violations, "empty_input_is_noop"):
        empty = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        out = _with_provenance(empty, "backfill:whatever")
        if len(out) != 0:
            violations.append(f"empty_input_is_noop: an empty backfill result must not manufacture marker rows, got {len(out)!r} rows")

    if violations:
        raise AssertionError(
            f"Validation def _with_provenance failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_apply_guessed_backfill():
    """Pins _apply_guessed_backfill across two independent scenarios: a run whose
    guessed key is itself a prior guess is re-candidated by
    _authoritative_run_ids, so a fresh proposal for it becomes an UPDATE, not
    a duplicate INSERT; and a re-candidated run whose fresh proposal is
    byte-identical to what's already stored produces NO rows in either
    bucket -- not a "value change" every single rerun forever."""
    violations: list[str] = []

    with checked(violations, "routes_re_guess_to_value_changes"):
        existing = pl.DataFrame(
            {
                "run_id": ["c1", "c1"],
                "key": ["model__fusion_point", "model__fusion_point__source"],
                "value": ["pre", "backfill:fusion_point_pretrain_cutoff_default"],
            }
        )
        raw = pl.DataFrame(
            {
                "run_id": ["c1", "c1"],
                "key": ["model__fusion_point", "model__fusion_point__source"],
                "value": ["post", "backfill:fusion_point_pretrain_cutoff_default"],
            }
        )
        new_rows, changed = _apply_guessed_backfill("test:fusion_point", raw, existing)
        if len(new_rows) != 0:
            violations.append(f"routes_re_guess_to_value_changes: both keys already exist in `existing`, so nothing is genuinely new, got {len(new_rows)!r} new rows")
        got = set(changed["run_id"].to_list())
        if got != {"c1"}:
            violations.append(f"routes_re_guess_to_value_changes: a re-proposed guess for an already-guessed run must be routed to the UPDATE bucket, not INSERT, got {got!r}")

    with checked(violations, "is_a_noop_when_the_re_proposed_guess_is_unchanged"):
        # Exactly what a stable, unmodified backfill default produces on a
        # second invocation: same candidates, same guessed value.
        existing = pl.DataFrame(
            {
                "run_id": ["c1", "c1"],
                "key": ["model__cascade_mode", "model__cascade_mode__source"],
                "value": ["independent", "backfill:cascade_mode_flat_default"],
            }
        )
        raw = pl.DataFrame(
            {
                "run_id": ["c1", "c1"],
                "key": ["model__cascade_mode", "model__cascade_mode__source"],
                "value": ["independent", "backfill:cascade_mode_flat_default"],
            }
        )
        new_rows, changed = _apply_guessed_backfill("test:cascade_mode", raw, existing)
        if not (len(new_rows) == 0 and len(changed) == 0):
            violations.append(f"is_a_noop_when_the_re_proposed_guess_is_unchanged: an unchanged re-proposed guess must be a true no-op, not a redundant UPDATE, got new_rows={len(new_rows)!r} changed={len(changed)!r}")

    if violations:
        raise AssertionError(
            f"Validation def _apply_guessed_backfill failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# Three real historical eras for tf1/tf2/tf3's n_splits (see
# _backfill_tfidf_n_splits's own module comment for the full git-archaeology):
# era A predates commit a9fc696 (2026-07-19T19:59:58Z), era B runs from there
# to commit 3800f12 (2026-07-26T16:41:20Z), era C is at/after 3800f12.
_ERA_A_STARTED = datetime(2026, 6, 15, tzinfo=timezone.utc)


_ERA_B_STARTED = datetime(2026, 7, 22, tzinfo=timezone.utc)


_ERA_C_STARTED = datetime(2026, 8, 1, tzinfo=timezone.utc)


def _tfidf_parent_fixture(pairs: list[tuple[str, str, str, datetime]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build (runs, tags) for a set of (run_id, model_family, stage, started) tfidf parents."""
    run_ids = [p[0] for p in pairs]
    runs = pl.DataFrame(
        {
            "run_id": run_ids,
            "run_type": ["parent"] * len(pairs),
            "started": [p[3] for p in pairs],
        }
    )
    tag_run_ids, tag_keys, tag_values = [], [], []
    for run_id, family, stage, _started in pairs:
        tag_run_ids += [run_id, run_id]
        tag_keys += ["model_family", "stage"]
        tag_values += [family, stage]
    tags = pl.DataFrame({"run_id": tag_run_ids, "key": tag_keys, "value": tag_values})
    return runs, tags


def test_backfill_tfidf_n_splits():
    """Pins _backfill_tfidf_n_splits across five independent scenarios, one
    per real historical era plus re-candidacy and the eval stage (see the
    production module's own git-archaeology comment): era A (before 2026-07-19,
    tf1/tf2 shared phase1_2_n_split=3, tf3 independently ran a genuine 5-fold the
    whole time); era B (2026-07-19 -> 2026-07-26, the short-lived {tf1:1, tf2:3,
    tf3:1} regression); era C (at/after 2026-07-26, uniformly 5-fold); a prior
    guess (not a logged value) staying eligible for re-candidacy; and tf4, which
    runs no CV in any era and so gets no guessed fold count."""
    violations: list[str] = []

    with checked(violations, "era_a_uses_the_pre_split_defaults"):
        runs, tags = _tfidf_parent_fixture(
            [
                ("p_tf1", "tfidf", "tf1", _ERA_A_STARTED),
                ("p_tf2", "tfidf", "tf2", _ERA_A_STARTED),
                ("p_tf3", "tfidf", "tf3", _ERA_A_STARTED),
            ]
        )
        params = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        out = _backfill_tfidf_n_splits(runs, tags, params)
        value_rows = out.filter(pl.col("key") == "cv_splits")
        got = dict(zip(value_rows["run_id"].to_list(), value_rows["value"].to_list()))
        expected = {"p_tf1": "3", "p_tf2": "3", "p_tf3": "5"}
        if got != expected:
            violations.append(f"era_a_uses_the_pre_split_defaults: tf1/tf2 shared the era-A default (3); tf3's own independent default (5) never dipped, expected {expected!r}, got {got!r}")

    with checked(violations, "era_b_matches_the_short_lived_regression"):
        runs, tags = _tfidf_parent_fixture(
            [
                ("p_tf1", "tfidf", "tf1", _ERA_B_STARTED),
                ("p_tf2", "tfidf", "tf2", _ERA_B_STARTED),
                ("p_tf3", "tfidf", "tf3", _ERA_B_STARTED),
            ]
        )
        params = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        out = _backfill_tfidf_n_splits(runs, tags, params)
        value_rows = out.filter(pl.col("key") == "cv_splits")
        got = dict(zip(value_rows["run_id"].to_list(), value_rows["value"].to_list()))
        expected = {"p_tf1": "1", "p_tf2": "3", "p_tf3": "1"}
        if got != expected:
            violations.append(f"era_b_matches_the_short_lived_regression: expected {expected!r}, got {got!r}")

    with checked(violations, "era_c_is_uniform_five"):
        runs, tags = _tfidf_parent_fixture(
            [
                ("p_tf1", "tfidf", "tf1", _ERA_C_STARTED),
                ("p_tf2", "tfidf", "tf2", _ERA_C_STARTED),
                ("p_tf3", "tfidf", "tf3", _ERA_C_STARTED),
            ]
        )
        params = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        out = _backfill_tfidf_n_splits(runs, tags, params)
        value_rows = out.filter(pl.col("key") == "cv_splits")
        got = dict(zip(value_rows["run_id"].to_list(), value_rows["value"].to_list()))
        expected = {"p_tf1": "5", "p_tf2": "5", "p_tf3": "5"}
        if got != expected:
            violations.append(f"era_c_is_uniform_five: expected {expected!r}, got {got!r}")
        got_sources = set(out.filter(pl.col("key") == "cv_splits__source")["run_id"].to_list())
        if got_sources != {"p_tf1", "p_tf2", "p_tf3"}:
            violations.append(f"era_c_is_uniform_five: every backfilled run must carry a provenance marker, got {got_sources!r}")

    with checked(violations, "re_candidates_a_prior_guess_not_a_logged_value"):
        runs, tags = _tfidf_parent_fixture(
            [
                ("p1", "tfidf", "tf1", _ERA_A_STARTED),
                ("p2", "tfidf", "tf1", _ERA_A_STARTED),
            ]
        )
        params = pl.DataFrame(
            {
                "run_id": ["p1", "p1", "p2"],
                "key": ["cv_splits", "cv_splits__source", "cv_splits"],
                "value": ["1", "backfill:tfidf_n_splits_stage_era_default", "3"],
            }
        )
        out = _backfill_tfidf_n_splits(runs, tags, params)
        got = out.filter(pl.col("key") == "cv_splits")["run_id"].to_list()
        if got != ["p1"]:
            violations.append(f"re_candidates_a_prior_guess_not_a_logged_value: p1's guessed cv_splits stays eligible for a fresh proposal; p2's directly-logged '3' must not, got {got!r}")

    with checked(violations, "tf4_gets_no_guessed_fold_count"):
        started = (_ERA_A_STARTED, _ERA_B_STARTED, _ERA_C_STARTED)
        runs, tags = _tfidf_parent_fixture(
            [(f"p_tf4_{i}", "tfidf", "tf4", s) for i, s in enumerate(started)]
            + [("p_tf3", "tfidf", "tf3", _ERA_C_STARTED)]
        )
        params = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
        out = _backfill_tfidf_n_splits(runs, tags, params)
        got = sorted(set(out["run_id"].to_list()))
        if got != ["p_tf3"]:
            violations.append(f"tf4_gets_no_guessed_fold_count: tf4 only scores tf3's winners, so no era may write cv_splits (or its marker) for it while tf3 keeps its own, got rows for {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _backfill_tfidf_n_splits failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_drop_transformer_only_params_from_tfidf_scopes_to_tfidf_only():
    violations: list[str] = []
    tags = pl.DataFrame(
        {
            "run_id": ["c_tfidf", "c_mbert"],
            "key": ["model_family", "model_family"],
            "value": ["tfidf", "mbert"],
        }
    )
    params = pl.DataFrame(
        {
            "run_id": ["c_tfidf", "c_tfidf", "c_mbert"],
            "key": ["model__input", "model__cascade_mode", "model__input"],
            "value": ["full", "independent", "full"],
        }
    )
    out = _drop_transformer_only_params_from_tfidf(tags, params)
    with checked(violations, "transformer_only_params_dropped_from"):
        if not (set(out["run_id"].to_list()) == {"c_tfidf"}):
            violations.append("transformer_only_params_dropped_from: transformer-only params must be dropped from the tfidf run but left alone on the "
                "transformer run, where they're legitimate")
    with checked(violations, "only_transformer_only_params_on_tfidf"):
        if not (set(out["key"].to_list()) == {"model__input", "model__cascade_mode"}):
            violations.append("only_transformer_only_params_on_tfidf: only transformer-only params on tfidf runs may be dropped, got "
                f"{sorted(out['key'].to_list())}")

    if violations:
        raise AssertionError(
            f"Validation def drop_transformer_only_params_from_tfidf_scopes_to_tfidf_only failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_final_params_for_required_check_recovers_matched_dropped_row():
    """Regression test: a (run_id, key) pair present in both params_to_drop AND
    params_parent (a matched sample_abs recovery -- dropped fabricated "2000",
    then reinserted with the real value in the same pass) must still read as
    present. Only a dropped row with NOTHING reinserting it should disappear.
    This is part of the atomic backfill design."""
    violations: list[str] = []
    df_p = pl.DataFrame(
        {
            "run_id": ["p1", "p2"],
            "key": ["sample_abs", "sample_abs"],
            "value": ["2000", "2000"],
        }
    )
    runs = pl.DataFrame({"run_id": ["p1", "p2"], "run_type": ["parent", "parent"]})
    params_child = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
    # p1's fabricated value was matched and recovered; p2's was not.
    params_parent = pl.DataFrame({"run_id": ["p1"], "key": ["sample_abs"], "value": ["3000"]})
    params_to_drop = pl.DataFrame({"run_id": ["p1", "p2"], "key": ["sample_abs", "sample_abs"]})

    out = _final_params_for_required_check(df_p, runs, params_child, params_parent, params_to_drop)
    present = set(zip(out["run_id"].to_list(), out["key"].to_list()))
    with checked(violations, "p1_dropped_then_recovered_sample_abs"):
        if not (("p1", "sample_abs") in present):
            violations.append("p1_dropped_then_recovered_sample_abs: p1's dropped-then-recovered sample_abs must still count as present")
    with checked(violations, "p2_dropped_not_recovered_sample_abs_read"):
        if not (("p2", "sample_abs") not in present):
            violations.append("p2_dropped_not_recovered_sample_abs_read: p2's dropped-and-not-recovered sample_abs must read as genuinely missing")

    if violations:
        raise AssertionError(
            f"Validation def final_params_for_required_check_recovers_matched_dropped_row failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_find_childless_parents_catches_parent_whose_children_are_all_deleted():
    """Regression test (2026-08-19 DB audit finding, run 750309e1...): a
    parent whose children were all soft-deleted by an earlier/different
    cleanup step must still be flagged as childless -- a deleted child's
    parent_id row doesn't count as "referencing" its parent. p1's only child
    c1 is deleted -> p1 must be flagged. p2's child c2 is active -> p2 must
    not be."""
    runs = pl.DataFrame(
        {
            "run_id": ["p1", "c1", "p2", "c2"],
            "parent_id": [None, "p1", None, "p2"],
            "run_type": ["parent", "child", "parent", "child"],
            "lc": ["active", "deleted", "active", "active"],
            "status": ["FINISHED"] * 4,
            "started": [datetime(2026, 8, 1)] * 4,
        }
    )
    out = _find_childless_parents(runs)
    assert out["run_id"].to_list() == ["p1"], (
        "p1 (only child already deleted) must be flagged as childless; "
        "p2 (child still active) must not be"
    )


def test_a_live_parent_is_neither_retired_nor_finished():
    """Regression test (2026-10-16): a migration run mid-sweep soft-deleted and FINISHED the parent
    of a live sh3 launch whose first trial had not logged yet; that trial then crashed on logging.
    A RUNNING parent started inside _LIVE_PARENT_WINDOW is a live launch: both steps skip it. A
    RUNNING parent older than the window is stale and is still cleaned up."""
    violations: list[str] = []
    now = db_migrate_transforms._NOW_NAIVE
    runs = pl.DataFrame(
        {
            "run_id": ["live", "stale"],
            "parent_id": [None, None],
            "run_type": ["parent", "parent"],
            "lc": ["active", "active"],
            "status": ["RUNNING", "RUNNING"],
            "started": [now - timedelta(hours=3), now - db_migrate_transforms._LIVE_PARENT_WINDOW - timedelta(days=1)],
            "ended": [None, None],
        },
        schema_overrides={"parent_id": pl.String, "started": pl.Datetime, "ended": pl.Datetime},
    )
    with checked(violations, "only_parent_older_than_live_window_may"):
        if not (_find_childless_parents(runs)["run_id"].to_list() == ["stale"]):
            violations.append("only_parent_older_than_live_window_may: only a parent older than the live window may be retired as childless")
    with checked(violations, "live_parent_not_marked_finished"):
        if not (_update_finished_parents(runs, _tiny_tags_df().clear(), _no_metrics())["run_id"].to_list() == ["stale"]):
            violations.append("live_parent_not_marked_finished: a live parent must not be marked finished")

    if violations:
        raise AssertionError(
            f"Validation def a_live_parent_is_neither_retired_nor_finished failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_recent_finished_parent_without_children_is_not_retired():
    """Regression test (2026-10-18 dry run): sh3/uh1 launches mark their parent FINISHED the second
    it is created and log trial children hours later, so a live launch's parent is FINISHED and
    childless until its first trial ends. Status must not decide liveness; age does."""
    now = db_migrate_transforms._NOW_NAIVE
    runs = pl.DataFrame(
        {
            "run_id": ["live_uh1", "old_empty"],
            "parent_id": [None, None],
            "run_type": ["parent", "parent"],
            "lc": ["active", "active"],
            "status": ["FINISHED", "FINISHED"],
            "started": [now - timedelta(hours=3), now - db_migrate_transforms._LIVE_PARENT_WINDOW - timedelta(days=1)],
            "ended": [now - timedelta(hours=3), now - db_migrate_transforms._LIVE_PARENT_WINDOW - timedelta(days=1)],
        },
        schema_overrides={"parent_id": pl.String, "started": pl.Datetime, "ended": pl.Datetime},
    )
    assert _find_childless_parents(runs)["run_id"].to_list() == ["old_empty"], (
        "a recent FINISHED parent without children is a live launch and must not be retired"
    )


# ── _backfill_trial_f1_from_logs ──────────────────────────────────────────────
#
# Recovery of the f1 scores lost to the 2026-08-22 metric-key regression. See the
# function's docstring for what is and is not recoverable.


def _trial_runs(run_ids, names, ended):
    return pl.DataFrame(
        {
            "run_id": run_ids,
            "run_type": ["child"] * len(run_ids),
            "name": names,
            "ended": ended,
        }
    )


_NO_METRICS = pl.DataFrame(
    schema={"run_id": pl.String, "key": pl.String, "value": pl.Float64, "step": pl.Int64}
)


def test_backfill_trial_f1_from_logs():
    """Pins _backfill_trial_f1_from_logs across four independent scenarios:
    every head plus the line's f1_mean is recovered as canonical keys with a
    provenance marker each; a run already holding ONE canonical f1 key still
    gets its other heads recovered (idempotent per key, not per run); two
    candidate runs tied within the ambiguity margin for one trial index
    recover nothing rather than guess; and a log line whose nearest run is
    outside the tolerance window is skipped."""
    violations: list[str] = []

    with checked(violations, "recovers_every_head_and_the_global_aggregate"):
        ts = _NOW - timedelta(hours=1)
        runs = _trial_runs(["c1"], ["trial__015"], [ts])
        scan = _ModelLogScan(
            pooling_input=[],
            trial_f1s=[(ts, 15, {"global": 0.0637, "priority": 0.1802, "l1": 0.05})],
        )
        metrics, provenance = _backfill_trial_f1_from_logs(runs, _NO_METRICS, scan)

        got = dict(zip(metrics["key"].to_list(), metrics["value"].to_list()))
        expected = {"f1__global__all__m": 0.0637, "f1__priority__all__m": 0.1802, "f1__l1__all__m": 0.05}
        if got != expected:
            violations.append(f"recovers_every_head_and_the_global_aggregate: every f1_<head>= token plus the line's f1_mean= must come back as canonical keys, expected {expected!r}, got {got!r}")
        run_ids = metrics["run_id"].unique().to_list()
        if run_ids != ["c1"]:
            violations.append(f"recovers_every_head_and_the_global_aggregate: all recovered metrics must belong to c1, got {run_ids!r}")
        got_prov = set(provenance["key"].to_list())
        expected_prov = {"f1__global__all__m__source", "f1__priority__all__m__source", "f1__l1__all__m__source"}
        if got_prov != expected_prov:
            violations.append(f"recovers_every_head_and_the_global_aggregate: each recovered metric needs a provenance marker so a full-precision source can supersede it, expected {expected_prov!r}, got {got_prov!r}")

    with checked(violations, "is_idempotent_per_key_not_per_run"):
        # A run that already holds ONE canonical f1 key must still have its other
        # heads recovered -- a run-level presence gate would recover nothing, since
        # every affected run already holds val_loss and elapsed_seconds.
        ts = _NOW - timedelta(hours=1)
        runs = _trial_runs(["c1"], ["trial__007"], [ts])
        existing = pl.DataFrame(
            {
                "run_id": ["c1"],
                "key": ["f1__priority__all__m"],
                "value": [0.9],
                "step": [0],
            }
        )
        scan = _ModelLogScan(
            pooling_input=[],
            trial_f1s=[(ts, 7, {"global": 0.4, "priority": 0.1802, "queue": 0.3})],
        )
        metrics, _ = _backfill_trial_f1_from_logs(runs, existing, scan)
        got = set(metrics["key"].to_list())
        if got != {"f1__global__all__m", "f1__queue__all__m"}:
            violations.append(f"is_idempotent_per_key_not_per_run: the already-present key must be left alone and the missing ones still recovered, got {got!r}")

    with checked(violations, "skips_ambiguous_trial_index"):
        # Two candidate runs for one trial index, within the ambiguity margin of
        # each other, must be skipped rather than guessed -- trial indices reset
        # every stage invocation, and the affected window includes a 292-trial sweep.
        ts = _NOW - timedelta(hours=1)
        runs = _trial_runs(
            ["c1", "c2"], ["trial__003", "trial__003"], [ts, ts + timedelta(seconds=1)]
        )
        scan = _ModelLogScan(
            pooling_input=[],
            trial_f1s=[(ts, 3, {"global": 0.5})],
        )
        metrics, provenance = _backfill_trial_f1_from_logs(runs, _NO_METRICS, scan)
        if len(metrics) != 0:
            violations.append(f"skips_ambiguous_trial_index: a tie between candidate runs must recover nothing, not pick one, got {len(metrics)!r} metrics")
        if len(provenance) != 0:
            violations.append(f"skips_ambiguous_trial_index: a tie must also produce no provenance rows, got {len(provenance)!r}")

    with checked(violations, "skips_line_with_no_candidate_in_window"):
        ts = _NOW - timedelta(hours=1)
        runs = _trial_runs(["c1"], ["trial__003"], [ts + timedelta(hours=5)])
        scan = _ModelLogScan(
            pooling_input=[],
            trial_f1s=[(ts, 3, {"global": 0.5})],
        )
        metrics, _ = _backfill_trial_f1_from_logs(runs, _NO_METRICS, scan)
        if len(metrics) != 0:
            violations.append(f"skips_line_with_no_candidate_in_window: a log line whose nearest run is outside the tolerance must be skipped, got {len(metrics)!r} metrics")

    if violations:
        raise AssertionError(
            f"Validation def _backfill_trial_f1_from_logs failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_backfill_pooling_input_from_logs_skips_tfidf_trials():
    """Pins _backfill_pooling_input_from_logs against the drop step: a transformer
    trial matched by an old-format log line gets model__pool/model__input, a tfidf
    trial matched the same way gets nothing, so
    _drop_transformer_only_params_from_tfidf has no backfilled row to delete on the
    next pass (2026-11-06: 66 rows inserted and deleted on alternate passes)."""
    violations: list[str] = []
    ts = _NOW - timedelta(hours=1)
    runs = _trial_runs(["tf1", "xl1"], ["trial__001", "trial__002"], [ts, ts])
    tags = pl.DataFrame(
        {
            "run_id": ["tf1", "xl1"],
            "key": ["model_family", "model_family"],
            "value": ["tfidf", "xlmr"],
        }
    )
    no_params = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
    scan = _ModelLogScan(
        pooling_input=[(ts, 1, "mean", "text"), (ts, 2, "cls", "text")],
        trial_f1s=[],
    )
    rows = _backfill_pooling_input_from_logs(runs, tags, no_params, scan)

    with checked(violations, "backfills_transformer_trials_only"):
        got = sorted(rows.select("run_id", "key", "value").iter_rows())
        expected = [("xl1", "model__input", "text"), ("xl1", "model__pool", "cls")]
        if got != expected:
            violations.append(f"backfills_transformer_trials_only: only the xlmr trial may receive model__pool/model__input, expected {expected!r}, got {got!r}")

    with checked(violations, "leaves_nothing_for_the_tfidf_drop"):
        dropped = _drop_transformer_only_params_from_tfidf(tags, rows)
        if len(dropped) != 0:
            violations.append(f"leaves_nothing_for_the_tfidf_drop: the drop step must find no backfilled row to delete, got {dropped.to_dicts()!r}")

    if violations:
        raise AssertionError(
            f"Validation def _backfill_pooling_input_from_logs failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_scan_model_pipeline_log(tmp_path):
    """Pins _scan_model_pipeline_log across two independent scenarios: all
    three known log-format generations for TF1/TF2/TF3's pass-start banners
    parse to the correct stage (with hyphenated corpus names from the older
    format normalized to the DB's underscored convention), and every
    f1_<head>= score off a real trial-summary line is picked up with the
    line's own f1_mean= folded into the canonical 'global' head."""
    violations: list[str] = []

    with checked(violations, "parses_tfidf_pass_start_variants"):
        log_path = tmp_path / "pass_start.log"
        log_path.write_text(
            "2026-06-13 22:58:24,472 - INFO - Model: Pass start  dataset=multi-lang  "
            "seed=1  sample_frac=0.20  n_iter=60\n"
            "2026-06-21 11:27:10,067 - INFO - Model: Pass start  dataset=multi_lang  "
            "seed=2  sample_frac=0.50  n_iter=30  top_k=20  lang=all\n"
            "2026-06-27 19:50:20,748 - INFO - Model: Phase 3 start  dataset=linux_bugs  "
            "seed=3  n_iter=40\n",
            encoding="utf-8",
        )
        scan = _scan_model_pipeline_log(log_path)
        got = [(stage, corpus, n_iter) for _, stage, corpus, n_iter in scan.tfidf_pass_starts]
        expected = [("tf1", "multi_lang", 60), ("tf2", "multi_lang", 30), ("tf3", "linux_bugs", 40)]
        if got != expected:
            violations.append(f"parses_tfidf_pass_start_variants: tf1 (no top_k), tf2 (top_k=), and tf3 (Phase 3 start) must each parse to the right stage, expected {expected!r}, got {got!r}")

    with checked(violations, "parses_all_head_scores"):
        log_path = tmp_path / "trial_summary.log"
        log_path.write_text(
            "2026-08-24 02:28:22,449 - INFO - Model: [015]  corpus=multi_lang  "
            "f1_mean=0.0637  f1_priority=0.1802  f1_type=0.0500  f1_queue=0.0084  59.7s\n",
            encoding="utf-8",
        )
        scan = _scan_model_pipeline_log(log_path)
        if len(scan.trial_f1s) != 1:
            violations.append(f"parses_all_head_scores: exactly one trial-summary line must be parsed, got {len(scan.trial_f1s)!r}")
        else:
            ts, idx, heads = scan.trial_f1s[0]
            if idx != 15:
                violations.append(f"parses_all_head_scores: trial index must be 15, got {idx!r}")
            expected_heads = {"global": 0.0637, "priority": 0.1802, "type": 0.05, "queue": 0.0084}
            if heads != expected_heads:
                violations.append(f"parses_all_head_scores: f1_mean must land under 'global' and every per-head token must be captured, expected {expected_heads!r}, got {heads!r}")

    if violations:
        raise AssertionError(
            f"Validation def _scan_model_pipeline_log failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_backfill_language_tag_marks_untagged_trials_false_with_provenance():
    """Every trial logged before the 2026-10-18 cleaning fix read text without the <xx>
    language tag: such trials get data__language_tag=false, provenance-tagged. A directly
    logged value is kept; parents and unexpected-parent orphans get nothing; a prior guess
    stays eligible to be superseded."""
    violations: list[str] = []

    runs = pl.DataFrame(
        {
            "run_id": ["p1", "c-old", "c-new", "c-guessed", "c-deleted", "o-grand", "o-unexpected"],
            "parent_id": [None, "p1", "p1", "p1", "p1", "c-old", None],
            "run_type": ["parent", "child", "child", "child", "child", "orphan", "orphan"],
            "reason": [None, None, None, None, None, "grandchild", "unexpected_parent"],
            "lc": ["active", "active", "active", "active", "deleted", "active", "active"],
        }
    )
    params = pl.DataFrame(
        {
            "run_id": ["c-new", "c-guessed", "c-guessed"],
            "key": ["data__language_tag", "data__language_tag", "data__language_tag__source"],
            "value": ["true", "false", "backfill:pre_language_tag_cleaning"],
        }
    )
    out = _backfill_language_tag(runs, params)
    values = {r["run_id"]: r["value"] for r in out.filter(pl.col("key") == "data__language_tag").iter_rows(named=True)}
    with checked(violations, "every_untagged_or_earlier_guessed_trial"):
        if not (values == {"c-old": "false", "c-guessed": "false", "o-grand": "false"}):
            violations.append(f"every_untagged_or_earlier_guessed_trial: every untagged (or earlier-guessed) trial must be marked false, got {values!r}")
    markers = out.filter(pl.col("key") == "data__language_tag__source")
    with checked(violations, "every_backfilled_value_carry_provenance"):
        if not (set(markers["run_id"].to_list()) == set(values)):
            violations.append("every_backfilled_value_carry_provenance: every backfilled value must carry a provenance marker")
    with checked(violations, "provenance_marker_name_this_backfill"):
        if not (set(markers["value"].to_list()) == {"backfill:pre_language_tag_cleaning"}):
            violations.append(f"provenance_marker_name_this_backfill: the provenance marker must name this backfill, got {set(markers['value'].to_list())}")

    if violations:
        raise AssertionError(
            f"Validation def backfill_language_tag_marks_untagged_trials_false_with_provenance failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── run_name_conforms ─────────────────────────────────────────────────────────────────────────
#
# db_migrate.run_name_conforms: the naming rule worker_admin's audit and the migration share.


@pytest.mark.parametrize(
    "name, is_child, ok",
    [
        ("hpo__multi_lang__sh1_2026-01-01 00:00:00", False, True),
        ("hpo__linux_bugs__xlmr__uh1_2026-10-15 08:00:00", False, True),
        ("hpo__multi_lang__tf3_2026-01-01 00:00:00", False, True),
        ("hpo__multi_lang__s1_2026-01-01 00:00:00", False, False),  # retired stage code
        ("garbage", False, False),
        (None, False, False),
        ("trial__001", True, True),
        ("trial__0042_FAILED", True, True),
        ("trial__eval", True, True),
        ("trial__pass", True, True),
        ("trial__log_backfill", True, True),
        ("trial__mid", True, False),
        ("candidate_3", True, False),
    ],
)
def test_run_name_conforms(name, is_child, ok):
    assert run_name_conforms(name, is_child) is ok, (
        f"run_name_conforms({name!r}, is_child={is_child}) must be {ok}"
    )


# ── metrics:rebuild_latest_from_history ───────────────────────────────────────


class _RecordingCursor:
    """Records every execute; `fetchall` answers the gap query with one canned row per run id
    bound in that call; `rowcount` is the number of ids bound in the last call."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []
        self.rowcount = -1
        self._last: list = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        self._last = list(params[0]) if params and isinstance(params[0], list) else []
        self.rowcount = len(self._last)

    def fetchall(self):
        return [(run_id, 2) for run_id in self._last]


def _inject_with_gaps(cur, gaps):
    db_migrate._inject(
        cur, lifecycle=_empty_lifecycle(), **_inject_empty_kwargs(latest_metrics_gaps=gaps)
    )


def test_rebuild_latest_metrics_from_history(monkeypatch):
    """The rebuild finds gaps with one set-based query per batch, inserts only missing rows by
    MLflow's own rule (greatest step, then timestamp, then value; is_nan kept), runs after the
    ghost purge inside _inject, does nothing without gaps, and tags each rebuilt run once."""

    violations: list[str] = []
    monkeypatch.setattr(db_migrate, "execute_batch", MagicMock())
    rebuild_sql = " ".join(db_migrate._LATEST_METRICS_REBUILD_SQL.split())

    with checked(violations, "mlflow_rule_inserts_only"):
        wanted = (
            "ORDER BY m.run_uuid, m.key, m.step DESC, m.timestamp DESC, m.value DESC",
            "ON CONFLICT DO NOTHING",
            "NOT EXISTS ( SELECT 1 FROM latest_metrics lm",
            "m.value, m.step, m.timestamp, m.is_nan",
        )
        missing = [w for w in wanted if w not in rebuild_sql]
        if missing or "UPDATE" in rebuild_sql or "DELETE" in rebuild_sql:
            violations.append(
                f"mlflow_rule_inserts_only: the rebuild must insert only, by MLflow's rule; missing {missing}"
            )

    with checked(violations, "gaps_found_in_batches_one_query_each"):
        cur = _RecordingCursor()
        run_ids = [f"r{i}" for i in range(db_migrate._LATEST_METRICS_BATCH + 1)]
        gaps = db_migrate._find_latest_metrics_gaps(cur, run_ids)
        if len(cur.calls) != 2 or gaps.height != len(run_ids) or gaps["n_keys"].sum() != 2 * len(run_ids):
            violations.append(
                "gaps_found_in_batches_one_query_each: expected two batched queries covering every run, "
                f"got {len(cur.calls)} calls and {gaps.height} rows"
            )

    with checked(violations, "rebuild_counts_inserted_rows"):
        cur = _RecordingCursor()
        n = db_migrate._rebuild_latest_metrics(cur, ["a", "b", "c"])
        if n != 3 or len(cur.calls) != 1 or cur.calls[0][1] != (["a", "b", "c"],):
            violations.append(f"rebuild_counts_inserted_rows: expected one call inserting 3, got {n} from {cur.calls!r}")

    with checked(violations, "runs_after_ghost_purge_in_inject"):
        cur = _RecordingCursor()
        _inject_with_gaps(cur, pl.DataFrame({"run_id": ["a", "b"], "n_keys": [1, 4]}))
        sqls = [" ".join(sql.split()) for sql, _ in cur.calls]
        # the purge runs through _exec_managed, whose contract aliases the table `x`
        purge = next(
            (i for i, s in enumerate(sqls) if s.startswith("DELETE FROM latest_metrics x WHERE NOT EXISTS")),
            None,
        )
        rebuild = next((i for i, s in enumerate(sqls) if s == rebuild_sql), None)
        if purge is None or rebuild is None or rebuild < purge:
            violations.append(
                f"runs_after_ghost_purge_in_inject: the rebuild must run after the ghost purge, got purge={purge} rebuild={rebuild}"
            )
        elif cur.calls[rebuild][1] != (["a", "b"],):
            violations.append(f"runs_after_ghost_purge_in_inject: expected the gap runs bound, got {cur.calls[rebuild][1]!r}")

    with checked(violations, "nothing_without_gaps"):
        for gaps in (None, pl.DataFrame(schema={"run_id": pl.String, "n_keys": pl.Int64})):
            cur = _RecordingCursor()
            _inject_with_gaps(cur, gaps)
            if any(" ".join(sql.split()) == rebuild_sql for sql, _ in cur.calls):
                violations.append(f"nothing_without_gaps: no rebuild may run for gaps={gaps!r}")

    with checked(violations, "one_provenance_tag_per_new_run"):
        gaps = pl.DataFrame({"run_id": ["a", "b"], "n_keys": [1, 4]})
        tags = pl.DataFrame(
            {"run_id": ["b"], "key": [db_migrate._LATEST_METRICS_SOURCE_KEY], "value": ["x"]}
        )
        got = db_migrate._latest_metrics_provenance_tags(gaps, tags).to_dicts()
        expected = [
            {
                "run_id": "a",
                "key": db_migrate._LATEST_METRICS_SOURCE_KEY,
                "value": db_migrate._LATEST_METRICS_SOURCE,
            }
        ]
        if got != expected:
            violations.append(f"one_provenance_tag_per_new_run: expected {expected}, got {got}")

    if violations:
        raise AssertionError(
            f"Validation def rebuild_latest_metrics_from_history failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── runs:import_compute_cost_rows / runs:import_early_stopping_probs (post-commit, MlflowClient) ──


def _cost_row(precision: str, started: str) -> dict:
    return {
        "kind": "cell", "family": "mbert", "corpus": "linux_bugs", "seq_len": 256, "batch_size": 8,
        "train_layers": 3, "n_examples": 2048, "precision": precision, "pass_seconds": [40.0, 41.0, 42.0],
        "device_label": "home_1660ti", "billing": "electricity", "cell_started_at": started, "cu_per_hour": None,
    }


def test_import_compute_cost_rows_logs_only_rows_not_yet_in_mlflow(mlflow_scratch_client, tmp_path):
    violations: list[str] = []
    client = mlflow_scratch_client
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    logged_at_measure = _cost_row("fp16", "2026-10-30T10:00:00Z")
    only_in_report = _cost_row("fp32", "2026-10-30T11:00:00Z")
    report = report_dir / "bench_home_1660ti.jsonl"
    # the same row twice in the report counts once
    report.write_text("".join(json.dumps(r) + "\n" for r in (logged_at_measure, only_in_report, only_in_report)))
    exp_id = ensure_experiment(client, COMPUTE_COST_EXPERIMENT)
    ccb.log_row(client, exp_id, logged_at_measure)

    dry = db_migrate._import_compute_cost_rows(client, write=False, report_dir=report_dir, experiment_id=exp_id)
    with checked(violations, "dry_run_counts_and_writes_nothing"):
        if dry != {"in_reports": 3, "already_logged": 2, "to_import": 1} or len(ccb.logged_row_ids(client, exp_id)) != 1:
            violations.append(f"dry_run_counts_and_writes_nothing: got {dry}")

    done = db_migrate._import_compute_cost_rows(client, write=True, report_dir=report_dir, experiment_id=exp_id)
    runs = client.search_runs([exp_id])
    imported = [r for r in runs if r.data.tags.get(ccb.BENCH_ROW_ID_TAG) == ccb.row_id(only_in_report)]
    with checked(violations, "imports_the_missing_row_once"):
        if done.get("imported") != 1 or len(runs) != 2 or len(imported) != 1:
            violations.append(f"imports_the_missing_row_once: got {done}, {len(runs)} runs")
    with checked(violations, "provenance_names_the_report"):
        source = imported[0].data.tags.get(db_migrate._IMPORTED_RUN_SOURCE_KEY) if imported else None
        if source != f"import:{report.name}" and not (source or "").endswith(f"/{report.name}"):
            violations.append(f"provenance_names_the_report: run__source must name the file, got {source!r}")
    with checked(violations, "measured_row_keeps_no_provenance"):
        measured = [r for r in runs if r.data.tags.get(ccb.BENCH_ROW_ID_TAG) == ccb.row_id(logged_at_measure)]
        if any(db_migrate._IMPORTED_RUN_SOURCE_KEY in r.data.tags for r in measured):
            violations.append("measured_row_keeps_no_provenance: a row logged at measure time is not touched")
    with checked(violations, "second_pass_is_a_no_op"):
        again = db_migrate._import_compute_cost_rows(client, write=True, report_dir=report_dir, experiment_id=exp_id)
        if again != {"in_reports": 3, "already_logged": 3, "to_import": 0} or len(client.search_runs([exp_id])) != 2:
            violations.append(f"second_pass_is_a_no_op: got {again}")

    if violations:
        raise AssertionError(
            f"Validation def import_compute_cost_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


class _FailingBatch:
    """A client whose log_batch raises (a dropped tunnel between create_run and the values)."""

    def __init__(self, client):
        self._client = client

    def __getattr__(self, name):
        return getattr(self._client, name)

    def log_batch(self, *args, **kwargs):
        raise ConnectionError("tunnel dropped")


def test_import_compute_cost_rows_imports_a_row_whose_measure_time_write_failed(mlflow_scratch_client, tmp_path):
    violations: list[str] = []
    client = mlflow_scratch_client
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    row = _cost_row("fp16", "2026-10-30T10:00:00Z")
    (report_dir / "bench_home_1660ti.jsonl").write_text(json.dumps(row) + "\n")
    exp_id = ensure_experiment(client, COMPUTE_COST_EXPERIMENT)
    with pytest.raises(ConnectionError):
        ccb.log_row(_FailingBatch(client), exp_id, row)  # the half-written run measure time left

    with checked(violations, "dry_run_counts_the_row_as_missing"):
        got = db_migrate._import_compute_cost_rows(client, write=False, report_dir=report_dir, experiment_id=exp_id)
        if got != {"in_reports": 1, "already_logged": 0, "to_import": 1}:
            violations.append(f"dry_run_counts_the_row_as_missing: got {got}")
    with checked(violations, "write_imports_it_and_readers_see_one_row"):
        got = db_migrate._import_compute_cost_rows(client, write=True, report_dir=report_dir, experiment_id=exp_id)
        statuses = sorted(r.info.status for r in client.search_runs([exp_id]))
        read = ccb.read_rows_mlflow(client)
        if got.get("imported") != 1 or statuses != ["FAILED", "FINISHED"] or len(read) != 1:
            violations.append(
                f"write_imports_it_and_readers_see_one_row: got {got}, statuses {statuses}, {len(read)} row(s) read"
            )

    if violations:
        raise AssertionError(
            f"Validation def import_compute_cost_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def _rescore_predictions(seed):
    """Three heads of synthetic test predictions, about 80 % correct."""
    rng = np.random.default_rng(seed)
    out = {}
    for head in ("type", "priority", "queue"):
        y_true = rng.integers(0, 4, 200)
        y_pred = np.where(rng.random(200) < 0.8, y_true, rng.integers(0, 4, 200))
        out[head] = {"y_true": y_true, "y_pred": y_pred, "row_id": np.arange(200)}
    return out


def _sh4_and_rescore(client, exp_id, tmp_path, label, *, replicate_idx=None, source_id=None, model_id=None, with_file=True, f1_offset=0.0):
    """One sh4 run and its raw_test_robustness re-score (tags as each stage logs them). A base
    sh4 run given `model_id` names that model as its source_run_id, and so does its re-score
    (as on production); otherwise the re-score names the sh4 run, as replicate re-scores do.
    The sh4 run logs the file's own per-head and global macro F1 plus `f1_offset` (the drift
    of a scoring pass on other hardware) and its accuracy; the re-score holds the predictions
    file unless `with_file` is false. Returns (re-score id, sh4 id, the file's bytes)."""
    replicate = {} if replicate_idx is None else {"replicate_of": "base_sh4", "replicate_idx": str(replicate_idx)}
    model = {} if model_id is None else {"source_run_id": model_id}
    target = client.create_run(exp_id, tags={"stage": "sh4", "corpus": "multi_lang", **replicate, **model}).info.run_id
    predictions = _rescore_predictions(len(label))
    scores = {h: base_scores(d["y_true"], d["y_pred"]) for h, d in predictions.items()}
    scores["global"] = {b: float(np.mean([s[b] for s in scores.values()])) for b in ("f1", "accuracy")}
    for head, s in scores.items():
        # the keys sh4 logs its test scores under
        client.log_metric(target, _test_key("f1", head), s["f1"] + f1_offset)
        client.log_metric(target, _test_key("accuracy", head), s["accuracy"])
    raw = client.create_run(
        exp_id,
        tags={
            "source_run_id": source_id or model_id or target, "source_stage": "sh4", "corpus": "multi_lang",
            "arch": "shared", "model_family": "byt5", **replicate,
        },
    ).info.run_id
    local = save_predictions_artifact(predictions, tmp_path / label / "multi_lang_shared_byt5_predictions_test.npz")
    if with_file:
        client.log_artifact(raw, str(local), artifact_path="predictions")
    return raw, target, local.read_bytes()


def test_import_substitute_predictions_copies_guarded_rescores_once(mlflow_scratch_client, tmp_path):
    """runs:import_substitute_predictions copies a re-score's test predictions onto its sh4
    run (base, and a replicate whose logged F1 drifts within the tolerance), tags the
    provenance and leaves the metrics alone; a dry run writes nothing, a second pass is a
    no-op, and a pair whose identity tags disagree, whose re-score has no file, or whose
    file's macro F1 is off the logged one by more than the tolerance is not copied."""
    violations: list[str] = []
    client = mlflow_scratch_client
    exp_id = ensure_experiment(client, "substitute_predictions_probe")
    tolerance = db_migrate._SUBSTITUTE_F1_TOLERANCE
    base = _sh4_and_rescore(client, exp_id, tmp_path, "base", model_id="sh3_model")
    rep = _sh4_and_rescore(client, exp_id, tmp_path, "rep0", replicate_idx=0, f1_offset=tolerance / 10)
    off = _sh4_and_rescore(client, exp_id, tmp_path, "off", replicate_idx=1, f1_offset=tolerance * 4)
    # a base re-score of another model than the one the sh4 run scored
    wrong = _sh4_and_rescore(client, exp_id, tmp_path, "wrong", model_id="sh3_model", source_id="another_model")
    nofile = _sh4_and_rescore(client, exp_id, tmp_path, "nofile", with_file=False)
    pairs = {raw: target for raw, target, _ in (base, rep, off, wrong, nofile)}
    name = "multi_lang_shared_byt5_predictions_test.npz"

    def files(run_id):
        return [Path(f.path).name for f in client.list_artifacts(run_id, "predictions")]

    with checked(violations, "score_rows_put_file_beside_logged"):
        for label, (raw, target, _), offset in (("base", base, 0.0), ("rep0", rep, tolerance / 10), ("off", off, tolerance * 4)):
            local = client.download_artifacts(raw, f"predictions/{name}", str(tmp_path / f"rows_{label}"))
            rows = db_migrate._substitute_score_rows(Path(local), client.get_run(target).data.metrics)
            diffs = {r["head"]: round(r["f1_logged"] - r["f1_file"], 6) for r in rows}
            if set(diffs) != {"type", "priority", "queue", "global"} or any(abs(d - offset) > 1e-6 for d in diffs.values()):
                violations.append(f"score_rows_put_file_beside_logged: {label} expected logged - file = {offset} on every head and global, got {diffs}")
            if any(r["accuracy_logged"] is None or abs(r["accuracy_logged"] - r["accuracy_file"]) > 1e-9 for r in rows):
                violations.append(f"score_rows_put_file_beside_logged: {label} accuracy must be read beside the file's, got {rows}")
    with checked(violations, "dry_run_counts_and_writes_nothing"):
        got = db_migrate._import_substitute_predictions(client, write=False, pairs=pairs)
        want = {"pairs": 5, "to_import": 2, "already_imported": 0, "other_source": 0, "original_present": 0,
                "guard_failed": 1, "missing_source": 1, "score_mismatch": 1}
        if got != want or files(base[1]):
            violations.append(f"dry_run_counts_and_writes_nothing: expected {want}, got {got}")
    with checked(violations, "write_copies_the_file_and_tags_the_source"):
        got = db_migrate._import_substitute_predictions(client, write=True, pairs=pairs)
        if got.get("imported") != 2:
            violations.append(f"write_copies_the_file_and_tags_the_source: expected 2 imported, got {got}")
        for raw, target, payload in (base, rep):
            copied = Path(client.download_artifacts(target, f"predictions/{name}", str(tmp_path / f"dl_{target}")))
            if copied.read_bytes() != payload:
                violations.append(f"write_copies_the_file_and_tags_the_source: {target} holds other bytes than its re-score")
            tag = client.get_run(target).data.tags.get("predictions__source")
            if tag != f"raw_test_robustness:{raw}":
                violations.append(f"write_copies_the_file_and_tags_the_source: provenance on {target} is {tag!r}")
    with checked(violations, "guarded_pairs_stay_untouched"):
        for _, target, _ in (off, wrong, nofile):
            if files(target) or "predictions__source" in client.get_run(target).data.tags:
                violations.append(f"guarded_pairs_stay_untouched: {target} received a file or a tag")
    with checked(violations, "metrics_are_left_alone"):
        for _, target, _ in (base, rep):
            key = _test_key("f1", "global")
            history = client.get_metric_history(target, key)
            if len(history) != 1:
                violations.append(f"metrics_are_left_alone: {target} {key} has {len(history)} values, expected the one logged")
    with checked(violations, "second_pass_is_a_no_op"):
        got = db_migrate._import_substitute_predictions(client, write=True, pairs=pairs)
        if got.get("already_imported") != 2 or got.get("imported") != 0:
            violations.append(f"second_pass_is_a_no_op: got {got}")

    if violations:
        raise AssertionError(
            f"Validation def import_substitute_predictions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_import_substitute_predictions_keeps_an_original_file(mlflow_scratch_client, tmp_path):
    """A sh4 run that already holds the predictions file without a predictions__source tag
    holds the original scoring pass: it is counted, never overwritten or tagged."""
    violations: list[str] = []
    client = mlflow_scratch_client
    exp_id = ensure_experiment(client, "substitute_predictions_original")
    raw, target, _ = _sh4_and_rescore(client, exp_id, tmp_path, "rescore")
    original = tmp_path / "orig" / "multi_lang_shared_byt5_predictions_test.npz"
    original.parent.mkdir()
    original.write_bytes(b"original scoring pass")
    client.log_artifact(target, str(original), artifact_path="predictions")

    got = db_migrate._import_substitute_predictions(client, write=True, pairs={raw: target})
    with checked(violations, "counted_as_original"):
        if got.get("original_present") != 1 or got.get("imported") != 0:
            violations.append(f"counted_as_original: got {got}")
    with checked(violations, "original_bytes_and_no_tag"):
        kept = Path(client.download_artifacts(target, f"predictions/{original.name}", str(tmp_path / "dl")))
        if kept.read_bytes() != b"original scoring pass":
            violations.append("original_bytes_and_no_tag: the original file was overwritten")
        if "predictions__source" in client.get_run(target).data.tags:
            violations.append("original_bytes_and_no_tag: an original must not get a substitute tag")

    if violations:
        raise AssertionError(
            f"Validation def import_substitute_predictions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_import_early_stopping_probs_logs_the_file_once(mlflow_scratch_client, tmp_path):
    violations: list[str] = []
    client = mlflow_scratch_client
    path = tmp_path / "es_probs.jsonl"
    path.write_text("".join(json.dumps({"scenario_id": f"s{i}", "gold": {}, "pred": {}}) + "\n" for i in range(4)))

    with checked(violations, "missing_file_imports_nothing"):
        got = db_migrate._import_early_stopping_probs(client, write=True, path=tmp_path / "absent.jsonl")
        if got != {"logged_runs": 0, "file_rows": 0, "to_import": 0} or esp.find_run(client) is not None:
            violations.append(f"missing_file_imports_nothing: got {got}")
    with checked(violations, "dry_run_counts_and_writes_nothing"):
        got = db_migrate._import_early_stopping_probs(client, write=False, path=path)
        if got != {"logged_runs": 0, "file_rows": 4, "to_import": 4} or esp.find_run(client) is not None:
            violations.append(f"dry_run_counts_and_writes_nothing: got {got}")
    with checked(violations, "write_logs_one_run_with_provenance"):
        got = db_migrate._import_early_stopping_probs(client, write=True, path=path)
        run = esp.find_run(client)
        source = run.data.tags.get(db_migrate._IMPORTED_RUN_SOURCE_KEY) if run else None
        if got.get("imported") != 4 or run is None or not (source or "").endswith("es_probs.jsonl"):
            violations.append(f"write_logs_one_run_with_provenance: got {got}, source {source!r}")
    with checked(violations, "second_pass_is_a_no_op"):
        got = db_migrate._import_early_stopping_probs(client, write=True, path=path)
        exp = client.get_experiment_by_name(AGENT_EVAL_EXPERIMENT)
        if got != {"logged_runs": 1, "file_rows": 4, "to_import": 0} or len(client.search_runs([exp.experiment_id])) != 1:
            violations.append(f"second_pass_is_a_no_op: got {got}")

    if violations:
        raise AssertionError(
            f"Validation def import_early_stopping_probs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


