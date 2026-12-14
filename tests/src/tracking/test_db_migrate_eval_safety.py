"""Deletion safety and the eval-run repair steps of src/tracking/db_migrate.py.

2026-10-18: runs:retire_childless_parents soft-deleted both sh4 runs, because sh4/uh4 log
one top-level run with no children and their seed replicates are more childless
top-level runs. These tests pin:

  * the protected set (eval stages, replicates, manifest / source_run_id runs and their
    families) is excluded from EVERY deleting step, through the whole pipeline on the
    synthetic tables plus eval-stage fixtures, in dry-run and write mode;
  * every deleting step declares a scope, and refuses (never deletes) out of it;
  * runs:restore_eval_parents restores exactly the two sh4 runs, with provenance, once;
  * params:applied_lr_peak rewrites model__lr with the original kept in its marker;
  * metrics:backfill_pr_auc skips replicates, runs without proba and runs already
    carrying a test__pr_auc__ key, and never logs in a dry run.
"""

import itertools
import json
import uuid
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import polars as pl
import pytest

from src.tracking import db_migrate
from src.tracking import db_migrate_transforms
from src.tracking import db_migrate_log_backfills
from tests.conftest import checked
from tests.src.tracking import _db_migrate_synthetic as synthetic

_EXPERIMENTS = [
    db_migrate.Experiment(i, name, f"file:///art/{name}", 0, 0, 0, 0, 0)
    for i, name in enumerate(["ticket_cls_tfidf", "ticket_cls_mbert", "ticket_cls_xlmr"], start=1)
]


@pytest.fixture(autouse=True)
def _isolated_module_state(monkeypatch, tmp_path):
    """Same isolation as test_db_migrate_lazy, plus a checkpoints/ tree of our own
    holding one manifest (the promoted sh3 trial)."""
    monkeypatch.setattr(db_migrate_transforms, "load_all_vocabs", lambda directory: {"language_encoded": {0: "en", 1: "de"}})
    monkeypatch.setattr(db_migrate, "_CHANGE_LOG", [])
    monkeypatch.setattr(db_migrate, "_PENDING_COUNTS", [])
    monkeypatch.setenv("DB_MIGRATE_SPOOL_DIR", str(tmp_path / "spool"))
    ckpt = tmp_path / "checkpoints" / "multi_lang" / "xlmr"
    ckpt.mkdir(parents=True)
    (ckpt / "best_mean.manifest.json").write_text(
        json.dumps({"run_id": synthetic.MANIFEST_RUN_ID, "stage": "sh3", "sha256": "x"})
    )
    monkeypatch.setattr(db_migrate, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    db_migrate_transforms._int_lang_map.cache_clear()
    yield
    db_migrate._close_spool()
    db_migrate_transforms._int_lang_map.cache_clear()


def _run_with_eval_fixture(tmp_path: Path, mode: str) -> db_migrate.MlflowMigrator:
    base = synthetic.build(20)
    extra = synthetic.eval_stage_fixture()
    runs, tags, params, raw = (pl.concat([a, b]) for a, b in zip(base, extra))
    log_path = tmp_path / "model_pipeline.log"
    log_path.write_text(synthetic.LOG_TEXT, encoding="utf-8")
    m = db_migrate.MlflowMigrator(Namespace(dry_run=True, verbose=False))
    m.should_write = mode == "write"
    m.experiments = _EXPERIMENTS
    # Stand-in for prepare()'s cursor in both modes, as in test_db_migrate_lazy._run_pipeline.
    m.cur = MagicMock()
    m.log_scan = db_migrate_log_backfills._scan_model_pipeline_log(log_path)
    db_migrate._open_spool()
    m._stage_frames(runs, tags, params, raw)
    m.apply_migrations()
    return m


def _deleted_ids(m: db_migrate.MlflowMigrator) -> set[str]:
    """Every run_id _inject would soft-delete."""
    frames = [getattr(m, attr) for attr, _ in m._DELETING_STEPS]
    frames.append(m.lifecycle.failed.select("run_id"))
    return set(pl.concat([db_migrate_transforms._lazy(f).select("run_id") for f in frames]).collect()["run_id"])


@pytest.mark.parametrize("mode", ["dry", "write"])
def test_pipeline_never_deletes_eval_stage_runs(tmp_path, monkeypatch, mode):
    if mode == "write":
        counter = itertools.count()
        monkeypatch.setattr(db_migrate.uuid, "uuid4", lambda: uuid.UUID(int=next(counter)))
        monkeypatch.setattr(db_migrate, "execute_batch", MagicMock())
    m = _run_with_eval_fixture(tmp_path, mode)
    deleted = _deleted_ids(m)
    report = pl.concat(m.deletion_reports).collect()
    violations: list[str] = []
    with checked(violations, "zero_eval_deletions"):
        hit = deleted & synthetic.EVAL_PROTECTED
        if hit:
            violations.append(f"zero_eval_deletions: protected runs condemned: {sorted(hit)}")
    with checked(violations, "positive_controls_still_deleted"):
        missed = synthetic.EVAL_DELETABLE - deleted
        if missed:
            violations.append(f"positive_controls_still_deleted: guard over-protected {sorted(missed)}")
    with checked(violations, "childless_sh4_reported_protected"):
        rows = report.filter(
            (pl.col("step") == "runs:retire_childless_parents") & (pl.col("stage") == "sh4")
        )
        if set(rows["verdict"]) != {"protected"} or rows["n"].sum() < 3:
            violations.append(f"childless_sh4_reported_protected: {rows.to_dicts()}")
    with checked(violations, "nothing_written_outside_delete_verdict"):
        delete_rows = report.filter(pl.col("verdict") == "delete")
        if delete_rows.filter(pl.col("stage").is_in(list(db_migrate._EVAL_STAGES))).height:
            violations.append("nothing_written_outside_delete_verdict: an eval stage got a delete verdict")
    if violations:
        raise AssertionError(
            f"Validation def db_migrate pipeline (eval-stage deletion safety) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_guard_fails_closed_out_of_scope():
    attrs = pl.DataFrame(
        {
            "run_id": ["a", "b", "c", "d", "e"],
            "run_type": ["child", "child", "child", "parent", None],
            "experiment": ["ticket_cls_xlmr", None, "ticket_cls_tfidf", "ticket_cls_xlmr", "ticket_cls_xlmr"],
            "stage": ["sh3", "sh3", "sh3", None, "sh3"],
        }
    )
    condemned = pl.DataFrame({"run_id": ["a", "b", "c", "d", "e", "ghost"]})
    no_protected = pl.DataFrame({"run_id": []}, schema={"run_id": pl.String})
    # A transformer-children-only scope, the narrowest shape a deleting step declares.
    scope = db_migrate._DeleteScope(
        db_migrate._TRANSFORMER_EXPERIMENTS, frozenset({"sh1", "sh2", "sh3"}), frozenset({"child"})
    )
    violations: list[str] = []
    with checked(violations, "only_in_scope_rows_kept"):
        kept, report = db_migrate._guard_deletions("s", condemned, attrs, no_protected, scope)
        if kept["run_id"].to_list() != ["a"]:
            violations.append(f"only_in_scope_rows_kept: kept {kept['run_id'].to_list()}")
        out = report.filter(pl.col("verdict") == "out_of_scope")["n"].sum()
        if out != 5:  # unknown experiment, wrong experiment, wrong run type, unknown type, not in runs
            violations.append(f"only_in_scope_rows_kept: {out} out_of_scope rows, want 5")
    with checked(violations, "undeclared_step_deletes_nothing"):
        kept, _ = db_migrate._guard_deletions("s", condemned, attrs, no_protected, None)
        if kept.height:
            violations.append("undeclared_step_deletes_nothing: a step without a scope deleted rows")
    with checked(violations, "stageless_only_where_declared"):
        legacy = db_migrate._DELETE_SCOPES["runs:retire_childless_parents"]
        kept, _ = db_migrate._guard_deletions("s", condemned, attrs, no_protected, legacy)
        if kept["run_id"].to_list() != ["d"]:
            violations.append(f"stageless_only_where_declared: kept {kept['run_id'].to_list()}")
    with checked(violations, "every_deleting_step_declares_a_scope"):
        steps = {s for _, s in db_migrate.MlflowMigrator._DELETING_STEPS} | {"runs:failed_runs"}
        if steps - set(db_migrate._DELETE_SCOPES):
            violations.append(f"every_deleting_step_declares_a_scope: {sorted(steps - set(db_migrate._DELETE_SCOPES))}")
        if any(s & db_migrate._EVAL_STAGES for sc in db_migrate._DELETE_SCOPES.values() for s in [sc.stages]):
            violations.append("every_deleting_step_declares_a_scope: a scope admits an eval stage")
    if violations:
        raise AssertionError(
            f"Validation def _guard_deletions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_protected_set_walks_family_not_siblings():
    runs, tags, _, _ = synthetic.eval_stage_fixture()
    protected = set(
        db_migrate._protected_run_ids(runs, tags, db_migrate._manifest_run_ids().collect())["run_id"]
    )
    missing = synthetic.EVAL_PROTECTED - protected
    over = protected & synthetic.EVAL_DELETABLE
    assert not missing and not over, f"missing {sorted(missing)}, over-protected {sorted(over)}"


def test_restore_eval_parents_is_idempotent_and_closed():
    runs, tags, _, _ = synthetic.eval_stage_fixture()
    other = pl.DataFrame(  # a deleted sh4 run NOT on the list stays deleted
        [("other_sh4", "x", "FINISHED", "deleted", "3", None, None, "parent", None)],
        schema=synthetic.RUN_SCHEMA,
        orient="row",
    )
    runs = pl.concat([runs, other])
    tags = pl.concat([tags, pl.DataFrame({"run_id": ["other_sh4"], "key": ["stage"], "value": ["sh4"]})])
    violations: list[str] = []
    first = db_migrate_transforms._find_eval_parents_to_restore(runs, tags)
    with checked(violations, "restores_exactly_the_two"):
        if set(first["run_id"]) != {synthetic.SH4_XLMR, synthetic.SH4_MBERT} or set(first["lc"]) != {"active"}:
            violations.append(f"restores_exactly_the_two: {first.to_dicts()}")
    with checked(violations, "provenance_tag"):
        prov = db_migrate_transforms._restore_provenance_tags(first)
        if set(prov["key"]) != {"lifecycle_stage__source"} or set(prov["value"]) != {
            "restore:eval_parent_retired_as_childless"
        }:
            violations.append(f"provenance_tag: {prov.to_dicts()}")
    with checked(violations, "second_pass_no_op"):
        again = db_migrate_transforms._find_eval_parents_to_restore(runs.update(first, on="run_id"), tags)
        if again.height:
            violations.append(f"second_pass_no_op: {again.to_dicts()}")
    with checked(violations, "stage_mismatch_not_restored"):
        retagged = tags.with_columns(
            pl.when((pl.col("run_id") == synthetic.SH4_MBERT) & (pl.col("key") == "stage"))
            .then(pl.lit("sh3"))
            .otherwise(pl.col("value"))
            .alias("value")
        )
        if synthetic.SH4_MBERT in db_migrate_transforms._find_eval_parents_to_restore(runs, retagged)["run_id"]:
            violations.append("stage_mismatch_not_restored: restored a run whose stage changed")
    if violations:
        raise AssertionError(
            f"Validation def _find_eval_parents_to_restore failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_inject_restores_only_deleted_runs(monkeypatch):
    violations: list[str] = []
    batched = MagicMock()
    monkeypatch.setattr(db_migrate, "execute_batch", batched)
    empty_id = pl.DataFrame(schema={"run_id": pl.String})
    kv = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.String})
    status = pl.DataFrame(schema={"run_id": pl.String, "status": pl.String, "ended": pl.Datetime})
    metric = pl.DataFrame(schema={"run_id": pl.String, "key": pl.String, "value": pl.Float64})
    db_migrate._inject(
        MagicMock(),
        db_migrate._RunLifecycleUpdates(status, status, status, pl.DataFrame(schema={"run_id": pl.String, "lc": pl.String})),
        pl.DataFrame(schema={"run_id": pl.String, "name": pl.String}),
        db_migrate._MetricsDelta(metric, pl.DataFrame(schema={"run_id": pl.String, "key": pl.String}),
                                 pl.DataFrame(schema={**metric.schema, "step": pl.Int64})),
        kv, kv, kv, kv, empty_id, kv,
        pl.DataFrame(schema={"run_id": pl.String, "key": pl.String}),
        restored_runs=pl.DataFrame({"run_id": [synthetic.SH4_MBERT], "lc": ["active"]}),
    )  # fmt: skip
    restores = [c for c in batched.call_args_list if "lifecycle_stage = 'active'" in c.args[1]]
    with checked(violations, "one_restore_update"):
        if not (len(restores) == 1):
            violations.append(f"one_restore_update: one restore UPDATE expected, got {len(restores)}")
    sql, rows = restores[0].args[1], list(restores[0].args[2])
    with checked(violations, "sql_has_and_lifecycle_stage_deleted"):
        if not ("AND lifecycle_stage = 'deleted'" in sql and "deleted_time = NULL" in sql):
            violations.append("sql_has_and_lifecycle_stage_deleted: " + str(sql))
    with checked(violations, "rows"):
        if not (rows == [(synthetic.SH4_MBERT,)]):
            violations.append("rows: " + str(rows))

    if violations:
        raise AssertionError(
            f"Validation def inject_restores_only_deleted_runs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_applied_lr_peak_rewrite_keeps_original():
    runs = pl.DataFrame(
        {"run_id": ["a", "b", "c", "d"], "lc": ["active", "active", "active", "deleted"]}
    )
    params = pl.DataFrame(
        [
            ("a", "model__lr", "3e-05"), ("a", "train__lr_sched", "on"), ("a", "train__lr_sched_peak", "5e-05"),
            ("b", "model__lr", "5.0e-05"), ("b", "train__lr_sched", "on"), ("b", "train__lr_sched_peak", "5e-05"),
            ("c", "model__lr", "3e-05"), ("c", "train__lr_sched", "off"), ("c", "train__lr_sched_peak", "5e-05"),
            ("d", "model__lr", "3e-05"), ("d", "train__lr_sched", "on"), ("d", "train__lr_sched_peak", "5e-05"),
        ],
        schema=synthetic.KV_SCHEMA,
        orient="row",
    )  # fmt: skip
    violations: list[str] = []
    rows = db_migrate_transforms._correct_applied_lr_peak(runs, params)
    with checked(violations, "only_the_differing_scheduler_run"):
        got = sorted(rows.iter_rows())
        want = [("a", "model__lr", "5e-05"), ("a", "model__lr__source", "correction:applied_lr_peak:sampled=3e-05")]
        if got != want:
            violations.append(f"only_the_differing_scheduler_run: {got}")
    with checked(violations, "update_plus_new_marker"):
        new, changed = db_migrate._apply_guessed_backfill("params:applied_lr_peak", rows, params)
        if changed.to_dicts() != [{"run_id": "a", "key": "model__lr", "value": "5e-05"}]:
            violations.append(f"update_plus_new_marker: changed {changed.to_dicts()}")
        if new["key"].to_list() != ["model__lr__source"]:
            violations.append(f"update_plus_new_marker: new {new.to_dicts()}")
    with checked(violations, "idempotent"):
        applied = params.update(changed, on=["run_id", "key"]).vstack(new)
        if db_migrate_transforms._correct_applied_lr_peak(runs, applied).height:
            violations.append("idempotent: a corrected run is proposed again")
    if violations:
        raise AssertionError(
            f"Validation def _correct_applied_lr_peak failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _pr_frames():
    runs, tags, _, raw = synthetic.eval_stage_fixture()
    restored = db_migrate_transforms._find_eval_parents_to_restore(runs, tags)
    return runs.update(restored, on="run_id"), tags, db_migrate._latest_metrics(raw)


def test_pr_auc_candidates_skip_replicates_and_existing_keys():
    violations: list[str] = []
    runs, tags, metrics = _pr_frames()
    got = set(db_migrate._find_pr_auc_backfill_candidates(runs, tags, metrics)["run_id"])
    # xlmr sh4 already has test__pr_auc__, e_rep_sh4 is a replicate, e_uh4_nopred has no
    # predictions_logged, tf4 (old pr_auc_{lang}) is not an sh4/uh4 run.
    with checked(violations, "got"):
        if not (got == {synthetic.SH4_MBERT, "e_uh4"}):
            violations.append("got: " + str(got))
    unrestored = synthetic.eval_stage_fixture()[0]
    got = set(db_migrate._find_pr_auc_backfill_candidates(unrestored, tags, metrics)["run_id"])
    with checked(violations, "still_deleted_run_not_candidate"):
        if not (got == {"e_uh4"}):
            violations.append(f"still_deleted_run_not_candidate: a still-deleted run must not be a candidate: {got}")

    if violations:
        raise AssertionError(
            f"Validation def pr_auc_candidates_skip_replicates_and_existing_keys failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_pr_auc_backfill_logs_only_runs_with_proba():
    runs, tags, metrics = _pr_frames()
    candidates = db_migrate._find_pr_auc_backfill_candidates(runs, tags, metrics).sort("run_id")
    with_proba = {"type": {"y_true": np.array([0, 1]), "y_pred": np.array([0, 1]), "proba": np.eye(2)}}
    without = {"type": {"y_true": np.array([0, 1]), "y_pred": np.array([0, 1])}}
    preds = {synthetic.SH4_MBERT: with_proba, "e_uh4": without}
    fetch = MagicMock(side_effect=lambda client, rid: preds[rid])
    violations: list[str] = []
    with checked(violations, "dry_run_never_logs"):
        client, log_curves = MagicMock(), MagicMock(return_value={"k": 1.0})
        out = db_migrate._backfill_pr_auc(candidates, client, write=False, fetch=fetch, log_curves=log_curves)
        if log_curves.called or client.set_tag.called:
            violations.append("dry_run_never_logs: wrote in a dry run")
        if out["would_log"] != [synthetic.SH4_MBERT] or out["no_proba"] != ["e_uh4"]:
            violations.append(f"dry_run_never_logs: {out}")
    with checked(violations, "write_logs_and_tags_with_proba_only"):
        client, log_curves = MagicMock(), MagicMock(return_value={"k": 1.0})
        out = db_migrate._backfill_pr_auc(candidates, client, write=True, fetch=fetch, log_curves=log_curves)
        if out["logged"] != [synthetic.SH4_MBERT] or out["no_proba"] != ["e_uh4"]:
            violations.append(f"write_logs_and_tags_with_proba_only: {out}")
        if [c.kwargs["run_id"] for c in log_curves.call_args_list] != [synthetic.SH4_MBERT]:
            violations.append(f"write_logs_and_tags_with_proba_only: logged {log_curves.call_args_list}")
        if [c.args for c in client.set_tag.call_args_list] != [
            (synthetic.SH4_MBERT, "pr_auc__source", "backfill:pr_curves")
        ]:
            violations.append(f"write_logs_and_tags_with_proba_only: tags {client.set_tag.call_args_list}")
    with checked(violations, "one_failure_does_not_stop_the_rest"):
        boom = MagicMock(side_effect=lambda client, rid: (_ for _ in ()).throw(OSError("gone")) if rid == "e_uh4" else preds[rid])
        out = db_migrate._backfill_pr_auc(candidates, MagicMock(), write=True, fetch=boom, log_curves=MagicMock(return_value={}))
        if out["failed"] != ["e_uh4"] or out["logged"] != [synthetic.SH4_MBERT]:
            violations.append(f"one_failure_does_not_stop_the_rest: {out}")
    if violations:
        raise AssertionError(
            f"Validation def _backfill_pr_auc failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_serving_promotion_run_is_protected():
    """A serving-promotion run is childless, top-level and stage-less, so the childless
    finder condemns it and the legacy scope admits it: only the purpose tag saves it."""
    runs, tags, _, _ = synthetic.eval_stage_fixture()
    attrs = db_migrate._run_scope_attrs(runs, tags, _EXPERIMENTS)
    scope = db_migrate._DELETE_SCOPES["runs:retire_childless_parents"]
    condemned = db_migrate_transforms._find_childless_parents(runs)
    no_manifests = pl.DataFrame({"run_id": []}, schema={"run_id": pl.String})
    violations: list[str] = []
    with checked(violations, "condemned_and_in_scope_without_the_tag"):
        if "e_promote" not in condemned["run_id"]:
            violations.append("condemned_and_in_scope_without_the_tag: the finder no longer condemns it")
        untagged = tags.filter(~((pl.col("run_id") == "e_promote") & (pl.col("key") == "purpose")))
        bare = db_migrate._protected_run_ids(runs, untagged, no_manifests)
        kept, _ = db_migrate._guard_deletions("runs:retire_childless_parents", condemned, attrs, bare, scope)
        if "e_promote" not in kept["run_id"]:
            violations.append("condemned_and_in_scope_without_the_tag: fixture does not exercise the guard")
    with checked(violations, "protected_with_the_tag"):
        protected = db_migrate._protected_run_ids(runs, tags, no_manifests)
        kept, report = db_migrate._guard_deletions(
            "runs:retire_childless_parents", condemned, attrs, protected, scope
        )
        if "e_promote" in kept["run_id"]:
            violations.append("protected_with_the_tag: serving-promotion run would be retired")
        if "e_sh3_empty" not in kept["run_id"]:
            violations.append("protected_with_the_tag: positive control e_sh3_empty no longer retired")
    if violations:
        raise AssertionError(
            f"Validation def _guard_deletions (serving promotion run) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
