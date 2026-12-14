"""Tests for src/tracking/mlflow_db.py::load_cross_pass_scores, and ensure_experiment /
mark_run_failed on a scratch store.

Cross-seed-agreement-aware family selection (from the TF-IDF
sweep-tightening analysis) needs every historical per-pass score for a (corpus, head, model_name): this is an
MLflow-SDK search_runs query, mocked here rather than hitting a real tracking DB.
"""

from unittest.mock import MagicMock

from src.tracking import mlflow_db
from src.tracking.mlflow_db import ensure_experiment, load_cross_pass_scores, mark_run_failed
from tests.conftest import checked


def test_ensure_experiment_and_mark_run_failed_on_the_passed_client(mlflow_scratch_client, tmp_path):
    violations: list[str] = []
    client = mlflow_scratch_client

    with checked(violations, "created_under_the_artifact_root"):
        exp_id = ensure_experiment(client, "scratch_exp")
        got = client.get_experiment(exp_id).artifact_location
        want = (mlflow_db.MLFLOW_ARTIFACT_ROOT / "scratch_exp").as_uri()
        if got != want or not str(mlflow_db.MLFLOW_ARTIFACT_ROOT).startswith(str(tmp_path)):
            violations.append(f"created_under_the_artifact_root: expected {want}, got {got}")
    with checked(violations, "existing_and_deleted_reused"):
        client.delete_experiment(exp_id)
        again = ensure_experiment(client, "scratch_exp")
        stage = client.get_experiment(again).lifecycle_stage
        if again != exp_id or stage != "active":
            violations.append(f"existing_and_deleted_reused: expected {exp_id} active, got {again} {stage}")
    with checked(violations, "mark_run_failed_sets_failed"):
        run_id = client.create_run(exp_id).info.run_id
        mark_run_failed(client, run_id)
        if client.get_run(run_id).info.status != "FAILED":
            violations.append(f"mark_run_failed_sets_failed: got {client.get_run(run_id).info.status}")
    with checked(violations, "mark_run_failed_never_raises"):
        broken = MagicMock()
        broken.set_terminated.side_effect = ConnectionError("tunnel dropped")
        mark_run_failed(broken, "r1")  # must only log

    if violations:
        raise AssertionError(
            f"Validation def ensure_experiment failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_setup_mlflow_turns_off_uv_detection_unless_set(monkeypatch):
    """log_model's `uv export` attempt finds no uv here and logged two fallback warnings per model;
    setup_mlflow defaults MLFLOW_UV_AUTO_DETECT off, and an explicit value still wins."""
    import mlflow  # pylint: disable=import-outside-toplevel

    violations: list[str] = []
    monkeypatch.setattr(mlflow_db, "build_pg_uri", lambda: "sqlite:///unused.db")
    monkeypatch.setattr(mlflow_db, "ensure_experiment", lambda client, name: "exp-1")
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "MlflowClient", MagicMock)
    monkeypatch.setattr(mlflow, "set_experiment", lambda **kw: None)

    monkeypatch.delenv("MLFLOW_UV_AUTO_DETECT", raising=False)
    with checked(violations, "defaults_off"):
        mlflow_db.setup_mlflow("scratch_exp")
        got = mlflow_db.os.environ.get("MLFLOW_UV_AUTO_DETECT")
        if got != "false":
            violations.append(f"defaults_off: an unset MLFLOW_UV_AUTO_DETECT must become 'false', got {got!r}")
    monkeypatch.setenv("MLFLOW_UV_AUTO_DETECT", "true")
    with checked(violations, "explicit_value_wins"):
        mlflow_db.setup_mlflow("scratch_exp")
        got = mlflow_db.os.environ.get("MLFLOW_UV_AUTO_DETECT")
        if got != "true":
            violations.append(f"explicit_value_wins: an explicit MLFLOW_UV_AUTO_DETECT must be kept, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def setup_mlflow_turns_off_uv_detection_unless_set failed with {len(violations)} "
            "error(s):\n" + "\n".join(violations)
        )


# ── setup and cross-pass scores ───────────────────────────────────────────────────────────────


def _run(metrics: dict):
    run = MagicMock()
    run.data.metrics = metrics
    return run


def _pass(mean: float, std: float = 0.01):
    """A post-rewrite pass: mean plus the __s companion every such pass logs."""
    return _run({"f1__priority__all__m": mean, "f1__priority__all__s": std})


def _call(client, **overrides):
    kwargs = {
        "experiment_id": "exp",
        "corpus": "multi_lang",
        "head": "priority",
        "model_name": "svm",
        "stage": "tf3",
        "metric_key": "f1__priority__all__m",
    }
    kwargs.update(overrides)
    return load_cross_pass_scores(client, **kwargs)


def test_load_cross_pass_scores_extracts_available_metric_values():
    violations: list[str] = []
    client = MagicMock()
    client.search_runs.return_value = [_pass(0.80), _pass(0.82)]
    with checked(violations, "every_run_carrying_metric_contribute"):
        if not (_call(client) == [0.80, 0.82]):
            violations.append("every_run_carrying_metric_contribute: every run carrying the metric must contribute its value, in run order")

    client.search_runs.return_value = [
        _pass(0.80),
        _run({}),  # run without the metric logged (e.g. a failed pass)
    ]
    with checked(violations, "run_missing_metric_failed_pass_skipped"):
        if not (_call(client) == [0.80]):
            violations.append("run_missing_metric_failed_pass_skipped: a run missing the metric (e.g. a failed pass) must be skipped, not raise or insert a placeholder")

    client.search_runs.return_value = []
    with checked(violations, "no_matching_runs_yield_empty_list_not"):
        if not (_call(client) == []):
            violations.append("no_matching_runs_yield_empty_list_not: no matching runs must yield an empty list, not raise")

    if violations:
        raise AssertionError(
            f"Validation def load_cross_pass_scores_extracts_available_metric_values failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_load_cross_pass_scores_excludes_passes_without_a_measured_std():
    """Pre-rewrite tf3 passes logged the same __m key from a single-fold search
    selected by raw-mean argmax, and carry no __s companion. Pooling them into
    cross_pass_mean/_std would mix incomparable estimators into family selection
    - the decision cross-pass selection exists
    to protect. See the function's own docstring."""
    violations: list[str] = []
    client = MagicMock()
    client.search_runs.return_value = [
        _run({"f1__priority__all__m": 0.80}),  # legacy: mean only
        _pass(0.82),  # post-rewrite: mean + std
    ]
    with checked(violations, "pass_with_no_measured_std_pre_rewrite"):
        if not (_call(client) == [0.82]):
            violations.append("pass_with_no_measured_std_pre_rewrite: a pass with no measured std is pre-rewrite and must not be pooled")

    client.search_runs.return_value = [
        _run({"f1__priority__all__m": 0.80}),
        _run({"f1__priority__all__m": 0.79}),
    ]
    with checked(violations, "all_legacy_history_yield_no_cross_pass"):
        if not (_call(client) == []):
            violations.append("all_legacy_history_yield_no_cross_pass: an all-legacy history must yield no cross-pass evidence, so TF3Stage falls back to "
                "this pass's own within-pass stability-adjusted score (n_cross_pass<=1 branch)")

    # n_splits is NOT the discriminator: some legacy passes were invoked with
    # --n_splits 5 but still used StratifiedShuffleSplit + raw-mean selection,
    # and logged no std either way. Only the __s companion separates them.
    client.search_runs.return_value = [_run({"f1__priority__all__m": 0.80, "n_splits": 5.0})]
    with checked(violations, "legacy_pass_excluded_on_missing_std"):
        if not (_call(client) == []):
            violations.append("legacy_pass_excluded_on_missing_std: a legacy pass is excluded on the missing std, regardless of its n_splits")

    if violations:
        raise AssertionError(
            f"Validation def load_cross_pass_scores_excludes_passes_without_a_measured_std failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_load_cross_pass_scores_filters_by_stage_corpus_head_model_and_run_name():
    """No run_name is passed -- the default (None) must apply no mlflow.runName
    filter at all, since TF3Stage now logs on the (head, model) parent directly
    rather than a nested trial__eval child (see load_cross_pass_scores'
    docstring)."""
    violations: list[str] = []
    client = MagicMock()
    client.search_runs.return_value = []

    load_cross_pass_scores(
        client,
        experiment_id="exp123",
        corpus="linux_bugs",
        head="l2",
        model_name="cnb",
        stage="tf3",
        metric_key="f1__l2__all__m",
    )

    _, kwargs = client.search_runs.call_args
    with checked(violations, "query_scope_search_runs_requested"):
        if not (kwargs["experiment_ids"] == ["exp123"]):
            violations.append("query_scope_search_runs_requested: the query must scope search_runs to the requested experiment")
    filter_string = kwargs["filter_string"]
    with checked(violations, "filter_restrict_runs_requested_stage_tag"):
        if not ("tags.stage = 'tf3'" in filter_string):
            violations.append("filter_restrict_runs_requested_stage_tag: the filter must restrict runs to the requested stage tag")
    with checked(violations, "filter_restrict_runs_requested_corpus"):
        if not ("tags.corpus = 'linux_bugs'" in filter_string):
            violations.append("filter_restrict_runs_requested_corpus: the filter must restrict runs to the requested corpus tag")
    with checked(violations, "filter_restrict_runs_requested_head_tag"):
        if not ("tags.head = 'l2'" in filter_string):
            violations.append("filter_restrict_runs_requested_head_tag: the filter must restrict runs to the requested head tag")
    with checked(violations, "filter_restrict_runs_requested_model"):
        if not ("tags.model_name = 'cnb'" in filter_string):
            violations.append("filter_restrict_runs_requested_model: the filter must restrict runs to the requested model_name tag")
    with checked(violations, "omitting_run_name_apply_no_mlflow"):
        if not ("mlflow.runName" not in filter_string):
            violations.append("omitting_run_name_apply_no_mlflow: omitting run_name must apply no mlflow.runName filter by default")

    if violations:
        raise AssertionError(
            f"Validation def load_cross_pass_scores_filters_by_stage_corpus_head_model_and_run_name failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_load_cross_pass_scores_explicit_run_name_still_filters_by_it():
    """An explicit run_name is still honored, for a caller that needs the old
    narrower filter (e.g. selecting a pre-rewrite trial__eval child)."""
    client = MagicMock()
    client.search_runs.return_value = []

    load_cross_pass_scores(
        client,
        experiment_id="exp123",
        corpus="linux_bugs",
        head="l2",
        model_name="cnb",
        stage="tf3",
        metric_key="f1__l2__all__m",
        run_name="trial__eval",
    )

    _, kwargs = client.search_runs.call_args
    filter_string = kwargs["filter_string"]
    assert "tags.`mlflow.runName` = 'trial__eval'" in filter_string, (
        "an explicit run_name must still narrow the filter by mlflow.runName"
    )
