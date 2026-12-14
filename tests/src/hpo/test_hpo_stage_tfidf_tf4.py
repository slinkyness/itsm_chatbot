"""
Tests for src/hpo/hpo_stage_tfidf.py::TF4Stage.

TF4Stage is the only tf-idf stage that touches the test split -- including the
PR-curve and per-language F1 reporting moved here from TF3Stage (TF-IDF
sweep-tightening analysis). It reads each head's tf3
winner from checkpoints/{corpus}/tfidf/best_{head}.pkl, verified through the
manifest beside it (the sh4/uh4 mechanism). Mocks mlflow, joblib, TFIDFDataset,
src.evaluation.scoring.evaluate/plot_pr_curve and the MLflow client; the checkpoint
directory and fig/ are redirected to tmp_path.
"""

import hashlib
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.schema.checkpoint_layout import write_checkpoint_manifest
from src.hpo.hpo_stage_tfidf import TF4Stage
from tests.conftest import checked
from tests.src.model.conftest import build_trainable_dataset as _s4_dataset
from tests.src.model.conftest import configure_mlflow_run_ctx, track_run_nesting_depth


def _fake_pipeline(with_predict_proba=True):
    pipeline = MagicMock()
    pipeline.predict.side_effect = lambda texts: np.zeros(len(texts), dtype=int)
    pipeline.predict_proba.side_effect = lambda texts: np.full((len(texts), 2), 0.5)
    pipeline.classes_ = np.array([0, 1])
    if not with_predict_proba:
        del pipeline.predict_proba
    return pipeline


def _s4_kwargs(**overrides):
    kwargs = dict(
        corpus="multi_lang",
        label_cols=["priority"],
        experiment_id="exp",
    )
    kwargs.update(overrides)
    return kwargs


def _write_canonical(ckpt_root, head="priority", content=b"x" * 123, run_id="tf3-run"):
    """tf3's output for one head: best_{head}.pkl + its verification manifest."""
    path = ckpt_root / "multi_lang" / "tfidf" / f"best_{head}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    write_checkpoint_manifest(path, run_id, "tf3")
    return path


@pytest.fixture()
def s4_mocks(tmp_path):
    with (
        patch("src.hpo.hpo_stage_tfidf.mlflow") as mock_mlflow,
        patch("src.hpo.hpo_stage_tfidf.TfidfHPOStage._mlflow_client") as mock_client_fn,
        patch("src.hpo.hpo_stage_tfidf.TFIDFDataset") as mock_ds_cls,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="eval-run-id"),
        patch("src.evaluation.scoring.evaluate") as mock_evaluate,
        patch("src.evaluation.scoring_pr_curves.plot_pr_curve") as mock_plot,
        patch("src.hpo.hpo_stage_tfidf.joblib") as mock_joblib,
        patch("src.hpo.hpo_stage_tfidf.model_predictions") as mock_predictions,
        # phase 4's validation slice -- the real one reads the train parquet
        patch("src.evaluation.scoring.validation_row_ids", return_value=np.array([0, 1])),
        patch("src.hpo.hpo_stage_tfidf.CHECKPOINTS_DIR", tmp_path / "checkpoints"),
        patch("src.hpo.hpo_stage_tfidf.FIG_DIR", tmp_path / "fig"),
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        mock_client_fn.return_value = MagicMock()
        mock_evaluate.return_value = {
            "model": "m",
            "accuracy": 1.0,
            "macro_f1": 0.9,
            "weighted_f1": 0.9,
        }
        mock_joblib.load.return_value = _fake_pipeline()
        canonical = _write_canonical(tmp_path / "checkpoints")
        yield {
            "mlflow": mock_mlflow,
            "ds_cls": mock_ds_cls,
            "evaluate": mock_evaluate,
            "plot_pr_curve": mock_plot,
            "joblib": mock_joblib,
            "predictions": mock_predictions,
            "canonical": canonical,
            "ckpt_root": tmp_path / "checkpoints",
            "fig_dir": tmp_path / "fig",
        }


def test_tf4stage_skips_head_when_precondition_missing(s4_mocks):
    """A head is skipped, producing no results, whenever any of TF4Stage's
    preconditions for evaluating it is missing -- no canonical tf3 checkpoint,
    a checkpoint whose manifest is missing or no longer verifies, or no valid
    (trainable) test rows for the head."""
    violations: list[str] = []
    canonical = s4_mocks["canonical"]
    ckpt_root = s4_mocks["ckpt_root"]

    with checked(violations, "no_checkpoint"):
        canonical.unlink()
        s4_mocks["ds_cls"].load.return_value = _s4_dataset(trainable=True)

        results = TF4Stage(**_s4_kwargs()).run()

        if results != []:
            violations.append(f"no_checkpoint: a head with no tf3 checkpoint must be skipped, got {results!r}")
        if s4_mocks["evaluate"].called:
            violations.append("no_checkpoint: evaluate must not be called")

    with checked(violations, "missing_manifest"):
        _write_canonical(ckpt_root).with_name("best_priority.manifest.json").unlink()

        results = TF4Stage(**_s4_kwargs()).run()

        if results != []:
            violations.append(f"missing_manifest: a checkpoint with no manifest must be skipped, got {results!r}")
        if s4_mocks["joblib"].load.called:
            violations.append("missing_manifest: joblib.load must not be called")

    with checked(violations, "sha256_mismatch"):
        # manifest still names the old bytes
        _write_canonical(ckpt_root).write_bytes(b"regenerated-after-tf3")

        results = TF4Stage(**_s4_kwargs()).run()

        if results != []:
            violations.append(f"sha256_mismatch: a checkpoint whose sha256 no longer matches its manifest must be skipped, got {results!r}")
        if s4_mocks["joblib"].load.called:
            violations.append("sha256_mismatch: joblib.load must not be called")

    with checked(violations, "no_valid_test_rows"):
        _write_canonical(ckpt_root)
        s4_mocks["ds_cls"].load.return_value = _s4_dataset(trainable=False)

        results = TF4Stage(**_s4_kwargs()).run()

        if results != []:
            violations.append(f"no_valid_test_rows: a head with no valid (trainable) test rows must be skipped, got {results!r}")
        if s4_mocks["evaluate"].called:
            violations.append("no_valid_test_rows: evaluate must not be called")

    if violations:
        raise AssertionError(
            f"Validation def test_tf4stage_skips_head_when_precondition_missing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf4stage_happy_path_promotes_and_logs_test_metrics(s4_mocks):
    violations: list[str] = []
    test_ds = _s4_dataset(
        n=12,
        n_classes=3,
        trainable=True,
        texts=[f"t{i}" for i in range(12)],
        lang_ids=np.array([0] * 6 + [1] * 6, dtype=np.int64),
    )
    s4_mocks["ds_cls"].load.return_value = test_ds
    s4_mocks["plot_pr_curve"].return_value = {
        "macro_pr_auc": 0.8,
        "per_class_pr_auc": {},
        "per_lang_pr_auc": {},
    }
    results = TF4Stage(**_s4_kwargs()).run()

    with checked(violations, "happy_path_produce_exactly_one_result"):
        if not (len(results) == 1):
            violations.append("happy_path_produce_exactly_one_result: the happy path must produce exactly one result for the one trainable head")
    with checked(violations, "result_tagged_with_head_was_computed_for"):
        if not (results[0]["head"] == "priority"):
            violations.append("result_tagged_with_head_was_computed_for: the result must be tagged with the head it was computed for")
    s4_mocks["evaluate"].assert_called_once()
    s4_mocks["plot_pr_curve"].assert_called_once()
    # the staged PR-curve PNG goes to fig/, named by the evaluated model's sha256 (the
    # manifest's), so another model's curve can't overwrite it
    png_path = s4_mocks["plot_pr_curve"].call_args.args[-1]
    sha = hashlib.sha256(s4_mocks["canonical"].read_bytes()).hexdigest()
    with checked(violations, "pr_curve_written_under_content_hash_name"):
        if not (png_path == s4_mocks["fig_dir"] / f"multi_lang_priority_tfidf_pr_curve_{sha[:10]}.png"):
            violations.append(f"pr_curve_written_under_content_hash_name: the PR curve must be written under its content-hash name, got {png_path}")
    s4_mocks["mlflow"].sklearn.log_model.assert_called_once()
    test_call, val_call = s4_mocks["predictions"].log_predictions_artifact.call_args_list
    logged_predictions = test_call.args[0]
    with checked(violations, "logged_true_predictions_for_significance"):
        if not (set(logged_predictions["priority"]["y_true"]) <= set(test_ds.labels["priority"])):
            violations.append("logged_true_predictions_for_significance: logged y_true predictions for significance testing must only contain labels actually present in the test dataset")
    # F1: probabilities widened to the head's full class count (multi_lang priority = 3)
    with checked(violations, "test_predictions_carry_one_probability"):
        if not (logged_predictions["priority"]["proba"].shape == (len(test_ds), 3)):
            violations.append("test_predictions_carry_one_probability: test predictions must carry one probability row per test row, got "
                f"{logged_predictions['priority']['proba'].shape}")
    # validation slice predictions for soft-voting weights, logged under their own split
    with checked(violations, "second_predictions_artifact_val_split"):
        if not (val_call.kwargs["split"] == "val"):
            violations.append("second_predictions_artifact_val_split: the second predictions artifact must be the val split")
    with checked(violations, "val_predictions_carry_their_row_ids"):
        if not (val_call.args[0]["priority"]["row_id"].tolist() == [0, 1]):
            violations.append("val_predictions_carry_their_row_ids: val predictions must carry their row ids, got "
                f"{val_call.args[0]['priority']['row_id'].tolist()}")
    logged_metrics = s4_mocks["mlflow"].log_metrics.call_args[0][0]
    with checked(violations, "uninformed_baseline_majority_accuracy"):
        if not (0.0 <= logged_metrics["test__accuracy__priority__all__bm"] <= 1.0):
            violations.append("uninformed_baseline_majority_accuracy: uninformed-baseline majority-accuracy must be logged alongside the real test metrics")
    with checked(violations, "uninformed_baseline_random_guess_macro"):
        if not (0.0 <= logged_metrics["test__f1__priority__all__br"] <= 1.0):
            violations.append("uninformed_baseline_random_guess_macro: uninformed-baseline random-guess macro-F1 must be logged alongside the real test metrics")
    with checked(violations, "per_language_baseline_metrics_logged_at"):
        if not ("test__accuracy__priority__en__bm" in logged_metrics):
            violations.append("per_language_baseline_metrics_logged_at: per-language baseline metrics must be logged at the same lang grain as lang_f1_metrics")
    with checked(violations, "per_language_bootstrap_test_metrics"):
        if not ("test__f1__priority__de__br" in logged_metrics):
            violations.append("per_language_bootstrap_test_metrics: per-language bootstrap test metrics must be logged")
    with checked(violations, "artefact_bytes_on_disk_size_canonical"):
        if not (logged_metrics["artefact_bytes"] == 123.0):
            violations.append("artefact_bytes_on_disk_size_canonical: artefact_bytes must be the on-disk size of the canonical checkpoint file")
    with checked(violations, "param_count_for_un_configured_magicmock"):
        if not (logged_metrics["param_count"] == 0.0):
            violations.append("param_count_for_un_configured_magicmock: param_count for an un-configured MagicMock pipeline (no named_steps content) must be 0, not raise")

    if violations:
        raise AssertionError(
            f"Validation def tf4stage_happy_path_promotes_and_logs_test_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf4stage_footprint_metrics_skipped_when_model_file_unreadable(s4_mocks):
    """An unreadable checkpoint file at footprint time must warn and skip both
    metrics, not abort the head."""
    violations: list[str] = []
    test_ds = _s4_dataset(n=12, n_classes=3, trainable=True, texts=[f"t{i}" for i in range(12)])
    s4_mocks["ds_cls"].load.return_value = test_ds

    with (
        patch("src.hpo.hpo_stage_tfidf.model_footprint.artefact_bytes", side_effect=OSError("gone")),
        patch("utils.logging_setup.model_logger") as mock_log,
    ):
        results = TF4Stage(**_s4_kwargs()).run()

    with checked(violations, "missing_footprint_file_not_abort_head"):
        if not (len(results) == 1):
            violations.append("missing_footprint_file_not_abort_head: a missing footprint file must not abort the head's result")
    logged_metrics = s4_mocks["mlflow"].log_metrics.call_args[0][0]
    with checked(violations, "unreadable_model_file_not_log_artefact"):
        if not ("artefact_bytes" not in logged_metrics):
            violations.append("unreadable_model_file_not_log_artefact: an unreadable model file must not log artefact_bytes")
    with checked(violations, "unreadable_model_file_not_log_param"):
        if not ("param_count" not in logged_metrics):
            violations.append("unreadable_model_file_not_log_param: an unreadable model file must not log param_count")
    with checked(violations, "missing_footprint_file_log_warning"):
        if not (any("footprint" in str(c.args[0]) for c in mock_log.warning.call_args_list)):
            violations.append("missing_footprint_file_log_warning: a missing footprint file must log a warning naming it")

    if violations:
        raise AssertionError(
            f"Validation def tf4stage_footprint_metrics_skipped_when_model_file_unreadable failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf4stage_pr_curve_handling(s4_mocks):
    """TF4Stage's PR-curve step is best-effort: skipped outright when the
    test split only has one language (a PR curve needs >=2 to compare), and
    swallowed (not raised) when plotting itself fails."""
    violations: list[str] = []

    with checked(violations, "single_test_language_skips_pr_curve"):
        test_ds = _s4_dataset(
            n=9,
            n_classes=3,
            trainable=True,
            texts=[f"t{i}" for i in range(9)],
            lang_ids=np.zeros(9, dtype=np.int64),  # only 1 language present
        )
        s4_mocks["ds_cls"].load.return_value = test_ds

        TF4Stage(**_s4_kwargs()).run()

        if s4_mocks["plot_pr_curve"].called:
            violations.append("single_test_language_skips_pr_curve: plot_pr_curve must not be called with only one test language")

    with checked(violations, "pr_curve_exception_swallowed"):
        test_ds = _s4_dataset(
            n=12,
            n_classes=3,
            trainable=True,
            texts=[f"t{i}" for i in range(12)],
            lang_ids=np.array([0] * 6 + [1] * 6, dtype=np.int64),
        )
        s4_mocks["ds_cls"].load.return_value = test_ds
        s4_mocks["plot_pr_curve"].side_effect = RuntimeError("plot failed")

        results = TF4Stage(**_s4_kwargs()).run()  # must not raise

        if len(results) != 1:
            violations.append(f"pr_curve_exception_swallowed: a PR-curve plotting exception must be swallowed, not abort the head's result, got {results!r}")

    if violations:
        raise AssertionError(
            f"Validation def test_tf4stage_pr_curve_handling failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf4stage_never_nests_a_run_inside_another_nested_run(s4_mocks):
    """Same invariant guarded for TF1/TF2/TF3 in test_hpo_stage_tfidf_search.py:
    the tree is exactly two levels deep. TF4Stage's own nested run is the
    promote__{head} child under the eval parent: it must never itself
    contain a further nested=True run."""
    depth = track_run_nesting_depth(s4_mocks["mlflow"])
    s4_mocks["ds_cls"].load.return_value = _s4_dataset(trainable=True)

    TF4Stage(**_s4_kwargs()).run()

    assert depth[1] <= 1, (
        f"TF4Stage.run() must never nest a run inside another already-open nested=True "
        f"run — max nesting depth observed was {depth[1]}, expected <= 1"
    )
