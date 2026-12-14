"""
Tests for src/hpo/hpo_stage_transformer.py's SH4Stage/UH4Stage.run() and the
shared TransformerStageCore._attempt_eval_and_promote helper both call.

Added alongside the code-smell remediation that collapsed SH4Stage/UH4Stage's near-identical 8-step
eval-and-promote sequences into _eval_and_promote, neither class had
dedicated test coverage before this, only passing mentions in
tests/model_service/ fixture docstrings. These tests exist specifically to
pin down that refactor's behavior (missing-checkpoint short-circuit, the
create_corpus_run kwargs each stage passes, the arch tag, and the returned
summary shape), not as a general SH4Stage/UH4Stage feature test suite.
"""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.hpo.hpo_stage_transformer import SH4Stage, UH4Stage
from src.schema.mlflow_naming import REPLICATE_IDX_TAG, REPLICATE_OF_TAG, SOURCE_RUN_ID_TAG
from tests.conftest import checked
from tests.src.model.conftest import configure_mlflow_run_ctx

# phase 4's validation slice, stubbed (the real one reads the train parquet)
VAL_ROWS = np.array([3, 7])
# The relaunch lookup, called by the eval-and-promote step and by the replicates.
LOGGED_RUNS = "src.hpo.transformer_stage_base._logged_eval_runs"
LOGGED_REPLICATE_RUNS = "src.hpo.transformer_stage_replicates._logged_eval_runs"


@pytest.fixture(autouse=True)
def _nothing_logged_yet():
    """Every test starts from an empty tracking store: no sh4/uh4 run of the checkpoint and no
    replicate is logged, so the relaunch skip never fires unless a test asks for it (and the
    lookup never reaches Postgres)."""
    with (
        patch(LOGGED_RUNS, return_value=[]) as mock_logged,
        patch(LOGGED_REPLICATE_RUNS, new=mock_logged),
        patch("src.schema.hpo_stage.HPOStage._mlflow_client", return_value=MagicMock()),
    ):
        yield mock_logged


def _logged_run(**tags: str) -> SimpleNamespace:
    return SimpleNamespace(data=SimpleNamespace(tags=tags))


def _write_stub_checkpoint_with_manifest(ckpt_dir, source_run_id: str, stage: str) -> None:
    """B6: _attempt_eval_and_promote now refuses a checkpoint with no valid
    verification manifest (see checkpoint_layout.read_checkpoint_manifest) --
    every test that writes a stub best_mean.pt directly must also write a matching
    best_mean.manifest.json, the same way sh3/uh3's real promote_checkpoint_pool does."""
    pt_path = ckpt_dir / "best_mean.pt"
    pt_path.write_bytes(b"stub")
    sha256 = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    (ckpt_dir / "best_mean.manifest.json").write_text(
        json.dumps({"run_id": source_run_id, "stage": stage, "sha256": sha256})
    )


def test_missing_checkpoint_returns_empty_list(tmp_path, monkeypatch):
    """Both SH4Stage and UH4Stage go through the same shared
    _attempt_eval_and_promote missing-checkpoint short-circuit."""
    violations: list[str] = []

    with checked(violations, "sh4"):
        monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
        stage = SH4Stage(family="mbert", corpus="multi_lang", device=torch.device("cpu"), experiment_id="exp")
        with patch("src.tracking.mlflow_logging.create_corpus_run") as mock_create:
            result = stage.run()
        if result != []:
            violations.append(f"sh4: no sh3 checkpoint on disk must short-circuit to an empty list, got {result!r}")
        if mock_create.called:
            violations.append(f"sh4: create_corpus_run must not be called, got {mock_create.call_count} call(s)")

    with checked(violations, "uh4"):
        monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
        stage = UH4Stage(family="mbert", corpus="linux_bugs", device=torch.device("cpu"), experiment_id="exp")
        with patch("src.tracking.mlflow_logging.create_corpus_run") as mock_create:
            result = stage.run()
        if result != []:
            violations.append(f"uh4: no uh3 combiner checkpoint on disk must short-circuit to an empty list, got {result!r}")
        if mock_create.called:
            violations.append(f"uh4: create_corpus_run must not be called, got {mock_create.call_count} call(s)")

    if violations:
        raise AssertionError(
            f"Validation def test_missing_checkpoint_returns_empty_list failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _sh4_happy_path_case(tmp_path, monkeypatch, violations: list[str]) -> None:
    case = "sh4"
    ckpt_dir = tmp_path / "multi_lang" / "mbert"
    ckpt_dir.mkdir(parents=True)
    _write_stub_checkpoint_with_manifest(ckpt_dir, "sh3-run-1", "sh3")
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    monkeypatch.setattr("src.evaluation.scoring.validation_row_ids", lambda corpus: VAL_ROWS)

    fake_model = MagicMock()
    with (
        patch("src.hpo.transformer_stage_base.mlflow") as mock_mlflow,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="run-1") as mock_create,
        patch(
            "src.evaluation.model_test_scoring.evaluate_checkpoint_on_test",
            return_value=(
                {"f1__global__all__m": 0.7, "f1__type__all__m": 0.6},
                {"type": {"y_true": np.array([0, 0, 0, 1]), "y_pred": np.array([0, 0, 0, 0])}},
            ),
        ) as mock_eval,
        patch(
            "src.model.training_loop.load_transformer_checkpoint",
            return_value=fake_model,
        ) as mock_load,
        patch("src.evaluation.model_predictions.log_predictions_artifact") as mock_sig,
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        fake_model.to.return_value = fake_model
        fake_model.eval.return_value = fake_model
        stage = SH4Stage(family="mbert", corpus="multi_lang", device=torch.device("cpu"), experiment_id="exp")
        result = stage.run()

    if mock_create.call_count != 1:
        violations.append(f"{case}: create_corpus_run must be called exactly once, got {mock_create.call_count}")
    _, kwargs = mock_create.call_args
    if kwargs["stage"] != "sh4":
        violations.append(f"{case}: parent run must be tagged stage='sh4', got {kwargs['stage']!r}")
    if kwargs["model_family"] != "mbert":
        violations.append(f"{case}: parent run must be tagged model_family='mbert', got {kwargs['model_family']!r}")
    if kwargs["model_name"] != "mbert":
        violations.append(f"{case}: parent run must be tagged model_name='mbert', got {kwargs['model_name']!r}")
    # once on test, once on phase 4's validation slice (for soft-voting weights)
    if mock_eval.call_count != 2:
        violations.append(f"{case}: evaluate_checkpoint_on_test must be called for test + validation, got {mock_eval.call_count}")
    elif "rows" in mock_eval.call_args_list[0].kwargs or not np.array_equal(
        mock_eval.call_args_list[1].kwargs.get("rows"), VAL_ROWS
    ):
        violations.append(f"{case}: the 2nd evaluate_checkpoint_on_test call must score the validation rows, got {mock_eval.call_args_list!r}")
    if mock_eval.call_args.args[0] != "mbert":
        violations.append(f"{case}: eval must be called with family='mbert', got {mock_eval.call_args.args[0]!r}")
    if mock_eval.call_args.args[1] != "multi_lang":
        violations.append(f"{case}: eval must be called with corpus='multi_lang', got {mock_eval.call_args.args[1]!r}")
    # load_transformer_checkpoint(path) now derives family/corpus from the
    # checkpoint path itself (path.parent.parts) rather than taking them as
    # separate positional args -- see src/model/training_loop.py.
    if mock_load.call_args != ((ckpt_dir / "best_mean.pt",), {}):
        violations.append(f"{case}: load_transformer_checkpoint must be called with just the checkpoint path, got {mock_load.call_args!r}")
    if not any(c.args == ("best_for_corpus", "multi_lang") for c in mock_mlflow.set_tag.call_args_list):
        violations.append(f"{case}: must tag best_for_corpus='multi_lang'")
    if not any(c.args == ("source_run_id", "sh3-run-1") for c in mock_mlflow.set_tag.call_args_list):
        violations.append(f"{case}: must tag source_run_id from the checkpoint's verification manifest")
    if mock_mlflow.pytorch.log_model.call_count != 1:
        violations.append(f"{case}: mlflow.pytorch.log_model must be called exactly once, got {mock_mlflow.pytorch.log_model.call_count}")
    _, log_model_kwargs = mock_mlflow.pytorch.log_model.call_args
    if log_model_kwargs["serialization_format"] != "pickle":
        violations.append(f"{case}: log_model must use serialization_format='pickle', got {log_model_kwargs['serialization_format']!r}")
    if [c.kwargs.get("split", "test") for c in mock_sig.call_args_list] != ["test", "val"]:
        violations.append(f"{case}: log_predictions_artifact must log test then val predictions, got {mock_sig.call_args_list!r}")
    if mock_sig.call_args.kwargs["arch"] != "shared":
        violations.append(f"{case}: predictions artifact must be tagged arch='shared', got {mock_sig.call_args.kwargs['arch']!r}")
    expected_result = [
        {"arch": "shared", "family": "mbert", "corpus": "multi_lang", "run_id": "run-1", "f1__global__all__m": 0.7, "f1__type__all__m": 0.6}
    ]
    if result != expected_result:
        violations.append(f"{case}: returned summary must be {expected_result!r}, got {result!r}")
    logged_metrics = mock_mlflow.log_metrics.call_args[0][0]
    # y_true=[0,0,0,1]: majority_accuracy=3/4, K=2 distinct classes so random_macro_f1=1/2.
    for key, expected in (
        ("test__accuracy__type__all__bm", 0.75),
        ("test__f1__type__all__br", 0.5),
        # global is the mean-of-heads aggregate (mirroring f1_mean); with one
        # head present it equals that head's own values.
        ("test__accuracy__global__all__bm", 0.75),
        ("test__f1__global__all__br", 0.5),
    ):
        if logged_metrics[key] != pytest.approx(expected):
            violations.append(f"{case}: logged metric {key} must be {expected}, got {logged_metrics[key]!r}")
    # Model footprint (cost and deployment metrics): the stub
    # checkpoint written by _write_stub_checkpoint_with_manifest is 4 bytes
    # (b"stub"); fake_model is a MagicMock, whose parameters() iterates empty.
    if logged_metrics.get("param_count") != 0.0:
        violations.append(f"{case}: param_count must be logged (0.0 for a MagicMock model), got {logged_metrics.get('param_count')!r}")
    if logged_metrics.get("artefact_bytes") != 4.0:
        violations.append(f"{case}: artefact_bytes must be the stub checkpoint's on-disk size (4), got {logged_metrics.get('artefact_bytes')!r}")
    # SQ4 inference cost: wall time of the test scoring on the eval run itself; no
    # peak VRAM on a CPU device; the device the eval ran on as device_name.
    elapsed = logged_metrics.get("elapsed_seconds")
    if not isinstance(elapsed, float) or elapsed < 0:
        violations.append(f"{case}: elapsed_seconds must be logged as a non-negative float, got {elapsed!r}")
    if "peak_vram_mb" in logged_metrics:
        violations.append(f"{case}: a CPU eval must not log peak_vram_mb, got {logged_metrics['peak_vram_mb']!r}")
    if not any(c.args and c.args[0] == "device_name" and c.args[1] for c in mock_mlflow.set_tag.call_args_list):
        violations.append(f"{case}: must tag device_name, got {mock_mlflow.set_tag.call_args_list!r}")


def _uh4_happy_path_case(tmp_path, monkeypatch, violations: list[str]) -> None:
    case = "uh4"
    # ckpt_family is f"{family}_ensemble" (underscore) -- see
    # TransformerStageCore._attempt_eval_and_promote -- not the hyphenated
    # "mbert-ensemble" model_family TAG used elsewhere (e.g. create_run_kwargs_fn
    # below); the two spellings are deliberately different things.
    ckpt_dir = tmp_path / "linux_bugs" / "mbert_ensemble"
    ckpt_dir.mkdir(parents=True)
    _write_stub_checkpoint_with_manifest(ckpt_dir, "uh3-run-1", "uh3")
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    monkeypatch.setattr("src.evaluation.scoring.validation_row_ids", lambda corpus: VAL_ROWS)

    fake_model = MagicMock()
    with (
        patch("src.hpo.transformer_stage_base.mlflow") as mock_mlflow,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="run-2") as mock_create,
        patch(
            "src.evaluation.model_test_scoring.evaluate_ensemble_on_test",
            return_value=(
                {"f1__global__all__m": 0.5, "f1__l1__all__m": 0.4},
                {"l1": {"y_true": np.array([0, 1, 2]), "y_pred": np.array([0, 0, 0])}},
            ),
        ) as mock_eval,
        patch(
            "src.model.transformer_worker.assemble_ensemble_model",
            return_value=fake_model,
        ) as mock_assemble,
        patch("src.evaluation.model_predictions.log_predictions_artifact") as mock_sig,
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        stage = UH4Stage(family="mbert", corpus="linux_bugs", device=torch.device("cpu"), experiment_id="exp")
        result = stage.run()

    if mock_create.call_count != 1:
        violations.append(f"{case}: create_corpus_run must be called exactly once, got {mock_create.call_count}")
    _, kwargs = mock_create.call_args
    if kwargs["stage"] != "uh4":
        violations.append(f"{case}: parent run must be tagged stage='uh4', got {kwargs['stage']!r}")
    if kwargs["model_family"] != "mbert-ensemble":
        violations.append(f"{case}: parent run must be tagged model_family='mbert-ensemble', got {kwargs['model_family']!r}")
    if kwargs["model_name"] != "mbert":
        violations.append(f"{case}: parent run must be tagged model_name='mbert', got {kwargs['model_name']!r}")
    if kwargs["ensemble_members"] != "mbert":
        violations.append(f"{case}: parent run must be tagged ensemble_members='mbert', got {kwargs['ensemble_members']!r}")
    # once on test, once on phase 4's validation slice (for soft-voting weights)
    if mock_eval.call_count != 2:
        violations.append(f"{case}: evaluate_ensemble_on_test must be called for test + validation, got {mock_eval.call_count}")
    elif "rows" in mock_eval.call_args_list[0].kwargs or not np.array_equal(
        mock_eval.call_args_list[1].kwargs.get("rows"), VAL_ROWS
    ):
        violations.append(f"{case}: the 2nd evaluate_ensemble_on_test call must score the validation rows, got {mock_eval.call_args_list!r}")
    if mock_assemble.call_args != (("mbert", "linux_bugs", torch.device("cpu")), {}):
        violations.append(f"{case}: assemble_ensemble_model must be called with (mbert, linux_bugs, cpu), got {mock_assemble.call_args!r}")
    if not any(c.args == ("source_run_id", "uh3-run-1") for c in mock_mlflow.set_tag.call_args_list):
        violations.append(f"{case}: must tag source_run_id from the checkpoint's verification manifest")
    if mock_mlflow.pytorch.log_model.call_count != 1:
        violations.append(f"{case}: mlflow.pytorch.log_model must be called exactly once, got {mock_mlflow.pytorch.log_model.call_count}")
    _, log_model_kwargs = mock_mlflow.pytorch.log_model.call_args
    if log_model_kwargs["serialization_format"] != "pickle":
        violations.append(f"{case}: log_model must use serialization_format='pickle', got {log_model_kwargs['serialization_format']!r}")
    if [c.kwargs.get("split", "test") for c in mock_sig.call_args_list] != ["test", "val"]:
        violations.append(f"{case}: log_predictions_artifact must log test then val predictions, got {mock_sig.call_args_list!r}")
    if mock_sig.call_args.kwargs["arch"] != "independent":
        violations.append(f"{case}: predictions artifact must be tagged arch='independent', got {mock_sig.call_args.kwargs['arch']!r}")
    expected_result = [
        {"arch": "independent", "family": "mbert", "corpus": "linux_bugs", "run_id": "run-2", "f1__global__all__m": 0.5, "f1__l1__all__m": 0.4}
    ]
    if result != expected_result:
        violations.append(f"{case}: returned summary must be {expected_result!r}, got {result!r}")
    logged_metrics = mock_mlflow.log_metrics.call_args[0][0]
    # y_true=[0,1,2]: balanced 3-class split -> majority_accuracy=1/3, random_macro_f1=1/3.
    for key, expected in (
        ("test__accuracy__l1__all__bm", 1 / 3),
        ("test__f1__l1__all__br", 1 / 3),
        ("test__accuracy__global__all__bm", 1 / 3),
        ("test__f1__global__all__br", 1 / 3),
    ):
        if logged_metrics[key] != pytest.approx(expected):
            violations.append(f"{case}: logged metric {key} must be {expected}, got {logged_metrics[key]!r}")
    if logged_metrics.get("param_count") != 0.0:
        violations.append(f"{case}: param_count must be logged (0.0 for a MagicMock model), got {logged_metrics.get('param_count')!r}")
    if logged_metrics.get("artefact_bytes") != 4.0:
        violations.append(f"{case}: artefact_bytes must be the stub checkpoint's on-disk size (4), got {logged_metrics.get('artefact_bytes')!r}")


def test_happy_path_evaluates_and_promotes(tmp_path, monkeypatch):
    """Both SH4Stage (shared arch) and UH4Stage (independent arch) go through
    the same shared _attempt_eval_and_promote -- this pins its behavior for
    both call shapes: the create_corpus_run kwargs each stage passes, the
    arch tag, and the returned summary shape."""
    violations: list[str] = []

    with checked(violations, "sh4"):
        _sh4_happy_path_case(tmp_path, monkeypatch, violations)

    with checked(violations, "uh4"):
        _uh4_happy_path_case(tmp_path, monkeypatch, violations)

    if violations:
        raise AssertionError(
            f"Validation def test_happy_path_evaluates_and_promotes failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_refuses_checkpoint_without_valid_manifest(tmp_path, monkeypatch):
    """B6: a best_mean.pt with no verification manifest (never promoted by
    promote_checkpoint_pool) must not be evaluated silently. Same short-circuit when a manifest
    exists but its recorded sha256 no longer matches the .pt on disk (regenerated/
    replaced since)."""
    violations: list[str] = []

    with checked(violations, "no_manifest_at_all"):
        ckpt_dir = tmp_path / "multi_lang" / "mbert"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "best_mean.pt").write_bytes(b"stub")  # no manifest written
        monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
        stage = SH4Stage(family="mbert", corpus="multi_lang", device=torch.device("cpu"), experiment_id="exp")
        with patch("src.tracking.mlflow_logging.create_corpus_run") as mock_create:
            result = stage.run()
        if result != []:
            violations.append(f"a checkpoint with no manifest must short-circuit to [], got {result!r}")
        if mock_create.called:
            violations.append("create_corpus_run must not be called when the manifest check refuses")

    with checked(violations, "manifest_hash_mismatch"):
        ckpt_dir = tmp_path / "linux_bugs" / "mbert"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "best_mean.pt").write_bytes(b"stub")
        # sha256 recorded for different bytes than what's actually on disk now.
        (ckpt_dir / "best_mean.manifest.json").write_text(
            json.dumps({"run_id": "stale-run", "stage": "sh3", "sha256": "0" * 64})
        )
        monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
        stage = SH4Stage(family="mbert", corpus="linux_bugs", device=torch.device("cpu"), experiment_id="exp")
        with patch("src.tracking.mlflow_logging.create_corpus_run") as mock_create:
            result = stage.run()
        if result != []:
            violations.append(f"a hash-mismatched manifest must short-circuit to [], got {result!r}")
        if mock_create.called:
            violations.append("create_corpus_run must not be called when the manifest hash mismatches")

    if violations:
        raise AssertionError(
            f"Validation def test_refuses_checkpoint_without_valid_manifest failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_allow_unlinked_checkpoint_overrides_the_manifest_refusal(tmp_path, monkeypatch):
    """B6: --allow-unlinked-checkpoint (args.allow_unlinked_checkpoint) must let a
    checkpoint with no valid manifest proceed anyway, e.g. one re-materialised by hand
    without re-running sh3."""
    violations: list[str] = []
    from types import SimpleNamespace

    ckpt_dir = tmp_path / "multi_lang" / "mbert"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "best_mean.pt").write_bytes(b"stub")  # no manifest
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)

    fake_model = MagicMock()
    with (
        patch("src.hpo.transformer_stage_base.mlflow") as mock_mlflow,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="run-3") as mock_create,
        patch(
            "src.evaluation.model_test_scoring.evaluate_checkpoint_on_test",
            return_value=(
                {"f1__global__all__m": 0.7, "f1__type__all__m": 0.6},
                {"type": {"y_true": np.array([0, 0, 0, 1]), "y_pred": np.array([0, 0, 0, 0])}},
            ),
        ),
        patch("src.model.training_loop.load_transformer_checkpoint", return_value=fake_model),
        patch("src.evaluation.model_predictions.log_predictions_artifact"),
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        fake_model.to.return_value = fake_model
        fake_model.eval.return_value = fake_model
        stage = SH4Stage(
            family="mbert",
            corpus="multi_lang",
            device=torch.device("cpu"),
            experiment_id="exp",
            args=SimpleNamespace(allow_unlinked_checkpoint=True),
        )
        result = stage.run()

    with checked(violations, "override_let_evaluation_proceed_create"):
        if not (mock_create.call_count == 1):
            violations.append("override_let_evaluation_proceed_create: the override must let evaluation proceed to create_corpus_run")
    with checked(violations, "override_produce_real_summary_not"):
        if not (result != []):
            violations.append("override_produce_real_summary_not: the override must produce a real summary, not the refusal short-circuit")
    with checked(violations, "with_no_manifest_there_no_source_run_id"):
        if not (not any(
                c.args and c.args[0] == "source_run_id" for c in mock_mlflow.set_tag.call_args_list
            )):
            violations.append("with_no_manifest_there_no_source_run_id: with no manifest there is no source_run_id to tag, override or not")

    if violations:
        raise AssertionError(
            f"Validation def allow_unlinked_checkpoint_overrides_the_manifest_refusal failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_replicate_run_logs_cost_metrics_and_device_name():
    """A seed replicate's run carries its whole cost (retrain + test scoring wall time,
    peak VRAM when on CUDA) next to its scores, and the device it ran on."""
    violations: list[str] = []
    from src.schema import training

    stage = SH4Stage(family="mbert", corpus="multi_lang", device=torch.device("cpu"), experiment_id="exp")
    runtime = training.TrainRuntime(data_seed=1)
    with (
        patch("src.hpo.transformer_stage_replicates.mlflow") as mock_mlflow,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="rep-1"),
        patch("src.evaluation.model_predictions.log_predictions_artifact"),
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        stage._log_replicate(  # pylint: disable=protected-access
            idx=0,
            source="sh3-run-1",
            arch_tag="shared",
            trial_seed=7,
            runtime=runtime,
            metrics={"f1__global__all__m": 0.7},
            predictions={"type": {"y_true": np.array([0, 1]), "y_pred": np.array([0, 1])}},
            create_run_kwargs={"model_family": "mbert", "model_name": "mbert"},
            cost_metrics={"elapsed_seconds": 12.5},
        )
    logged = mock_mlflow.log_metrics.call_args[0][0]
    with checked(violations, "replicate_elapsed_time_logged"):
        if not (logged["elapsed_seconds"] == 12.5):
            violations.append(f"replicate_elapsed_time_logged: the replicate's elapsed time must be logged, got {logged.get('elapsed_seconds')!r}")
    tags = mock_mlflow.set_tags.call_args[0][0]
    with checked(violations, "tags_replicate_of"):
        if not (tags["replicate_of"] == "sh3-run-1" and tags["device_name"]):
            violations.append("tags_replicate_of: " + str(tags))

    if violations:
        raise AssertionError(
            f"Validation def replicate_run_logs_cost_metrics_and_device_name failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _replicate_context(hp: dict, target_head, *, runtime_peak=7e-5, cli_epochs=10):
    """The TrialContext _train_copy builds for `hp`, with the actual training mocked."""
    from types import SimpleNamespace  # pylint: disable=import-outside-toplevel

    from tests.src.hpo.conftest import build_train_runtime  # pylint: disable=import-outside-toplevel

    runtime = build_train_runtime(
        lr_sched=True,
        lr_sched_peak=runtime_peak,
        lr_sched_peak_by_head={("xlmr", "type"): runtime_peak},
    )
    stage = UH4Stage(
        family="xlmr",
        corpus="multi_lang",
        device=torch.device("cpu"),
        experiment_id="exp",
        args=SimpleNamespace(n_epochs=cli_epochs, sample_n=0),
        runtime=runtime,
    )
    seen = {}

    def _fake_run(request, _cfg, _cap):
        seen["context"] = request.context
        return MagicMock(), SimpleNamespace(metrics={})

    with (
        patch("src.model.transformer_worker._build_family_config", return_value=(None, None)),
        patch("src.model.transformer_worker._run_family_trial", side_effect=_fake_run),
    ):
        stage._train_copy(hp, 1, runtime, target_head)  # pylint: disable=protected-access
    return seen["context"]


_HP = {"model_name": "xlmr", "learning_rate": 5e-5, "dropout": 0.1, "batch_size": 16}


@pytest.mark.parametrize("target_head", [None, "type"])
def test_replicate_takes_peak_and_epochs_from_the_checkpoint_hp(target_head):
    violations: list[str] = []
    ctx = _replicate_context({**_HP, "lr_sched_peak": 5e-5, "n_epochs": 6}, target_head)
    with checked(violations, "runtime_7e_5_not_override_peak"):
        if not (ctx.lr_sched_peak == 5e-5):
            violations.append("runtime_7e_5_not_override_peak: runtime's 7e-5 must not override the peak the checkpoint trained at")
    with checked(violations, "uh1_10_epoch_cli_default_not_override"):
        if not (ctx.n_epochs == 6):
            violations.append("uh1_10_epoch_cli_default_not_override: uh1's 10-epoch CLI default must not override the checkpoint's epochs")

    if violations:
        raise AssertionError(
            f"Validation def replicate_takes_peak_and_epochs_from_the_checkpoint_hp failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_relaunch_does_not_score_an_already_scored_checkpoint(tmp_path, monkeypatch, _nothing_logged_yet):
    """A relaunched sh4 (a queue step restarted after a crash) finds the FINISHED sh4 run of the
    same checkpoint and neither scores test again nor logs a second promoted model."""
    violations: list[str] = []
    ckpt_dir = tmp_path / "linux_bugs" / "xlmr"
    ckpt_dir.mkdir(parents=True)
    _write_stub_checkpoint_with_manifest(ckpt_dir, "sh3-run-1", "sh3")
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    _nothing_logged_yet.return_value = [_logged_run(**{SOURCE_RUN_ID_TAG: "sh3-run-1"})]
    stage = SH4Stage(family="xlmr", corpus="linux_bugs", device=torch.device("cpu"), experiment_id="exp")
    with (
        patch("src.tracking.mlflow_logging.create_corpus_run") as mock_create,
        patch("src.evaluation.model_test_scoring.evaluate_checkpoint_on_test") as mock_eval,
    ):
        result = stage.run()

    with checked(violations, "nothing_returned"):
        if result != []:
            violations.append(f"an already scored checkpoint must return [], got {result!r}")
    with checked(violations, "no_test_scoring"):
        if mock_eval.called:
            violations.append(f"test must not be scored again, got {mock_eval.call_count} call(s)")
    with checked(violations, "no_second_run"):
        if mock_create.called:
            violations.append("no second sh4 run may be created")
    with checked(violations, "lookup_keyed_on_the_checkpoint"):
        kwargs = _nothing_logged_yet.call_args.kwargs
        if kwargs.get("tags") != {SOURCE_RUN_ID_TAG: "sh3-run-1"} or kwargs.get("replicates") is not False:
            violations.append(f"the lookup must ask for non-replicate runs of this checkpoint, got {kwargs!r}")

    if violations:
        raise AssertionError(
            f"Validation def relaunch_does_not_score_an_already_scored_checkpoint failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_relaunch_trains_only_the_missing_replicates(tmp_path, monkeypatch, _nothing_logged_yet):
    """Replicate 0 was logged before the crash: the relaunch trains and logs indices 1 and 2
    only, so no replicate_idx appears twice."""
    violations: list[str] = []
    ckpt_dir = tmp_path / "linux_bugs" / "xlmr"
    ckpt_dir.mkdir(parents=True)
    _write_stub_checkpoint_with_manifest(ckpt_dir, "sh3-run-1", "sh3")
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    _nothing_logged_yet.return_value = [
        _logged_run(**{REPLICATE_OF_TAG: "sh3-run-1", REPLICATE_IDX_TAG: "0"})
    ]
    stage = SH4Stage(
        family="xlmr",
        corpus="linux_bugs",
        device=torch.device("cpu"),
        experiment_id="exp",
        args=SimpleNamespace(seed=None, seed_replicates=3),
        runtime=MagicMock(data_seed=1),
    )
    with (
        patch("src.model.training_loop._load_checkpoint_blob", return_value=(None, dict(_HP), None)),
        patch.object(SH4Stage, "_train_copy", return_value=(MagicMock(), {}, MagicMock())) as mock_train,
        patch.object(SH4Stage, "_save_copy"),
        patch(
            "src.evaluation.model_test_scoring.evaluate_checkpoint_on_test",
            return_value=({"f1__global__all__m": 0.5}, {}),
        ),
        patch.object(SH4Stage, "_log_replicate", side_effect=lambda **kw: {"replicate_idx": kw["idx"]}) as mock_log,
    ):
        result = stage._shared_seed_replicates(3)  # pylint: disable=protected-access

    logged_idx = [c.kwargs["idx"] for c in mock_log.call_args_list]
    with checked(violations, "missing_indices_logged"):
        if logged_idx != [1, 2]:
            violations.append(f"only replicates 1 and 2 may be logged, got {logged_idx!r}")
    with checked(violations, "missing_indices_trained"):
        if mock_train.call_count != 2:
            violations.append(f"two replicates must be trained, got {mock_train.call_count}")
    with checked(violations, "result_lists_new_replicates"):
        if [r["replicate_idx"] for r in result] != [1, 2]:
            violations.append(f"the result must list the new replicates only, got {result!r}")
    with checked(violations, "lookup_keyed_on_the_source"):
        kwargs = _nothing_logged_yet.call_args.kwargs
        if kwargs.get("tags") != {REPLICATE_OF_TAG: "sh3-run-1"} or kwargs.get("replicates") is not True:
            violations.append(f"the lookup must ask for replicates of this checkpoint, got {kwargs!r}")

    if violations:
        raise AssertionError(
            f"Validation def relaunch_trains_only_the_missing_replicates failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_replicate_falls_back_to_runtime_for_checkpoints_without_recipe_keys():
    ctx = _replicate_context(dict(_HP), "type", runtime_peak=7e-5, cli_epochs=10)
    assert (ctx.lr_sched_peak, ctx.n_epochs) == (7e-5, 10), (
        "without recipe keys in the checkpoint the runtime's peak and epochs must be used, got "
        f"{(ctx.lr_sched_peak, ctx.n_epochs)!r}"
    )


def _resumed_uh4_run(tmp_path, monkeypatch, saved_hp):
    """A uh4 --seed-replicates 3 --resume-replicate 2:777 launch on stubs: replicates 0 and 1
    are logged, replicate 2's directory holds every specialist but the last head's. Returns
    (heads, heads trained, _log_replicate calls)."""
    from src.config import model as mc
    from src.schema import checkpoint_layout

    corpus, family = "linux_bugs", "mbert"
    heads = list(mc.CORPUS_ENSEMBLE_HEADS[corpus])
    combiner = checkpoint_layout.combiner_checkpoint(tmp_path, corpus, mc.ensemble_family_key(corpus, family))
    promoted = [checkpoint_layout.specialist_checkpoint(tmp_path, corpus, family, h) for h in heads]
    spec_dir = checkpoint_layout.replicate_dir(tmp_path, corpus, "uh4", 2, 777)
    on_disk = [spec_dir / checkpoint_layout.specialist_name(h) for h in heads[:-1]]
    for path in [combiner, *promoted, *on_disk]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.ENSEMBLE_DATA", tmp_path / "ensemble")
    stage = UH4Stage(
        family=family,
        corpus=corpus,
        device=torch.device("cpu"),
        experiment_id="exp",
        args=SimpleNamespace(seed=None, seed_replicates=3, resume_replicate=(2, 777)),
        runtime=MagicMock(data_seed=1),
    )

    def _blob(path):
        return None, dict(saved_hp if path in on_disk else _HP), None

    module = "src.hpo.transformer_stage_replicates"
    with (
        patch(f"{module}.torch.load", return_value={"hp": dict(_HP)}),
        patch("src.model.training_loop._load_checkpoint_blob", side_effect=_blob),
        patch.object(UH4Stage, "_replicate_source", return_value="uh3-run-1"),
        patch.object(UH4Stage, "_train_copy", return_value=(MagicMock(), {}, MagicMock())) as mock_train,
        patch.object(UH4Stage, "_save_copy"),
        patch(f"{module}.transformer_worker.build_embedding_cache"),
        patch(f"{module}.TrialContext"),
        patch(f"{module}.TrialHyperparams"),
        patch(f"{module}.TrialRequest"),
        patch(
            f"{module}.transformer_worker.run_ensemble_trial",
            side_effect=lambda _request, pool: pool.append(SimpleNamespace(path=tmp_path / "combiner.pt")),
        ),
        patch(
            "src.evaluation.model_test_scoring.evaluate_ensemble_on_test",
            return_value=({"f1__global__all__m": 0.5}, {}),
        ),
        patch.object(UH4Stage, "_log_replicate", side_effect=lambda **kw: {"replicate_idx": kw["idx"]}) as mock_log,
    ):
        stage._independent_seed_replicates(3)  # pylint: disable=protected-access
    return heads, [c.args[3] for c in mock_train.call_args_list], mock_log.call_args_list


def test_resumed_replicate_uses_the_specialists_on_disk(tmp_path, monkeypatch, _nothing_logged_yet):
    """An interrupted uh4 replicate is finished under its own index and seed: specialists it
    had saved are not retrained, and the run is tagged resumed without cost metrics."""
    violations: list[str] = []
    _nothing_logged_yet.return_value = [
        _logged_run(**{REPLICATE_OF_TAG: "uh3-run-1", REPLICATE_IDX_TAG: str(i)}) for i in (0, 1)
    ]
    heads, trained, log_calls = _resumed_uh4_run(tmp_path, monkeypatch, saved_hp=_HP)

    with checked(violations, "only_the_missing_head_trained"):
        if trained != heads[-1:]:
            violations.append(f"only {heads[-1:]!r} may be trained, got {trained!r}")
    with checked(violations, "logged_under_its_own_index_and_seed"):
        got = [(c.kwargs["idx"], c.kwargs["trial_seed"]) for c in log_calls]
        if got != [(2, 777)]:
            violations.append(f"replicate 2 with seed 777 must be the only one logged, got {got!r}")
    with checked(violations, "tagged_resumed_without_cost"):
        got = [(c.kwargs["resumed"], c.kwargs["cost_metrics"]) for c in log_calls]
        if got != [(True, {})]:
            violations.append(f"a resumed replicate must be tagged and log no cost metrics, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def resumed_replicate_uses_the_specialists_on_disk failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_combiner_heads_launch_trains_subset_combiners_on_cached_replicates(
    tmp_path, monkeypatch, _nothing_logged_yet
):
    """uh4 --seed-replicates 3 --combiner-heads l1 l2: only replicates with cached embeddings
    are used under their own seeds, no specialist is trained, the combiner is saved in its own
    directory, the registry is restored and the selected model is not scored."""
    from src.config import model as mc
    from src.schema import checkpoint_layout

    violations: list[str] = []
    _nothing_logged_yet.return_value = []
    corpus, family, subset = "linux_bugs", "mbert", ("l1", "l2")
    full = mc.CORPUS_ENSEMBLE_HEADS[corpus]
    seeds = {0: 111, 1: 222}  # replicate 2 has no cache
    stubs = [checkpoint_layout.combiner_checkpoint(tmp_path, corpus, family)]
    stubs += [checkpoint_layout.specialist_checkpoint(tmp_path, corpus, family, h) for h in full]
    for idx, seed in seeds.items():
        spec_dir = checkpoint_layout.replicate_dir(tmp_path, corpus, "uh4", idx, seed)
        stubs += [spec_dir / checkpoint_layout.specialist_name(h) for h in full]
        cache = tmp_path / "ensemble" / "replicates" / spec_dir.name / corpus / family
        stubs += [cache / "train.pt", cache / "test.pt"]
    for path in stubs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.ENSEMBLE_DATA", tmp_path / "ensemble")
    stage = UH4Stage(
        family=family,
        corpus=corpus,
        device=torch.device("cpu"),
        experiment_id="exp",
        args=SimpleNamespace(seed=None, seed_replicates=3, resume_replicate=None, combiner_heads=list(subset)),
        runtime=MagicMock(data_seed=1),
    )
    heads_seen: list = []
    module = "src.hpo.transformer_stage_replicates"
    with (
        patch(f"{module}.torch.load", return_value={"hp": dict(_HP)}),
        patch("src.model.training_loop._load_checkpoint_blob", return_value=(None, dict(_HP), None)),
        patch.object(UH4Stage, "_replicate_source", return_value="uh3-run-1"),
        patch.object(UH4Stage, "_attempt_eval_and_promote") as mock_promote,
        patch.object(UH4Stage, "_train_copy") as mock_train,
        patch(f"{module}.transformer_worker.build_embedding_cache"),
        patch(f"{module}.TrialContext") as mock_context,
        patch(f"{module}.TrialHyperparams"),
        patch(f"{module}.TrialRequest"),
        patch(
            f"{module}.transformer_worker.run_ensemble_trial",
            side_effect=lambda _request, pool: (
                heads_seen.append(mc.CORPUS_ENSEMBLE_HEADS[corpus]),
                pool.append(SimpleNamespace(path=tmp_path / "combiner.pt")),
            ),
        ),
        patch(
            "src.evaluation.model_test_scoring.evaluate_ensemble_on_test",
            return_value=({"f1__global__all__m": 0.5}, {}),
        ),
        patch.object(UH4Stage, "_log_replicate", side_effect=lambda **kw: {"replicate_idx": kw["idx"]}) as mock_log,
    ):
        stage.run()

    with checked(violations, "cached_replicates_under_their_own_seeds"):
        got = [(c.kwargs["idx"], c.kwargs["trial_seed"]) for c in mock_log.call_args_list]
        if got != sorted(seeds.items()):
            violations.append(f"replicates {sorted(seeds.items())!r} must be logged, got {got!r}")
    with checked(violations, "nothing_trained_or_promoted"):
        if mock_train.called or mock_promote.called:
            violations.append("no specialist may be trained and the selected model must not be scored")
    with checked(violations, "combiner_sees_the_subset"):
        if heads_seen != [subset, subset]:
            violations.append(f"the combiner must run under heads {subset!r}, got {heads_seen!r}")
    with checked(violations, "combiner_saved_in_its_own_directory"):
        got = sorted(c.kwargs["checkpoint_dir"].name for c in mock_context.call_args_list)
        if got != ["combiner_l1-l2", "combiner_l1-l2"]:
            violations.append(f"the combiner directory must be combiner_l1-l2, got {got!r}")
    with checked(violations, "registry_restored"):
        if mc.CORPUS_ENSEMBLE_HEADS[corpus] != full:
            violations.append(f"the ensemble heads must be restored, got {mc.CORPUS_ENSEMBLE_HEADS[corpus]!r}")

    if violations:
        raise AssertionError(
            "Validation def combiner_heads_launch_trains_subset_combiners_on_cached_replicates failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_restricted_ensemble_heads_rejects_a_head_outside_the_corpus():
    from src.config import model as mc

    with pytest.raises(ValueError, match="not a subset"):
        with mc.restricted_ensemble_heads("linux_bugs", ["l1", "queue"]):
            pass


def test_resumed_replicate_refuses_a_specialist_trained_with_other_settings(
    tmp_path, monkeypatch, _nothing_logged_yet
):
    _nothing_logged_yet.return_value = []
    with pytest.raises(ValueError, match="was not trained with the promoted"):
        _resumed_uh4_run(tmp_path, monkeypatch, saved_hp={**_HP, "model_name": "other"})