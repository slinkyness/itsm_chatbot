"""
Tests for src/evaluation/model_predictions.py: the per-instance predictions artifact.

save/load_predictions_artifact round-trip through a real tmp_path .npz file;
log_predictions_artifact mocks only mlflow; the sweeps' missing-artifact handling mocks only
the MLflow client.
"""

import re
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.evaluation.model_bootstrap import collect_copies
from src.evaluation.model_predictions import (
    MissingCopiesError,
    _assert_aligned,
    load_predictions_artifact,
    log_predictions_artifact,
    save_predictions_artifact,
)
from src.evaluation.model_significance import compare_all, compare_replicates
from tests.conftest import checked


def test_predictions_artifact_round_trips_through_disk(tmp_path):
    violations: list[str] = []
    predictions = {
        "priority": {"y_true": np.array([0, 1, 2]), "y_pred": np.array([0, 1, 1])},
        "queue": {"y_true": np.array([1, 1]), "y_pred": np.array([0, 1])},
    }
    path = save_predictions_artifact(predictions, tmp_path / "preds.npz")
    with checked(violations, "save_predictions_artifact_actually_write"):
        if not (path.exists()):
            violations.append("save_predictions_artifact_actually_write: save_predictions_artifact must actually write the .npz file to disk")

    loaded = load_predictions_artifact(path)
    with checked(violations, "every_head_predictions_survive_round"):
        if not (set(loaded) == {"priority", "queue"}):
            violations.append("every_head_predictions_survive_round: every head's predictions must survive the round trip")
    np.testing.assert_array_equal(loaded["priority"]["y_true"], predictions["priority"]["y_true"])
    np.testing.assert_array_equal(loaded["queue"]["y_pred"], predictions["queue"]["y_pred"])
    # Neither head was written with a row_id -- an older-style artifact must round-trip
    # without one rather than erroring or synthesizing a fake identity.
    with checked(violations, "artifact_written_without_row_ids_load"):
        if not ("row_id" not in loaded["priority"]):
            violations.append("artifact_written_without_row_ids_load: an artifact written without row ids must load without them")
    with checked(violations, "artifact_written_without_row_ids_load_2"):
        if not ("row_id" not in loaded["queue"]):
            violations.append("artifact_written_without_row_ids_load_2: an artifact written without row ids must load without them")

    if violations:
        raise AssertionError(
            f"Validation def predictions_artifact_round_trips_through_disk failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predictions_artifact_round_trips_row_id_when_present(tmp_path):
    """B5: row_id is optional per head -- when a caller supplies it (tf4/sh4/uh4's
    live call sites all do), it must survive the round trip alongside y_true/y_pred."""
    predictions = {
        "priority": {
            "y_true": np.array([0, 1, 2]),
            "y_pred": np.array([0, 1, 1]),
            "row_id": np.array([10, 11, 12]),
        },
        "queue": {"y_true": np.array([1, 1]), "y_pred": np.array([0, 1])},  # no row_id
    }
    path = save_predictions_artifact(predictions, tmp_path / "preds_rowid.npz")
    loaded = load_predictions_artifact(path)

    violations: list[str] = []
    with checked(violations, "row_id_survives_round_trip"):
        np.testing.assert_array_equal(loaded["priority"]["row_id"], predictions["priority"]["row_id"])
    with checked(violations, "no_fabricated_row_id"):
        if "row_id" in loaded["queue"]:
            violations.append(
                "no_fabricated_row_id: a head without a row_id must round-trip without one, "
                f"got {loaded['queue']['row_id']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def save_predictions_artifact/load_predictions_artifact failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_assert_aligned_catches_same_labels_different_row_order_via_row_id():
    """B5: the old alignment check hashed y_true alone, so two runs with an IDENTICAL
    label sequence but different underlying test rows passed undetected (a hash of
    reordered values would actually differ -- the real gap is two different row sets
    that happen to produce the same label sequence). With row_id present on both
    sides, _assert_aligned must catch this case that the y_true hash cannot."""
    y_true_a = np.array([0, 1, 0, 1])
    y_true_b = np.array([0, 1, 0, 1])  # identical label sequence...
    row_id_a = np.array([100, 101, 102, 103])
    row_id_b = np.array([200, 201, 202, 203])  # ...but completely different underlying rows

    # Without row_id, an identical y_true sequence passes the old hash check even
    # though the rows aren't the same (the pre-existing gap this fix closes) -- pin
    # that too, so the row_id branch is the thing actually being tested below, not a
    # change in the row-count/hash checks.
    _assert_aligned(y_true_a, y_true_b, context="no-row-id")

    with pytest.raises(ValueError, match="row_id arrays differ"):
        _assert_aligned(
            y_true_a, y_true_b, context="with-row-id", row_id_a=row_id_a, row_id_b=row_id_b
        )


def test_assert_aligned_falls_back_to_y_true_hash_when_row_id_missing(caplog):
    """B5: when row_id is missing on either side (an older artifact, or a stage that
    doesn't persist it yet), _assert_aligned must fall back to the y_true-hash check
    rather than erroring or silently skipping alignment -- and it should say so."""
    violations: list[str] = []
    y_true_a = np.array([0, 1, 0, 1])
    y_true_b = np.array([0, 1, 0, 1])
    with checked(violations, "fallback_is_logged"):
        with caplog.at_level("WARNING"):
            _assert_aligned(y_true_a, y_true_b, context="ctx", row_id_a=np.array([1, 2, 3, 4]))
        if "row_id missing" not in caplog.text:
            violations.append(
                f"fallback_is_logged: falling back to the y_true hash must be logged, "
                f"got {caplog.text!r}"
            )

    with checked(violations, "raises_valueerror"):
        try:
            _assert_aligned(y_true_a, np.array([1, 0, 1, 0]), context="ctx")
        except ValueError as raised:
            if not re.search('y_true arrays differ', str(raised)):
                violations.append(f"raises_valueerror: raised ValueError, but the message must match {'y_true arrays differ'!r}, got {raised!r}")
        else:
            violations.append("raises_valueerror: must raise ValueError, returned normally")

    if violations:
        raise AssertionError(
            f"Validation def assert_aligned_falls_back_to_y_true_hash_when_row_id_missing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_log_predictions_artifact_calls_mlflow_log_artifact_and_tags_run(monkeypatch):
    mock_mlflow = MagicMock()
    monkeypatch.setattr("src.evaluation.model_predictions.mlflow", mock_mlflow)

    predictions = {"priority": {"y_true": np.array([0, 1]), "y_pred": np.array([0, 0])}}
    log_predictions_artifact(predictions, corpus="multi_lang", arch="tfidf", family="tfidf")

    violations: list[str] = []
    with checked(violations, "logs_one_artifact"):
        mock_mlflow.log_artifact.assert_called_once()
    with checked(violations, "artifact_path_is_predictions"):
        args, kwargs = mock_mlflow.log_artifact.call_args
        if not (kwargs.get("artifact_path") == "predictions" or "predictions" in args):
            violations.append(
                "artifact_path_is_predictions: the predictions artifact must be logged under the "
                f"'predictions' artifact path, got args={args!r} kwargs={kwargs!r}"
            )
    with checked(violations, "tags_run"):
        mock_mlflow.set_tag.assert_called_once_with("predictions_logged", "true")

    if violations:
        raise AssertionError(
            f"Validation def log_predictions_artifact failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _client_with_artifact(tmp_path: Path, predictions: dict, run_id: str) -> MagicMock:
    """Real .npz on disk (the round-trip already covered above); mock only the
    MLflow client method that would otherwise hit a tracking server."""
    art_dir = tmp_path / run_id
    save_predictions_artifact(predictions, art_dir / "predictions.npz")
    client = MagicMock()
    client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)
    return client


def _run_mock(run_id, family, stage, arch=None):
    run = MagicMock()
    run.info.run_id = run_id
    run.data.tags = {"stage": stage, "model_name": family, "arch": arch or family}
    return run


def test_predictions_artifact_round_trips_proba_as_float16_and_stays_optional(tmp_path):
    """F1: proba is persisted (as float16) when present and simply absent when not,
    older artifacts without it keep loading."""
    violations: list[str] = []
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
    with_proba = {
        "type": {
            "y_true": np.array([0, 2]),
            "y_pred": np.array([0, 2]),
            "row_id": np.array([4, 9]),
            "proba": proba,
        },
        "queue": {"y_true": np.array([1, 1]), "y_pred": np.array([1, 0])},
    }
    path = save_predictions_artifact(with_proba, tmp_path / "p.npz")
    with checked(violations, "probabilities_stored_as_float16_keep"):
        if not (np.load(path)["type__proba"].dtype == np.float16):
            violations.append("probabilities_stored_as_float16_keep: probabilities must be stored as float16 to keep the artifact small")

    loaded = load_predictions_artifact(path)
    np.testing.assert_allclose(loaded["type"]["proba"], proba, atol=1e-3)
    with checked(violations, "stored_probabilities_load_back_as"):
        if not (loaded["type"]["proba"].dtype == np.float32):
            violations.append("stored_probabilities_load_back_as: stored probabilities must load back as float32")
    with checked(violations, "probabilities_stay_optional_per_head"):
        if not ("proba" not in loaded["queue"]):
            violations.append("probabilities_stay_optional_per_head: probabilities must stay optional per head")
    np.testing.assert_array_equal(loaded["type"]["row_id"], [4, 9])

    if violations:
        raise AssertionError(
            f"Validation def predictions_artifact_round_trips_proba_as_float16_and_stays_optional failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_log_predictions_artifact_val_split_uses_its_own_path_and_tag(monkeypatch):
    mock_mlflow = MagicMock()
    monkeypatch.setattr("src.evaluation.model_predictions.mlflow", mock_mlflow)

    predictions = {"priority": {"y_true": np.array([0, 1]), "y_pred": np.array([0, 0])}}
    log_predictions_artifact(predictions, corpus="multi_lang", arch="tfidf", family="tfidf", split="val")

    violations: list[str] = []
    with checked(violations, "val_artifact_path"):
        got = mock_mlflow.log_artifact.call_args.kwargs["artifact_path"]
        if got != "predictions_val":
            violations.append(
                f"val_artifact_path: the val split's predictions must be logged under their own "
                f"path 'predictions_val', got {got!r}"
            )
    # a val artifact must not make the run look like a test-predictions run to compare_all
    with checked(violations, "val_tag"):
        mock_mlflow.set_tag.assert_called_once_with("val_predictions_logged", "true")

    if violations:
        raise AssertionError(
            f"Validation def log_predictions_artifact failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sweeps_fail_on_missing_artifacts_unless_reduced_and_honour_run_ids(tmp_path):
    """A run tagged predictions_logged whose artifact is not in the store (a Colab run not yet
    synced) fails the sweep by default, naming the run, so a design never silently enters with
    fewer copies. With allow_reduced, compare_all compares the rest, compare_replicates drops
    the replicate, and collect_copies leaves a design on its promoted run. compare_all's run_ids
    keeps the sweep, and so its Holm family, to the runs given."""
    violations: list[str] = []
    y_true = np.array([0, 1, 0, 1])
    for rid, pred in (("a", y_true), ("b", 1 - y_true), ("c", y_true)):
        save_predictions_artifact(
            {"queue": {"y_true": y_true, "y_pred": pred.copy()}},
            tmp_path / rid / "predictions.npz",
        )
    (tmp_path / "unsynced").mkdir()  # tagged, but no .npz

    def client_for(runs):
        client = MagicMock()
        client.search_runs.return_value = runs
        client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)
        return client

    def raises_naming_run(call, what):
        try:
            call()
        except MissingCopiesError as exc:
            if "unsynced" not in str(exc):
                violations.append(f"{what}: the error must name the run, got {exc}")
            return
        violations.append(f"{what}: an unreadable run must raise MissingCopiesError by default")

    sweep_runs = [_run_mock("a", "tfidf", "tf4"), _run_mock("unsynced", "byt5", "sh4", "shared"),
                  _run_mock("b", "xlmr", "sh4", "shared")]
    with checked(violations, "compare_all_strict_by_default"):
        raises_naming_run(
            lambda: compare_all(client_for(sweep_runs), experiment_ids="exp", corpus="multi_lang"),
            "compare_all_strict_by_default",
        )

    with checked(violations, "compare_all_reduced_skips_unsynced_run"):
        df = compare_all(
            client_for(sweep_runs), experiment_ids="exp", corpus="multi_lang", allow_reduced=True
        )
        got = {frozenset((r["run_id_a"], r["run_id_b"])) for r in df.iter_rows(named=True)}
        if got != {frozenset(("a", "b"))}:
            violations.append(
                "compare_all_reduced_skips_unsynced_run: only the two readable runs are "
                f"compared, got {got}"
            )

    replicate_runs = []
    for rid, family in (("a", "tfidf"), ("unsynced", "byt5"), ("b", "xlmr")):
        run = _run_mock(rid, family, "tf4" if family == "tfidf" else "sh4",
                        None if family == "tfidf" else "shared")
        run.data.tags.update({"replicate_of": "x", "replicate_idx": "0"})
        replicate_runs.append(run)
    with checked(violations, "compare_replicates_strict_by_default"):
        raises_naming_run(
            lambda: compare_replicates(client_for(replicate_runs), "exp", "multi_lang", "queue"),
            "compare_replicates_strict_by_default",
        )

    with checked(violations, "compare_all_honours_run_ids"):
        client = client_for(
            [_run_mock("a", "tfidf", "tf4"), _run_mock("b", "xlmr", "sh4", "shared"),
             _run_mock("c", "xlmr", "sh4", "shared")]
        )
        df = compare_all(client, experiment_ids="exp", corpus="multi_lang", run_ids={"a", "c"})
        got = {frozenset((r["run_id_a"], r["run_id_b"])) for r in df.iter_rows(named=True)}
        if got != {frozenset(("a", "c"))}:
            violations.append(
                f"compare_all_honours_run_ids: run b is outside run_ids, so only a vs c, got {got}"
            )

    replicate = _run_mock("unsynced", "byt5", "sh4", "shared")
    replicate.data.tags.update({"replicate_of": "x", "replicate_idx": "0"})
    copies_runs = [replicate, _run_mock("c", "byt5", "sh4", "shared")]
    with checked(violations, "collect_copies_strict_by_default"):
        raises_naming_run(
            lambda: collect_copies(client_for(copies_runs), "exp", "multi_lang"),
            "collect_copies_strict_by_default",
        )

    with checked(violations, "collect_copies_reduced_falls_back_to_promoted"):
        copies = collect_copies(client_for(copies_runs), "exp", "multi_lang", allow_reduced=True)
        got = len(copies.get(("shared", "byt5"), []))
        if got != 1:
            violations.append(
                "collect_copies_reduced_falls_back_to_promoted: the unreadable replicate is "
                f"skipped and the promoted run is the design's one copy, got {got} copies"
            )

    with checked(violations, "collect_copies_no_readable_run_raises"):
        lone = _run_mock("unsynced", "byt5", "sh4", "shared")
        raises_naming_run(
            lambda: collect_copies(client_for([lone]), "exp", "multi_lang"),
            "collect_copies_no_readable_run_raises",
        )

    if violations:
        raise AssertionError(
            f"Validation def sweeps_fail_on_missing_artifacts failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
