"""Tests for src/evaluation/model_voting.py: soft voting and validation-only weight tuning (F2)."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.evaluation import model_voting
from src.evaluation.model_predictions import MisalignedPredictionsError, save_predictions_artifact
from src.schema.mlflow_naming import REPLICATE_OF_TAG
from tests.conftest import checked


def _record(proba, y_true, row_id=None):
    proba = np.asarray(proba, dtype=np.float32)
    return {
        "y_true": np.asarray(y_true),
        "y_pred": proba.argmax(1),
        "row_id": np.arange(len(y_true)) if row_id is None else np.asarray(row_id),
        "proba": proba,
    }


def _component(label_family, test, val=None, stage="sh4", arch="shared"):
    return model_voting.Component(
        stage=stage, family=label_family, arch=arch, run_ids=[f"run-{label_family}"],
        test=test, val=val or {},
    )


P_A = [[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]
P_B = [[0.3, 0.7], [0.1, 0.9], [0.1, 0.9]]


def test_uniform_vote_over_identical_members_equals_either_member():
    y_pred, blended = model_voting.soft_vote([np.array(P_A), np.array(P_A)])

    violations: list[str] = []
    with checked(violations, "same_predictions"):
        np.testing.assert_array_equal(y_pred, np.array(P_A).argmax(1))
    with checked(violations, "same_probabilities"):
        np.testing.assert_allclose(blended, P_A)

    if violations:
        raise AssertionError(
            f"Validation def soft_vote failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_weight_one_zero_equals_the_first_member():
    y_pred, _ = model_voting.soft_vote([np.array(P_A), np.array(P_B)], weights=[1.0, 0.0])
    np.testing.assert_array_equal(y_pred, np.array(P_A).argmax(1))


def test_vote_refuses_members_with_different_row_ids():
    a = _component("mbert", {"queue": _record(P_A, [0, 1, 0], row_id=[1, 2, 3])})
    b = _component("byt5", {"queue": _record(P_B, [0, 1, 0], row_id=[1, 2, 4])})
    with pytest.raises(MisalignedPredictionsError):
        model_voting.vote([a, b], tuned=False)


def test_vote_refuses_members_without_probabilities():
    rec = _record(P_B, [0, 1, 0])
    del rec["proba"]
    a = _component("mbert", {"queue": _record(P_A, [0, 1, 0])})
    b = _component("tfidf", {"queue": rec}, stage="tf4", arch="tfidf")
    with pytest.raises(ValueError, match="proba"):
        model_voting.vote([a, b], tuned=False)


def test_simplex_grid_covers_the_simplex_at_step():
    violations: list[str] = []
    grid = model_voting.simplex_grid(3, step=0.1)
    # C(12, 2)
    with checked(violations, "3_member_simplex_at_step_0_1_has_12_2_66"):
        if not (len(grid) == 66):
            violations.append(f"3_member_simplex_at_step_0_1_has_12_2_66: a 3-member simplex at step 0.1 has C(12, 2) = 66 points, got {len(grid)}")
    with checked(violations, "every_grid_point_non_negative_weights"):
        if not (all(abs(sum(w) - 1.0) < 1e-9 and min(w) >= 0 for w in grid)):
            violations.append("every_grid_point_non_negative_weights: every grid point must be non-negative weights summing to 1")

    if violations:
        raise AssertionError(
            f"Validation def simplex_grid_covers_the_simplex_at_step failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tune_weights_favours_the_member_that_is_right_on_validation():
    violations: list[str] = []
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    good = np.eye(2)[y] * 0.8 + 0.1  # confidently right
    noise = rng.dirichlet([1, 1], size=200)  # uninformative
    tuned = model_voting.tune_weights(y, [noise, good])

    with checked(violations, "member_that_right_on_validation_get"):
        if not (tuned.weights[1] > tuned.weights[0]):
            violations.append(f"member_that_right_on_validation_get: the member that is right on validation must get the larger weight, got {tuned.weights!r}")
    with checked(violations, "held_out_folds_scored_with_weights_tuned"):
        if not (tuned.cv_val_macro_f1 > 0.9):
            violations.append("held_out_folds_scored_with_weights_tuned: held-out folds are scored with weights tuned elsewhere")
    with checked(violations, "one_weight_vector_per_cross_fit_fold"):
        if not (len(tuned.fold_weights) == model_voting.N_FOLDS):
            violations.append(f"one_weight_vector_per_cross_fit_fold: one weight vector per cross-fit fold is expected, got {len(tuned.fold_weights)}")

    if violations:
        raise AssertionError(
            f"Validation def tune_weights_favours_the_member_that_is_right_on_validation failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tuned_vote_uses_validation_predictions_only():
    """Test predictions where member A is always right, validation where member B
    is: tuned weights must come from validation, so the vote follows B."""
    y_test = np.array([0, 1] * 10)
    y_val = np.array([0, 1] * 10)
    right = np.eye(2)[y_test] * 0.8 + 0.1
    wrong = np.eye(2)[1 - y_test] * 0.8 + 0.1
    a = _component("mbert", {"queue": _record(right, y_test)}, {"queue": _record(wrong, y_val)})
    b = _component("byt5", {"queue": _record(wrong, y_test)}, {"queue": _record(right, y_val)})

    result = model_voting.vote([a, b], tuned=True)

    violations: list[str] = []
    with checked(violations, "weights_from_validation"):
        if not result.weights["queue"][1] > result.weights["queue"][0]:
            violations.append(
                f"weights_from_validation: weights must be tuned on validation predictions only, "
                f"got {result.weights['queue']!r}"
            )
    with checked(violations, "vote_follows_validation_winner"):
        np.testing.assert_array_equal(result.predictions["queue"]["y_pred"], 1 - y_test)

    if violations:
        raise AssertionError(
            f"Validation def vote (tuned) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tuned_vote_requires_validation_predictions():
    a = _component("mbert", {"queue": _record(P_A, [0, 1, 0])})
    b = _component("byt5", {"queue": _record(P_B, [0, 1, 0])})
    with pytest.raises(ValueError, match="no validation predictions"):
        model_voting.vote([a, b], tuned=True)


def test_load_component_merges_heads_newest_run_first_and_skips_voting_runs(tmp_path: Path):
    violations: list[str] = []
    def run(run_id, tags=None):
        r = MagicMock()
        r.info.run_id = run_id
        r.data.tags = {"arch": "tfidf", **(tags or {})}
        return r

    save_predictions_artifact(
        {"queue": _record(P_A, [0, 1, 0])}, tmp_path / "new" / "predictions" / "p.npz"
    )
    save_predictions_artifact(
        {"queue": _record(P_B, [0, 1, 0]), "type": _record(P_B, [1, 1, 1])},
        tmp_path / "old" / "predictions" / "p.npz",
    )
    client = MagicMock()
    client.search_runs.return_value = [
        run("vote", {"ensemble": "voting"}), run("new"), run("old"),
    ]

    def download(run_id, path):
        target = tmp_path / run_id / path
        if not target.exists():
            raise OSError("no such artifact")
        return str(target)

    client.download_artifacts.side_effect = download

    comp = model_voting.load_component(client, "exp", "multi_lang", "tf4", "tfidf")

    with checked(violations, "runs_merged_newest_first"):
        if not (comp.run_ids == ["new", "old"]):
            violations.append(f"runs_merged_newest_first: runs must be merged newest first, got {comp.run_ids!r}")
    np.testing.assert_allclose(comp.test["queue"]["proba"], P_A, atol=1e-3)
    with checked(violations, "heads_from_both_runs_merged"):
        if not (set(comp.test) == {"queue", "type"}):
            violations.append(f"heads_from_both_runs_merged: heads from both runs must be merged, got {sorted(comp.test)}")
    with checked(violations, "voting_runs_skipped_no_val_predictions"):
        if not (comp.val == {}):
            violations.append(f"voting_runs_skipped_no_val_predictions: voting runs must be skipped, so no val predictions come in, got {comp.val!r}")
    with checked(violations, "component_labelled_arch_family_stage"):
        if not (comp.label == "tfidf/tfidf@tf4"):
            violations.append(f"component_labelled_arch_family_stage: the component must be labelled arch/family@stage, got {comp.label!r}")

    if violations:
        raise AssertionError(
            f"Validation def load_component_merges_heads_newest_run_first_and_skips_voting_runs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_load_component_ignores_seed_replicates_and_skips_val_of_runs_adding_no_head(
    tmp_path: Path,
):
    """A seed replicate logged after the promoted run must not replace it in the vote, and a
    run that adds no head must not have its val predictions downloaded."""
    violations: list[str] = []

    def run(run_id, tags=None):
        r = MagicMock()
        r.info.run_id = run_id
        r.data.tags = {"arch": "shared", **(tags or {})}
        return r

    for run_id, proba in (("rep", P_B), ("promoted", P_A), ("older", P_B)):
        save_predictions_artifact(
            {"queue": _record(proba, [0, 1, 0])}, tmp_path / run_id / "predictions" / "p.npz"
        )
    client = MagicMock()
    client.search_runs.return_value = [
        run("rep", {REPLICATE_OF_TAG: "sh3-source"}), run("promoted"), run("older"),
    ]
    downloads: list[tuple[str, str]] = []

    def download(run_id, path):
        downloads.append((run_id, path))
        target = tmp_path / run_id / path
        if not target.exists():
            raise OSError("no such artifact")
        return str(target)

    client.download_artifacts.side_effect = download

    comp = model_voting.load_component(client, "exp", "multi_lang", "sh4", "xlmr")

    with checked(violations, "replicate_never_a_member"):
        if comp.run_ids != ["promoted"]:
            violations.append(
                f"replicate_never_a_member: only the promoted run may serve the head, got {comp.run_ids!r}"
            )
    with checked(violations, "promoted_predictions_voted"):
        np.testing.assert_allclose(comp.test["queue"]["proba"], P_A, atol=1e-3)
    with checked(violations, "no_val_download_for_run_adding_no_head"):
        if ("older", "predictions_val") in downloads:
            violations.append(
                "no_val_download_for_run_adding_no_head: a run whose heads are already served "
                f"must not have its val predictions fetched, got {downloads!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def load_component (replicates, val fetch) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
