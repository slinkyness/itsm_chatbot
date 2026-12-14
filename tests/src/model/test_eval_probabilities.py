"""F1: the phase-4 scorers return per-class probabilities aligned with their
predictions: training_loop.evaluate (sh4) and run_ensemble_eval_loop (uh4),
and eval_transformer maps validation-slice positions back to absolute rows."""

import numpy as np
import torch
from torch import nn

from src.evaluation.model_test_scoring import _to_absolute_row_ids
from src.model.model_helpers import run_ensemble_eval_loop
from src.model.training_loop import evaluate
from tests.conftest import checked

ABSENT = -1


class _FixedLogitsModel(nn.Module):
    """forward(input_ids, ...) -> {"logits": {"type": ...}, "loss": 0}: logits are
    the input_ids themselves, so each row's probabilities are known up front."""

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, **_):
        return {"logits": {"type": input_ids.float()}, "loss": torch.tensor(0.0)}


def test_evaluate_returns_softmax_probabilities_for_non_absent_rows():
    violations: list[str] = []
    logits = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    batch = {
        "input_ids": logits,
        "attention_mask": torch.ones_like(logits),
        "label_type": torch.tensor([0, ABSENT, 2]),
    }
    _, _, predictions = evaluate(
        _FixedLogitsModel(), [batch], "multi_lang", torch.device("cpu"), return_predictions=True
    )

    pred = predictions["type"]
    with checked(violations, "absent_row_dropped"):
        if not (pred["row_id"].tolist() == [0, 2]):
            violations.append("absent_row_dropped: the ABSENT row is dropped")
    np.testing.assert_allclose(pred["proba"], torch.softmax(logits[[0, 2]], -1).numpy(), rtol=1e-6)
    with checked(violations, "probabilities_argmax_agree_with"):
        if not (pred["proba"].argmax(1).tolist() == pred["y_pred"].tolist()):
            violations.append("probabilities_argmax_agree_with: the probabilities' argmax must agree with the predictions")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_returns_softmax_probabilities_for_non_absent_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


class _EmbeddingHead(nn.Module):
    def forward(self, embs):
        return {"queue": embs["queue"]}


def test_run_ensemble_eval_loop_probs_align_with_predictions_across_batches():
    violations: list[str] = []
    embs = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0, 1, ABSENT, 1])
    loader = [
        {"emb_queue": embs[:2], "label_queue": labels[:2]},
        {"emb_queue": embs[2:], "label_queue": labels[2:]},
    ]
    out = run_ensemble_eval_loop(_EmbeddingHead(), loader, ["queue"], torch.device("cpu"))

    with checked(violations, "absent_rows_skipped_across_batches"):
        if not (out.row_ids["queue"] == [0, 1, 3]):
            violations.append(f"absent_rows_skipped_across_batches: absent rows must be skipped across batches, got {out.row_ids['queue']!r}")
    with checked(violations, "one_probability_row_per_kept_row"):
        if not (out.probs["queue"].shape == (3, 2)):
            violations.append(f"one_probability_row_per_kept_row: one probability row per kept row, got {out.probs['queue'].shape}")
    with checked(violations, "probabilities_stay_aligned_with"):
        if not (out.probs["queue"].argmax(1).tolist() == out.preds["queue"]):
            violations.append("probabilities_stay_aligned_with: the probabilities must stay aligned with the predictions across batches")
    np.testing.assert_allclose(out.probs["queue"].sum(1), 1.0, rtol=1e-6)

    if violations:
        raise AssertionError(
            f"Validation def run_ensemble_eval_loop_probs_align_with_predictions_across_batches failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_to_absolute_row_ids_maps_subset_positions_to_split_indices():
    violations: list[str] = []
    cases = [
        ("subset_positions_mapped", np.array([40, 41, 57]), [40, 57], "subset positions must map to split indices"),
        ("no_subset_unchanged", None, [0, 2], "without a subset the row ids must stay as they are"),
    ]
    for label, rows, want, invariant in cases:
        with checked(violations, label):
            predictions = {"type": {"row_id": np.array([0, 2])}}
            _to_absolute_row_ids(predictions, rows=rows)
            got = predictions["type"]["row_id"].tolist()
            if got != want:
                violations.append(f"{label}: {invariant}, expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _to_absolute_row_ids failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
