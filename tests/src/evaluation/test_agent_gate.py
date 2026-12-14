"""agent_gate.py on synthetic development rows: the gate mask is the assistant's own acceptance
rule, a score that ranks every wrong prediction first detects errors perfectly, and the best pair
reaches its target."""

import numpy as np

from src.evaluation import agent_gate as gv
from src.evaluation.agent_thresholds import is_accepted
from tests.conftest import checked


def _rows(n: int = 200, seed: int = 0) -> list[dict]:
    """Rows of three targets whose top probability tracks whether the prediction is right."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        pred, gold = {}, {}
        for head, classes in (("type", ["a", "b", "c", "d"]), ("priority", ["h", "m", "l"]), ("queue", list("qrstuvwxyz"))):
            right = rng.random() < 0.7
            top = rng.uniform(0.6, 0.99) if right else rng.uniform(0.25, 0.7)
            rest = rng.dirichlet(np.ones(len(classes) - 1)) * (1 - top)
            probs = [top, *rest]
            label = classes[0] if i % 2 else classes[1]
            pred[head] = {"label": label, "confidence": top, "probs": probs}
            gold[head] = label if right else classes[2]
        rows.append({"scenario_id": f"s{i:04d}", "gold": gold, "pred": pred})
    return rows


def test_gate_mask_is_the_assistants_rule():
    violations: list[str] = []
    rows = _rows()
    d = gv.target_data(rows, "priority")
    mask = gv.accepted_mask(d, 0.60, 0.70, 0.15)
    expected = np.array([is_accepted(r["pred"]["priority"], 0.60, 0.70, 0.15) for r in rows])
    with checked(violations, "mask_matches_is_accepted"):
        if not np.array_equal(mask, expected):
            violations.append(f"mask_matches_is_accepted: {int((mask != expected).sum())} rows differ")
    with checked(violations, "switched_off_check_accepts_more"):
        if gv.accepted_mask(d, 0.60, None, None).sum() < mask.sum():
            violations.append("switched_off_check_accepts_more: switching both checks off accepted fewer rows")
    if violations:
        raise AssertionError(f"Validation def accepted_mask failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_error_detection_and_best_pairs():
    violations: list[str] = []
    d = gv.target_data(_rows(), "queue")
    result = gv.error_detection(d)
    with checked(violations, "top_probability_detects_errors"):
        if not result["scores"]["top probability"]["auroc"] > 0.9:
            violations.append(f"top_probability_detects_errors: AUROC {result['scores']['top probability']['auroc']}")
    with checked(violations, "error_rate_is_share_wrong"):
        if abs(result["error_rate"] - d.wrong.mean()) > 1e-12:
            violations.append(f"error_rate_is_share_wrong: {result['error_rate']} vs {d.wrong.mean()}")
    with checked(violations, "logistic_scores_are_out_of_fold_probabilities"):
        s = gv.logistic_scores(d)
        if s.shape != d.top.shape or s.min() < 0 or s.max() > 1:
            violations.append(f"logistic_scores_are_out_of_fold_probabilities: shape {s.shape}, range {s.min()}..{s.max()}")
    grid = gv.check_grid(d, 0.50)
    with checked(violations, "best_pair_reaches_its_target"):
        for g in gv.best_pairs(grid, "accuracy", 0.8):
            if g["accuracy"] < 0.8:
                violations.append(f"best_pair_reaches_its_target: {g}")
    with checked(violations, "risk_coverage_ends_at_overall_accuracy"):
        curve = gv.risk_coverage(d.predicted == d.gold, -d.top)
        if abs(curve[-1][1] - (1 - d.wrong.mean())) > 1e-9:
            violations.append(f"risk_coverage_ends_at_overall_accuracy: {curve[-1]}")
    if violations:
        raise AssertionError(f"Validation def error_detection failed with {len(violations)} error(s):\n" + "\n".join(violations))
