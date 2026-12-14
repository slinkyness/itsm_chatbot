"""
agent_gate_sweep.py: the cost-based acceptance gate over the whole range of its one parameter, on the
development half of a classifier's held-out training tickets (the rows of
agent_thresholds.load_dev_rows_file; the hold-out half and the test split are never read).

The gate is Chow's rule on calibrated probabilities: accept a label when its calibrated
probability reaches 1 - c, where c is the cost of a question relative to a wrong label.

Calibration is temperature scaling as Guo et al. (2017) define it: the log-probabilities serve
as logits (they differ from the network's by a constant per ticket, which the softmax removes),
the calibrated distribution is softmax(log p / T), and the one scalar T per classifier and
target minimises the negative log-likelihood of the correct class. Dividing by T never changes
the predicted label. Every number here is out of fold: each ticket is scored with a T fitted on
the other four of five folds.

    sweep(rows, setting)    per target, over c = 0.01 .. 0.99: the share of labels accepted, the
                            accuracy and macro-averaged precision of the accepted labels and the
                            cost per label; the earlier gate (thresholds with entropy and lead
                            checks, agent_gate.GATES) and the c at which the rule accepts as
                            many labels; the accuracy of the labels kept against the share kept,
                            most certain first by the calibrated probability; and the share of
                            tickets with every target accepted at once, with c on every target
                            and with c/2 on the severe target (queue, component)

Nothing here is chosen for the assistant: c and the factor of the severe target are stated cost
ratios, read off the sweep.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from src.evaluation.agent_gate import FOLDS, GATES, SEED, accepted_mask, risk_coverage, target_data
from src.evaluation.agent_thresholds import Row, macro_precision
from src.schema.app_config import SEVERE_COST_FACTOR, SEVERE_HEADS

COSTS: tuple[float, ...] = tuple(round(0.01 * i, 2) for i in range(1, 100))
_EPS = 1e-12


def class_index(rows: Sequence[Row], head: str) -> dict[str, int]:
    """The position of each class in the probability vector, which is in the model's fixed class
    order: recovered by matching each listed candidate's probability to its one entry (a row
    without candidates gives its predicted label, the most probable entry)."""
    votes: dict[str, dict[int, int]] = {}
    for row in rows:
        pred = row["pred"][head]
        probs = pred.get("probs") or []
        listed = pred.get("candidates") or ([{"label": pred["label"], "prob": max(probs)}] if probs else [])
        for candidate in listed:
            hits = [j for j, p in enumerate(probs) if abs(p - candidate["prob"]) < _EPS]
            if len(hits) == 1:
                counts = votes.setdefault(candidate["label"], {})
                counts[hits[0]] = counts.get(hits[0], 0) + 1
    index = {label: max(counts, key=lambda j: counts[j]) for label, counts in votes.items()}
    if len(set(index.values())) != len(index):
        raise ValueError(f"{head}: two classes share a position in the probability vector")
    return index


def head_arrays(rows: Sequence[Row], head: str) -> dict[str, Any]:
    """One target's rows that carry a probability vector and a correct label the model knows:
    `logp` (rows, classes) log-probabilities, `gold` the correct class's position, `predicted`
    and `correct` the labels, `ids` the scenario ids, `classes` every label seen."""
    index = class_index(rows, head)
    kept = [r for r in rows if r["pred"][head].get("probs") and r["gold"][head] in index]
    probs = np.clip(np.array([r["pred"][head]["probs"] for r in kept], dtype=float), _EPS, None)
    predicted = np.array([r["pred"][head]["label"] for r in kept])
    correct = np.array([r["gold"][head] for r in kept])
    return {
        "logp": np.log(probs / probs.sum(axis=1, keepdims=True)),
        "gold": np.array([index[label] for label in correct]),
        "predicted": predicted,
        "correct": correct,
        "ids": [r["scenario_id"] for r in kept],
        "classes": sorted(set(predicted) | set(correct)),
    }


def calibrated(logp: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(log p / T) per row."""
    z = logp / temperature
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logp: np.ndarray, gold: np.ndarray) -> float:
    """The T that minimises the mean negative log-likelihood of the correct class."""
    from scipy.optimize import minimize_scalar  # pylint: disable=import-outside-toplevel

    rows = np.arange(len(gold))

    def loss(log_t: float) -> float:
        return float(-np.log(calibrated(logp, float(np.exp(log_t)))[rows, gold]).mean())

    return float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))


def calibrated_top(logp: np.ndarray, gold: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """(each row's calibrated top probability, the T of each fold): every row is scaled with the
    T fitted on the other folds, the folds stratified by whether the label is right."""
    from sklearn.model_selection import StratifiedKFold  # pylint: disable=import-outside-toplevel

    top, temperatures = np.zeros(len(gold)), []
    for fit, score in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(gold)), right):
        temperatures.append(fit_temperature(logp[fit], gold[fit]))
        top[score] = calibrated(logp[score], temperatures[-1]).max(axis=1)
    return top, temperatures


def _at(top: np.ndarray, cost: float, arrays: dict[str, Any], right: np.ndarray) -> dict[str, float]:
    """The rule p >= 1 - c at one cost: share accepted, accuracy and macro precision of the
    accepted labels (NaN with none accepted), and the cost per label."""
    accepted = top >= 1 - cost
    share = float(accepted.mean())
    if not accepted.any():
        return {"share": share, "accuracy": float("nan"), "macro_precision": float("nan"), "cost": cost}
    pairs = zip(arrays["predicted"][accepted], arrays["correct"][accepted])
    return {
        "share": share,
        "accuracy": float(right[accepted].mean()),
        "macro_precision": float(macro_precision(pairs, arrays["classes"])),
        "cost": float(cost * (1 - share) + (accepted & ~right).mean()),
    }


def sweep(rows: Sequence[Row], setting: str) -> dict[str, Any]:
    """Every result of one classifier of agent_gate.GATES (module docstring)."""
    gate = GATES[setting]
    out: dict[str, Any] = {"setting": setting, "classifier": gate["name"], "corpus": gate["corpus"],
                           "n_rows": len(rows), "costs": list(COSTS), "targets": {}}
    accepted_ids: dict[str, tuple[np.ndarray, list[str]]] = {}
    earlier_ids: set[str] | None = None
    for head, threshold in gate["thresholds"].items():
        arrays = head_arrays(rows, head)
        right = arrays["predicted"] == arrays["correct"]
        top, temperatures = calibrated_top(arrays["logp"], arrays["gold"], right)
        points = [_at(top, c, arrays, right) for c in COSTS]
        # The earlier gate (raw thresholds with its checks), on gate_validation's rows.
        data = target_data(rows, head)
        mask = accepted_mask(data, threshold, gate["entropy"], gate["lead"])
        earlier = {
            "share": float(mask.mean()),
            "accuracy": float((data.predicted[mask] == data.gold[mask]).mean()),
            "macro_precision": float(macro_precision(zip(data.predicted[mask], data.gold[mask]), data.classes)),
        }
        matched = next((i for i, p in enumerate(points) if p["share"] >= earlier["share"]), None)
        out["targets"][head] = {
            "n": len(right),
            "accuracy": float(right.mean()),
            "temperature": fit_temperature(arrays["logp"], arrays["gold"]),
            "temperature_folds": temperatures,
            "sweep": points,
            "earlier": earlier,
            "implied_cost": None if matched is None else COSTS[matched],
            "risk_coverage": risk_coverage(right, -top),
        }
        accepted_ids[head] = (top, arrays["ids"])
        with_probs = [r["scenario_id"] for r in rows if r["pred"][head].get("probs")]
        kept = {i for i, a in zip(with_probs, mask) if a}
        earlier_ids = kept if earlier_ids is None else earlier_ids & kept

    def joint(factor: float) -> list[float]:
        shares = []
        for c in COSTS:
            every: set[str] | None = None
            for head, (top, ids) in accepted_ids.items():
                kept = {i for i, a in zip(ids, top >= 1 - c * (factor if head in SEVERE_HEADS else 1.0)) if a}
                every = kept if every is None else every & kept
            shares.append(len(every or ()) / len(rows))
        return shares

    shared = joint(1.0)
    earlier_share = len(earlier_ids or ()) / len(rows)
    matched = next((i for i, s in enumerate(shared) if s >= earlier_share), None)
    out["joint"] = {"shared": shared, "severe": joint(SEVERE_COST_FACTOR), "earlier": earlier_share,
                    "implied_cost": None if matched is None else COSTS[matched]}
    return out


def operating_point(result: Mapping[str, Any], head: str, cost: float) -> dict[str, float]:
    """The rule's point of one target at `cost` (c/2 on a severe target), from sweep's result."""
    at = round(cost * (SEVERE_COST_FACTOR if head in SEVERE_HEADS else 1.0), 2)
    return result["targets"][head]["sweep"][COSTS.index(at)]


def sweep_markdown(results: Sequence[dict[str, Any]], cost: float) -> str:
    """Per classifier and target: T, the rule at `cost` and the earlier gate with the cost it implies."""
    lines = [
        "| Classifier | Target | T | Rule: share / accuracy / macro precision | Accuracy alone | "
        "Earlier gate: share / accuracy / macro precision | Implied c |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results:
        for head, t in result["targets"].items():
            p, e = operating_point(result, head, cost), t["earlier"]
            lines.append(
                f"| {result['classifier']} ({result['corpus']}) | {head} | {t['temperature']:.2f} | "
                f"{p['share']:.3f} / {p['accuracy']:.3f} / {p['macro_precision']:.3f} | {t['accuracy']:.3f} | "
                f"{e['share']:.3f} / {e['accuracy']:.3f} / {e['macro_precision']:.3f} | {t['implied_cost']} |"
            )
    lines += ["", "| Classifier | All accepted at once: earlier gate | c on every target | c/2 on the severe target |", "|---|---|---|---|"]
    at = COSTS.index(round(cost, 2))
    for result in results:
        j = result["joint"]
        lines.append(f"| {result['classifier']} ({result['corpus']}) | {j['earlier']:.3f} | {j['shared'][at]:.3f} | {j['severe'][at]:.3f} |")
    return "\n".join(lines)
