"""
agent_thresholds.py: how the assistant's confidence thresholds trade questions against label
quality, computed from the served classifier's probabilities on the early-stopping subset
(held-out training tickets used only for early stopping and model selection).

Input: JSON-lines rows, one object per ticket: scenario_id, the gold labels per target, and per
target the predicted label, its confidence and the probability vector the model service returns.
They are scored once through the model service and logged under agent_eval
(src/evaluation/agent_dev_probs.py, which reads them back through load_dev_rows).

Only the development half is ever returned (dev_half): the hold-out half was read once and stays
out of every number computed here. The thesis's Figure E1 and the findings notebook both draw
from these functions; the notebook recomputes single points live for thresholds a reader picks.
Pure Python (json and math), so it also runs in the browser.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence

Row = Mapping[str, Any]

# src.schema.agent_eval.KPI_HEADS, restated: that module loads pydantic, and this one runs in the
# browser. A test holds the two equal.
HEADS = ("type", "priority", "queue")
# The per-head confidence thresholds of the assistant's former threshold rule, the rule this
# trade-off was measured for (the assistant now gates by Chow's cost rule alone,
# agent/state.py::confidence_threshold).
THRESHOLDS_IN_USE = {"type": 0.60, "priority": 0.60, "queue": 0.50}
# The former rule's ambiguity check: a label is ambiguous when the normalised entropy of its
# distribution exceeds ENTROPY_CUTOFF or its top-2 margin falls below MARGIN_CUTOFF.
ENTROPY_CUTOFF = 0.70
MARGIN_CUTOFF = 0.15
THRESHOLD_GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(13))


@dataclass(frozen=True)
class TradeoffPoint:
    """One threshold of one target's curve. accuracy is NaN when nothing is accepted."""

    threshold: float
    share_accepted: float
    macro_precision: float
    accuracy: float

    def measure(self, name: str) -> float:
        """One field by name: "share_accepted" | "macro_precision" | "accuracy"."""
        return float(getattr(self, name))


@dataclass(frozen=True)
class PlateauRow:
    """Why a curve is flat at low t: every label under `bound` that an ambiguity check holds
    back, by the check that holds it (entropy first, then margin only)."""

    head: str
    flat_to: float
    bound: float
    below: int
    by_entropy: int
    by_margin_only: int

    @property
    def not_held_back(self) -> int:
        """Labels under `bound` that neither ambiguity check holds back."""
        return self.below - self.by_entropy - self.by_margin_only


@dataclass(frozen=True)
class ThresholdTradeoff:
    """Every number Figure E1 and its text output need: `curves` head -> one TradeoffPoint
    per THRESHOLD_GRID value, `knees` / `knees_accuracy` head -> the threshold at the knee of
    the macro-precision / accuracy curve, `clear_shares` threshold-set name (as in
    threshold_sets) -> share of tickets whose labels on every target are accepted at once,
    `plateaus` the PlateauRows of every target (plateau_rows)."""

    n_rows: int
    curves: dict[str, list[TradeoffPoint]]
    knees: dict[str, float]
    knees_accuracy: dict[str, float]
    clear_shares: dict[str, float]
    plateaus: list[PlateauRow]

    def point(self, head: str, threshold: float) -> TradeoffPoint:
        """The curve point at exactly `threshold` (a THRESHOLD_GRID value); StopIteration
        otherwise."""
        return next(p for p in self.curves[head] if p.threshold == threshold)

    def threshold_sets(self) -> list[tuple[str, Mapping[str, float]]]:
        """(name, {head: threshold}) for the thresholds in use and the two knee sets."""
        return [
            ("in use", THRESHOLDS_IN_USE),
            ("knees on macro precision", self.knees),
            ("knees on accuracy", self.knees_accuracy),
        ]


# ---------------------------------------------------------------------------
# Early-stopping subset
# ---------------------------------------------------------------------------


def dev_half(rows: Iterable[Row]) -> list[Row]:
    """The development half: rows sorted by scenario_id, every second row from the first.
    The other half is the hold-out, which was read once and is never returned."""
    return sorted(rows, key=lambda r: r["scenario_id"])[0::2]


def load_dev_rows_file(path: Path) -> list[Row]:
    """The development rows of an es_probs.jsonl file (one JSON object per line: scenario_id,
    gold labels and per target the predicted label, its confidence and the probability vector).
    The hold-out rows are dropped here, on loading."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return dev_half(json.loads(line) for line in lines if line.strip())


def target_classes(rows: Sequence[Row], head: str) -> set[str]:
    """Every class of one target: each label among the rows' gold labels or predictions."""
    return {r["gold"][head] for r in rows} | {r["pred"][head]["label"] for r in rows}


# ---------------------------------------------------------------------------
# Accepted labels and their measures
# ---------------------------------------------------------------------------


def distribution_uncertainty(probs: Sequence[float]) -> tuple[float, float]:
    """(normalised Shannon entropy in [0, 1], top-1 minus top-2 probability) of one
    distribution, as the assistant's former threshold rule measured them."""
    if len(probs) < 2:
        return 0.0, 1.0
    total = sum(probs)
    normalised = [p / total for p in probs] if total > 0 else [1.0 / len(probs)] * len(probs)
    max_entropy = math.log2(len(normalised))
    entropy = -sum(p * math.log2(p) for p in normalised if p > 0) / max_entropy
    top1, top2 = sorted(normalised, reverse=True)[:2]
    return entropy, top1 - top2


def is_ambiguous(
    probs: Sequence[float],
    entropy_cutoff: float = ENTROPY_CUTOFF,
    margin_cutoff: float = MARGIN_CUTOFF,
) -> bool:
    """The assistant's ambiguity check with both checks on and the cut-offs passed explicitly."""
    entropy, margin = distribution_uncertainty(probs)
    return entropy > entropy_cutoff or margin < margin_cutoff


def is_accepted(
    pred: Mapping[str, Any],
    threshold: float,
    entropy_cutoff: float = ENTROPY_CUTOFF,
    margin_cutoff: float = MARGIN_CUTOFF,
) -> bool:
    """A predicted label is accepted without a question when its top probability is at least
    `threshold` and its distribution is not ambiguous. A label without a probability vector
    has no distribution signal and is judged on the threshold alone."""
    probs = pred.get("probs")
    if (pred.get("confidence") or 0.0) < threshold:
        return False
    return not (probs and is_ambiguous(probs, entropy_cutoff, margin_cutoff))


def macro_precision(pairs: Iterable[tuple[str, Optional[str]]], classes: Collection[str]) -> float:
    """Macro-averaged precision of (predicted, gold) pairs over every class of the target,
    a class with no prediction counting as precision 0 (zero_division = 0)."""
    predicted: dict[str, int] = {}
    correct: dict[str, int] = {}
    for pred, gold in pairs:
        predicted[pred] = predicted.get(pred, 0) + 1
        correct[pred] = correct.get(pred, 0) + (pred == gold)
    precisions = [correct[c] / predicted[c] if predicted.get(c) else 0.0 for c in sorted(classes)]
    return sum(precisions) / len(precisions)


def tradeoff_point(
    rows: Sequence[Row], head: str, threshold: float, classes: Collection[str]
) -> TradeoffPoint:
    """The curve point of one target at `threshold`: share of rows accepted without a question
    (is_accepted), and macro precision over `classes` and accuracy of the accepted labels."""
    pairs = [
        (r["pred"][head]["label"], r["gold"][head])
        for r in rows
        if is_accepted(r["pred"][head], threshold)
    ]
    accuracy = sum(p == g for p, g in pairs) / len(pairs) if pairs else float("nan")
    return TradeoffPoint(
        threshold, len(pairs) / len(rows), macro_precision(pairs, classes), accuracy
    )


def tradeoff_curve(
    rows: Sequence[Row], head: str, grid: Sequence[float] = THRESHOLD_GRID
) -> list[TradeoffPoint]:
    """One point per threshold of `grid`, the classes taken from the same rows."""
    classes = target_classes(rows, head)
    return [tradeoff_point(rows, head, t, classes) for t in grid]


def knee(curve: Sequence[TradeoffPoint], measure: str = "macro_precision") -> float:
    """Threshold of the point whose (share accepted, measure) lies furthest from the chord
    between the curve's first and last points (t = 0.30 and t = 0.90 on the default grid);
    a tie goes to the lower threshold."""
    first, last = curve[0], curve[-1]
    x0, y0, x1, y1 = (
        first.share_accepted,
        first.measure(measure),
        last.share_accepted,
        last.measure(measure),
    )
    den = math.hypot(x1 - x0, y1 - y0) or 1.0

    def distance(p: TradeoffPoint) -> float:
        x, y = p.share_accepted, p.measure(measure)
        return abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / den

    return max(curve, key=distance).threshold


def clear_share(rows: Sequence[Row], thresholds: Mapping[str, float]) -> float:
    """Share of tickets whose labels on every target are accepted at the first classification."""
    return sum(all(is_accepted(r["pred"][h], thresholds[h]) for h in HEADS) for r in rows) / len(
        rows
    )


def plateau_rows(
    rows: Sequence[Row], head: str, curve: Sequence[TradeoffPoint]
) -> list[PlateauRow]:
    """The highest t at which the share accepted still equals that at the curve's first point,
    and the labels below the next grid step and below 0.60, by the check holding them back."""
    flat_to = max(p.threshold for p in curve if p.share_accepted == curve[0].share_accepted)
    out = []
    for bound in dict.fromkeys((round(flat_to + 0.05, 2), 0.60)):
        low = [r["pred"][head] for r in rows if (r["pred"][head]["confidence"] or 0.0) < bound]
        flags = [
            (entropy > ENTROPY_CUTOFF, margin < MARGIN_CUTOFF)
            for entropy, margin in (distribution_uncertainty(p.get("probs") or []) for p in low)
        ]
        by_entropy = sum(e for e, _ in flags)
        by_margin = sum(m and not e for e, m in flags)
        out.append(PlateauRow(head, flat_to, bound, len(low), by_entropy, by_margin))
    return out


def threshold_tradeoff(
    rows: Sequence[Row], grid: Sequence[float] = THRESHOLD_GRID
) -> ThresholdTradeoff:
    """Curves, knees and joint shares of Figure E1 from the development rows."""
    curves = {h: tradeoff_curve(rows, h, grid) for h in HEADS}
    knees = {h: knee(curves[h], "macro_precision") for h in HEADS}
    knees_accuracy = {h: knee(curves[h], "accuracy") for h in HEADS}
    clear = {
        "in use": clear_share(rows, THRESHOLDS_IN_USE),
        "knees on macro precision": clear_share(rows, knees),
        "knees on accuracy": clear_share(rows, knees_accuracy),
    }
    plateaus = [row for h in HEADS for row in plateau_rows(rows, h, curves[h])]
    return ThresholdTradeoff(len(rows), curves, knees, knees_accuracy, clear, plateaus)


def threshold_tradeoff_markdown(result: ThresholdTradeoff) -> str:
    """The knees, the joint shares at each set of thresholds, and why the flat curves are flat."""
    out = [
        f"Development half of the early-stopping subset: {result.n_rows} tickets; both ambiguity "
        f"checks on (entropy <= {ENTROPY_CUTOFF:.2f}, margin >= {MARGIN_CUTOFF:.2f}).",
        "",
        "| Target | Threshold in use | Knee on macro precision | Knee on accuracy |",
        "|---|---|---|---|",
    ]
    out += [
        f"| {h} | {THRESHOLDS_IN_USE[h]:.2f} | {result.knees[h]:.2f} | "
        f"{result.knees_accuracy[h]:.2f} |"
        for h in HEADS
    ]
    out += [
        "",
        "| Thresholds (type / priority / queue) | Clear every check at the first classification | "
        + " | ".join(f"{h}: accepted / macro precision / accuracy" for h in HEADS)
        + " |",
        "|---|---|" + "---|" * len(HEADS),
    ]
    for label, thresholds in result.threshold_sets():
        cells = []
        for h in HEADS:
            p = result.point(h, thresholds[h])
            cells.append(f"{p.share_accepted:.3f} / {p.macro_precision:.3f} / {p.accuracy:.3f}")
        out.append(
            f"| {label}: {' / '.join(f'{thresholds[h]:.2f}' for h in HEADS)} | "
            f"{result.clear_shares[label]:.3f} | " + " | ".join(cells) + " |"
        )
    out += [
        "",
        "| Target | Flat from 0.30 to | Dev tickets with top probability below that / below 0.60 | "
        "Held back by entropy | by margin only | Accepted |",
        "|---|---|---|---|---|---|",
    ]
    out += [
        f"| {r.head} | {r.flat_to:.2f} | {r.below} (< {r.bound:.2f}) | {r.by_entropy} | "
        f"{r.by_margin_only} | {r.not_held_back} |"
        for r in result.plateaus
    ]
    return "\n".join(out)
