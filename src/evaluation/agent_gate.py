"""
agent_gate.py: how well the assistant's acceptance gate separates right from wrong predictions,
on the development half of a classifier's held-out training tickets (the rows of
agent_thresholds.load_dev_rows_file; the hold-out half is never read).

The assistant's former threshold rule accepted a prediction when its top probability reached the
target's threshold and it passed each check switched on for the classifier: normalised entropy at most
a cut-off, and a lead over the second class of at least a cut-off (the assistant now gates by Chow's
cost rule alone, agent/state.py::confidence_threshold). This module asks, per target:

  1. error detection: how well each score ranks wrong predictions above right ones (area under the
     ROC curve and average precision, the wrong predictions as the positive class), for the top
     probability, the normalised entropy, the negative lead, and a logistic regression on entropy and
     lead whose scores are out of fold (5 folds), so it is not scored on the rows it was fitted on;
  2. a grid of entropy and lead cut-offs, with and without the target's threshold: the share of
     predictions accepted and their accuracy, macro-averaged precision (every class of the target, an
     unpredicted class counting as 0, as threshold_tradeoff and KPI 3) and macro-averaged recall;
  3. risk-coverage curves: accuracy of the accepted predictions against their share, accepting in the
     order of each score;
  4. thresholds per predicted class: whether a cut-off pair chosen per class beats one pair for the
     target, chosen and scored in 5-fold cross-validation within the development half.

Every measure is computed on the development half only; nothing here is chosen for the assistant.

The error-detection step is the misclassification-detection set-up of Hendrycks and Gimpel (2017):
threshold-free AUROC and AUPR, reported with the wrong and with the right predictions as the positive
class, beside the classifier's accuracy; entropy, lead and their combination are scored beside the
maximum softmax probability.

Run from the repo root:
    python -m src.evaluation.agent_gate xlmr=<es_probs.jsonl> mbert=<...> tfidf=<...> byt5=<...> \\
        mbert_bugs=<...> --out-dir DIR [--target-accuracy A]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from src.evaluation.agent_thresholds import (
    ENTROPY_CUTOFF,
    MARGIN_CUTOFF,
    THRESHOLDS_IN_USE,
    Row,
    distribution_uncertainty,
    load_dev_rows_file,
    macro_precision,
)

# Per classifier behind the assistant: corpus, the thresholds in use and the checks switched on (None =
# off), as the test runs used them (Section 6.2; Appendix E.1 thresholds table and E.3).
GATES: dict[str, dict[str, Any]] = {
    "xlmr": {"corpus": "multi_lang", "name": "XLM-R", "thresholds": THRESHOLDS_IN_USE, "entropy": ENTROPY_CUTOFF,
             "lead": MARGIN_CUTOFF},
    "mbert": {"corpus": "multi_lang", "name": "mBERT", "thresholds": THRESHOLDS_IN_USE, "entropy": ENTROPY_CUTOFF,
              "lead": MARGIN_CUTOFF},
    "tfidf": {"corpus": "multi_lang", "name": "TF-IDF", "thresholds": THRESHOLDS_IN_USE, "entropy": ENTROPY_CUTOFF,
              "lead": None},
    "byt5": {"corpus": "multi_lang", "name": "ByT5", "thresholds": {**THRESHOLDS_IN_USE, "priority": 0.30},
             "entropy": ENTROPY_CUTOFF, "lead": None},
    "mbert_bugs": {"corpus": "linux_bugs", "name": "mBERT", "thresholds": {"priority": 0.60, "l1": 0.60, "l2": 0.55},
                   "entropy": ENTROPY_CUTOFF, "lead": None},
}
ENTROPY_GRID: tuple[Optional[float], ...] = (0.5, 0.6, 0.7, 0.8, 0.9, None)
LEAD_GRID: tuple[Optional[float], ...] = (None, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
SCORES = ("top probability", "entropy", "negative lead", "logistic regression")
FOLDS = 5
SEED = 0


@dataclass(frozen=True)
class TargetData:
    """One target's development rows as arrays: top probability, normalised entropy, lead,
    predicted and correct labels, and every class of the target (gold or predicted)."""

    head: str
    top: np.ndarray
    entropy: np.ndarray
    lead: np.ndarray
    predicted: np.ndarray
    gold: np.ndarray
    classes: tuple[str, ...]

    @property
    def wrong(self) -> np.ndarray:
        """1 for a wrong prediction, 0 for a right one."""
        return (self.predicted != self.gold).astype(int)


def target_data(rows: Sequence[Row], head: str) -> TargetData:
    """The rows of one target that carry a probability vector, as a TargetData."""
    kept = [r for r in rows if r["pred"][head].get("probs")]
    shape = [distribution_uncertainty(r["pred"][head]["probs"]) for r in kept]
    predicted = np.array([r["pred"][head]["label"] for r in kept])
    gold = np.array([r["gold"][head] for r in kept])
    return TargetData(
        head=head,
        top=np.array([float(r["pred"][head]["confidence"] or 0.0) for r in kept]),
        entropy=np.array([e for e, _ in shape]),
        lead=np.array([m for _, m in shape]),
        predicted=predicted,
        gold=gold,
        classes=tuple(sorted(set(predicted) | set(gold))),
    )


# ---------------------------------------------------------------------------
# 1. Error detection
# ---------------------------------------------------------------------------


def logistic_scores(d: TargetData, folds: int = FOLDS, seed: int = SEED) -> np.ndarray:
    """Out-of-fold probability of a wrong prediction from a logistic regression on entropy and lead:
    each row is scored by the model fitted on the other folds (stratified by right or wrong)."""
    # pylint: disable-next=import-outside-toplevel
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold  # pylint: disable=import-outside-toplevel

    x = np.column_stack([d.entropy, d.lead])
    y = d.wrong
    out = np.zeros(len(y))
    for fit, score in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y):
        out[score] = LogisticRegression().fit(x[fit], y[fit]).predict_proba(x[score])[:, 1]
    return out


def risk_scores(d: TargetData) -> dict[str, np.ndarray]:
    """Each score oriented so that a higher value means a prediction more likely wrong."""
    return {
        "top probability": -d.top,
        "entropy": d.entropy,
        "negative lead": -d.lead,
        "logistic regression": logistic_scores(d),
    }


def error_detection(d: TargetData) -> dict[str, Any]:
    """Base error rate, and per score the area under the ROC curve and the average precision with
    the wrong predictions as the positive class (0.5 and the error rate are chance)."""
    # pylint: disable-next=import-outside-toplevel
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = d.wrong
    return {
        "n": int(len(y)),
        "error_rate": float(y.mean()),
        "accuracy": float(1 - y.mean()),
        "scores": {
            name: {
                "auroc": float(roc_auc_score(y, s)),
                "aupr": float(average_precision_score(y, s)),
                # The same score with the right predictions as the positive class (Hendrycks and Gimpel's "Succ").
                "aupr_success": float(average_precision_score(1 - y, -s)),
            }
            for name, s in risk_scores(d).items()
        },
    }


# ---------------------------------------------------------------------------
# 2. Grid of cut-offs
# ---------------------------------------------------------------------------


def accepted_mask(d: TargetData, threshold: float, entropy: Optional[float], lead: Optional[float]) -> np.ndarray:
    """The gate: top probability at least `threshold` and each switched-on check passed."""
    mask = d.top >= threshold
    if entropy is not None:
        mask &= d.entropy <= entropy
    if lead is not None:
        mask &= d.lead >= lead
    return mask


def macro_recall(predicted: np.ndarray, gold: np.ndarray) -> float:
    """Macro-averaged recall over the classes among `gold` (the accepted predictions' correct labels)."""
    classes = sorted(set(gold))
    return float(np.mean([np.mean(predicted[gold == c] == c) for c in classes])) if classes else float("nan")


def measures(d: TargetData, mask: np.ndarray) -> dict[str, float]:
    """Share accepted, and accuracy, macro precision (every class of the target, an unpredicted class
    as 0) and macro recall of the accepted predictions."""
    p, g = d.predicted[mask], d.gold[mask]
    n = int(mask.sum())
    return {
        "share": n / len(mask),
        "n": n,
        "accuracy": float((p == g).mean()) if n else float("nan"),
        "macro_precision": macro_precision(zip(p, g), d.classes) if n else float("nan"),
        "macro_recall": macro_recall(p, g),
    }


def check_grid(d: TargetData, threshold: float) -> list[dict[str, Any]]:
    """Every pair of ENTROPY_GRID and LEAD_GRID cut-offs, with the checks alone (threshold 0) and
    with the target's threshold."""
    return [
        {"threshold": t, "entropy": e, "lead": m, **measures(d, accepted_mask(d, t, e, m))}
        for t in (0.0, threshold)
        for e in ENTROPY_GRID
        for m in LEAD_GRID
    ]


def best_pairs(grid: Sequence[dict[str, Any]], measure: str, target: float) -> list[dict[str, Any]]:
    """Per threshold setting, the pair with the largest share accepted whose `measure` reaches `target`."""
    out = []
    for t in sorted({g["threshold"] for g in grid}):
        ok = [g for g in grid if g["threshold"] == t and g["n"] and g[measure] >= target]
        if ok:
            out.append(max(ok, key=lambda g: (g["share"], g[measure])))
    return out


# ---------------------------------------------------------------------------
# 3. Risk-coverage
# ---------------------------------------------------------------------------


def risk_coverage(
    right: np.ndarray, risk: np.ndarray, points: int = 50, first_share: float = 0.05
) -> list[tuple[float, float]]:
    """(share accepted, accuracy) when the predictions (`right`: whether each is correct) are
    accepted from the lowest risk upwards, at `points` evenly spaced shares from `first_share`
    (smaller shares rest on a handful of predictions) to 1 (ties broken by row order)."""
    order = np.argsort(risk, kind="stable")
    cumulative = np.cumsum(right[order]) / np.arange(1, len(right) + 1)
    shares = np.linspace(first_share, 1.0, points)
    return [(float(s), float(cumulative[max(int(round(s * len(right))) - 1, 0)])) for s in shares]


# ---------------------------------------------------------------------------
# 4. Cut-offs per predicted class
# ---------------------------------------------------------------------------


def _choose(
    d: TargetData, rows: np.ndarray, threshold: float, target: float
) -> Optional[tuple[Optional[float], Optional[float]]]:
    """The grid pair with the largest share of `rows` accepted at accuracy >= target; None (accept
    none of these rows) when no pair reaches it."""
    best: Optional[tuple[Optional[float], Optional[float]]] = None
    best_share = -1.0
    for e in ENTROPY_GRID:
        for m in LEAD_GRID:
            mask = accepted_mask(d, threshold, e, m) & rows
            n = mask.sum()
            if n and (d.predicted[mask] == d.gold[mask]).mean() >= target and n / max(rows.sum(), 1) > best_share:
                best, best_share = (e, m), n / max(rows.sum(), 1)
    return best


def per_class_comparison(d: TargetData, threshold: float, target: float, folds: int = FOLDS, seed: int = SEED) -> dict[str, Any]:
    """5-fold cross-validation within the development half: on each training fold choose one cut-off
    pair for the target, and one per predicted class, each the pair with the largest share at
    accuracy >= target (a class for which no pair reaches it is not accepted at all); score both on
    the held-out fold. Returns the pooled out-of-fold measures."""
    rng = np.random.default_rng(seed)
    fold_of = rng.permutation(np.arange(len(d.top)) % folds)
    target_mask: np.ndarray = np.zeros(len(d.top), bool)
    class_mask: np.ndarray = np.zeros(len(d.top), bool)
    for k in range(folds):
        train, test = fold_of != k, fold_of == k
        pair = _choose(d, train, threshold, target)
        if pair is not None:
            target_mask |= accepted_mask(d, threshold, *pair) & test
        for c in d.classes:
            pair = _choose(d, train & (d.predicted == c), threshold, target)
            if pair is not None:
                class_mask |= accepted_mask(d, threshold, *pair) & test & (d.predicted == c)
    return {"one pair": measures(d, target_mask), "pair per class": measures(d, class_mask)}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def validate(rows: Sequence[Row], setting: str, target_accuracy: Optional[float] = None) -> dict[str, Any]:
    """Every result per target for one classifier of GATES. The target accuracy defaults to the accuracy
    of the predictions the gate in use accepts (the bar of the threshold rule of Section 5.7)."""
    gate = GATES[setting]
    out: dict[str, Any] = {"setting": setting, "corpus": gate["corpus"], "classifier": gate["name"],
                           "n_rows": len(rows), "gate": gate, "targets": {}}
    for head, threshold in gate["thresholds"].items():
        d = target_data(rows, head)
        in_use = measures(d, accepted_mask(d, threshold, gate["entropy"], gate["lead"]))
        bar = in_use["accuracy"] if target_accuracy is None else target_accuracy
        grid = check_grid(d, threshold)
        out["targets"][head] = {
            "in_use": in_use,
            "target_accuracy": bar,
            "error_detection": error_detection(d),
            "grid": grid,
            "best_for_accuracy": best_pairs(grid, "accuracy", bar),
            "best_for_precision": best_pairs(grid, "macro_precision", in_use["macro_precision"]),
            "risk_coverage": {name: risk_coverage(d.predicted == d.gold, s) for name, s in risk_scores(d).items()},
            "per_class": per_class_comparison(d, threshold, bar),
        }
    return out


def _cut(value: Optional[float]) -> str:
    return "off" if value is None else f"{value:.2f}"


def report_markdown(result: Mapping[str, Any]) -> str:
    """The results as markdown tables."""
    gate = result["gate"]
    lines = [f"# Gate validation, {result['classifier']} on {result['corpus']} ({result['n_rows']} development rows)", "",
             f"Gate in use: thresholds {gate['thresholds']}, entropy cut-off {_cut(gate['entropy'])}, "
             f"lead cut-off {_cut(gate['lead'])}.", "",
             "## 1. Error detection (logistic regression out of fold)", "",
             "AUROC (chance 0.5); AUPR with the wrong predictions as positive class (chance = error rate) and with "
             "the right ones as positive class (chance = accuracy).", "",
             "| Target | n | Error rate | " + " | ".join(f"{s}: AUROC / AUPR wrong / AUPR right" for s in SCORES) + " |",
             "|---|---|---|" + "---|" * len(SCORES)]
    for head, r in result["targets"].items():
        e = r["error_detection"]
        lines.append(f"| {head} | {e['n']} | {e['error_rate']:.3f} | "
                     + " | ".join(f"{e['scores'][s]['auroc']:.3f} / {e['scores'][s]['aupr']:.3f} / "
                                  f"{e['scores'][s]['aupr_success']:.3f}" for s in SCORES) + " |")
    lines += ["", "## 2. The gate in use, and the best cut-off pairs", "",
              "Best = the largest share accepted whose accuracy (or macro precision) reaches that of the gate in use.", "",
              "| Target | Setting | Threshold | Entropy | Lead | Share | Accuracy | Macro precision | Macro recall |",
              "|---|---|---|---|---|---|---|---|---|"]
    for head, r in result["targets"].items():
        u = r["in_use"]
        t = gate["thresholds"][head]
        lines.append(f"| {head} | in use | {t:.2f} | {_cut(gate['entropy'])} | {_cut(gate['lead'])} | {u['share']:.3f} | "
                     f"{u['accuracy']:.3f} | {u['macro_precision']:.3f} | {u['macro_recall']:.3f} |")
        for label, key in (("best for accuracy", "best_for_accuracy"), ("best for precision", "best_for_precision")):
            for g in r[key]:
                lines.append(f"| {head} | {label} | {g['threshold']:.2f} | {_cut(g['entropy'])} | {_cut(g['lead'])} | "
                             f"{g['share']:.3f} | {g['accuracy']:.3f} | {g['macro_precision']:.3f} | {g['macro_recall']:.3f} |")
    lines += ["", "## 3. Cut-offs per predicted class (5-fold cross-validation within the development half)", "",
              "| Target | Target accuracy | One pair: share / accuracy / macro precision | Pair per class: share / accuracy / macro precision |",
              "|---|---|---|---|"]
    for head, r in result["targets"].items():
        a, b = r["per_class"]["one pair"], r["per_class"]["pair per class"]
        lines.append(f"| {head} | {r['target_accuracy']:.3f} | {a['share']:.3f} / {a['accuracy']:.3f} / {a['macro_precision']:.3f} | "
                     f"{b['share']:.3f} / {b['accuracy']:.3f} / {b['macro_precision']:.3f} |")
    lines += ["", "## 4. Full grid (threshold 0 = the checks alone)", "",
              "| Target | Threshold | Entropy | Lead | Share | Accuracy | Macro precision | Macro recall |", "|---|---|---|---|---|---|---|---|"]
    for head, r in result["targets"].items():
        lines += [f"| {head} | {g['threshold']:.2f} | {_cut(g['entropy'])} | {_cut(g['lead'])} | {g['share']:.3f} | "
                  f"{g['accuracy']:.3f} | {g['macro_precision']:.3f} | {g['macro_recall']:.3f} |" for g in r["grid"]]
    return "\n".join(lines) + "\n"


def summary_markdown(results: Sequence[Mapping[str, Any]]) -> str:
    """One table over every classifier: error rate and, per score, AUROC, AUPR (wrong positive) and AUPR
    (right positive), then the gate in use against the best pair and the per-class comparison."""
    lines = ["| Classifier | Target | Error rate | " + " | ".join(f"{s}: AUROC / AUPR wrong / AUPR right" for s in SCORES)
             + " | Gate in use: share / accuracy | Best pair, same accuracy: share | One pair / per class: share |",
             "|---|---|---|" + "---|" * len(SCORES) + "---|---|---|"]
    for res in results:
        for head, r in res["targets"].items():
            e = r["error_detection"]
            best = max((g["share"] for g in r["best_for_accuracy"]), default=float("nan"))
            pc = r["per_class"]
            lines.append(
                f"| {res['classifier']} ({res['corpus']}) | {head} | {e['error_rate']:.3f} | "
                + " | ".join(f"{e['scores'][s]['auroc']:.3f} / {e['scores'][s]['aupr']:.3f} / {e['scores'][s]['aupr_success']:.3f}"
                             for s in SCORES)
                + f" | {r['in_use']['share']:.3f} / {r['in_use']['accuracy']:.3f} | {best:.3f} | "
                f"{pc['one pair']['share']:.3f} / {pc['pair per class']['share']:.3f} |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """CLI: SETTING=FILE pairs (SETTING one of GATES), --out-dir and --target-accuracy."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pairs", nargs="+", help="setting=es_probs.jsonl, setting one of " + ", ".join(GATES))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-accuracy", type=float, default=None)
    return parser


def write_reports(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Validate each SETTING=FILE pair's development half, write one markdown and JSON file per
    setting into args.out_dir and a summary over all (printed too); returns the results."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for pair in args.pairs:
        setting, path = pair.split("=", 1)
        result = validate(load_dev_rows_file(Path(path)), setting, args.target_accuracy)
        result["source"] = path
        results.append(result)
        (args.out_dir / f"gate_{setting}.md").write_text(report_markdown(result), encoding="utf-8")
        (args.out_dir / f"gate_{setting}.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    summary = summary_markdown(results)
    (args.out_dir / "gate_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry: write_reports on the parsed arguments."""
    write_reports(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
