"""Fixtures shared by the tests/src/evaluation modules."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import model_cells as pc

# Classes per target of the synthetic es_probs file; any distinct labels will do.
_ES_PROBS_CLASSES = {
    "type": ["Incident", "Request", "Problem", "Change"],
    "priority": ["low", "medium", "high"],
    "queue": ["q0", "q1", "q2", "q3", "q4"],
}


def _es_probs_row(scenario_id: str, rng: random.Random) -> dict:
    """One es_probs-shaped row: gold labels and per target a label, its confidence and the
    probability vector, the gold class usually but not always the most probable."""
    gold, pred = {}, {}
    for head, classes in _ES_PROBS_CLASSES.items():
        gold[head] = rng.choice(classes)
        weights = [rng.random() for _ in classes]
        if rng.random() < 0.7:
            weights[classes.index(gold[head])] += rng.uniform(0.5, 6.0)
        total = sum(weights)
        probs = [w / total for w in weights]
        top = max(range(len(classes)), key=probs.__getitem__)
        pred[head] = {"label": classes[top], "confidence": probs[top], "probs": probs}
    return {"scenario_id": scenario_id, "language": "en", "gold": gold, "pred": pred}


@pytest.fixture
def es_probs(tmp_path: Path) -> Path:
    """A shuffled synthetic es_probs.jsonl of 120 rows, so sorting decides the split. Used by
    the threshold trade-off, early-stopping probabilities and results-figure tests."""
    rng = random.Random(20261028)
    rows = [_es_probs_row(f"es-{i:04d}", rng) for i in range(120)]
    rng.shuffle(rows)
    path = tmp_path / "es_probs.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    return path


# ── Synthetic phase-four runs and predictions (phase4_cells, findings data, figures) ──

PHASE4_N_TEST = 300


def phase4_labels(seed: int, n_classes: int = 4) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_classes, size=PHASE4_N_TEST)


def noisy_labels(y_true: np.ndarray, seed: int, flip: float) -> np.ndarray:
    """y_true with a share `flip` of its rows replaced by a random class."""
    rng = np.random.default_rng(seed)
    out = y_true.copy()
    mask = rng.random(len(out)) < flip
    out[mask] = rng.integers(0, int(y_true.max()) + 1, size=int(mask.sum()))
    return out


def phase4_metrics(prefix: str, values: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}__{m}__type__all__m": v for m, v in values.items()}


def phase4_run(run_id: str, stage: str, family: str, **kw) -> pc.LoggedRun:
    defaults = {
        "corpus": "multi_lang",
        "unit": run_id,
        "start_time": 0,
        "metrics": {},
        "copy": None,
        "predictions_logged": True,
    }
    return pc.LoggedRun(run_id=run_id, stage=stage, family=family, **{**defaults, **kw})


def phase4_synthetic():
    """Kaggle: TF-IDF at tf4 (one copy), XLM-R at sh4 (three replicates), mBERT at sh4 with one
    replicate lacking its predictions artifact; a Bugzilla run and an sh3 run that must be
    ignored. Raw-test runs for TF-IDF and XLM-R. The fake fetch serves 'type' predictions."""
    y = phase4_labels(11)
    preds: dict[tuple[str, str], dict] = {}
    evals: list[pc.LoggedRun] = []
    raws: list[pc.LoggedRun] = []

    def add(run_id, stage, family, split_preds, metrics, raw=False, **kw):
        for split, p in split_preds.items():
            preds[run_id, split] = {"type": {"y_true": y, "y_pred": p}}
        (raws if raw else evals).append(phase4_run(run_id, stage, family, metrics=metrics, **kw))

    tfidf = noisy_labels(y, 20, 0.2)
    add("tf", "tf4", "tfidf", {"test": tfidf}, phase4_metrics("test", {"f1": 0.80, "accuracy": 0.81}))
    for i in range(3):
        p = noisy_labels(y, 30 + i, 0.3)
        add(
            f"x{i}",
            "sh4",
            "xlmr",
            {"test": p},
            phase4_metrics("test", {"f1": 0.70 + i / 100, "accuracy": 0.72}),
            copy=i,
        )
        add(
            f"rx{i}",
            "sh4",
            "xlmr",
            {"test": p, "test_raw": noisy_labels(p, 40 + i, 0.05)},
            {
                **phase4_metrics("test", {"f1": 0.70, "accuracy": 0.72}),
                **phase4_metrics("test_raw", {"f1": 0.68 + i / 100, "accuracy": 0.71}),
            },
            raw=True,
            copy=i,
        )
    add("m0", "sh4", "mbert", {"test": noisy_labels(y, 50, 0.3)}, phase4_metrics("test", {"f1": 0.6}), copy=0)
    add("m1", "sh4", "mbert", {}, phase4_metrics("test", {"f1": 0.62}), copy=1)
    add(
        "rtf",
        "tf4",
        "tfidf",
        {"test": tfidf, "test_raw": tfidf},
        {
            **phase4_metrics("test", {"f1": 0.80, "accuracy": 0.81}),
            **phase4_metrics("test_raw", {"f1": 0.80, "accuracy": 0.81}),
        },
        raw=True,
    )
    add("bz", "tf4", "tfidf", {}, phase4_metrics("test", {"f1": 0.1}), corpus="linux_bugs")
    add("val", "sh3", "xlmr", {}, phase4_metrics("test", {"f1": 0.1}))
    return y, evals, raws, (lambda run_id, split: preds.get((run_id, split)))


# ── Synthetic labels and seed copies for the macro-F1 bootstrap (significance, tables) ──

BOOTSTRAP_N_CLASSES = 5


def bootstrap_labels(n: int = 1500, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, BOOTSTRAP_N_CLASSES, size=n)


def bootstrap_predict(y: np.ndarray, accuracy: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wrong = rng.random(len(y)) > accuracy
    noise = rng.integers(0, BOOTSTRAP_N_CLASSES, size=len(y))
    return np.where(wrong, noise, y)


def bootstrap_copies(y: np.ndarray) -> dict:
    def run(acc: float, seed: int) -> dict:
        return {"queue": {"y_true": y, "y_pred": bootstrap_predict(y, acc, seed), "row_id": np.arange(len(y))}}

    return {
        ("shared", "byt5"): [run(0.74, s) for s in (1, 2, 3)],
        ("shared", "mbert"): [run(0.70, s) for s in (4, 5, 6)],
        ("shared", "xlmr"): [run(0.76, s) for s in (7, 8, 9)],
        ("tfidf", "tfidf"): [run(0.60, 10)],
    }
