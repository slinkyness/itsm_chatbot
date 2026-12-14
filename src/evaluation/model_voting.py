"""
model_voting.py: soft-voting ensembles over phase-4 models (SQ4, thesis §5.10).

Averages the per-class probabilities that tf4/sh4/uh4 persist with their
predictions (model_predictions.save_predictions_artifact's `proba`), per head, with
either uniform weights or weights tuned on phase 4's fixed VALIDATION slice of
train (src/evaluation/scoring.py::validation_row_ids), never on test (thesis §5.7).

Weight tuning cross-fits within that slice: the reported estimate
(`cv_val_macro_f1`) scores each fold with weights chosen on the other folds, and
the final weights are the ones that maximise macro-F1 over the whole slice. The
slice is still rows every component saw during training (tf3 refits on all of
train; sh/uh trials sample from it), so the tuned weights are an in-sample choice
- cross-fitting keeps the weight search from overfitting the slice, it doesn't
make the slice unseen. Uniform weights have no such caveat.

The voting run is logged under the first component's experiment and stage (no
separate stage code), tagged arch=voting / ensemble=voting, with its own test
predictions artifact, so compare_all's McNemar sweep compares it against its
components like any other eval run.

Run:
    python -m src.evaluation.model_voting --corpus multi_lang \\
        --components tf4:tfidf sh4:byt5 [--tuned] [--no-mlflow]
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass, field
from typing import Optional, Sequence

import mlflow
import numpy as np
from mlflow.exceptions import MlflowException
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, StratifiedKFold

from src.config.etl import GLOBAL_LANG_VOCAB
from src.evaluation import model_predictions
from src.evaluation.model_predictions import (
    MisalignedPredictionsError,
    _fetch_predictions,
)
from src.evaluation.model_runs import VOTING, eval_runs
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.mlflow_naming import CLEANED_SPLIT, VAL_SPLIT
from src.tracking import mlflow_db, mlflow_logging
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY

ENSEMBLE_TAG = VOTING
WEIGHT_STEP = 0.1
N_FOLDS = 5
# Seed of the cross-fitting folds tune_weights draws.
CV_SEED = 0


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------


@dataclass
class Component:
    """One ensemble member: a (stage, family) phase-4 model's per-head test and
    validation predictions, merged across its eval runs (tf4 logs one run per
    head; sh4/uh4 one run for every head)."""

    stage: str
    family: str
    arch: str
    run_ids: list[str] = field(default_factory=list)
    test: dict[str, dict] = field(default_factory=dict)
    val: dict[str, dict] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Display label "arch/family@stage", same form as model_runs.EvalRun.label."""
        return f"{self.arch}/{self.family}@{self.stage}"


def load_component(
    client: mlflow.MlflowClient, experiment_id: str, corpus: str, stage: str, family: str
) -> Component:
    """Resolve the newest predictions-logged eval run(s) for (corpus, stage, family)
    and merge their predictions per head (newest run wins a head). Seed replicates
    are never members (model_runs.eval_runs leaves them out)."""
    runs = eval_runs(
        client,
        experiment_id,
        corpus,
        stage,
        predictions_logged=True,
        tags={"model_name": family},
    )
    runs = [r for r in runs if r.data.tags.get("ensemble") != ENSEMBLE_TAG]
    if not runs:
        raise ValueError(f"no predictions-logged {stage} run for {family} on {corpus}")
    component = Component(stage=stage, family=family, arch=runs[0].data.tags.get("arch", stage))
    for run in runs:
        run_id = run.info.run_id
        test = _fetch_predictions(client, run_id, CLEANED_SPLIT)
        new_heads = [h for h in test if h not in component.test]
        if not new_heads:
            continue
        try:
            val = _fetch_predictions(client, run_id, VAL_SPLIT)
        except (OSError, MlflowException):  # phase-4 run logged before val predictions
            val = {}
        component.run_ids.append(run_id)
        for head in new_heads:
            component.test[head] = test[head]
            if head in val:
                component.val[head] = val[head]
    return component


def _aligned(records: Sequence[dict], context: str) -> tuple[np.ndarray, np.ndarray, list]:
    """(y_true, row_id, [proba per record]) for one head across components.
    Refuses to vote over records that don't cover the same rows in the same
    order, or that carry no probabilities."""
    for rec in records:
        if rec.get("row_id") is None or rec.get("proba") is None:
            raise ValueError(f"{context}: every member needs row_id and proba to vote")
    first = records[0]
    for rec in records[1:]:
        if not np.array_equal(rec["row_id"], first["row_id"]):
            raise MisalignedPredictionsError(f"{context}: members' row_id arrays differ")
    return first["y_true"], first["row_id"], [rec["proba"] for rec in records]


# ---------------------------------------------------------------------------
# Voting and weight tuning
# ---------------------------------------------------------------------------


def soft_vote(
    probas: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None
) -> tuple[np.ndarray, np.ndarray]:
    """(y_pred, blended proba): the weighted mean of the members' (n, K)
    probability matrices, uniform when `weights` is None."""
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in probas])
    w = np.full(len(probas), 1.0 / len(probas)) if weights is None else np.asarray(weights, float)
    if len(w) != len(probas):
        raise ValueError(f"{len(w)} weights for {len(probas)} members")
    blended = np.tensordot(w / w.sum(), stacked, axes=1)
    return blended.argmax(axis=1), blended


def simplex_grid(n_members: int, step: float = WEIGHT_STEP) -> list[tuple[float, ...]]:
    """Every weight vector on the simplex with the given step (all >= 0, sum 1)."""
    units = round(1 / step)
    return [
        tuple(c / units for c in combo)
        for combo in itertools.product(range(units + 1), repeat=n_members)
        if sum(combo) == units
    ]


@dataclass
class TunedWeights:
    """tune_weights' result: the member weights chosen on the whole validation slice (one per
    member, summing to 1), the cross-fitted macro-F1 estimate and each fold's chosen weights."""

    weights: tuple[float, ...]
    cv_val_macro_f1: float  # cross-fitted estimate: each fold scored with weights tuned on the rest
    fold_weights: list[tuple[float, ...]]


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _best(grid: list, preds: np.ndarray, y_true: np.ndarray, rows: np.ndarray) -> int:
    """Index of the grid point with the highest macro-F1 on `rows`: ties go to
    the point closest to uniform, so an uninformative slice doesn't pick an extreme."""
    uniform = np.full(len(grid[0]), 1.0 / len(grid[0]))
    scores = [_macro_f1(y_true[rows], preds[g][rows]) for g in range(len(grid))]
    best_score = max(scores)
    ties = [g for g, sc in enumerate(scores) if sc == best_score]
    return min(ties, key=lambda g: float(np.abs(np.asarray(grid[g]) - uniform).sum()))


def tune_weights(
    y_true: np.ndarray,
    probas: Sequence[np.ndarray],
    step: float = WEIGHT_STEP,
    n_folds: int = N_FOLDS,
    seed: int = CV_SEED,
) -> TunedWeights:
    """Pick simplex weights maximising macro-F1 on the VALIDATION slice, and
    cross-fit an honest estimate of how well tuned weights generalise within it.
    y_true is the slice's (n,) gold class ids, probas one (n, K) probability matrix per
    member, row-aligned; the grid has `step` spacing, folds are stratified when every
    class has at least n_folds rows."""
    y_true = np.asarray(y_true)
    grid = simplex_grid(len(probas), step)
    preds = np.stack([soft_vote(probas, w)[0] for w in grid])
    everything = np.arange(len(y_true))

    _, counts = np.unique(y_true, return_counts=True)
    splitter = (
        StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        if counts.min() >= n_folds
        else KFold(n_folds, shuffle=True, random_state=seed)
    )
    fold_scores, fold_weights = [], []
    for fit_rows, held_rows in splitter.split(everything, y_true):
        g = _best(grid, preds, y_true, fit_rows)
        fold_weights.append(grid[g])
        fold_scores.append(_macro_f1(y_true[held_rows], preds[g][held_rows]))
    return TunedWeights(
        weights=grid[_best(grid, preds, y_true, everything)],
        cv_val_macro_f1=float(np.mean(fold_scores)),
        fold_weights=fold_weights,
    )


# ---------------------------------------------------------------------------
# Ensemble evaluation
# ---------------------------------------------------------------------------


@dataclass
class VotingResult:
    """vote()'s output, keyed by head: `predictions` holds the voted test predictions ({"y_true",
    "y_pred", "row_id": int64 arrays, "proba": float32 (n, K)}), `weights` the member weights used
    (uniform unless tuned), `tuned` the TunedWeights of each tuned head."""
    predictions: dict[str, dict]  # voted test predictions, same record shape as a member's
    weights: dict[str, tuple[float, ...]]
    tuned: dict[str, TunedWeights]


def vote(components: Sequence[Component], tuned: bool) -> VotingResult:
    """Soft-vote every head all components predict. tuned=True needs every
    member's validation predictions for that head."""
    heads = sorted(set.intersection(*(set(c.test) for c in components)))
    if not heads:
        raise ValueError("the components share no head to vote on")
    out = VotingResult(predictions={}, weights={}, tuned={})
    for head in heads:
        y_true, row_id, probas = _aligned([c.test[head] for c in components], f"test [{head}]")
        weights: Optional[tuple[float, ...]] = None
        if tuned:
            missing = [c.label for c in components if head not in c.val]
            if missing:
                raise ValueError(
                    f"[{head}] no validation predictions for {missing} — rerun phase 4"
                )
            val_true, _, val_probas = _aligned([c.val[head] for c in components], f"val [{head}]")
            out.tuned[head] = tune_weights(val_true, val_probas)
            weights = out.tuned[head].weights
        y_pred, blended = soft_vote(probas, weights)
        out.weights[head] = weights or tuple([1.0 / len(components)] * len(components))
        out.predictions[head] = {
            "y_true": np.asarray(y_true, dtype=np.int64),
            "y_pred": y_pred.astype(np.int64),
            "row_id": np.asarray(row_id, dtype=np.int64),
            "proba": blended.astype(np.float32),
        }
    return out


def ensemble_test_metrics(corpus: str, predictions: dict[str, dict]) -> dict[str, float]:
    """test__{f1,accuracy,recall}__{head}__{lang}__m (+ global, baselines,
    consistency) for voted predictions: the same names sh4/uh4 log."""
    # scoring imports matplotlib; model_test_scoring and training_loop import torch
    # pylint: disable=import-outside-toplevel
    from src.evaluation import scoring as eval_
    from src.evaluation.model_test_scoring import _baseline_metric_names, _eval_metric_names
    from src.model.training_loop import _compute_head_metrics, accumulate_lang_metrics

    # pylint: enable=import-outside-toplevel
    lang_ids = TFIDFDataset.load(corpus=corpus, split=CLEANED_SPLIT).lang_ids
    preds = {h: p["y_pred"].tolist() for h, p in predictions.items()}
    labels = {h: p["y_true"].tolist() for h, p in predictions.items()}
    langs = {h: lang_ids[p["row_id"]].astype(int).tolist() for h, p in predictions.items()}
    metrics = _compute_head_metrics(preds, labels)
    metrics.update(accumulate_lang_metrics(preds, labels, langs, lang_vocab=GLOBAL_LANG_VOCAB))
    return {
        **_eval_metric_names(metrics),
        **_baseline_metric_names(predictions),
        **eval_.consistency_test_metric(corpus, predictions),
    }


def log_voting_run(
    client: mlflow.MlflowClient,
    corpus: str,
    components: Sequence[Component],
    result: VotingResult,
    metrics: dict[str, float],
    tuned: bool,
) -> str:
    """Log the ensemble as an eval run under the first component's experiment and
    stage, tagged so model_significance.compare_all and the results tables can tell it apart."""
    first = components[0]
    experiment_id = client.get_run(first.run_ids[0]).info.experiment_id
    family = "+".join(c.family for c in components)
    run_id = mlflow_logging.create_corpus_run(
        client,
        experiment_id,
        corpus,
        stage=first.stage,
        model_family=ENSEMBLE_TAG,
        model_name=family,
    )
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tags(
            {
                "arch": ENSEMBLE_TAG,
                "ensemble": ENSEMBLE_TAG,
                "voting_weighting": "tuned" if tuned else "uniform",
                "voting_components": ",".join(c.label for c in components),
                "voting_component_runs": ",".join(r for c in components for r in c.run_ids),
            }
        )
        mlflow.log_params(
            {f"voting_weights__{h}": json.dumps(list(w)) for h, w in result.weights.items()}
        )
        if result.tuned:
            mlflow.log_params(
                {
                    f"cv_val_macro_f1__{h}": round(t.cv_val_macro_f1, 4)
                    for h, t in result.tuned.items()
                }
            )
        mlflow.log_metrics(metrics)
        model_predictions.log_predictions_artifact(
            result.predictions, corpus=corpus, arch=ENSEMBLE_TAG, family=family
        )
    return run_id


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_component(spec: str) -> tuple[str, str]:
    stage, sep, family = spec.partition(":")
    if not sep or stage[-1:] != "4":
        raise argparse.ArgumentTypeError(
            f"expected <phase-4 stage>:<family>, e.g. sh4:byt5 — got {spec!r}"
        )
    return stage, family


def build_parser() -> argparse.ArgumentParser:
    """CLI: --corpus, --components (two or more <stage>:<family>), --tuned and --no-mlflow."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--corpus", required=True)
    parser.add_argument(
        "--components",
        nargs="+",
        type=_parse_component,
        required=True,
        help="Two or more members as <stage>:<family>, e.g. tf4:tfidf sh4:byt5 uh4:mbert.",
    )
    parser.add_argument(
        "--tuned",
        action="store_true",
        help="Tune weights on phase 4's validation slice (cross-fitted); default is uniform.",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="Print metrics; log nothing.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry: load each component's phase-four predictions from its family's experiment,
    soft-vote them (vote), score the voted test predictions, print the weights and every
    all-language metric (keys with __all__m, per head and global), and log a voting run unless
    --no-mlflow."""
    args = build_parser().parse_args(argv)
    if len(args.components) < 2:
        raise SystemExit("soft voting needs at least two --components")
    client = mlflow.MlflowClient(tracking_uri=mlflow_db.build_pg_uri())
    mlflow.set_tracking_uri(mlflow_db.build_pg_uri())

    components = []
    for stage, family in args.components:
        experiment = client.get_experiment_by_name(EXPERIMENT_BY_FAMILY[family])
        if experiment is None:
            raise SystemExit(f"no MLflow experiment for family {family!r}")
        components.append(
            load_component(client, experiment.experiment_id, args.corpus, stage, family)
        )

    result = vote(components, tuned=args.tuned)
    metrics = ensemble_test_metrics(args.corpus, result.predictions)
    for head, weights in result.weights.items():
        extra = ""
        if head in result.tuned:
            extra = f"  cv_val_macro_f1={result.tuned[head].cv_val_macro_f1:.4f}"
        print(f"[{head}] weights={weights}{extra}")
    for key in sorted(k for k in metrics if "__all__m" in k):
        print(f"  {key} = {metrics[key]:.4f}")
    if not args.no_mlflow:
        run_id = log_voting_run(client, args.corpus, components, result, metrics, args.tuned)
        print(f"Logged voting run {run_id}")


if __name__ == "__main__":
    main()
