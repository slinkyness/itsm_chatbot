"""
model_cells.py: the phase-four results as cells, one per (target, family, stage, measure) of a
corpus, for every reader that shows them (the thesis figures and the findings notebook's
staged data).

A cell holds the logged test score of each seed copy of a design and, when the copies' test
predictions can be read, its 95 % two-level bootstrap interval over copies and test tickets
(model_bootstrap.bootstrap_rounds, the draws of model_bootstrap.bootstrap_macro_f1). `score_cells`
builds the test scores, `raw_cells` the raw-text check (raw minus cleaned test score of each
copy, paired per copy). `load_phase4_inputs` finds the runs and reads their predictions:
read-only, run search and artifact download only. `with_unit_copies` completes
model_bootstrap.collect_copies' copies with the whole run unit of a design without seed
replicates (tf4 logs one artifact per target on its child runs), so every target is compared.

Runs come from model_runs.fetch_eval_runs (the one finder) and the raw-test experiment;
`LoggedRun` adds what grouping needs on top of an eval run: the seed-copy index, the unit
(a tf4 parent and its per-target children) and whether predictions were logged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from src.config.model import SUPPORTED_BACKBONES
from src.evaluation.model_runs import (
    EVAL_STAGES,
    VOTING,
    experiment_ids,
    fetch_eval_runs,
    search_all_runs,
    select_units,
)
from src.schema.display_names import ALPHA
from src.schema.mlflow_naming import (
    AGG_MEAN,
    CLEANED_SPLIT,
    LANG_ALL,
    RAW_SPLIT,
    RAW_TEST_EXPERIMENT,
    REPLICATE_IDX_TAG,
    REPLICATE_OF_TAG,
    MetricKey,
    RawTestMetricKey,
    test_metric_key,
)
from src.tracking import mlflow_db
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY

log = logging.getLogger(__name__)

# Targets per corpus, in the order the thesis reports them.
CORPUS_HEADS = {
    "multi_lang": ("type", "priority", "queue"),
    "linux_bugs": ("l1", "l2", "flattened", "priority"),
}
FAMILIES = ("tfidf", *SUPPORTED_BACKBONES)
PHASE4_STAGES = EVAL_STAGES
MEASURES = (("f1", "Macro F1"), ("accuracy", "Accuracy"))

# Rounds of the two-level bootstrap (thesis Section 5.6) and its seed: the defaults of every
# bootstrap in model_bootstrap.py, model_raw_test.py and model_arm_compare.py.
N_BOOT = 10_000
BOOT_SEED = 0


@dataclass(frozen=True)
class LoggedRun:
    """One finished run as the phase-four cells read it. `unit` groups a run with its child
    runs (tf4 logs one model as a parent and one child per target); `copy` is the seed-replicate
    index, None for the promoted run itself."""

    run_id: str
    corpus: str
    stage: str
    family: str
    unit: str
    start_time: int
    metrics: Mapping[str, float]
    copy: Optional[int] = None
    predictions_logged: bool = False


def _copy_index(tags: Mapping[str, str]) -> Optional[int]:
    return int(tags.get(REPLICATE_IDX_TAG, 0)) if REPLICATE_OF_TAG in tags else None


def eval_logged_run(run: Any) -> LoggedRun:
    """A model_runs.EvalRun (a tf4/sh4/uh4 eval run) as a LoggedRun."""
    return LoggedRun(
        run_id=run.run_id,
        corpus=run.corpus,
        stage=run.stage,
        family=run.family,
        unit=run.tags.get("mlflow.parentRunId", run.run_id),
        start_time=run.start_time,
        metrics=run.metrics,
        copy=_copy_index(run.tags),
        predictions_logged=run.tags.get("predictions_logged") == "true",
    )


def raw_logged_run(run: Any) -> LoggedRun:
    """An MLflow run of the raw-test experiment (model_raw_test_cli.log_to_mlflow) as a
    LoggedRun: its stage is the scored model's (source_stage), and it always logs the cleaned
    and the raw predictions."""
    tags = run.data.tags
    return LoggedRun(
        run_id=run.info.run_id,
        corpus=tags.get("corpus", ""),
        stage=tags.get("source_stage", ""),
        family=tags.get("model_family", ""),
        unit=run.info.run_id,
        start_time=int(run.info.start_time or 0),
        metrics=dict(run.data.metrics),
        copy=_copy_index(tags),
        predictions_logged=True,
    )


Unit = list[LoggedRun]
CellKey = tuple[str, str, str, str]  # (head, family, stage, measure)


def _newest(unit: Unit) -> int:
    return max(r.start_time for r in unit)


def copy_groups(runs: Iterable[LoggedRun]) -> dict[tuple[str, str, str], list[Unit]]:
    """(corpus, stage, family) -> the units that are its seed copies, as model_bootstrap.collect_copies
    picks them: the seed replicates where they exist (the newest unit per replicate index, in
    index order), otherwise the newest unit of the promoted run alone."""
    groups: dict[tuple[str, str, str], dict[tuple[Optional[int], str], Unit]] = {}
    for run in runs:
        key = (run.corpus, run.stage, run.family)
        groups.setdefault(key, {}).setdefault((run.copy, run.unit), []).append(run)
    out: dict[tuple[str, str, str], list[Unit]] = {}
    for key, units in groups.items():
        by_copy: dict[int, Unit] = {}
        for (copy, _), unit in units.items():
            if copy is not None and (copy not in by_copy or _newest(unit) > _newest(by_copy[copy])):
                by_copy[copy] = unit
        if by_copy:
            out[key] = [by_copy[i] for i in sorted(by_copy)]
        else:
            out[key] = [max(units.values(), key=_newest)]
    return out


def unit_value(unit: Unit, key: str) -> Optional[float]:
    """The value of a metric in a unit; inside a unit the newest run wins a key logged twice."""
    for run in sorted(unit, key=lambda r: r.start_time, reverse=True):
        if key in run.metrics:
            return float(run.metrics[key])
    return None


Fetch = Callable[[str, str], Optional[Mapping[str, Mapping[str, Any]]]]


def unit_predictions(
    unit: Unit, head: str, split: str, fetch: Fetch
) -> Optional[Mapping[str, Any]]:
    """One target's predictions ({"y_true", "y_pred", ...}) of a unit for `split` ("test" or
    "test_raw"), from the newest run whose artifact holds that target; None when none does."""
    for run in sorted(unit, key=lambda r: r.start_time, reverse=True):
        if not run.predictions_logged:
            continue
        predictions = fetch(run.run_id, split)
        if predictions and head in predictions:
            return predictions[head]
    return None


@dataclass(frozen=True)
class Cell:
    """One (target, family, stage, measure) point: the logged value of every seed copy and the
    95 % bootstrap interval when the predictions were there to draw it."""

    corpus: str
    head: str
    family: str
    stage: str
    measure: str
    copies: tuple[float, ...]
    ci: Optional[tuple[float, float]] = None

    @property
    def value(self) -> float:
        """Mean over the seed copies."""
        return float(np.mean(self.copies))

    @property
    def key(self) -> CellKey:
        """(head, family, stage, measure), the cell's dict key."""
        return (self.head, self.family, self.stage, self.measure)


def bootstrap_intervals(
    y_true: Sequence[Any] | np.ndarray,
    preds_a: Sequence[Sequence[Any]],
    preds_b: Optional[Sequence[Sequence[Any]]] = None,
    *,
    paired: bool = False,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    alpha: float = ALPHA,
) -> dict[str, tuple[float, float]]:
    """Two-level percentile intervals of macro F1 and accuracy of design A (one prediction
    vector per seed copy), or of A minus B when `preds_b` is given. Each round resamples the
    tickets and draws one copy per design, with the draws of model_bootstrap.bootstrap_macro_f1,
    so for A minus B its macro-F1 interval is the one that function reports for the same
    seed. `paired` draws one index for both, for B's copy k being A's copy k scored another
    way (raw against cleaned text): the interval then holds what the change does to a model,
    not the spread between its seed copies."""
    # model_bootstrap imports mlflow at module level; the findings notebook imports this module
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_bootstrap import bootstrap_rounds

    truth = np.asarray(y_true)
    groups = [list(preds_a)] + ([list(preds_b)] if preds_b is not None else [])
    if any(not g for g in groups):
        raise ValueError("bootstrap_intervals needs at least one copy per design")
    if paired and (preds_b is None or len(preds_a) != len(preds_b)):
        raise ValueError("paired copies need one B copy per A copy")
    for p in (p for g in groups for p in g):
        if len(p) != len(truth):
            raise ValueError("a prediction vector differs in length from y_true")
    rounds = bootstrap_rounds(
        truth, groups, paired=paired, n_boot=n_boot, seed=seed, accuracy=True
    )
    assert rounds.accuracy is not None, "accuracy=True yields the accuracy rounds"
    return {
        name: (float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2)))
        for name, r in (("f1", rounds.f1), ("accuracy", rounds.accuracy))
    }


def _aligned_y_true(predictions: Sequence[Mapping[str, Any]], context: str) -> np.ndarray:
    y_true = np.asarray(predictions[0]["y_true"])
    for other in predictions[1:]:
        if not np.array_equal(np.asarray(other["y_true"]), y_true):
            raise ValueError(f"{context}: the copies' predictions are not row-aligned")
    return y_true


def score_cells(
    runs: Iterable[LoggedRun],
    corpus: str,
    fetch: Optional[Fetch] = None,
    n_boot: int = N_BOOT,
) -> dict[CellKey, Cell]:
    """Every (target, family, stage, measure) cell of one corpus with a logged test score:
    the logged test__{measure}__{head}__all__m of each seed copy, and with `fetch` the
    bootstrap interval from the copies' test predictions (left out when a copy has none)."""
    out: dict[CellKey, Cell] = {}
    for (c, stage, family), units in copy_groups(runs).items():
        if c != corpus or stage not in PHASE4_STAGES:
            continue
        for head in CORPUS_HEADS[corpus]:
            ci: dict[str, tuple[float, float]] = {}
            if fetch is not None:
                preds = [
                    p for u in units if (p := unit_predictions(u, head, CLEANED_SPLIT, fetch)) is not None
                ]
                if len(preds) == len(units):
                    y_true = _aligned_y_true(preds, f"{corpus} {stage} {family} {head}")
                    ci = bootstrap_intervals(y_true, [p["y_pred"] for p in preds], n_boot=n_boot)
            for measure, _ in MEASURES:
                key = test_metric_key(measure, head)
                values = tuple(v for u in units if (v := unit_value(u, key)) is not None)
                if values:
                    cell = Cell(corpus, head, family, stage, measure, values, ci.get(measure))
                    out[cell.key] = cell
    return out


def raw_metric_key(measure: str, head: str) -> str:
    """The raw-text score's metric name, test_raw__{measure}__{head}__all__m."""
    return str(RawTestMetricKey(MetricKey(measure, head, LANG_ALL, AGG_MEAN)))


def raw_cells(
    runs: Iterable[LoggedRun],
    corpus: str,
    fetch: Optional[Fetch] = None,
    n_boot: int = N_BOOT,
) -> dict[CellKey, Cell]:
    """The raw-text check per cell: raw minus cleaned test score of each copy (both logged on
    the same robustness run), and with `fetch` the bootstrap interval of that difference, the
    each copy paired with itself (`bootstrap_intervals(paired=True)`), the draws of
    model_raw_test.compare_cleaned_raw's macro-F1 interval."""
    out: dict[CellKey, Cell] = {}
    for (c, stage, family), units in copy_groups(runs).items():
        if c != corpus or stage not in PHASE4_STAGES:
            continue
        for head in CORPUS_HEADS[corpus]:
            ci: dict[str, tuple[float, float]] = {}
            if fetch is not None:
                raw = [
                    p for u in units if (p := unit_predictions(u, head, RAW_SPLIT, fetch)) is not None
                ]
                cleaned = [
                    p for u in units if (p := unit_predictions(u, head, CLEANED_SPLIT, fetch)) is not None
                ]
                if len(raw) == len(cleaned) == len(units):
                    y_true = _aligned_y_true(raw + cleaned, f"{corpus} {family} {head} raw")
                    ci = bootstrap_intervals(
                        y_true,
                        [p["y_pred"] for p in raw],
                        [p["y_pred"] for p in cleaned],
                        paired=True,
                        n_boot=n_boot,
                    )
            for measure, _ in MEASURES:
                diffs = []
                for u in units:
                    r = unit_value(u, raw_metric_key(measure, head))
                    cl = unit_value(u, test_metric_key(measure, head))
                    if r is not None and cl is not None:
                        diffs.append(r - cl)
                if diffs:
                    cell = Cell(corpus, head, family, stage, measure, tuple(diffs), ci.get(measure))
                    out[cell.key] = cell
    return out


def available_predictions(client, runs: Iterable[Any], split: str = CLEANED_SPLIT) -> set[str]:
    """Ids of the runs tagged predictions_logged whose predictions artifact is in the store."""
    # model_predictions imports mlflow at module level
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_predictions import _PREDICTION_ARTIFACT_PATHS

    return {
        run.run_id
        for run in runs
        if run.tags.get("predictions_logged") == "true"
        and client.list_artifacts(run.run_id, _PREDICTION_ARTIFACT_PATHS[split])
    }


def with_unit_copies(
    client,
    copies: dict,
    runs: Sequence[Any],
    replicates: Sequence[Any],
    corpus: str,
    available: Optional[set[str]] = None,
) -> dict:
    """model_bootstrap.collect_copies' copies, with each design that has no readable seed
    replicates represented by the unit its table rows report (`select_units`), its predictions
    merged over the unit's runs (newest run wins a head). tf4 logs one artifact per head on its
    child runs, so collect_copies' single promoted run would carry one head only. `runs` and
    `replicates` are model_runs.EvalRun records."""
    # model_predictions imports mlflow at module level
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_predictions import _fetch_predictions

    with_replicates = {
        (r.arch, r.family)
        for r in replicates
        if r.corpus == corpus and (available is None or r.run_id in available)
    }
    out = dict(copies)
    for key, unit in select_units(runs, corpus, available).items():
        if key in with_replicates or key[0] == VOTING or key not in copies:
            continue
        merged: dict = {}
        for run in sorted(unit, key=lambda r: r.start_time, reverse=True):
            if run.tags.get("predictions_logged") == "true" and (
                available is None or run.run_id in available
            ):
                for head, pred in _fetch_predictions(client, run.run_id).items():
                    merged.setdefault(head, pred)
        if merged:
            out[key] = [merged]
    return out


def indexed_copies(
    client,
    runs: Sequence[Any],
    replicates: Sequence[Any],
    corpus: str,
    available: Optional[set[str]] = None,
    *,
    allow_reduced: bool = False,
) -> dict:
    """Per design, its test predictions by replicate index (newest run per index) where seed
    replicates exist, else {None: its reported unit (`select_units`) merged over the unit's
    runs}: the input of model_significance.mcnemar_per_index and compare_replicates. Voting runs are
    left out. A run tagged predictions_logged whose artifact is not in `available` (a Colab run
    not yet synced) raises model_predictions.MissingCopiesError naming it, unless `allow_reduced`,
    which leaves it out with a warning. `runs` and `replicates` are model_runs.EvalRun records."""
    # model_predictions imports mlflow at module level
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_predictions import MissingCopiesError, _fetch_predictions

    unreadable: list[str] = []

    def readable(run: Any) -> bool:
        if run.tags.get("predictions_logged") != "true":
            return False
        if available is not None and run.run_id not in available:
            unreadable.append(f"{run.arch}/{run.family} run {run.run_id}")
            return False
        return True

    newest: dict[tuple[str, str], dict[int, Any]] = {}
    for run in sorted(replicates, key=lambda r: r.start_time):
        idx = run.tags.get(REPLICATE_IDX_TAG, "")
        if run.corpus == corpus and idx.isdigit() and readable(run):
            newest.setdefault((run.arch, run.family), {})[int(idx)] = run
    out: dict = {
        key: {i: _fetch_predictions(client, r.run_id) for i, r in sorted(by_idx.items())}
        for key, by_idx in newest.items()
    }
    for key, unit in select_units(runs, corpus, available).items():
        if key in out or key[0] == VOTING:
            continue
        merged: dict = {}
        for run in sorted(unit, key=lambda r: r.start_time, reverse=True):
            if readable(run):
                for head, pred in _fetch_predictions(client, run.run_id).items():
                    merged.setdefault(head, pred)
        if merged:
            out[key] = {None: merged}
    if unreadable:
        message = f"{corpus}: predictions not in the store for " + ", ".join(unreadable)
        if not allow_reduced:
            raise MissingCopiesError(message + " (sync the artifacts, or pass allow_reduced=True)")
        log.warning("%s; comparing a reduced set", message)
    return out


# What the phase-four cells read, loaded once per process: (eval runs, raw-test runs, fetch).
_PHASE4_INPUTS: dict[str, tuple[list[LoggedRun], list[LoggedRun], Fetch]] = {}


def load_phase4_inputs() -> tuple[list[LoggedRun], list[LoggedRun], Fetch]:
    """Every tf4/sh4/uh4 eval run (promoted and seed replicates, no voting runs), every finished
    raw-test run, and a cached reader of their predictions artifacts. Read-only: run search and
    artifact download only."""
    if "inputs" not in _PHASE4_INPUTS:
        # mlflow and model_predictions (which imports mlflow) only where the store is read
        # pylint: disable=import-outside-toplevel
        import mlflow

        from src.evaluation.model_predictions import _fetch_predictions

        # pylint: enable=import-outside-toplevel
        client = mlflow.MlflowClient(tracking_uri=mlflow_db.build_pg_uri())
        ids = experiment_ids(client, sorted(set(EXPERIMENT_BY_FAMILY.values())))
        evals = [
            eval_logged_run(r)
            for replicates in (False, True)
            for r in fetch_eval_runs(client, ids, replicates=replicates)
            if not r.is_voting
        ]
        raw_exp = client.get_experiment_by_name(RAW_TEST_EXPERIMENT)
        raws = (
            [
                raw_logged_run(r)
                for r in search_all_runs(
                    client, raw_exp.experiment_id, "attributes.status = 'FINISHED'"
                )
            ]
            if raw_exp is not None
            else []
        )
        cache: dict[tuple[str, str], Optional[Mapping[str, Mapping[str, Any]]]] = {}

        def fetch(run_id: str, split: str) -> Optional[Mapping[str, Mapping[str, Any]]]:
            if (run_id, split) not in cache:
                try:
                    cache[run_id, split] = _fetch_predictions(client, run_id, split)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    # A missing artifact leaves that cell without an interval, not the reader.
                    log.warning(
                        "no %s predictions for run %s: %s", split, run_id, type(exc).__name__
                    )
                    cache[run_id, split] = None
            return cache[run_id, split]

        _PHASE4_INPUTS["inputs"] = (evals, raws, fetch)
    return _PHASE4_INPUTS["inputs"]
