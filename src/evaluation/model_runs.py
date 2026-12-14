"""
model_runs.py: finding phase-four eval runs (tf4/sh4/uh4 and soft-voting runs) and choosing
the run unit each design reports, shared by the significance sweep, soft voting, the raw-test
replicates, the latency benchmark and the comparison and table reports.

`eval_runs` is the one finder: FINISHED, active runs, every page, seed replicates left out
unless asked for. `fetch_eval_runs` wraps it into `EvalRun` records and `select_units` picks
the newest unit of each design whole. `macro_scores`, `md_table`, `signed` and `p_text` are the
scoring and markdown helpers the reports share; `experiment_ids` resolves experiment names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from src.schema.mlflow_naming import PREDICTIONS_LOGGED_TAG, REPLICATE_OF_TAG, SOURCE_RUN_ID_TAG
# The generic paging search lives with the other MLflow helpers; the phase-four readers still
# import it from here.
from src.tracking.mlflow_db import search_all_runs

EVAL_STAGES = ("tf4", "sh4", "uh4")
VOTING = "voting"


# ---------------------------------------------------------------------------
# Finder
# ---------------------------------------------------------------------------


def eval_runs(
    client: Any,
    experiment_ids: str | Sequence[str],
    corpus: Optional[str] = None,
    stage: Optional[str] = None,
    replicates: bool = False,
    predictions_logged: bool = False,
    tags: Optional[dict[str, str]] = None,
) -> list:
    """Returns mlflow.entities.Run objects; `client` is an mlflow.MlflowClient and
    `experiment_ids` one experiment id or several (one per family experiment).

    The one finder for phase-four eval runs (tf4 parents and per-head children, sh4, uh4,
    voting): FINISHED, active runs, every page, in MLflow's default order (newest start
    first). `stage=None` keeps any of tf4/sh4/uh4. Seed replicates (tagged replicate_of) are
    left out, since newest-run-wins merging would let them replace the promoted model;
    `replicates=True` returns only them. `predictions_logged` keeps runs with a test
    predictions artifact; `tags` adds exact-match tag filters."""
    clauses = ["attributes.status = 'FINISHED'"]
    filters = {"corpus": corpus, "stage": stage, **(tags or {})}
    if predictions_logged:
        filters[PREDICTIONS_LOGGED_TAG] = "true"
    clauses += [f"tags.{key} = '{value}'" for key, value in filters.items() if value is not None]
    ids = [experiment_ids] if isinstance(experiment_ids, str) else list(experiment_ids)
    return [
        run
        for experiment_id in ids
        for run in search_all_runs(client, experiment_id, " AND ".join(clauses))
        if (stage is not None or run.data.tags.get("stage") in EVAL_STAGES)
        and (REPLICATE_OF_TAG in run.data.tags) == replicates
    ]


# ---------------------------------------------------------------------------
# Runs and units
# ---------------------------------------------------------------------------


@dataclass
class EvalRun:
    """One phase-four eval run, flattened from an MLflow Run by `to_eval_run`: `stage`
    "tf4" | "sh4" | "uh4", `arch` and `family` from its tags, `start_time` in epoch ms,
    `metrics` all its logged metrics (the test__* scores among them), `tags` all its tags."""

    run_id: str
    corpus: str
    stage: str
    arch: str
    family: str
    start_time: int
    metrics: dict[str, float]
    tags: dict[str, str]

    @property
    def label(self) -> str:
        """Display label "arch/family@stage", e.g. "shared/xlmr@sh4"."""
        return f"{self.arch}/{self.family}@{self.stage}"

    @property
    def is_voting(self) -> bool:
        """True for a soft-voting run (tag ensemble=voting)."""
        return self.tags.get("ensemble") == VOTING


def fetch_eval_runs(
    client, experiment_ids: Iterable[str], replicates: bool = False
) -> list[EvalRun]:
    """Every phase-4 eval run (tf4 parent + per-head child runs, sh4, uh4, voting), found by
    `eval_runs`. Seed replicates (sh4/uh4 --seed-replicates, tagged replicate_of) are
    excluded, since newest-run-wins merging would let them replace the promoted model's
    numbers; `replicates=True` returns only them instead."""
    return [
        to_eval_run(run, stage)
        for experiment_id in experiment_ids
        for stage in EVAL_STAGES
        for run in eval_runs(client, experiment_id, stage=stage, replicates=replicates)
    ]


def to_eval_run(run: Any, stage: str, family_tag: str = "model_name") -> EvalRun:
    """An MLflow run as an EvalRun; `family_tag` names the tag that holds the family (the
    raw-test runs carry it as model_family)."""
    tags = dict(run.data.tags)
    return EvalRun(
        run_id=run.info.run_id,
        corpus=tags.get("corpus", ""),
        stage=stage,
        arch=tags.get("arch", ""),
        family=tags.get(family_tag, ""),
        start_time=int(run.info.start_time or 0),
        metrics=dict(run.data.metrics),
        tags=tags,
    )


def design_key(run: EvalRun) -> tuple[str, str]:
    """The design (table row) a run belongs to. Voting runs are keyed
    ("voting", "<members>|<weighting>")."""
    if run.is_voting:
        return (VOTING, f"{run.family}|{run.tags.get('voting_weighting', 'uniform')}")
    return (run.arch, run.family)


def _unit_checkpoint(unit: Sequence[EvalRun]) -> frozenset[str]:
    """The promoted checkpoint(s) a unit scores, by the eval runs' source_run_id tags."""
    return frozenset(r.tags[SOURCE_RUN_ID_TAG] for r in unit if r.tags.get(SOURCE_RUN_ID_TAG))


def _unit_has_predictions(unit: Sequence[EvalRun], available: set[str]) -> bool:
    return any(r.run_id in available for r in unit)


def select_units(
    runs: Sequence[EvalRun], corpus: str, available: Optional[set[str]] = None
) -> dict[tuple[str, str], list[EvalRun]]:
    """The one run unit each design row reports: a run plus its child runs (tf4 spreads one
    model over a parent and a child per head, linked by `mlflow.parentRunId`). A design with
    several units (a re-scored sh4, a re-run tf4) reports its newest unit WHOLE, so a row never
    mixes metrics from different runs. Which model a phase-four run evaluates was decided
    upstream on validation data (the promoted checkpoint); nothing here chooses on test.

    `available` (run ids whose predictions artifact can be read): when the newest unit's
    artifact is missing (a Colab run not yet synced), an older unit that scores the SAME
    checkpoint and has its artifact stands in for it. A unit of another checkpoint never does:
    that would be a different model."""
    groups: dict[tuple[str, str], dict[str, list[EvalRun]]] = {}
    for run in runs:
        if run.corpus != corpus:
            continue
        unit = run.tags.get("mlflow.parentRunId", run.run_id)
        groups.setdefault(design_key(run), {}).setdefault(unit, []).append(run)
    out = {}
    for key, units in groups.items():
        ordered = sorted(
            units.values(), key=lambda unit: max(r.start_time for r in unit), reverse=True
        )
        chosen = ordered[0]
        checkpoint = _unit_checkpoint(chosen)
        if available is not None and checkpoint and not _unit_has_predictions(chosen, available):
            chosen = next(
                (
                    u
                    for u in ordered
                    if _unit_checkpoint(u) == checkpoint and _unit_has_predictions(u, available)
                ),
                chosen,
            )
        out[key] = chosen
    return out


# ---------------------------------------------------------------------------
# Scores and formatting
# ---------------------------------------------------------------------------


def macro_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy and macro F1 / precision / recall of one head, the four numbers Zangari et al.
    report. Macro precision is 0/0 for a class the model never predicts; it counts as 0 there
    (as macro-F1 does) and `never_predicted` says how many such classes there are, because with
    rare classes (Bugzilla l2/flattened: about half under 30 test tickets) that choice moves the
    number. Classes are those with test support. y_true / y_pred are row-aligned (n,) class-id
    arrays; the result has keys accuracy, f1, precision, recall, never_predicted."""
    # pylint: disable-next=import-outside-toplevel
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.unique(y_true)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "never_predicted": float(len(set(labels.tolist()) - set(np.unique(y_pred).tolist()))),
    }


def md_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """A GitHub-markdown table: one header row, a separator, one line per row (cells str()-ed)."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# The true minus sign the reports print (thesis 5.8), never a hyphen.
MINUS = "−"
# A p-value below this prints as "<0.001".
P_FLOOR = 0.001


def signed(value: float, places: int) -> str:
    """`value` signed to `places` decimals with a true minus sign; zero is unsigned."""
    text = f"{value:+.{places}f}"
    zero = f"{0:.{places}f}"
    return zero if text in (f"+{zero}", f"-{zero}") else text.replace("-", MINUS)


def p_text(value: Optional[float]) -> str:
    """A p-value to three decimals, "<0.001" below P_FLOOR, "-" when there is none."""
    if value is None:
        return "-"
    return f"<{P_FLOOR}" if value < P_FLOOR else f"{value:.3f}"


def experiment_ids(client: Any, names: Iterable[str]) -> list[str]:
    """The ids of the MLflow experiments `names` that exist, in the order given."""
    return [
        exp.experiment_id for name in names if (exp := client.get_experiment_by_name(name)) is not None
    ]
