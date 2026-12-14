"""
agent_dev_probs.py: the served classifier's probabilities on the early-stopping subset
(held-out training tickets used only for early stopping and model selection), stored in MLflow.

The probabilities are what the assistant's confidence thresholds were read from
(threshold_tradeoff, Figure E1, the findings notebook). They are scored once through the model
service and logged as one run of AGENT_EVAL_EXPERIMENT tagged PURPOSE_TAG = PURPOSE: the
JSON-lines file as the run's artifact (one object per ticket: scenario_id, language, gold labels
and per target the predicted label, its confidence and the probability vector), the row count and
the file's SHA-256 as params. Every reader takes them from that run; a local copy of the file is
only the scoring script's output.

`load_dev_rows` returns the development half only (agent_thresholds.dev_half): the hold-out half
was read once and stays out of every number computed from here.

Several classifiers' probabilities can be logged (one run per scored model, tagged
CLASSIFIER_RUN_TAG). The thesis readers ask for REPORTED_CLASSIFIER_RUN_ID by name; without a name
the newest run is read.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

from src.evaluation.agent_thresholds import Row, load_dev_rows_file
from src.schema.mlflow_naming import AGENT_EVAL_EXPERIMENT, CLASSIFIER_RUN_TAG, PURPOSE_TAG
from src.tracking.mlflow_db import (
    ensure_experiment,
    get_mlflow_client,
    mark_run_failed,
    search_all_runs,
)

PURPOSE = "early_stopping_probs"
ARTIFACT = "es_probs.jsonl"
N_ROWS_PARAM = "n_rows"
SHA256_PARAM = "sha256"
RUN_NAME = PURPOSE
# The classifier whose probabilities the thesis reports (Figure E1, Appendix E.4, the findings
# notebook): the XLM-R shared-encoder phase-four evaluation run of Table 5, which the assistant serves.
REPORTED_CLASSIFIER_RUN_ID = "270fcc129ac74108b43389fd801d8f3a"


def file_facts(path: Path) -> dict[str, str]:
    """The params a probabilities file is logged with: its row count and SHA-256."""
    data = path.read_bytes()
    n_rows = sum(1 for line in data.decode("utf-8").splitlines() if line.strip())
    return {N_ROWS_PARAM: str(n_rows), SHA256_PARAM: hashlib.sha256(data).hexdigest()}


def find_run(client: Any, classifier_run_id: Optional[str] = None) -> Optional[Any]:
    """The newest active, FINISHED probabilities run of AGENT_EVAL_EXPERIMENT, restricted to the
    runs tagged with `classifier_run_id` when one is given; None when there is none."""
    experiment = client.get_experiment_by_name(AGENT_EVAL_EXPERIMENT)
    if experiment is None:
        return None
    query = f"tags.{PURPOSE_TAG} = '{PURPOSE}' AND attributes.status = 'FINISHED'"
    if classifier_run_id:
        query += f" AND tags.{CLASSIFIER_RUN_TAG} = '{classifier_run_id}'"
    runs = search_all_runs(client, experiment.experiment_id, query)
    return max(runs, key=lambda r: r.info.start_time, default=None)


def log_probs(path: Path, client: Any = None, tags: Optional[Mapping[str, str]] = None) -> str:
    """Log one probabilities file as a FINISHED run of AGENT_EVAL_EXPERIMENT; returns its run id.
    `tags` carries what scored it (the model service's model) or, from db_migrate, a provenance
    tag. A failure after the run is created marks it FAILED (find_run never reads it) and
    raises."""
    if client is None:
        client = get_mlflow_client()
    run = client.create_run(
        ensure_experiment(client, AGENT_EVAL_EXPERIMENT),
        run_name=RUN_NAME,
        tags={PURPOSE_TAG: PURPOSE, **(tags or {})},
    )
    run_id = run.info.run_id
    try:
        for key, value in file_facts(path).items():
            client.log_param(run_id, key, value)
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / ARTIFACT
            shutil.copyfile(path, staged)
            client.log_artifact(run_id, str(staged))
        client.set_terminated(run_id, "FINISHED")
    except Exception:
        mark_run_failed(client, run_id)
        raise
    return run_id


def load_dev_rows(client: Any = None, classifier_run_id: Optional[str] = None) -> list[Row]:
    """The development rows of the newest probabilities run (of `classifier_run_id`'s runs when
    given, as find_run); [] when none is logged."""
    if client is None:
        client = get_mlflow_client()
    run = find_run(client, classifier_run_id)
    if run is None:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        local = client.download_artifacts(run.info.run_id, ARTIFACT, tmp)
        return load_dev_rows_file(Path(local))
