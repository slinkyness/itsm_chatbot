"""agent_dev_probs.py: the classifier probabilities as an agent_eval run (artifact, params,
purpose tag), the newest FINISHED run as the one read, a failed write never read, and only the
development half returned. MLflow is a throwaway sqlite store (mlflow_scratch_client), never the
tracking database. es_probs comes from tests/src/evaluation/conftest.py."""

import itertools
import json
from pathlib import Path

from src.evaluation import agent_dev_probs as esp
from src.evaluation import agent_thresholds as tt
from src.schema.mlflow_naming import AGENT_EVAL_EXPERIMENT
from tests.conftest import checked


class _Clocked:
    """The scratch client with explicit, increasing run start times, so "newest" is defined
    without waiting for the wall clock. `fail_artifact` makes the artifact upload raise."""

    def __init__(self, client):
        self._client = client
        self._clock = itertools.count(1_000)
        self.fail_artifact = False

    def __getattr__(self, name):
        return getattr(self._client, name)

    def create_run(self, experiment_id, **kw):
        return self._client.create_run(experiment_id, start_time=next(self._clock), **kw)

    def log_artifact(self, run_id, local_path):
        if self.fail_artifact:
            raise ConnectionError("tunnel dropped")
        return self._client.log_artifact(run_id, local_path)


def _ids(rows):
    return sorted(r["scenario_id"] for r in rows)


def test_logged_probabilities_read_back_as_the_development_half(mlflow_scratch_client, es_probs: Path, tmp_path):
    violations: list[str] = []
    client = _Clocked(mlflow_scratch_client)
    all_rows = [json.loads(line) for line in es_probs.read_text(encoding="utf-8").splitlines() if line.strip()]

    with checked(violations, "nothing_logged_reads_nothing"):
        got = (esp.load_dev_rows(client), esp.find_run(client))
        if got != ([], None):
            violations.append(f"nothing_logged_reads_nothing: no run must mean no rows and no run, got {got}")

    run_id = esp.log_probs(es_probs, client, tags={"scored_by": "test"})
    run = client.get_run(run_id)

    with checked(violations, "run_identity"):
        got = (
            run.info.status,
            run.data.tags.get(esp.PURPOSE_TAG),
            run.data.tags.get("scored_by"),
            client.get_experiment(run.info.experiment_id).name,
        )
        if got != ("FINISHED", esp.PURPOSE, "test", AGENT_EVAL_EXPERIMENT):
            violations.append(f"run_identity: a FINISHED agent_eval run with the purpose and passed tags, got {got}")
    with checked(violations, "params_describe_the_file"):
        if run.data.params != esp.file_facts(es_probs) or run.data.params[esp.N_ROWS_PARAM] != str(len(all_rows)):
            violations.append(f"params_describe_the_file: row count and sha256, got {run.data.params}")
    with checked(violations, "development_half_only"):
        got = esp.load_dev_rows(client)
        if got != tt.dev_half(all_rows):
            violations.append(
                "development_half_only: the read rows must be dev_half of the logged file, "
                f"expected {_ids(tt.dev_half(all_rows))[:4]}..., got {_ids(got)[:4]}... ({len(got)} rows)"
            )

    smaller = tmp_path / "smaller.jsonl"
    smaller.write_text("".join(json.dumps(r) + "\n" for r in all_rows[:10]), encoding="utf-8")
    newer = esp.log_probs(smaller, client)

    with checked(violations, "newest_run_is_read"):
        found = esp.find_run(client).info.run_id
        got = esp.load_dev_rows(client)
        if found != newer or got != tt.dev_half(all_rows[:10]):
            violations.append(
                f"newest_run_is_read: expected run {newer} with {len(tt.dev_half(all_rows[:10]))} rows, "
                f"got run {found} with {len(got)} rows"
            )
    with checked(violations, "unfinished_run_ignored"):
        exp_id = client.get_experiment_by_name(AGENT_EVAL_EXPERIMENT).experiment_id
        client.create_run(exp_id, tags={esp.PURPOSE_TAG: esp.PURPOSE})  # RUNNING, no artifact
        found = esp.find_run(client).info.run_id
        if found != newer:
            violations.append(f"unfinished_run_ignored: a RUNNING probabilities run must never be read, got {found}")
    with checked(violations, "failed_write_marked_failed_and_never_read"):
        client.fail_artifact = True
        try:
            esp.log_probs(es_probs, client)
        except ConnectionError:
            pass
        else:
            violations.append("failed_write_marked_failed_and_never_read: the upload error must be raised")
        client.fail_artifact = False
        statuses = sorted(r.info.status for r in client.search_runs([exp_id]))
        found = esp.find_run(client).info.run_id
        if found != newer or "FAILED" not in statuses:
            violations.append(
                "failed_write_marked_failed_and_never_read: the half-written run must be FAILED and the "
                f"older complete run still read, got run {found}, statuses {statuses}"
            )

    if violations:
        raise AssertionError(
            f"Validation def load_dev_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_a_named_classifier_is_read_even_when_another_run_is_newer(mlflow_scratch_client, es_probs: Path, tmp_path):
    """Two classifiers' probabilities logged (the reported one first), then an untagged import: asked for
    the reported classifier, the reader must take its run, not the newest one."""
    violations: list[str] = []
    client = _Clocked(mlflow_scratch_client)
    all_rows = [json.loads(line) for line in es_probs.read_text(encoding="utf-8").splitlines() if line.strip()]
    other_file = tmp_path / "other.jsonl"
    other_file.write_text("".join(json.dumps(r) + "\n" for r in all_rows[:10]), encoding="utf-8")
    untagged_file = tmp_path / "untagged.jsonl"
    untagged_file.write_text("".join(json.dumps(r) + "\n" for r in all_rows[:6]), encoding="utf-8")

    reported = esp.log_probs(es_probs, client, tags={esp.CLASSIFIER_RUN_TAG: "classifier-reported"})
    other = esp.log_probs(other_file, client, tags={esp.CLASSIFIER_RUN_TAG: "classifier-other"})
    untagged = esp.log_probs(untagged_file, client)

    with checked(violations, "named_classifier_run_found"):
        found = esp.find_run(client, classifier_run_id="classifier-reported")
        got = found.info.run_id if found else None
        if got != reported:
            violations.append(
                f"named_classifier_run_found: expected the reported classifier's run {reported}, got {got} "
                f"(the newer runs are {other} and {untagged})"
            )
    with checked(violations, "named_classifier_rows_read"):
        got = esp.load_dev_rows(client, classifier_run_id="classifier-reported")
        if got != tt.dev_half(all_rows):
            violations.append(
                f"named_classifier_rows_read: expected {len(tt.dev_half(all_rows))} development rows of the "
                f"reported classifier's file, got {len(got)}"
            )
    with checked(violations, "unnamed_read_is_still_the_newest"):
        found = esp.find_run(client)
        got = found.info.run_id if found else None
        if got != untagged:
            violations.append(f"unnamed_read_is_still_the_newest: expected {untagged}, got {got}")
    with checked(violations, "unknown_classifier_reads_nothing"):
        got = (
            esp.find_run(client, classifier_run_id="classifier-absent"),
            esp.load_dev_rows(client, classifier_run_id="classifier-absent"),
        )
        if got != (None, []):
            violations.append(f"unknown_classifier_reads_nothing: expected (None, []), got {got}")

    if violations:
        raise AssertionError(
            f"Validation def find_run failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
