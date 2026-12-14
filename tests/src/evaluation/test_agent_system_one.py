"""
tests/src/evaluation/test_agent_system_one.py
───────────────────────────────────────────────
src/evaluation/agent_system_one.py and the files a run writes
(agent_system_one_scoring.write_outputs, run_label): the artefact phase-four
readers can load, the run label, the MLflow metrics, the logged run, and the
reference run a comparison reads.

Everything runs on hand-built rows and a keyword-driven evaluator: no corpus
file is read, no provider is called, and nothing is written outside tmp_path.
"""

import numpy as np
import pytest

import src.schema.mlflow_naming as naming
from lib.system_one_client import FakeSystemOneClient
from src.evaluation.agent_system_one import log_to_mlflow, mlflow_metrics, reference_run_id
from src.evaluation.agent_system_one_requests import CachedEvaluator, run
from src.evaluation.agent_system_one_scoring import (
    compare_with,
    global_comparison,
    run_label,
    write_outputs,
)
from src.evaluation.model_predictions import _fetch_predictions, load_predictions_artifact
from src.model.system_one_classifier import TEMPLATE_VERSION, SystemOneClassifier
from src.model.system_one_descriptions import LabelDescriptions
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from tests.conftest import checked
from tests.src.evaluation.test_agent_system_one_scoring import (
    _TREE_MAX_OPTIONS,
    _VOCAB,
    _classifier,
    _KeywordEvaluator,
    _rows,
    _tree_vocab,
)
async def test_run_writes_an_artefact_significance_can_read(tmp_path):
    violations: list[str] = []
    rows = _rows()
    evaluator = _KeywordEvaluator()
    cache = CachedEvaluator(evaluator, tmp_path / "cache.jsonl", provider="ollama", model="tev1")
    classifier = _classifier(cache)

    summary, predictions = await run(classifier, rows, concurrency=2, retry_wait=0)
    paths = write_outputs(tmp_path / "out", "test", summary, predictions)

    with checked(violations, "summary"):
        expected = {
            "corpus": "multi_lang",
            "template_version": TEMPLATE_VERSION,
            "complete": True,
            "stopped_early": None,
            "beam_width": 1,
            "catch_all": False,
            "models_resolved": {"keyword-1.0": 5},
            "requests": 5,
            "input_tokens": 250,
        }
        for field, value in expected.items():
            if summary.get(field, "missing") != value:
                violations.append(f"summary: {field} must be {value!r}, got {summary.get(field)!r}")
        if "mean_unassigned" in summary:
            violations.append(
                "summary: no head is narrowed on this corpus, so no unassigned share is reported"
            )

    with checked(violations, "artefact_round_trip"):
        loaded = load_predictions_artifact(paths["predictions"])
        for head, record in predictions.items():
            for key in ("y_true", "y_pred", "row_id"):
                if not np.array_equal(loaded[head][key], record[key]):
                    violations.append(
                        f"artefact_round_trip: {head}/{key} must survive the .npz round trip"
                    )
            if not np.allclose(loaded[head]["proba"], record["proba"], atol=1e-3):
                violations.append(f"artefact_round_trip: {head}/proba must survive the round trip")

    with checked(violations, "metrics_csv"):
        lines = paths["metrics"].read_text(encoding="utf-8").strip().splitlines()
        if lines[0] != "head,language,n,accuracy,macro_f1,macro_recall":
            violations.append(f"metrics_csv: unexpected header {lines[0]!r}")
        if not any(line.startswith("queue,all,5,") for line in lines):
            violations.append("metrics_csv: the all-language queue row must be present")
        if not any(line.startswith("queue,de,2,") for line in lines):
            violations.append("metrics_csv: a per-language row must be present")

    with checked(violations, "second_run_makes_no_request"):
        requests_before = evaluator.requests
        rerun_summary, _ = await run(classifier, rows, retry_wait=0)
        if evaluator.requests != requests_before:
            violations.append(
                "second_run_makes_no_request: a finished run must be re-scored from the cache, "
                f"got {evaluator.requests - requests_before} new request(s)"
            )
        if rerun_summary["heads"] != summary["heads"]:
            violations.append("second_run_makes_no_request: re-scoring must give the same figures")

    if violations:
        raise AssertionError(
            f"Validation def run failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_run_label_distinguishes_runs():
    violations: list[str] = []
    base = _classifier(FakeSystemOneClient())
    shifted = SystemOneClassifier("multi_lang", FakeSystemOneClient(), _VOCAB, option_shift=2)

    labels = {
        run_label("cloudflare", "typesafe/jev", base),
        run_label("ollama", "tev1", base),
        run_label("ollama", "tev1:0.8b", base),
        run_label("ollama", "tev1", shifted),
    }

    with checked(violations, "runs_that_differ_provider_model_or"):
        if not (len(labels) == 4):
            violations.append(f"runs_that_differ_provider_model_or: runs that differ in provider, model or option order must not share a directory, got {labels!r}")
    with checked(violations, "run_label_usable_as_directory_name"):
        if not (all(
                "/" not in label and ":" not in label for label in labels
            )):
            violations.append(f"run_label_usable_as_directory_name: a run label must be usable as a directory name, got {labels!r}")

    def _narrowed(**kwargs) -> SystemOneClassifier:
        return SystemOneClassifier(
            "linux_bugs",
            FakeSystemOneClient(),
            _tree_vocab(),
            max_options=_TREE_MAX_OPTIONS,
            **kwargs,
        )

    narrowed_labels = {
        run_label("ollama", "tev1", _narrowed()),
        run_label("ollama", "tev1", _narrowed(beam_width=2)),
        run_label("ollama", "tev1", _narrowed(catch_all=True)),
        run_label("ollama", "tev1", _narrowed(beam_width=2, catch_all=True)),
    }
    with checked(violations, "runs_that_ask_narrowed_head_differently"):
        if not (len(narrowed_labels) == 4):
            violations.append(f"runs_that_ask_narrowed_head_differently: runs that ask a narrowed head differently must not share a directory, got {narrowed_labels!r}")
    with checked(violations, "where_no_head_narrowed_two_settings"):
        if not (run_label("ollama", "tev1", base) == run_label(
                "ollama",
                "tev1",
                SystemOneClassifier(
                    "multi_lang", FakeSystemOneClient(), _VOCAB, beam_width=2, catch_all=True
                ),
            )):
            violations.append("where_no_head_narrowed_two_settings: where no head is narrowed the two settings change nothing, so the run is the same run")

    if violations:
        raise AssertionError(
            f"Validation def run_label_distinguishes_runs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── MLflow, the reference run, --check ────────────────────────────────────────


def _finished(summary: dict, split: str = "test", limit: int | None = None) -> dict:
    """run()'s summary with what _main_async adds before it is written and logged."""
    return {
        **summary,
        "split": split,
        "limit": limit,
        "provider": "cloudflare",
        "model_requested": "typesafe/jev",
        "wall_clock_s": 1.5,
        # A run answered from the cache alone has no latency to report.
        "request_latency_ms_p50": None,
        "request_latency_ms_p95": None,
    }


@pytest.fixture(scope="module")
def tracking(tmp_path_factory):
    """An empty MLflow tracking store of this module's own, set as the store
    the fluent API writes to for as long as the module's tests run."""
    import mlflow

    root = tmp_path_factory.mktemp("mlflow")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{root / 'tracking.sqlite'}")
    yield root
    mlflow.set_tracking_uri(previous)


async def test_mlflow_metrics_carry_the_canonical_names():
    violations: list[str] = []
    summary, predictions = await run(_classifier(_KeywordEvaluator()), _rows(), retry_wait=0)
    heads = summary["heads"]
    metrics = mlflow_metrics(_finished(summary))

    with checked(violations, "scores"):
        expected = {
            "test__f1__queue__all__m": heads["queue"]["macro_f1"],
            "test__accuracy__queue__all__m": heads["queue"]["accuracy"],
            "test__recall__queue__all__m": heads["queue"]["macro_recall"],
            "test__accuracy__queue__de__m": heads["queue"]["by_language"]["de"]["accuracy"],
            "test__accuracy__queue__all__bm": heads["queue"]["majority_accuracy"],
            "test__f1__queue__all__br": heads["queue"]["random_macro_f1"],
            "test__f1__global__all__m": np.mean([heads[h]["macro_f1"] for h in heads]),
        }
        for name, value in expected.items():
            if metrics.get(name) != pytest.approx(value):
                violations.append(f"scores: {name} must be {value!r}, got {metrics.get(name)!r}")

    with checked(violations, "every_test_score_is_canonical"):
        stray = [
            name
            for name in metrics
            if name.startswith("test__") and naming.TestMetricKey.parse(name) is None
        ]
        if stray:
            violations.append(f"every_test_score_is_canonical: not a test__ metric key: {stray!r}")

    with checked(violations, "plain_names"):
        plain = {name for name in metrics if not name.startswith("test__")}
        allowed = {
            "n_rows",
            "n_answered",
            "n_failed",
            "requests",
            "input_tokens",
            "output_tokens",
            "wall_clock_s",
        } | {f"{name}__{head}" for name in ("ece", "mean_confidence") for head in heads}
        if plain != allowed:
            violations.append(
                "plain_names: what has no canonical name is logged under these names only, "
                f"and a figure that is None is left out, got {sorted(plain ^ allowed)!r}"
            )
        if any(naming.MetricKey.parse(name) is not None for name in plain):
            violations.append("plain_names: none may read as a canonical score")

    with checked(violations, "validation_slice"):
        val_metrics = mlflow_metrics(_finished(summary, split="val"))
        if any(name.startswith("test__") for name in val_metrics):
            violations.append("validation_slice: a validation score must never carry test__")
        if val_metrics.get("f1__queue__all__m") != pytest.approx(heads["queue"]["macro_f1"]):
            violations.append(
                "validation_slice: scores go under the plain canonical name, got "
                f"{val_metrics.get('f1__queue__all__m')!r}"
            )
        if naming.MetricKey.parse("f1__queue__all__m") is None:
            violations.append("validation_slice: the name must be a canonical MetricKey")

    with checked(violations, "comparison"):
        compared = _finished(summary)
        compared["comparison"] = compare_with(predictions, predictions)
        compared["comparison_global"] = global_comparison(compared["comparison"])
        with_comparison = mlflow_metrics(compared)
        got = {
            name: with_comparison.get(name)
            for name in ("delta_f1__queue", "mcnemar_p__queue", "delta_f1__global")
        }
        if got != {"delta_f1__queue": 0.0, "mcnemar_p__queue": 1.0, "delta_f1__global": 0.0}:
            violations.append(
                "comparison: a record compared with itself differs by nothing, per head and "
                f"over the heads paired, got {got!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def mlflow_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_log_to_mlflow_updates_the_run_of_a_repeated_command(tracking, tmp_path):
    import mlflow

    violations: list[str] = []
    client = mlflow.MlflowClient()
    experiment_id = client.create_experiment(
        "system_one_logging_test", artifact_location=(tracking / "artifacts").as_uri()
    )
    result, predictions = await run(_classifier(_KeywordEvaluator()), _rows(), retry_wait=0)
    summary = _finished(result)
    paths = write_outputs(tmp_path / "out", "test", summary, predictions)
    label = "cloudflare__typesafe_jev"

    first = log_to_mlflow(experiment_id, summary, predictions, paths, label)
    second = log_to_mlflow(
        experiment_id, {**summary, "compare_run_id": "abc123"}, predictions, paths, label
    )
    limited = log_to_mlflow(experiment_id, _finished(result, limit=2), predictions, paths, label)
    logged = client.get_run(first)

    with checked(violations, "one_run_per_identity"):
        if first != second:
            violations.append("one_run_per_identity: the same command must update its run")
        if limited == first:
            violations.append(
                "one_run_per_identity: a --limit run must not write into the full one"
            )

    with checked(violations, "tags"):
        expected = {
            "corpus": "multi_lang",
            "split": "test",
            "arch": "system_one",
            "provider": "cloudflare",
            "model_name": "typesafe/jev",
            "model_resolved": "keyword-1.0",
            "template_version": TEMPLATE_VERSION,
            "run_label": label,
            "limit": "all",
            "complete": "true",
            "compare_run_id": "abc123",
            "predictions_logged": "true",
        }
        for tag, value in expected.items():
            if logged.data.tags.get(tag) != value:
                violations.append(
                    f"tags: {tag} must be {value!r}, got {logged.data.tags.get(tag)!r}"
                )
        if "stage" in logged.data.tags:
            violations.append("tags: these runs belong to no stage of the vocabulary")
        if logged.info.status != "FINISHED":
            violations.append(f"tags: the run must be closed, got status {logged.info.status!r}")

    with checked(violations, "metrics_and_params"):
        score_name = "test__f1__queue__all__m"
        expected_score = pytest.approx(summary["heads"]["queue"]["macro_f1"])
        if logged.data.metrics.get(score_name) != expected_score:
            violations.append(
                f"metrics_and_params: {score_name} must be logged, got "
                f"{logged.data.metrics.get(score_name)!r}"
            )
        if logged.data.params.get("beam_width") != "1" or "heads_asked" not in logged.data.params:
            violations.append(
                f"metrics_and_params: the question plan must be logged, got {logged.data.params!r}"
            )

    with checked(violations, "artefacts"):
        files = {artifact.path for artifact in client.list_artifacts(first, "benchmark")}
        if files != {"benchmark/summary_test.json", "benchmark/metrics_test.csv"}:
            violations.append(f"artefacts: summary and metrics must be attached, got {files!r}")
        fetched = _fetch_predictions(client, first)
        if not np.array_equal(fetched["queue"]["y_pred"], predictions["queue"]["y_pred"]):
            violations.append(
                "artefacts: the predictions must be readable the way a phase-four run's are"
            )

    if violations:
        raise AssertionError(
            f"Validation def log_to_mlflow failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_reference_run_id_is_the_newest_finished_run_with_predictions(tracking):
    import mlflow

    violations: list[str] = []
    client = mlflow.MlflowClient()
    experiment_id = client.create_experiment(
        EXPERIMENT_BY_FAMILY["xlmr"], artifact_location=(tracking / "reference").as_uri()
    )

    def _logged(start: int, status: str = "FINISHED", **tags: str) -> str:
        base = {"corpus": "multi_lang", "stage": "sh4", "predictions_logged": "true"}
        created = client.create_run(experiment_id, start_time=start, tags={**base, **tags})
        client.set_terminated(created.info.run_id, status=status)
        return created.info.run_id

    _logged(1_000)
    with_val = _logged(2_000, val_predictions_logged="true")
    newest = _logged(3_000)
    _logged(4_000, status="FAILED")
    _logged(5_000, corpus="linux_bugs")
    _logged(6_000, stage="sh3")
    _logged(7_000, predictions_logged="false")
    _logged(8_000, replicate_of=newest)  # a seed replicate is never the reference

    cases = {
        "newest_finished": (("xlmr", "multi_lang", "sh4", "test"), newest),
        "validation_slice": (("xlmr", "multi_lang", "sh4", "val"), with_val),
        "no_such_stage_run": (("xlmr", "multi_lang", "uh4", "test"), None),
        "no_such_experiment": (("mbert", "multi_lang", "sh4", "test"), None),
    }
    for name, (arguments, expected) in cases.items():
        with checked(violations, name):
            found = reference_run_id(client, *arguments)
            if found != expected:
                violations.append(f"{name}: expected run {expected!r}, got {found!r}")

    if violations:
        raise AssertionError(
            f"Validation def reference_run_id failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_run_label_names_the_descriptions_file():
    def _described(sha256: str, **kwargs) -> SystemOneClassifier:
        descriptions = LabelDescriptions(
            corpus="multi_lang", name="k2", sha256=sha256, heads={}, source={}
        )
        return SystemOneClassifier(
            "multi_lang", FakeSystemOneClient(), _VOCAB, descriptions=descriptions, **kwargs
        )

    labels = {
        run_label("cloudflare", "typesafe/jev", _classifier(FakeSystemOneClient())),
        run_label("cloudflare", "typesafe/jev", _described("a" * 64)),
        run_label("cloudflare", "typesafe/jev", _described("b" * 64)),
        run_label("cloudflare", "typesafe/jev", _described("a" * 64, description_format="text")),
    }

    assert len(labels) == 4, (
        "a names-only run, two files of one name with different content, and the same file sent "
        f"as text must each have a directory of their own, got {labels!r}"
    )
