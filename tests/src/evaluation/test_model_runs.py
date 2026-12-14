"""Tests for src/evaluation/model_runs.py: the phase-four eval-run finder, run units, macro
scores and the markdown table helper. The MLflow client is mocked (the I/O boundary)."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.evaluation import model_runs as p4
from src.schema.mlflow_naming import REPLICATE_OF_TAG
from tests.conftest import Page, checked


def _mlflow_run(run_id, family, stage, extra_tags=None):
    run = MagicMock()
    run.info.run_id = run_id
    run.data.tags = {"stage": stage, "model_name": family, "arch": family, **(extra_tags or {})}
    return run


def _run(run_id, arch, family, stage, corpus="multi_lang", tags=None, t=0):
    return p4.EvalRun(
        run_id=run_id,
        corpus=corpus,
        stage=stage,
        arch=arch,
        family=family,
        start_time=t,
        metrics={},
        tags={"arch": arch, "model_name": family, "corpus": corpus, **(tags or {})},
    )


def test_eval_runs_is_the_one_phase_four_finder():
    """eval_runs: FINISHED runs only, seed replicates out unless asked for, every page read,
    tf4/sh4/uh4 kept when no stage is named, and the caller's tag filters passed through."""
    violations: list[str] = []
    promoted = _mlflow_run("promoted", "xlmr", "sh4")
    replicate = _mlflow_run("replicate", "xlmr", "sh4", {REPLICATE_OF_TAG: "promoted-source"})
    trial = _mlflow_run("trial", "xlmr", "sh3")
    first, second = Page([replicate, trial]), Page([promoted])
    first.token = "next"
    filters: list[str] = []

    def search(experiment_ids, filter_string, max_results, page_token):
        filters.append(filter_string)
        return second if page_token == "next" else first

    client = MagicMock()
    client.search_runs.side_effect = search

    with checked(violations, "replicates_excluded_by_default"):
        got = [r.info.run_id for r in p4.eval_runs(client, "exp", "multi_lang")]
        if got != ["promoted"]:
            violations.append(
                "replicates_excluded_by_default: a seed replicate and a non-eval stage must be "
                f"left out and the second page read, expected ['promoted'], got {got}"
            )
    with checked(violations, "finished_and_corpus_filtered"):
        if not all(
            "attributes.status = 'FINISHED'" in f and "tags.corpus = 'multi_lang'" in f
            for f in filters
        ):
            violations.append(
                f"finished_and_corpus_filtered: every query must ask for FINISHED runs of the "
                f"corpus, got {filters}"
            )
    with checked(violations, "replicates_only_when_asked"):
        got = [r.info.run_id for r in p4.eval_runs(client, ["exp"], replicates=True)]
        if got != ["replicate"]:
            violations.append(
                f"replicates_only_when_asked: replicates=True must return only the replicate, "
                f"got {got}"
            )
    with checked(violations, "stage_and_tag_filters_passed"):
        filters.clear()
        p4.eval_runs(
            client, "exp", stage="sh4", predictions_logged=True, tags={"model_name": "xlmr"}
        )
        wanted = (
            "tags.stage = 'sh4'",
            "tags.predictions_logged = 'true'",
            "tags.model_name = 'xlmr'",
        )
        if not all(w in filters[0] for w in wanted) or "tags.corpus" in filters[0]:
            violations.append(
                f"stage_and_tag_filters_passed: expected {wanted} and no corpus clause, got "
                f"{filters[0]!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def eval_runs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_fetch_eval_runs_reads_tags_and_metrics_from_every_eval_stage():
    violations: list[str] = []
    run = MagicMock()
    run.info.run_id, run.info.start_time = "r1", 5
    run.data.tags = {"corpus": "multi_lang", "arch": "shared", "model_name": "mbert"}
    run.data.metrics = {"f1__queue__all__m": 0.5}
    client = MagicMock()
    filters = []

    def search(experiment_ids, filter_string, max_results, page_token):
        filters.append(filter_string)
        return [run] if "sh4" in filter_string else []

    client.search_runs.side_effect = search

    runs = p4.fetch_eval_runs(client, ["exp"])

    with checked(violations, "one_sh4_run_labelled"):
        got = [(r.run_id, r.stage, r.label) for r in runs]
        if got != [("r1", "sh4", "shared/mbert@sh4")]:
            violations.append(f"one_sh4_run_labelled: expected the sh4 run only, got {got}")
    with checked(violations, "finished_only"):
        if not all("attributes.status = 'FINISHED'" in f for f in filters):
            violations.append(f"finished_only: every query must ask for FINISHED runs, got {filters}")
    if violations:
        raise AssertionError(
            f"Validation def fetch_eval_runs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_fetch_eval_runs_follows_page_tokens_past_one_thousand_runs():
    def make(i):
        r = MagicMock()
        r.info.run_id, r.info.start_time = f"r{i}", i
        r.data.tags = {"corpus": "multi_lang", "arch": "shared", "model_name": "xlmr"}
        r.data.metrics = {}
        return r

    first, second = Page(make(i) for i in range(1000)), Page([make(1000)])
    first.token = "next"
    client = MagicMock()
    client.search_runs.side_effect = lambda experiment_ids, filter_string, max_results, page_token: (
        (second if page_token == "next" else first) if "sh4" in filter_string else Page()
    )
    got = len(p4.fetch_eval_runs(client, ["exp"]))
    assert got == 1001, f"both pages must be read, expected 1001 runs, got {got}"


def test_select_units_stands_in_only_a_unit_of_the_same_checkpoint():
    """The newest unit's artifact is missing: an older unit scoring the same checkpoint stands
    in, one scoring another checkpoint never does, and without `available` the newest wins."""
    violations: list[str] = []
    same = _run("same", "shared", "byt5", "sh4", tags={"source_run_id": "ckpt"}, t=1)
    other = _run("other", "shared", "byt5", "sh4", tags={"source_run_id": "old"}, t=2)
    newest = _run("newest", "shared", "byt5", "sh4", tags={"source_run_id": "ckpt"}, t=3)
    runs = [same, other, newest]

    def picked(available):
        return [r.run_id for r in p4.select_units(runs, "multi_lang", available)[("shared", "byt5")]]

    with checked(violations, "same_checkpoint_stands_in"):
        if (got := picked({"same", "other"})) != ["same"]:
            violations.append(f"same_checkpoint_stands_in: expected ['same'], got {got}")
    with checked(violations, "other_checkpoint_never_stands_in"):
        if (got := picked({"other"})) != ["newest"]:
            violations.append(f"other_checkpoint_never_stands_in: expected ['newest'], got {got}")
    with checked(violations, "newest_without_available"):
        if (got := picked(None)) != ["newest"]:
            violations.append(f"newest_without_available: expected ['newest'], got {got}")
    if violations:
        raise AssertionError(
            f"Validation def select_units failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_macro_scores_matches_sklearn_and_counts_never_predicted_classes():
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    violations: list[str] = []
    y = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    p = np.array([0, 0, 1, 1, 1, 0, 0, 1])  # class 2 is never predicted
    s = p4.macro_scores(y, p)
    expected = {
        "accuracy": accuracy_score(y, p),
        "f1": f1_score(y, p, average="macro", zero_division=0),
        "precision": precision_score(y, p, average="macro", zero_division=0),
        "recall": recall_score(y, p, average="macro", zero_division=0),
        "never_predicted": 1,
    }
    for name, value in expected.items():
        with checked(violations, f"{name}_matches"):
            if s[name] != pytest.approx(value):
                violations.append(f"{name}_matches: expected {value}, got {s[name]}")
    if violations:
        raise AssertionError(
            f"Validation def macro_scores failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_macro_scores_ignores_a_predicted_class_absent_from_test():
    """A class with no test support is not part of the macro average (labels = test classes)."""
    violations: list[str] = []
    s = p4.macro_scores(np.array([0, 0, 1, 1]), np.array([0, 3, 1, 1]))
    with checked(violations, "recall_over_test_classes"):
        if s["recall"] != pytest.approx((0.5 + 1.0) / 2):
            violations.append(f"recall_over_test_classes: expected 0.75, got {s['recall']}")
    with checked(violations, "precision_over_test_classes"):
        if s["precision"] != pytest.approx((1.0 + 1.0) / 2):
            violations.append(f"precision_over_test_classes: expected 1.0, got {s['precision']}")
    if violations:
        raise AssertionError(
            f"Validation def macro_scores (absent class) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_md_table_renders_header_rule_and_rows():
    got = p4.md_table(["A", "B"], [["1", 2]])
    expected = "| A | B |\n|---|---|\n| 1 | 2 |"
    assert got == expected, f"expected {expected!r}, got {got!r}"
