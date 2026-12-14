"""findings_assistant.py on a synthetic frozen agent run: the KPI tables, the outcomes per
classifier and the threshold tables' source. Also the frozen-run builder (_kpi_run) other test
modules import."""

import json

import polars as pl
import pytest

from src.evaluation import agent_dev_probs
from src.evaluation import findings_assistant as fd
from src.schema.display_names import KPI_LEVELS
from tests.conftest import checked
def _kpi_run(tmp_path):
    """A frozen-run folder per level with two release variants: four conversations each, one
    completed without a question, one after a queue question the customer confirmed, one after
    a queue question it could not settle (submitted manually), one manual with every target asked."""
    header = ("scenario_id,instruction_variant,terminal_state,turns_used,asked_heads,confirmed_heads,"
              "predicted_type,predicted_priority,predicted_queue,correct_type,correct_priority,correct_queue,"
              "corpus\n")
    lines = [
        "s{i},{v},dispatched,1,,,Incident,high,q1,True,True,True,multi_lang",
        "s{i},{v},dispatched,2,queue,queue,Incident,low,q2,True,False,True,multi_lang",
        "s{i},{v},dispatched_manual,2,queue,,Request,low,q1,False,True,False,multi_lang",
        "s{i},{v},dispatched_manual,3,type priority queue,type,Request,high,q2,True,True,False,multi_lang",
    ]
    # The run's record holds the correct labels; q3 is a correct queue that is never predicted.
    gold = [("Incident", "high", "q1"), ("Incident", "high", "q2"), ("Incident", "low", "q2"), ("Request", "high", "q3")]
    for level in KPI_LEVELS:
        (tmp_path / level / "logs").mkdir(parents=True)
        rows = [line.format(i=i, v=v) for v in ("complete", "terse") for i, line in enumerate(lines)]
        (tmp_path / level / "scenarios_x.csv").write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
        records = [json.dumps({"scenario_id": f"s{i}", "instruction_variant": v,
                               "gold": dict(zip(("type", "priority", "queue"), gold[i]))})
                   for v in ("terse", "complete") for i in range(len(lines))]  # not the CSV's order
        (tmp_path / level / "logs" / "partial_results_x.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")
    return tmp_path


def test_kpi_tables_from_the_frozen_run(tmp_path):
    violations: list[str] = []
    conv = fd.load_kpi_conversations(_kpi_run(tmp_path))
    tables = fd.kpi_tables(conv)

    with checked(violations, "no_identifier_leaves_the_loader"):
        if "scenario_id" in conv.columns:
            violations.append("no_identifier_leaves_the_loader: scenario_id must be dropped on loading")

    with checked(violations, "outcomes_split_completion_by_question"):
        pooled = next(r for r in tables["kpi_outcomes"] if r["level"] == "knows" and r["variant"] == fd.ALL_VARIANTS)
        got = (pooled["n"], pooled["completed_unasked"], pooled["completed_asked"], pooled["manual"])
        if got != (8, 2, 2, 4):
            violations.append(f"outcomes_split_completion_by_question: (n, unasked, asked, manual) got {got}, expected (8, 2, 2, 4)")

    with checked(violations, "coverage_counts_confirmed_questions"):
        queue = next(r for r in tables["kpi_coverage"]
                     if r["level"] == "knows" and r["variant"] == "complete" and r["head"] == "queue")
        if (queue["asked"], queue["confirmed"]) != (3, 1):
            violations.append(f"coverage_counts_confirmed_questions: (asked, confirmed) got {(queue['asked'], queue['confirmed'])}, expected (3, 1)")

    with checked(violations, "macro_precision_over_predicted_classes"):
        # Incident 2 of 2 right, Request 1 of 2: (1 + 0.5) / 2
        rows = next(r for r in tables["kpi_labels"]
                    if r["level"] == "knows" and r["variant"] == "complete" and r["head"] == "type")
        if rows["macro_precision"] != pytest.approx(0.75) or rows["accuracy"] != pytest.approx(0.75):
            violations.append(f"macro_precision_over_predicted_classes: got {rows}")

    with checked(violations, "macro_precision_counts_an_unpredicted_class_as_zero"):
        # q1 1 of 2 right, q2 1 of 2, q3 correct once and never predicted: (0.5 + 0.5 + 0) / 3
        queue = next(r for r in tables["kpi_labels"]
                     if r["level"] == "knows" and r["variant"] == "complete" and r["head"] == "queue")
        if queue["macro_precision"] != pytest.approx(1 / 3):
            violations.append(f"macro_precision_counts_an_unpredicted_class_as_zero: got {queue['macro_precision']}, expected 1/3")

    with checked(violations, "the_earlier_definition_stays_selectable"):
        earlier = next(r for r in fd.kpi_tables(conv, n_boot=50, every_class=False)["kpi_labels"]
                       if r["level"] == "knows" and r["variant"] == "complete" and r["head"] == "queue")
        if earlier["macro_precision"] != pytest.approx(0.5):
            violations.append(f"the_earlier_definition_stays_selectable: got {earlier['macro_precision']}, expected 0.5")

    with checked(violations, "gold_labels_follow_the_csv_rows"):
        got = conv.filter((pl.col("level") == "knows") & (pl.col("variant") == "complete"))["gold_queue"].to_list()
        if got != ["q1", "q2", "q2", "q3"]:
            violations.append(f"gold_labels_follow_the_csv_rows: got {got}")

    with checked(violations, "intervals_bracket_their_point_values"):
        for r in tables["kpi_outcomes"]:
            point = (r["completed_unasked"] + r["completed_asked"]) / r["n"]
            if not r["completed_low"] <= point <= r["completed_high"]:
                violations.append(f"intervals_bracket_their_point_values: completed {point} outside its interval in {r}")
        for r in tables["kpi_labels"]:
            if not r["accuracy_low"] <= r["accuracy"] <= r["accuracy_high"]:
                violations.append(f"intervals_bracket_their_point_values: accuracy outside its interval in {r}")
            if r["head"] != "all" and not r["precision_low"] <= r["macro_precision"] <= r["precision_high"]:
                violations.append(f"intervals_bracket_their_point_values: precision outside its interval in {r}")

    with checked(violations, "intervals_resample_tickets_with_a_fixed_seed"):
        again = fd.kpi_tables(conv)
        if again["kpi_outcomes"] != tables["kpi_outcomes"] or again["kpi_labels"] != tables["kpi_labels"]:
            violations.append("intervals_resample_tickets_with_a_fixed_seed: a second call gave other intervals")
        # A ticket carries its release styles along: both styles hold the same four tickets, so
        # the pooled interval of a share equals each style's.
        pooled, single = (next(r for r in tables["kpi_outcomes"] if r["level"] == "knows" and r["variant"] == v)
                          for v in (fd.ALL_VARIANTS, "complete"))
        got, want = (pooled["completed_low"], pooled["completed_high"]), (single["completed_low"], single["completed_high"])
        if got != pytest.approx(want):
            violations.append(f"intervals_resample_tickets_with_a_fixed_seed: pooled {got}, one style {want}")

    with checked(violations, "turns_only_for_completed_conversations"):
        got = sorted((r["asked"], r["turns"], r["n"]) for r in tables["kpi_turns"]
                     if r["level"] == "knows" and r["variant"] == "complete")
        if got != [(False, 1, 1), (True, 2, 1)]:
            violations.append(f"turns_only_for_completed_conversations: got {got}")

    if violations:
        raise AssertionError(
            f"Validation def kpi_tables failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_backend_rows_pool_every_complete_backend_run(tmp_path):
    violations: list[str] = []
    backends = tmp_path / "backends"
    for name in ("xlmr", "tfidf"):
        run = backends / name / "test"
        run.mkdir(parents=True)
        _kpi_run(run)
    for level in KPI_LEVELS:  # name the files as the agent runner does, with the thresholds used
        (backends / "tfidf" / "test" / level / "scenarios_x.csv").rename(
            backends / "tfidf" / "test" / level / "scenarios_raw__entropy_threshold-0.7_margin_threshold-0_priority-0.6_queue-0.5_type-0.6.csv")
    (backends / "byt5" / "test" / "knows").mkdir(parents=True)  # incomplete: left out
    (backends / "discarded_x").mkdir()
    rows = fd.backend_rows(backends)
    expected_conv = fd.kpi_tables(fd.load_kpi_conversations(backends / "xlmr" / "test"))

    with checked(violations, "only_complete_runs"):
        got = sorted({r["backend"] for r in rows})
        if got != ["tfidf", "xlmr"]:
            violations.append(f"only_complete_runs: got {got}")

    with checked(violations, "values_equal_the_reported_tables"):
        o = next(r for r in expected_conv["kpi_outcomes"] if r["level"] == "knows" and r["variant"] == fd.ALL_VARIANTS)
        lab = next(r for r in expected_conv["kpi_labels"] if r["level"] == "knows" and r["variant"] == fd.ALL_VARIANTS and r["head"] == "queue")
        row = next(r for r in rows if r["backend"] == "xlmr" and r["level"] == "knows")
        want = ((o["completed_unasked"] + o["completed_asked"]) / o["n"], o["manual"] / o["n"], lab["macro_precision"])
        if (row["completed"], row["manual"], row["precision_queue"]) != pytest.approx(want):
            violations.append(f"values_equal_the_reported_tables: got {row}, expected {want}")

    with checked(violations, "first_folder_wins_per_backend"):
        rerun = tmp_path / "rerun" / "today"
        (rerun / "xlmr" / "test").mkdir(parents=True)
        _kpi_run(rerun / "xlmr" / "test")
        got = {(r["backend"], r["source"]) for r in fd.backend_rows([rerun, backends])}
        want = {("xlmr", "rerun/today"), ("tfidf", f"{tmp_path.name}/backends")}
        if got != want:
            violations.append(f"first_folder_wins_per_backend: got {got}, expected {want}")

    with checked(violations, "thresholds_from_the_file_name"):
        row = next(r for r in rows if r["backend"] == "tfidf")
        got = (row["threshold_margin_threshold"], row["threshold_queue"], row["threshold_type"])
        if got != pytest.approx((0.0, 0.5, 0.6)):
            violations.append(f"thresholds_from_the_file_name: got {got}")

    if violations:
        raise AssertionError(
            f"Validation def backend_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_stage_assistant_reads_the_reported_classifiers_probabilities(tmp_path, monkeypatch):
    """With no rows passed in, the threshold tables come from the reported classifier's probabilities
    run, not from whichever probabilities run is newest."""
    asked_for: list = []

    def fake_load_dev_rows(**kw):
        asked_for.append(kw.get("classifier_run_id"))
        return []

    monkeypatch.setattr(agent_dev_probs, "load_dev_rows", fake_load_dev_rows)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fd.stage_assistant(tmp_path / "out", kpi_dir=_kpi_run(run_dir))
    expected = [agent_dev_probs.REPORTED_CLASSIFIER_RUN_ID]
    assert asked_for == expected, (
        f"stage_assistant must read the reported classifier's probabilities {expected}, got {asked_for}"
    )
