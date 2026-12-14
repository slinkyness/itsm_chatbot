"""
tests/src/evaluation/test_agent_kpi_summary.py
────────────────────────────────────────────────
KPI arithmetic on a hand-built ScenarioResult outcome table -- no live graph,
no docker mocks, as the KPI harness's acceptance criterion
"KPI arithmetic on a hand-built outcome table" asks
(src/evaluation/agent_kpi_summary.py: the summary, the per-scenario CSV, the
failed-conversation record and the MLflow metrics). Also the ScenarioResult
builder test_agent_kpi.py imports.
"""

from src.evaluation.agent_kpi_summary import ScenarioResult, _accuracy, _macro_precision, compute_summary
from tests.conftest import checked


def _result(
    scenario_id: str,
    language: str = "en",
    queue_gold: str = "IT Support",
    variant: str = "complete",
    terminal_state: str = "dispatched",
    turns_used: int = 2,
    predicted_type: str | None = "Incident",
    gold_type: str = "Incident",
    predicted_queue: str | None = None,
) -> ScenarioResult:
    predicted_queue = predicted_queue if predicted_queue is not None else queue_gold
    predicted = {"type": predicted_type, "priority": "high", "queue": predicted_queue}
    gold = {"type": gold_type, "priority": "high", "queue": queue_gold}
    correct = {
        head: (predicted[head] == gold[head]) if predicted[head] is not None else None
        for head in ("type", "priority", "queue")
    }
    return ScenarioResult(
        scenario_id=scenario_id,
        corpus="multi_lang",
        language=language,
        queue_gold=queue_gold,
        instruction_variant=variant,
        input_strategy="raw_append",
        terminal_state=terminal_state,
        escalation_reason=None if terminal_state == "dispatched" else "turn_cap",
        turns_used=turns_used,
        predicted=predicted,
        gold=gold,
        correct=correct,
        turn_latencies_s=[0.1, 0.1],
        total_latency_s=0.2,
        llm_calls=0,
        llm_failures=0,
        self_help_offered=False,
        answering_corpus="multi_lang",
        answering_arch="tfidf",
        answering_model_family="keyword_mock",
        dispatch_error=None,
    )


def test_accuracy_counts_only_scored_predictions():
    rows = [
        _result("s1", predicted_type="Incident", gold_type="Incident"),
        _result("s2", predicted_type="Request", gold_type="Incident"),
        _result("s3", predicted_type=None, gold_type="Incident"),  # no prediction -- excluded
    ]
    assert _accuracy(rows, "type") == 0.5, "2 scored rows (1 correct, 1 wrong); the None prediction must not count"


def test_accuracy_returns_none_when_no_row_has_a_prediction():
    rows = [_result("s1", predicted_type=None)]
    assert _accuracy(rows, "type") is None, (
        "accuracy over rows with no prediction must be None, not 0"
    )


def test_macro_precision_averages_per_class_not_per_row():
    # class "A": 2 correct predictions, 0 false positives -> precision 1.0
    # class "B": 1 correct, 1 false positive (a row predicted B but gold was A) -> precision 0.5
    # macro average over {A, B} = 0.75, NOT the per-row (micro) accuracy of 3/4=0.75 coincidentally
    # matching here -- use an imbalanced case to actually distinguish macro from micro:
    rows = [
        _result("s1", predicted_type="A", gold_type="A"),
        _result("s2", predicted_type="A", gold_type="A"),
        _result("s3", predicted_type="A", gold_type="A"),
        _result("s4", predicted_type="B", gold_type="A"),  # false positive for B
    ]
    # micro accuracy = 3/4 = 0.75; macro precision = mean(precision(A)=1.0, precision(B)=0/1=0.0) = 0.5
    assert _macro_precision(rows, "type") == 0.5, (
        "macro-precision must average per-class precision, not equal micro accuracy, "
        f"got {_macro_precision(rows, 'type')}"
    )


def test_macro_precision_ignores_rows_with_no_prediction():
    rows = [
        _result("s1", predicted_type="A", gold_type="A"),
        _result("s2", predicted_type=None, gold_type="A"),
    ]
    assert _macro_precision(rows, "type") == 1.0, (
        "rows without a prediction must not count against precision"
    )


def test_macro_precision_every_class_counts_an_unpredicted_class_as_zero():
    # gold classes {A, B}; only A is predicted: precision(A) = 2/3, precision(B) = 0 (never predicted)
    rows = [
        _result("s1", predicted_type="A", gold_type="A"),
        _result("s2", predicted_type="A", gold_type="A"),
        _result("s3", predicted_type="A", gold_type="B"),
    ]
    expected = (2 / 3 + 0.0) / 2
    got = _macro_precision(rows, "type", every_class=True)
    assert got == expected, (
        f"every_class must average over gold and predicted classes, an unpredicted class as 0: expected {expected}, got {got}"
    )


def test_macro_precision_every_class_matches_default_when_every_class_is_predicted():
    rows = [
        _result("s1", predicted_type="A", gold_type="A"),
        _result("s2", predicted_type="B", gold_type="A"),
        _result("s3", predicted_type="B", gold_type="B"),
        _result("s4", predicted_type=None, gold_type="C"),  # no prediction: neither its row nor its gold class counts
    ]
    default, every = _macro_precision(rows, "type"), _macro_precision(rows, "type", every_class=True)
    assert default == every, (
        f"with every gold class of the predicted rows predicted, both definitions must agree: {default} vs {every}"
    )


def test_compute_summary_completion_rate():
    violations: list[str] = []
    rows = [
        _result("s1", terminal_state="dispatched"),
        _result("s2", terminal_state="dispatched"),
        _result("s3", terminal_state="escalated"),
        _result("s4", terminal_state="escalated"),
    ]
    summary = compute_summary(rows)
    overall = next(r for r in summary if r["group_dim"] == "all")
    with checked(violations, "every_scenario_counted"):
        if not (overall["n_scenarios"] == 4):
            violations.append(f"every_scenario_counted: every scenario must be counted, got {overall['n_scenarios']}")
    with checked(violations, "only_dispatched_scenarios_count_as"):
        if not (overall["n_completed"] == 2):
            violations.append(f"only_dispatched_scenarios_count_as: only dispatched scenarios count as completed, got {overall['n_completed']}")
    with checked(violations, "completion_rate_completed_scenarios"):
        if not (overall["kpi_completion_rate"] == 0.5):
            violations.append(f"completion_rate_completed_scenarios: completion rate is completed / scenarios, got {overall['kpi_completion_rate']}")

    if violations:
        raise AssertionError(
            f"Validation def compute_summary_completion_rate failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compute_summary_turns_median_over_completed_only():
    rows = [
        _result("s1", terminal_state="dispatched", turns_used=1),
        _result("s2", terminal_state="dispatched", turns_used=3),
        _result("s3", terminal_state="escalated", turns_used=100),  # must not pollute the median
    ]
    summary = compute_summary(rows)
    overall = next(r for r in summary if r["group_dim"] == "all")
    assert overall["kpi_turns_median"] == 2, f"median of [1, 3] (escalated row excluded) must be 2, got {overall['kpi_turns_median']}"


def test_compute_summary_breaks_down_by_language_and_queue():
    violations: list[str] = []
    rows = [
        _result("s1", language="en", queue_gold="IT Support"),
        _result("s2", language="de", queue_gold="Billing"),
    ]
    summary = compute_summary(rows)
    dims = {r["group_dim"] for r in summary}
    with checked(violations, "summary_break_down_by_language_queue"):
        if not (dims == {"all", "language", "queue"}):
            violations.append(f"summary_break_down_by_language_queue: the summary must break down by language and queue, got {dims}")
    lang_values = {r["group_value"] for r in summary if r["group_dim"] == "language"}
    with checked(violations, "every_scenario_language_get_row"):
        if not (lang_values == {"en", "de"}):
            violations.append(f"every_scenario_language_get_row: every scenario language must get a row, got {lang_values}")
    queue_values = {r["group_value"] for r in summary if r["group_dim"] == "queue"}
    with checked(violations, "every_gold_queue_get_row"):
        if not (queue_values == {"IT Support", "Billing"}):
            violations.append(f"every_gold_queue_get_row: every gold queue must get a row, got {queue_values}")

    if violations:
        raise AssertionError(
            f"Validation def compute_summary_breaks_down_by_language_and_queue failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compute_summary_separates_instruction_variants():
    violations: list[str] = []
    rows = [
        _result("s1", variant="complete", terminal_state="dispatched"),
        _result("s2", variant="terse", terminal_state="escalated"),
    ]
    summary = compute_summary(rows)
    complete_overall = next(r for r in summary if r["group_dim"] == "all" and r["instruction_variant"] == "complete")
    terse_overall = next(r for r in summary if r["group_dim"] == "all" and r["instruction_variant"] == "terse")
    with checked(violations, "complete_variant_summarised_on_own"):
        if not (complete_overall["kpi_completion_rate"] == 1.0):
            violations.append("complete_variant_summarised_on_own: the complete variant must be summarised on its own, got "
                f"{complete_overall['kpi_completion_rate']}")
    with checked(violations, "terse_variant_summarised_on_own"):
        if not (terse_overall["kpi_completion_rate"] == 0.0):
            violations.append("terse_variant_summarised_on_own: the terse variant must be summarised on its own, got "
                f"{terse_overall['kpi_completion_rate']}")

    if violations:
        raise AssertionError(
            f"Validation def compute_summary_separates_instruction_variants failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compute_summary_handles_empty_group_without_crashing():
    assert compute_summary([]) == [], "an empty result list must summarise to nothing, not crash"


def test_per_scenario_csv_carries_system_one_counts(tmp_path):
    violations: list[str] = []
    import csv
    import dataclasses

    from src.evaluation.agent_kpi_summary import _write_per_scenario_csv

    path = tmp_path / "scenarios.csv"
    row = dataclasses.replace(_result("s1"), system_one_calls=3, system_one_failures=1)
    _write_per_scenario_csv([row, _result("s2")], path)

    with path.open(encoding="utf-8") as f:
        written = list(csv.DictReader(f))

    with checked(violations, "scenario_system_one_call_failure_counts"):
        if not ((written[0]["system_one_calls"], written[0]["system_one_failures"]) == ("3", "1")):
            violations.append("scenario_system_one_call_failure_counts: a scenario's System One call and failure counts must be written to its CSV row, "
                f"got {written[0]!r}")
    with checked(violations, "scenario_run_with_component_off_report"):
        if not (written[1]["system_one_calls"] == "0"):
            violations.append("scenario_run_with_component_off_report: a scenario run with the component off must report zero System One calls")

    if violations:
        raise AssertionError(
            f"Validation def per_scenario_csv_carries_system_one_counts failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── second corpus: the bug reports (priority, product l1, component l2) ──


def _bug_result(
    scenario_id: str,
    product: str = "ACPI",
    predicted_l1: str | None = "ACPI",
    predicted_l2: str | None = "EC",
    terminal_state: str = "dispatched",
) -> ScenarioResult:
    from src.schema.agent_eval import kpi_group_label, kpi_heads

    gold = {"priority": "P3", "l1": product, "l2": "EC"}
    predicted = {"priority": "P3", "l1": predicted_l1, "l2": predicted_l2}
    return ScenarioResult(
        scenario_id=scenario_id,
        corpus="linux_bugs",
        language="en",
        queue_gold=kpi_group_label("linux_bugs", gold),
        instruction_variant="complete",
        input_strategy="raw_append",
        terminal_state=terminal_state,
        escalation_reason=None,
        turns_used=2,
        predicted=predicted,
        gold=gold,
        correct={
            head: (predicted[head] == gold[head]) if predicted[head] is not None else None
            for head in kpi_heads("linux_bugs")
        },
        turn_latencies_s=[0.1],
        total_latency_s=0.1,
        llm_calls=0,
        llm_failures=0,
        self_help_offered=False,
        answering_corpus="linux_bugs",
        answering_arch="tfidf",
        answering_model_family="keyword_mock",
        dispatch_error=None,
    )


def _csv_rows(results: list[ScenarioResult], tmp_path) -> tuple[list[str], list[dict]]:
    import csv

    from src.evaluation.agent_kpi_summary import _write_per_scenario_csv

    path = tmp_path / "scenarios.csv"
    _write_per_scenario_csv(results, path)
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def test_per_scenario_csv_keeps_the_helpdesk_columns(tmp_path):
    violations: list[str] = []
    from src.schema.agent_eval import KPI_HEADS

    expected = [*(f"predicted_{h}" for h in KPI_HEADS), *(f"correct_{h}" for h in KPI_HEADS)]
    for label, results in (("one_row", [_result("s1")]), ("no_rows", [])):
        with checked(violations, label):
            header, _ = _csv_rows(results, tmp_path)
            block = header[header.index("turns_used") + 1 : header.index("total_latency_s")]
            if block != expected:
                violations.append(f"{label}: the helpdesk target columns must stay {expected}, got {block}")

    if violations:
        raise AssertionError(
            f"Validation def per_scenario_csv_keeps_the_helpdesk_columns failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_per_scenario_csv_scores_the_bug_report_targets_and_pair(tmp_path):
    violations: list[str] = []
    from src.schema.agent_eval import kpi_heads

    results = [
        _bug_result("b1"),
        _bug_result("b2", predicted_l2="USB"),
        _bug_result("b3", predicted_l2=None),
    ]
    header, written = _csv_rows(results, tmp_path)
    with checked(violations, "target_columns"):
        missing = [f"{kind}_{h}" for kind in ("predicted", "correct") for h in kpi_heads("linux_bugs")
                   if f"{kind}_{h}" not in header]
        if missing:
            violations.append(f"target_columns: the bug-report targets must have columns, missing {missing}")
    with checked(violations, "no_helpdesk_columns"):
        stray = [c for c in header if c.endswith(("_type", "_queue", "_flattened"))]
        if stray:
            violations.append(f"no_helpdesk_columns: a bug-report file must not carry {stray}")
    with checked(violations, "pair_column"):
        got = [row["correct_pair"] for row in written]
        if got != ["True", "False", ""]:
            violations.append(
                "pair_column: correct_pair must be True when product and component are right, False when "
                f"either is wrong and empty when either has no prediction, got {got}"
            )

    if violations:
        raise AssertionError(
            f"Validation def per_scenario_csv_scores_the_bug_report_targets_and_pair failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compute_summary_breaks_bug_reports_down_by_pair():
    violations: list[str] = []
    from src.schema.agent_eval import kpi_group_head, kpi_group_label, kpi_heads

    results = [_bug_result("b1", product="ACPI"), _bug_result("b2", product="Drivers")]
    summary = compute_summary(results)
    with checked(violations, "group_dims"):
        dims = {r["group_dim"] for r in summary}
        if dims != {"all", "language", kpi_group_head("linux_bugs")}:
            violations.append(f"group_dims: bug reports must break down by language and pair, got {dims}")
    with checked(violations, "group_values"):
        values = {r["group_value"] for r in summary if r["group_dim"] == kpi_group_head("linux_bugs")}
        want = {kpi_group_label("linux_bugs", r.gold) for r in results}
        if values != want:
            violations.append(f"group_values: every gold pair must get a row, expected {want}, got {values}")
    with checked(violations, "kpi_targets"):
        overall = next(r for r in summary if r["group_dim"] == "all")
        scored = [k.removeprefix("kpi_accuracy__") for k in overall if k.startswith("kpi_accuracy__")]
        if scored != list(kpi_heads("linux_bugs")):
            violations.append(f"kpi_targets: KPI 3 must score the bug-report targets only, got {scored}")

    if violations:
        raise AssertionError(
            f"Validation def compute_summary_breaks_bug_reports_down_by_pair failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_failed_result_uses_the_scenario_corpus_targets():
    violations: list[str] = []
    from src.evaluation.agent_kpi_summary import _failed_result
    from src.schema.agent_eval import AgentScenario, InstructionVariant, kpi_group_label, kpi_heads

    scenario = AgentScenario(
        scenario_id="linux_bugs-7", corpus="linux_bugs", language="en", text="suspend fails",
        gold={"priority": "P3", "l1": "ACPI", "l2": "EC"},
    )
    result = _failed_result(scenario, InstructionVariant.COMPLETE, "raw_append", RuntimeError("down"))
    with checked(violations, "predicted_keys"):
        if tuple(result.predicted) != kpi_heads("linux_bugs"):
            violations.append(f"predicted_keys: expected {kpi_heads('linux_bugs')}, got {tuple(result.predicted)}")
    with checked(violations, "group_gold"):
        want = kpi_group_label("linux_bugs", scenario.gold)
        if result.queue_gold != want:
            violations.append(f"group_gold: queue_gold must carry the gold pair {want!r}, got {result.queue_gold!r}")

    if violations:
        raise AssertionError(
            f"Validation def failed_result_uses_the_scenario_corpus_targets failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_mlflow_metrics_follow_the_corpus_targets(monkeypatch):
    """The helpdesk run logs the same KPI 3 keys as before; a bug-report run logs its own."""
    violations: list[str] = []
    import contextlib
    import sys
    import types

    import src.evaluation.agent_kpi_summary as agent_kpi_summary
    from src.schema.agent_eval import KPI_HEADS, kpi_heads
    from src.schema.mlflow_naming import LANG_ALL, kpi_metric_key

    logged: list[dict] = []
    fake = types.SimpleNamespace(
        set_tracking_uri=lambda uri: None,
        set_experiment=lambda name: None,
        start_run=lambda **kwargs: contextlib.nullcontext(),
        log_param=lambda key, value: None,
        log_params=lambda params: None,
        log_metrics=logged.append,
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setattr(agent_kpi_summary, "build_pg_uri", lambda: "sqlite://")
    for corpus, results in (("multi_lang", [_result("s1")]), ("linux_bugs", [_bug_result("b1")])):
        with checked(violations, corpus):
            logged.clear()
            agent_kpi_summary._log_to_mlflow(compute_summary(results), "raw_append", {})
            keys = {k for metrics in logged for k in metrics if k.startswith("kpi_accuracy")}
            heads = KPI_HEADS if corpus == "multi_lang" else kpi_heads(corpus)
            expected = {kpi_metric_key("kpi_accuracy", h, lang) for h in heads for lang in (LANG_ALL, "en")}
            if keys != expected:
                violations.append(f"{corpus}: expected accuracy keys {sorted(expected)}, got {sorted(keys)}")

    if violations:
        raise AssertionError(
            f"Validation def mlflow_metrics_follow_the_corpus_targets failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
