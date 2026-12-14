"""
tests/src/evaluation/test_agent_kpi.py
──────────────────────────────────────────
The KPI harness (src/evaluation/agent_kpi.py) without a live graph: the log
redirect around run(), --thresholds and the command line, and a conversation
that raises.
"""

import re

import agent.feedback_log as feedback_log
import agent.timing_log as timing_log
from src.evaluation.agent_kpi import run
from src.evaluation.agent_kpi_summary import compute_summary
from tests.conftest import checked
from tests.src.evaluation.test_agent_kpi_summary import _result


async def test_run_redirects_feedback_and_timing_logs_away_from_production_paths(tmp_path):
    # No scenarios -> the per-scenario loop body never runs (no graph/model
    # service call needed), which is enough to exercise run()'s log-path
    # redirect-then-restore around it without needing docker mocks up.
    violations: list[str] = []
    original_feedback_path = feedback_log._LOG_PATH
    original_timing_path = timing_log._LOG_PATH

    out_dir = tmp_path / "out"
    results = await run([], "raw_append", out_dir)

    with checked(violations, "no_scenarios_give_no_results"):
        if not (results == []):
            violations.append(f"no_scenarios_give_no_results: no scenarios must give no results, got {results!r}")
    with checked(violations, "run_create_out_dir_logs_even_with_zero"):
        if not ((out_dir / "logs" / "feedback_events_raw_append.jsonl").parent.exists()):
            violations.append("run_create_out_dir_logs_even_with_zero: run() must create out_dir/logs/ even with zero scenarios")
    with checked(violations, "run_restore_agent_feedback_log_py"):
        if not (feedback_log._LOG_PATH == original_feedback_path):
            violations.append("run_restore_agent_feedback_log_py: run() must restore agent/feedback_log.py's default path after finishing, "
                "not leave it pointed at the harness's own run directory")
    with checked(violations, "run_restore_production_timing_log_path"):
        if not (timing_log._LOG_PATH == original_timing_path):
            violations.append("run_restore_production_timing_log_path: the run must restore the production timing log path afterwards")

    if violations:
        raise AssertionError(
            f"Validation def run_redirects_feedback_and_timing_logs_away_from_production_paths failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── --thresholds (K3): cfg.agent is read per call, so overriding it re-gates routing ──


def test_parse_thresholds_reads_scalar_and_prefixed_keys():
    from src.evaluation.agent_kpi import parse_thresholds

    assert parse_thresholds("question_cost=0.5, cost_factor.queue=0.25") == {
        "question_cost": 0.5, "cost_factor.queue": 0.25,
    }, "scalar and prefixed per-head keys must both be parsed"


def test_classifier_run_id_flag_is_parsed_and_defaults_to_empty():
    violations: list[str] = []
    from src.evaluation.agent_kpi import build_parser

    base = ["--scenarios", "s.jsonl", "--strategy", "raw_append"]
    run_id = "270fcc129ac74108b43389fd801d8f3a"
    with checked(violations, "flag_value_is_kept"):
        parsed = build_parser().parse_args([*base, "--classifier-run-id", run_id])
        assert parsed.classifier_run_id == run_id, (
            f"--classifier-run-id must be kept as given, got {parsed.classifier_run_id!r}"
        )
    with checked(violations, "default_is_empty"):
        default = build_parser().parse_args(base).classifier_run_id
        assert default == "", f"without the flag the run id must be empty (logged as unrecorded), got {default!r}"
    assert not violations, "\n".join(violations)


async def test_thresholds_applied_changes_routing_and_restores_config(monkeypatch):
    violations: list[str] = []
    import agent.nodes as nodes
    from agent.graph import route_after_classification, route_after_clarification
    from agent.state import confidence_threshold
    from src.config.app import cfg
    from src.evaluation.agent_kpi import _thresholds_applied
    from src.schema.app import HeadPrediction, PredictResponse
    from tests.agent._shared import _FakeTool

    original = (cfg.agent.question_cost, dict(cfg.agent.question_cost_factors))
    original_turns = cfg.agent.max_clarification_turns
    confidence = confidence_threshold("type") - 0.1
    response = PredictResponse(
        corpus="multi_lang",
        arch="tfidf",
        model_family="test",
        predictions={"type": HeadPrediction(label="Incident", class_id=0, confidence=confidence)},
    )
    monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(lambda payload: response))

    async def _route() -> str:
        # The gate is applied by classification_node; the router reads its result.
        state = {"problem_description": "vpn issue"}
        return route_after_classification({**state, **await nodes.classification_node(state)})

    with checked(violations, "below_default_gate_question_asked"):
        if not (await _route() == "clarification"):
            violations.append("below_default_gate_question_asked: a probability below the default gate must be asked about")
    # A dearer question lowers the gate below the type's probability.
    applied = {"question_cost": 1 - (confidence - 0.05), "cost_factor.type": 1.0, "max_clarification_turns": 2}
    with _thresholds_applied(applied):
        with checked(violations, "applied_cost_changes_routing"):
            if not (await _route() == "enrichment"):
                violations.append("applied_cost_changes_routing: the applied question cost must change the routing")
        with checked(violations, "applied_max_clarification_turns_change"):
            if not (route_after_clarification({"turn_count": 2, "fields_complete": False}) == "escalation"):
                violations.append("applied_max_clarification_turns_change: the applied max_clarification_turns must change the routing")
    with checked(violations, "config_cost_rule_restored_afterwards"):
        got = (cfg.agent.question_cost, dict(cfg.agent.question_cost_factors))
        if got != original:
            violations.append(f"config_cost_rule_restored_afterwards: expected {original!r}, got {got!r}")
    with checked(violations, "config_max_clarification_turns_restored"):
        if not (cfg.agent.max_clarification_turns == original_turns):
            violations.append("config_max_clarification_turns_restored: the config's max_clarification_turns must be restored afterwards")

    for label, spec, pattern in (
        ("unknown_key_rejected", {"type": 0.1}, "unknown --thresholds key"),
        ("zero_question_cost_rejected", {"question_cost": 0.0}, "question_cost must be above 0"),
    ):
        with checked(violations, label):
            try:
                with _thresholds_applied(spec):
                    pass
            except ValueError as raised:
                if not re.search(pattern, str(raised)):
                    violations.append(f"{label}: raised ValueError, but the message must match {pattern!r}, got {raised!r}")
            else:
                violations.append(f"{label}: must raise ValueError, returned normally")

    if violations:
        raise AssertionError(
            f"Validation def thresholds_applied_changes_routing_and_restores_config failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_thresholds_applied_sets_the_cost_rule_and_restores_it():
    """`question_cost`, `cost_factor.<head>` and `temperature.<head>` set Chow's cost rule for
    one run: the run's temperatures replace the configured table (key "*"), and everything is
    restored afterwards."""
    violations: list[str] = []
    from agent.state import confidence_threshold
    from agent.uncertainty import head_temperature
    from src.config.app import cfg
    from src.evaluation.agent_kpi import _thresholds_applied, parse_thresholds

    before = (cfg.agent.question_cost, dict(cfg.agent.question_cost_factors),
              {k: dict(v) for k, v in cfg.agent.calibration_temperatures.items()})
    spec = parse_thresholds("question_cost=0.5,cost_factor.queue=0.5,temperature.queue=1.4,temperature.type=0.8")
    with _thresholds_applied(spec):
        with checked(violations, "gate_follows_cost"):
            want = 1 - spec["question_cost"] * spec["cost_factor.queue"]
            if abs(confidence_threshold("queue") - want) > 1e-12:
                violations.append(f"gate_follows_cost: expected {want}, got {confidence_threshold('queue')}")
        with checked(violations, "run_temperatures_apply_to_any_classifier"):
            got = (head_temperature("multi_lang", "xlmr", "queue"), head_temperature("multi_lang", "mbert", "type"))
            if got != (spec["temperature.queue"], spec["temperature.type"]):
                violations.append(f"run_temperatures_apply_to_any_classifier: got {got}")
        with checked(violations, "head_without_run_temperature_is_one"):
            if head_temperature("multi_lang", "xlmr", "priority") != 1.0:
                violations.append("head_without_run_temperature_is_one: the run's temperatures replace the configured table")
    with checked(violations, "restored"):
        after = (cfg.agent.question_cost, dict(cfg.agent.question_cost_factors),
                 {k: dict(v) for k, v in cfg.agent.calibration_temperatures.items()})
        if after != before:
            violations.append(f"restored: expected {before!r}, got {after!r}")
    with checked(violations, "unknown_prefixed_head_rejected"):
        try:
            with _thresholds_applied({"temperature.not_a_head": 1.0}):
                pass
        except ValueError:
            pass
        else:
            violations.append("unknown_prefixed_head_rejected: a temperature for an unknown head must raise ValueError")

    if violations:
        raise AssertionError(
            f"Validation def thresholds_applied (cost rule) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── System One (agent/system_one.py): log redirect and per-scenario counts ──


async def test_run_restores_the_system_one_log_path(tmp_path):
    import agent.system_one_log as system_one_log

    original_path = system_one_log._LOG_PATH

    await run([], "raw_append", tmp_path / "out")

    assert system_one_log._LOG_PATH == original_path, (
        "run() must restore agent/system_one_log.py's path after finishing, the same way it "
        "restores the feedback and timing log paths"
    )


async def test_run_records_a_raising_conversation_as_incomplete_and_continues(tmp_path, monkeypatch):
    """One conversation that raises out of the graph must not end the run: it
    is recorded as incomplete and the remaining conversations still run, and
    every finished conversation is already on disk when the next one starts."""
    violations: list[str] = []
    import json

    import src.evaluation.agent_kpi as agent_kpi
    from src.schema.agent_eval import AgentScenario

    calls = []

    async def _fake_run_scenario(graph, scenario, variant, strategy, dump_transcripts, *customer):
        calls.append(variant.value)
        if len(calls) == 1:
            raise RuntimeError("server disconnected")
        return _result(scenario.scenario_id, variant=variant.value)

    monkeypatch.setattr(agent_kpi, "_run_scenario", _fake_run_scenario)
    scenario = AgentScenario(
        scenario_id="multi_lang-1",
        corpus="multi_lang",
        language="en",
        text="vpn drops",
        gold={"type": "Incident", "priority": "high", "queue": "IT Support"},
    )

    results = await run([scenario], "raw_append", tmp_path / "out")

    with checked(violations, "raising_conversation_recorded_as"):
        if not ([r.terminal_state for r in results] == ["incomplete", "dispatched", "dispatched"]):
            violations.append("raising_conversation_recorded_as: a raising conversation must be recorded as incomplete and the run continue, got "
                f"{[r.terminal_state for r in results]!r}")
    with checked(violations, "harness_error_recorded_on_result"):
        if not (results[0].dispatch_error.startswith("harness: RuntimeError")):
            violations.append(f"harness_error_recorded_on_result: the harness error must be recorded on the result, got {results[0].dispatch_error!r}")
    with checked(violations, "conversation_that_raised_has_no"):
        if not (results[0].predicted == {"type": None, "priority": None, "queue": None}):
            violations.append(f"conversation_that_raised_has_no: a conversation that raised has no predictions, got {results[0].predicted!r}")
    partial = (tmp_path / "out" / "logs" / "partial_results_raw_append.jsonl").read_text("utf-8")
    with checked(violations, "every_finished_conversation_already_on"):
        if not ([json.loads(line)["terminal_state"] for line in partial.splitlines()] == [
                "incomplete",
                "dispatched",
                "dispatched",
            ]):
            violations.append("every_finished_conversation_already_on: every finished conversation must already be on disk when the next one starts")
    summary = compute_summary(results)
    overall = [r for r in summary if r["group_dim"] == "all"]
    with checked(violations, "summary_count_all_three_scenarios_two"):
        if not (sum(r["n_scenarios"] for r in overall) == 3 and sum(r["n_completed"] for r in overall) == 2):
            violations.append("summary_count_all_three_scenarios_two: the summary must count all three scenarios and the two completed")

    if violations:
        raise AssertionError(
            f"Validation def run_records_a_raising_conversation_as_incomplete_and_continues failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
