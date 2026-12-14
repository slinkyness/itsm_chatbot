"""
src/evaluation/agent_kpi.py
──────────────────────────────
KPI evaluation harness for the agentic chat-bot prototype (thesis MQ1,
KPI 1-3).

Drives the REAL compiled LangGraph orchestrator (agent/graph.py::build_graph)
via its async ainvoke/aget_state/aupdate_state contract, exactly the way
agent/chat.py's FastAPI endpoints do: auto-approving at human_review and
declining at self_help_review, so every scenario proceeds to a dispatched
ticket, an escalation, or a self-help resolution rather than sitting on a
paused interrupt forever.

Not the module-level agent.graph.graph singleton (that graph's checkpointer
is picked by cfg.checkpointer.kind, and a durable backend across ~600 harness
runs would leave real checkpoint files/rows behind for no reason): this
module builds its own compiled graph with a fresh in-process MemorySaver,
same as tests/agent/conftest.py::compiled_graph. Isolation between scenarios
comes from each (scenario, variant) run getting its own LangGraph thread_id,
not from a fresh checkpointer per run.

KPI 1 (Task Completion Rate), KPI 2 (Task Efficiency), KPI 3 (Task
Precision), each aggregated by queue label / language / instruction variant
/ input strategy, as the thesis proposal's prototype evaluation specifies.

Run:
    python -m src.evaluation.agent_kpi --scenarios data/agent_eval/scenarios.jsonl \\
        --strategy raw_append --out docs/results/agent_kpi/
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, cast, get_args

import agent.feedback_log as feedback_log
import agent.settings as settings
import agent.system_one_log as system_one_log
import agent.timing_log as timing_log
from agent.graph import INTERRUPT_BEFORE, build_graph
from agent.routing import final_labels
from lib.llm_client import LLMCallStats, current_llm_calls
from lib.system_one_client import SystemOneCallStats, current_system_one_calls
from src.config.app import cfg
from src.config.model import CORPUS_HEAD_MAP
from src.evaluation.agent_kpi_summary import (
    ScenarioResult,
    _failed_result,
    _log_to_mlflow,
    _outcome,
    _output_label,
    _run_identity,
    compute_summary,
    write_outputs,
)
from src.evaluation.agent_simulated_user import (
    ANSWER_LANGUAGES,
    ANSWER_STYLES,
    DEFAULT_ANSWER_STYLE,
    DEFAULT_ANSWERS,
    SCENARIO_LANGUAGE,
    SimulatedUser,
)
from src.schema.agent_eval import AgentScenario, InstructionVariant, kpi_group_label, kpi_heads
from src.schema.app import ConversationTurn
from src.schema.display_names import KPI_LEVELS
from utils.paths import DOCS_DIR

_logger = logging.getLogger(__name__)

# --strategy: the raw description appended per turn with templated questions, or an LLM
# summary with LLM-worded questions (_set_strategy).
STRATEGIES = get_args(settings.DistillationStrategy)

_DEFAULT_OUT_DIR = DOCS_DIR / "results" / "agent_kpi"
# Safety bound on the per-scenario turn loop - MAX_CLARIFICATION_TURNS
# (config.yaml's agent.max_clarification_turns) plus a couple of
# self_help/human_review resume steps should always terminate well under
# this; it exists only to guarantee the harness itself can never hang on an
# unexpected graph state.
_MAX_LOOP_TURNS = 25


def _set_strategy(strategy: str) -> None:
    """Forces agent/settings.py's DISTILLATION_STRATEGY/
    CLARIFICATION_STRATEGY for the whole harness run, both are read fresh
    from the module on every call (see agent/questions.py::clarifying_question,
    agent/description.py::extract_and_summarize), so a plain attribute
    assignment here takes effect immediately, the same mechanism
    tests/agent/conftest.py's _no_real_llm_calls_by_default fixture already
    relies on. Normally these two pick themselves from whether
    cfg.llm.provider is set: the harness needs an explicit --strategy
    choice instead, independent of what config.yaml happens to have."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown --strategy {strategy!r}; expected {'|'.join(STRATEGIES)}")
    settings.DISTILLATION_STRATEGY = cast(settings.DistillationStrategy, strategy)
    settings.CLARIFICATION_STRATEGY = "llm_question" if strategy == "llm_summarize" else "templated"


# Scalar cfg.agent fields --thresholds may set.
_SCALAR_THRESHOLDS = (
    "max_clarification_turns",
    "question_cost",
)
# Prefixed per-head keys for Chow's cost rule (the agent's only gate): `cost_factor.<head>` sets
# cfg.agent.question_cost_factors[head], `temperature.<head>` the temperature of
# the served classifier's head (cfg.agent.calibration_temperatures["*"][head]).
_COST_FACTOR = "cost_factor."
_TEMPERATURE = "temperature."


def parse_thresholds(spec: str) -> dict[str, float]:
    """`question_cost=0.5,cost_factor.queue=0.5` -> {"question_cost": 0.5, ...}."""
    out: dict[str, float] = {}
    for item in (part.strip() for part in spec.split(",")):
        if not item:
            continue
        key, sep, value = item.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"expected key=value, got {item!r}")
        out[key.strip()] = float(value)
    return out


@contextmanager
def _thresholds_applied(overrides: dict[str, float]) -> Iterator[None]:
    """Apply --thresholds to cfg.agent for one harness run and restore it after.
    agent/graph.py's routers, agent/nodes.py's classification gate and
    agent/uncertainty.py all read cfg.agent per call, so this is the whole
    mechanism: no module-level constants to patch."""
    agent_cfg = cfg.agent
    heads = set(CORPUS_HEAD_MAP)
    unknown = {
        key for key in overrides
        if key not in _SCALAR_THRESHOLDS
        and not (key.startswith((_COST_FACTOR, _TEMPERATURE)) and key.partition(".")[2] in heads)
    }
    if unknown:
        raise ValueError(
            f"unknown --thresholds key(s) {sorted(unknown)}; expected one of {_SCALAR_THRESHOLDS}, "
            f"or {_COST_FACTOR}<head> / {_TEMPERATURE}<head> with a head in {sorted(heads)}"
        )
    if overrides.get("question_cost", 1.0) <= 0:
        raise ValueError("question_cost must be above 0: Chow's cost rule is the agent's only gate")
    saved = dataclasses.replace(
        agent_cfg,
        question_cost_factors=dict(agent_cfg.question_cost_factors),
        calibration_temperatures={k: dict(v) for k, v in agent_cfg.calibration_temperatures.items()},
    )
    try:
        if any(key.startswith(_TEMPERATURE) for key in overrides):
            # A run's temperatures belong to the classifier it serves: they replace
            # the configured table, so no other classifier's entry can shadow them.
            agent_cfg.calibration_temperatures = {"*": {}}
        for key, value in overrides.items():
            if key == "max_clarification_turns":
                agent_cfg.max_clarification_turns = int(value)
            elif key.startswith(_COST_FACTOR):
                agent_cfg.question_cost_factors[key.removeprefix(_COST_FACTOR)] = value
            elif key.startswith(_TEMPERATURE):
                agent_cfg.calibration_temperatures.setdefault("*", {})[key.removeprefix(_TEMPERATURE)] = value
            else:
                setattr(agent_cfg, key, value)
        yield
    finally:
        for f in dataclasses.fields(saved):
            setattr(agent_cfg, f.name, getattr(saved, f.name))


async def _run_scenario(
    graph,
    scenario: AgentScenario,
    variant: InstructionVariant,
    strategy: str,
    dump_transcripts: bool,
    answers: str = DEFAULT_ANSWERS,
    answer_style: str = DEFAULT_ANSWER_STYLE,
    answer_language: str = SCENARIO_LANGUAGE,
) -> ScenarioResult:
    # Per-scenario LLM call/failure count via lib/llm_client.py's ContextVar (the
    # same counter agent/chat.py's turn TimingEvent reads) - the graph's node tasks
    # inherit this context, so every real LLM call in this scenario lands here.
    llm_stats = LLMCallStats()
    token = current_llm_calls.set(llm_stats)
    # Same mechanism for System One calls (lib/system_one_client.py).
    system_one_stats = SystemOneCallStats()
    system_one_token = current_system_one_calls.set(system_one_stats)
    try:
        return await _drive_scenario(
            graph,
            scenario,
            variant,
            strategy,
            dump_transcripts,
            llm_stats,
            system_one_stats,
            answers,
            answer_style,
            answer_language,
        )
    finally:
        current_llm_calls.reset(token)
        current_system_one_calls.reset(system_one_token)


async def _drive_scenario(
    graph,
    scenario: AgentScenario,
    variant: InstructionVariant,
    strategy: str,
    dump_transcripts: bool,
    llm_stats: LLMCallStats,
    system_one_stats: SystemOneCallStats,
    answers: str = DEFAULT_ANSWERS,
    answer_style: str = DEFAULT_ANSWER_STYLE,
    answer_language: str = SCENARIO_LANGUAGE,
) -> ScenarioResult:
    thread_id = f"{scenario.scenario_id}::{variant.value}::{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    user = SimulatedUser(scenario, variant, answers, answer_style, answer_language)

    turn_latencies: list[float] = []
    transcript: Optional[list[dict]] = [] if dump_transcripts else None

    turn_index = 0
    message = user.message_for_turn(0)
    result: dict[str, Any] = {}

    for _ in range(_MAX_LOOP_TURNS):
        turn = ConversationTurn(
            timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message
        )
        start = time.perf_counter()
        result = await graph.ainvoke({"chat_log": [turn], "session_id": thread_id}, config)
        turn_latencies.append(time.perf_counter() - start)
        if transcript is not None:
            transcript.append({"speaker": "user", "message": message})
            if result.get("agent_message"):
                transcript.append({"speaker": "bot", "message": result["agent_message"]})

        state = await graph.aget_state(config)

        if state.next == ("self_help_review",):
            # Always decline - a scenario that resolved without a ticket
            # would otherwise never exercise draft/human_review/dispatch,
            # and KPI 1-3 are all scored on the dispatched ticket. The offer
            # itself is still recorded (self_help_offered, below).
            await graph.aupdate_state(config, {"self_help_resolved": False})
            start = time.perf_counter()
            result = await graph.ainvoke(None, config)
            turn_latencies.append(time.perf_counter() - start)
            state = await graph.aget_state(config)

        if state.next == ("human_review",):
            await graph.aupdate_state(config, {"user_approved": True, "user_feedback": None})
            start = time.perf_counter()
            result = await graph.ainvoke(None, config)
            turn_latencies.append(time.perf_counter() - start)
            state = await graph.aget_state(config)

        if state.next == ("manual_review",):
            # The agent gave up and shows what it has. The scripted customer
            # submits it, as it approves every draft: the ticket is created
            # through dispatch_node and recorded as "dispatched_manual".
            if transcript is not None and result.get("agent_message"):
                transcript.append({"speaker": "bot", "message": result["agent_message"]})
            await graph.aupdate_state(config, {"user_approved": True, "user_feedback": None})
            start = time.perf_counter()
            result = await graph.ainvoke(None, config)
            turn_latencies.append(time.perf_counter() - start)
            state = await graph.aget_state(config)

        if state.next == ():
            if (
                result.get("dispatched")
                or result.get("escalated")
                or result.get("self_help_resolved") is True
            ):
                break
            pending = state.values.get("pending_heads") or []
            if pending:
                # Closed questions are out: answer them.
                message = user.reply_to_questions(
                    pending, state.values.get("question_options") or {}
                )
                continue
            # The graph ended this invoke waiting for the NEXT real user
            # turn (the description was too short) -- release the next
            # held-back chunk and continue.
            turn_index += 1
            message = user.message_for_turn(turn_index)
            continue

        # Paused on something this driver doesn't know how to resume from --
        # stop rather than loop forever; recorded as "incomplete" below.
        break

    final_state = await graph.aget_state(config)
    values = final_state.values

    terminal_state, escalation_reason = _outcome(values)
    # The label the ticket carries: the customer's choice where there is one.
    labels = final_labels(values)
    heads = kpi_heads(scenario.corpus)
    predicted = {head: labels.get(head) for head in heads}
    correct = {
        head: (predicted[head] == scenario.gold.get(head)) if predicted[head] is not None else None
        for head in heads
    }

    return ScenarioResult(
        scenario_id=scenario.scenario_id,
        corpus=scenario.corpus,
        language=scenario.language,
        queue_gold=kpi_group_label(scenario.corpus, scenario.gold),
        instruction_variant=variant.value,
        input_strategy=strategy,
        terminal_state=terminal_state,
        escalation_reason=escalation_reason,
        turns_used=int(values.get("turn_count", turn_index + 1)),
        predicted=predicted,
        gold=dict(scenario.gold),
        correct=correct,
        turn_latencies_s=turn_latencies,
        total_latency_s=sum(turn_latencies),
        llm_calls=llm_stats.calls,
        llm_failures=llm_stats.failures,
        self_help_offered=bool(values.get("self_help_offered")),
        answering_corpus=values.get("corpus"),
        answering_arch=values.get("model_arch"),
        answering_model_family=values.get("model_family"),
        dispatch_error=values.get("dispatch_error"),
        system_one_calls=system_one_stats.calls,
        system_one_failures=system_one_stats.failures,
        asked_heads=list(values.get("asked_heads") or []),
        confirmed_heads=sorted(values.get("confirmed_labels") or {}),
        transcript=transcript,
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


async def run(
    scenarios: list[AgentScenario],
    strategy: str,
    out_dir: Path,
    dump_transcripts: bool = False,
    thresholds: Optional[dict[str, float]] = None,
    answers: str = DEFAULT_ANSWERS,
    answer_style: str = DEFAULT_ANSWER_STYLE,
    answer_language: str = SCENARIO_LANGUAGE,
    variants: Optional[list[InstructionVariant]] = None,
) -> list[ScenarioResult]:
    """Drives every scenario x InstructionVariant combination (or only
    `variants`, when given) through a
    fresh compiled graph. Redirects agent/feedback_log.py's and
    agent/timing_log.py's default log paths to `out_dir/logs/` for the
    duration of this call: every real graph node this harness runs
    (classification_node/dispatch_node/escalation_node/...) calls
    append_feedback_event/append_timing_event exactly as it would in
    production, and without this redirect those calls land in the SAME
    data/feedback_events.jsonl / data/timing_events.jsonl that tests were
    already kept out of as pollution, and a harness run is no less
    synthetic than a test run. Restored in `finally` so a second call in the
    same process (or an import of agent.feedback_log elsewhere) isn't left
    pointed at a stale harness-run directory. `thresholds` overrides cfg.agent
    for this call only (see _thresholds_applied)."""
    _set_strategy(strategy)

    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    prev_feedback_path, prev_timing_path = feedback_log._LOG_PATH, timing_log._LOG_PATH
    prev_system_one_path = system_one_log._LOG_PATH
    feedback_log._LOG_PATH = log_dir / f"feedback_events_{strategy}.jsonl"
    timing_log._LOG_PATH = log_dir / f"timing_events_{strategy}.jsonl"
    # Written only when config.yaml's system_one.mode is "observe" - same
    # redirect, same reason: a harness run's answers are no less synthetic.
    system_one_log._LOG_PATH = log_dir / f"system_one_events_{strategy}.jsonl"

    try:
        from langgraph.checkpoint.memory import MemorySaver

        from agent.checkpointer import state_serde

        graph = build_graph().compile(
            checkpointer=MemorySaver(serde=state_serde()),
            interrupt_before=INTERRUPT_BEFORE,
        )

        results: list[ScenarioResult] = []
        # One line per finished conversation, written as it finishes: a run of
        # several hours that dies late otherwise leaves nothing behind (the
        # CSVs are only written once every conversation has run).
        partial_path = log_dir / f"partial_results_{strategy}.jsonl"
        partial_path.write_text("", encoding="utf-8")
        with _thresholds_applied(thresholds or {}):
            for scenario in scenarios:
                for variant in variants or InstructionVariant:
                    try:
                        result = await _run_scenario(
                            graph,
                            scenario,
                            variant,
                            strategy,
                            dump_transcripts,
                            answers,
                            answer_style,
                            answer_language,
                        )
                    except Exception as exc:  # noqa: BLE001 -- one conversation must not end the run
                        _logger.exception(
                            "conversation %s/%s raised; recorded as incomplete",
                            scenario.scenario_id,
                            variant.value,
                        )
                        result = _failed_result(scenario, variant, strategy, exc)
                    results.append(result)
                    with partial_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(dataclasses.asdict(result)) + "\n")
        return results
    finally:
        feedback_log._LOG_PATH = prev_feedback_path
        timing_log._LOG_PATH = prev_timing_path
        system_one_log._LOG_PATH = prev_system_one_path


def load_scenarios(path: Path) -> list[AgentScenario]:
    """Read a scenarios JSON-lines file (scripts/build_eval_data.py scenarios) into AgentScenario
    objects, skipping blank lines."""
    scenarios = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                scenarios.append(AgentScenario.model_validate_json(line))
    return scenarios


def build_parser() -> argparse.ArgumentParser:
    """CLI: --scenarios, --strategy (raw_append | llm_summarize), --out, --dump-transcripts,
    --thresholds, --no-mlflow, --repeat-index (suffixes the outputs of a repeated run),
    --classifier-run-id (logged), and the simulated customer's --answers, --answer-style,
    --answer-language and --variants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT_DIR)
    parser.add_argument(
        "--dump-transcripts",
        action="store_true",
        help="Also write one JSONL file with the full turn-by-turn transcript per scenario "
        "(replaces the former scripts/record_transcript.py, which drove the graph incorrectly).",
    )
    parser.add_argument(
        "--thresholds",
        type=parse_thresholds,
        default={},
        help="Override config.yaml's agent: cost-rule gate for this run, e.g. "
        "'question_cost=0.5,cost_factor.queue=0.5,temperature.type=1.4'; keys are "
        f"{', '.join(_SCALAR_THRESHOLDS)}, {_COST_FACTOR}<head> or {_TEMPERATURE}<head>. Output files are suffixed per setting, so a "
        "completion-vs-precision sweep is one invocation per setting.",
    )
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Skip MLflow logging; write CSVs only."
    )
    parser.add_argument(
        "--answers",
        choices=KPI_LEVELS,
        default=DEFAULT_ANSWERS,
        help="What the scripted customer knows when asked a closed question: every target, "
        "priority and type but not the queue, or nothing (src/evaluation/agent_simulated_user.py).",
    )
    parser.add_argument(
        "--answer-style",
        choices=ANSWER_STYLES,
        default=DEFAULT_ANSWER_STYLE,
        help="How a known answer is worded: the option's own text, or a sentence that "
        "describes it without naming it (which only a model-backed reader can place).",
    )
    parser.add_argument(
        "--answer-language",
        choices=(SCENARIO_LANGUAGE, *ANSWER_LANGUAGES),
        default=SCENARIO_LANGUAGE,
        help="Language of the scripted customer's replies: the ticket's own language "
        "(default since 2026-10-17), or one fixed language; 'en' reproduces the earlier, "
        "English-only runs.",
    )
    parser.add_argument(
        "--variants",
        type=lambda s: [InstructionVariant(v) for v in s.split(",")],
        default=None,
        help="Comma-separated release variants to run (e.g. 'complete'); default: all. "
        "A restricted run is suffixed in its output files and logged.",
    )
    parser.add_argument(
        "--repeat-index",
        type=int,
        default=None,
        help="Index of a repeated run of the same set-up (0, 1, 2, ...). Suffixes the "
        "output files and is logged, so repeats do not overwrite each other.",
    )
    parser.add_argument(
        "--classifier-run-id",
        default="",
        help="MLflow run id of the model the classifier service serves, logged as "
        "classifier__run_id. The service reports only arch, corpus and family, which do not "
        "tell two promotions of one design apart.",
    )
    return parser


async def _main_async(args: argparse.Namespace) -> None:
    scenarios = load_scenarios(args.scenarios)
    if not scenarios:
        raise ValueError(f"No scenarios loaded from {args.scenarios}")

    results = await run(
        scenarios,
        args.strategy,
        args.out,
        dump_transcripts=args.dump_transcripts,
        thresholds=args.thresholds,
        answers=args.answers,
        answer_style=args.answer_style,
        answer_language=args.answer_language,
        variants=args.variants,
    )
    summary_rows = compute_summary(results)

    label = _output_label(
        args.strategy, args.thresholds, args.answers, args.answer_style, args.answer_language,
        args.variants, args.repeat_index,
    )
    written = write_outputs(results, summary_rows, args.out, label, args.dump_transcripts)
    if not args.no_mlflow:
        with _thresholds_applied(args.thresholds):  # log the effective gate settings
            _log_to_mlflow(
                summary_rows,
                args.strategy,
                args.thresholds,
                {
                    **_run_identity(results, args.strategy),
                    "classifier__run_id": args.classifier_run_id or "unrecorded",
                    "customer__answers": args.answers,
                    "customer__answer_style": args.answer_style,
                    "customer__answer_language": args.answer_language,
                    "run__variants": ",".join(v.value for v in args.variants or InstructionVariant),
                    "run__repeat_index": (
                        "" if args.repeat_index is None else str(args.repeat_index)
                    ),
                    "run_label": label,
                },
            )

    overall = next(
        (
            r
            for r in summary_rows
            if r["group_dim"] == "all" and r["instruction_variant"] == InstructionVariant.COMPLETE.value
        ),
        None,
    )
    print(f"Ran {len(results)} scenario x variant combinations for strategy={args.strategy!r}")
    raised = sum(1 for r in results if (r.dispatch_error or "").startswith("harness:"))
    if raised:
        print(f"  {raised} conversation(s) raised and are recorded as incomplete (see the log)")
    if overall:
        print(
            f"  complete variant: completion_rate={overall['kpi_completion_rate']}, n={overall['n_scenarios']}"
        )
    for path in written:
        print(f"Wrote {path}")


def main() -> None:
    """CLI entry: parse the arguments and run the harness."""
    args = build_parser().parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
