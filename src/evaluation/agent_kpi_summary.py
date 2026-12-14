"""
src/evaluation/agent_kpi_summary.py
─────────────────────────────────────
The results side of the KPI harness (src/evaluation/agent_kpi.py): one
ScenarioResult per conversation, KPI 1-3 aggregated per instruction variant,
language and routing group, and the writers of the per-scenario CSV, the
summary CSV, the transcripts file and the MLflow run.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from src.config.app import cfg
from src.evaluation.agent_simulated_user import DEFAULT_ANSWER_STYLE, DEFAULT_ANSWERS, SCENARIO_LANGUAGE
from src.evaluation.agent_thresholds import macro_precision
from src.evaluation.stats_utils import percentile
from src.schema.agent_eval import KPI_HEADS as _KPI_HEADS
from src.schema.agent_eval import (
    AgentScenario,
    InstructionVariant,
    kpi_group_head,
    kpi_group_heads,
    kpi_group_label,
    kpi_heads,
)
from src.schema.mlflow_naming import AGENT_EVAL_EXPERIMENT, LANG_ALL, kpi_metric_key
from src.tracking.mlflow_db import build_pg_uri

# The bug-report corpus's (product, component) pair: the per-scenario file also
# says whether both were right.
_PAIR_HEADS = kpi_group_heads("linux_bugs")


def _heads_of(results: Sequence[ScenarioResult]) -> tuple[str, ...]:
    """The KPI targets of the corpora in `results` (kpi_heads, first corpus first);
    multi_lang's when there are none, so an empty file keeps its columns."""
    heads: dict[str, None] = {}
    for corpus in dict.fromkeys(r.corpus for r in results):
        heads.update(dict.fromkeys(kpi_heads(corpus)))
    return tuple(heads) or _KPI_HEADS


def _run_label(strategy: str, thresholds: dict[str, float]) -> str:
    """Output-file/MLflow-run label: distinct per threshold setting, so a sweep's
    runs don't overwrite each other's CSVs."""
    if not thresholds:
        return strategy
    return strategy + "__" + "_".join(f"{k}-{v:g}" for k, v in sorted(thresholds.items()))


def _output_label(
    strategy: str,
    thresholds: dict[str, float],
    answers: str,
    answer_style: str,
    answer_language: str,
    variants: Optional[Sequence[InstructionVariant]],
    repeat_index: Optional[int],
) -> str:
    """_run_label with a suffix per setting the command line changed: a customer other than
    the default one is a different experiment, whose files and MLflow run must not replace
    the default run's; a restricted variant set and a repeat index are suffixed too."""
    label = _run_label(strategy, thresholds)
    if (answers, answer_style) != (DEFAULT_ANSWERS, DEFAULT_ANSWER_STYLE):
        label += f"__answers-{answers}-{answer_style}"
    if answer_language != SCENARIO_LANGUAGE:
        label += f"__lang-{answer_language}"
    if variants:
        label += "__variants-" + "-".join(v.value for v in variants)
    if repeat_index is not None:
        label += f"__rep{repeat_index}"
    return label


# ---------------------------------------------------------------------------
# Per-scenario result
# ---------------------------------------------------------------------------


@dataclass
class ScenarioResult:
    """One scenario's outcome in the KPI harness, one row of the results file. `predicted`, `gold`
    and `correct` are keyed by head; answering_corpus, answering_arch and answering_model_family
    name the model that classified; latencies are in seconds. The field comments give the
    vocabularies."""
    scenario_id: str
    corpus: str
    language: str
    queue_gold: str  # kpi_group_label of the gold: the queue; on linux_bugs the pair "product > component"
    instruction_variant: str
    input_strategy: str
    # "dispatched" (the agent completed the ticket) | "dispatched_manual" (the
    # agent failed and the customer submitted what it had) | "escalated" (the
    # agent failed and no ticket was created) | "resolved_without_ticket" |
    # "incomplete". Only "dispatched" counts towards KPI 1.
    terminal_state: str
    escalation_reason: Optional[str]  # "turn_cap" | "classification_error" | "other" | None
    turns_used: int
    predicted: dict[str, Optional[str]]
    gold: dict[str, str]
    correct: dict[str, Optional[bool]]  # None where no prediction exists for that head
    turn_latencies_s: list[float]
    total_latency_s: float
    llm_calls: int
    llm_failures: int
    self_help_offered: bool
    answering_corpus: Optional[str]
    answering_arch: Optional[str]
    answering_model_family: Optional[str]
    dispatch_error: Optional[str]
    # Both 0 unless config.yaml's system_one.mode is "observe" (agent/system_one.py).
    system_one_calls: int = 0
    system_one_failures: int = 0
    # Closed questions (agent/questions.py::closed_questions): targets asked
    # about, and the ones the customer's reply settled. `predicted` holds
    # the label the ticket carries, i.e. the customer's choice for those.
    asked_heads: list[str] = dataclasses.field(default_factory=list)
    confirmed_heads: list[str] = dataclasses.field(default_factory=list)
    transcript: Optional[list[dict]] = None  # only populated with --dump-transcripts


def _failed_result(
    scenario: AgentScenario, variant: InstructionVariant, strategy: str, exc: Exception
) -> ScenarioResult:
    """The result recorded for a conversation that raised out of the graph: not
    completed ("incomplete"), no prediction, and the exception in
    dispatch_error's place prefixed with "harness:" so it cannot be mistaken for
    a dispatch failure the agent itself reported."""
    return ScenarioResult(
        scenario_id=scenario.scenario_id,
        corpus=scenario.corpus,
        language=scenario.language,
        queue_gold=kpi_group_label(scenario.corpus, scenario.gold),
        instruction_variant=variant.value,
        input_strategy=strategy,
        terminal_state="incomplete",
        escalation_reason=None,
        turns_used=0,
        predicted={head: None for head in kpi_heads(scenario.corpus)},
        gold=dict(scenario.gold),
        correct={head: None for head in kpi_heads(scenario.corpus)},
        turn_latencies_s=[],
        total_latency_s=0.0,
        llm_calls=0,
        llm_failures=0,
        self_help_offered=False,
        answering_corpus=None,
        answering_arch=None,
        answering_model_family=None,
        dispatch_error=f"harness: {type(exc).__name__}: {exc}"[:300],
    )


def _outcome(values: dict[str, Any]) -> tuple[str, Optional[str]]:
    """(terminal_state, escalation_reason) of a finished conversation from the graph's final
    state values (the vocabularies of ScenarioResult)."""
    if values.get("escalated"):
        confirmed = values.get("confirmed_labels") or {}
        if values.get("classification_error"):
            escalation_reason = "classification_error"
        elif [h for h in values.get("low_confidence_heads") or [] if h not in confirmed]:
            escalation_reason = "targets_not_settled"
        elif values.get("turn_count", 0) >= cfg.agent.max_clarification_turns:
            escalation_reason = "turn_cap"
        else:
            escalation_reason = "other"
        return ("dispatched_manual" if values.get("dispatched") else "escalated"), escalation_reason
    if values.get("dispatched"):
        return "dispatched", None
    if values.get("self_help_resolved") is True:
        return "resolved_without_ticket", None
    return "incomplete", None


# ---------------------------------------------------------------------------
# KPI aggregation
# ---------------------------------------------------------------------------


def _macro_precision(
    rows: list[ScenarioResult], head: str, every_class: bool = False
) -> Optional[float]:
    """Macro-average per-class precision for one head over `rows`: for every
    class the harness predicted at least once, precision = TP/(TP+FP);
    macro-precision is the unweighted mean across those classes. None if no
    row in `rows` produced a prediction for `head` at all (e.g. every
    scenario escalated before classification ever ran).

    every_class=True averages instead over every class among the gold labels
    and predictions of the rows that carry a prediction, a class never
    predicted counting as 0: the classifiers' macro precision (Section 5.6,
    agent_thresholds.macro_precision, which it calls). The default keeps the
    meaning of the kpi_precision_macro metric already logged per run."""
    if every_class:
        pairs = [(label, r.gold.get(head)) for r in rows if (label := r.predicted.get(head)) is not None]
        if not pairs:
            return None
        return macro_precision(pairs, {p for p, _ in pairs} | {g for _, g in pairs if g is not None})
    tp: dict[str, int] = {}
    fp: dict[str, int] = {}
    classes: set[str] = set()
    for r in rows:
        pred = r.predicted.get(head)
        if pred is None:
            continue
        classes.add(pred)
        gold = r.gold.get(head)
        if pred == gold:
            tp[pred] = tp.get(pred, 0) + 1
        else:
            fp[pred] = fp.get(pred, 0) + 1

    precisions = [tp.get(c, 0) / (tp.get(c, 0) + fp.get(c, 0)) for c in classes]
    return sum(precisions) / len(precisions) if precisions else None


def _accuracy(rows: list[ScenarioResult], head: str) -> Optional[float]:
    scored = [r.correct.get(head) for r in rows if r.correct.get(head) is not None]
    return sum(1 for c in scored if c) / len(scored) if scored else None


def _iqr(values: Sequence[float]) -> float:
    q1, _, q3 = statistics.quantiles(values, n=4)
    return q3 - q1


def _group_summary(
    rows: list[ScenarioResult], group_dim: str, group_value: str, variant: str
) -> dict[str, Any]:
    completed = [r for r in rows if r.terminal_state == "dispatched"]
    n_manual = sum(1 for r in rows if r.terminal_state == "dispatched_manual")
    turns = [r.turns_used for r in completed]
    # Every individual ainvoke call across every scenario in this group --
    # the harness's own equivalent of agent/chat.py's HTTP-layer __turn__
    # TimingEvent, since the harness drives the graph directly rather
    # than through the HTTP endpoints.
    all_latencies = [latency for r in rows for latency in r.turn_latencies_s]
    summary: dict[str, Any] = {
        "group_dim": group_dim,
        "group_value": group_value,
        "instruction_variant": variant,
        "n_scenarios": len(rows),
        "n_completed": len(completed),
        "kpi_completion_rate": len(completed) / len(rows) if rows else None,
        # Tickets created at all: completed by the agent, or submitted by the
        # customer after the agent gave up ("dispatched_manual").
        "n_tickets": len(completed) + n_manual,
        "ticket_rate": (len(completed) + n_manual) / len(rows) if rows else None,
        "questions_per_conversation": (
            sum(len(r.asked_heads) for r in rows) / len(rows) if rows else None
        ),
        "kpi_turns_median": statistics.median(turns) if turns else None,
        "kpi_turns_iqr": _iqr(turns) if len(turns) >= 4 else None,
        "turn_latency_p50_s": percentile(all_latencies, 50),
        "turn_latency_p95_s": percentile(all_latencies, 95),
        "llm_calls_total": sum(r.llm_calls for r in rows),
        "llm_failures_total": sum(r.llm_failures for r in rows),
        "system_one_calls_total": sum(r.system_one_calls for r in rows),
        "system_one_failures_total": sum(r.system_one_failures for r in rows),
    }
    for head in _heads_of(rows):
        summary[f"kpi_precision_macro__{head}"] = _macro_precision(completed, head)
        summary[f"kpi_accuracy__{head}"] = _accuracy(completed, head)
    return summary


def compute_summary(results: list[ScenarioResult]) -> list[dict[str, Any]]:
    """One row per (instruction_variant, group_dim, group_value): group_dim
    is "all" (one rollup row per variant), "language", or the corpus's
    kpi_group_head ("queue"; "pair", product > component, on linux_bugs), per the
    proposal's "aggregated by label, language, instruction variant, and
    input strategy" requirement (input_strategy is constant across one
    harness invocation, so it is not itself a grouping dimension here, see
    agent_kpi's module docstring)."""
    rows: list[dict[str, Any]] = []
    variants = sorted({r.instruction_variant for r in results})
    for variant in variants:
        variant_rows = [r for r in results if r.instruction_variant == variant]
        rows.append(_group_summary(variant_rows, "all", "all", variant))
        for lang in sorted({r.language for r in variant_rows}):
            rows.append(
                _group_summary(
                    [r for r in variant_rows if r.language == lang], "language", lang, variant
                )
            )
        groups = {(kpi_group_head(r.corpus), r.queue_gold) for r in variant_rows}
        for dim, value in sorted(groups):
            rows.append(
                _group_summary(
                    [
                        r
                        for r in variant_rows
                        if (kpi_group_head(r.corpus), r.queue_gold) == (dim, value)
                    ],
                    dim,
                    value,
                    variant,
                )
            )
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _pair_correct(r: ScenarioResult) -> Optional[bool]:
    """Both of the (product, component) pair right; None when either has no prediction."""
    scored = [r.correct.get(head) for head in _PAIR_HEADS]
    return None if None in scored else all(scored)


def _write_per_scenario_csv(results: list[ScenarioResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    heads = _heads_of(results)
    with_pair = set(_PAIR_HEADS) <= set(heads)
    fieldnames = [
        "scenario_id",
        "corpus",
        "language",
        "queue_gold",
        "instruction_variant",
        "input_strategy",
        "terminal_state",
        "escalation_reason",
        "turns_used",
        *(f"predicted_{head}" for head in heads),
        *(f"correct_{head}" for head in heads),
        *(["correct_pair"] if with_pair else []),
        "total_latency_s",
        "llm_calls",
        "llm_failures",
        "self_help_offered",
        "answering_corpus",
        "answering_arch",
        "answering_model_family",
        "dispatch_error",
        "system_one_calls",
        "system_one_failures",
        "asked_heads",
        "confirmed_heads",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "scenario_id": r.scenario_id,
                    "corpus": r.corpus,
                    "language": r.language,
                    "queue_gold": r.queue_gold,
                    "instruction_variant": r.instruction_variant,
                    "input_strategy": r.input_strategy,
                    "terminal_state": r.terminal_state,
                    "escalation_reason": r.escalation_reason,
                    "turns_used": r.turns_used,
                    **{f"predicted_{head}": r.predicted.get(head) for head in heads},
                    **{f"correct_{head}": r.correct.get(head) for head in heads},
                    **({"correct_pair": _pair_correct(r)} if with_pair else {}),
                    "total_latency_s": r.total_latency_s,
                    "llm_calls": r.llm_calls,
                    "llm_failures": r.llm_failures,
                    "self_help_offered": r.self_help_offered,
                    "answering_corpus": r.answering_corpus,
                    "answering_arch": r.answering_arch,
                    "answering_model_family": r.answering_model_family,
                    "dispatch_error": r.dispatch_error,
                    "system_one_calls": r.system_one_calls,
                    "system_one_failures": r.system_one_failures,
                    "asked_heads": " ".join(r.asked_heads),
                    "confirmed_heads": " ".join(r.confirmed_heads),
                }
            )


def _write_summary_csv(summary_rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not summary_rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(summary_rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def _write_transcripts(results: list[ScenarioResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            if r.transcript is None:
                continue
            f.write(
                json.dumps(
                    {
                        "scenario_id": r.scenario_id,
                        "instruction_variant": r.instruction_variant,
                        "input_strategy": r.input_strategy,
                        "turns": r.transcript,
                    }
                )
                + "\n"
            )


def write_outputs(
    results: list[ScenarioResult],
    summary_rows: list[dict[str, Any]],
    out_dir: Path,
    label: str,
    transcripts: bool = False,
) -> tuple[Path, Path]:
    """Write scenarios_<label>.csv, summary_<label>.csv and, with `transcripts`,
    transcripts_<label>.jsonl under `out_dir`; returns the two CSV paths."""
    scenarios_path, summary_path = out_dir / f"scenarios_{label}.csv", out_dir / f"summary_{label}.csv"
    _write_per_scenario_csv(results, scenarios_path)
    _write_summary_csv(summary_rows, summary_path)
    if transcripts:
        _write_transcripts(results, out_dir / f"transcripts_{label}.jsonl")
    return scenarios_path, summary_path


def _run_identity(results: list[ScenarioResult], strategy: str) -> dict[str, Any]:
    """What a KPI run measured, as MLflow params: the classifier that answered
    (read off the conversations themselves, so a mock and a promoted model are
    never confused) and, for the LLM-backed strategy, the language model and the
    per-call timeout its fallback rate depends on."""

    def _answered(field: str) -> str:
        values = sorted({getattr(r, field) for r in results} - {None})
        return ",".join(values) if values else "none"

    identity: dict[str, Any] = {
        "classifier__arch": _answered("answering_arch"),
        "classifier__family": _answered("answering_model_family"),
        "classifier__corpus": _answered("answering_corpus"),
        "n_scenarios": len({r.scenario_id for r in results}),
        # Who could read a customer's reply to a closed question in this run
        # (agent/answers.py): the order is in agent__answer_readers, and these
        # two say which of the model-backed readers were switched on.
        "system_one__mode": cfg.system_one.mode,
        "llm__provider": cfg.llm.provider or "none",
    }
    if cfg.system_one.mode != "off":
        identity["system_one__model"] = cfg.system_one.model
    if cfg.llm.provider:
        identity |= {"llm__model": cfg.llm.model, "llm__timeout": cfg.llm.timeout}
        if cfg.llm.reasoning_effort:
            identity["llm__reasoning_effort"] = cfg.llm.reasoning_effort
    return identity


def _log_to_mlflow(
    summary_rows: list[dict[str, Any]],
    strategy: str,
    thresholds: dict[str, float],
    identity: Optional[dict[str, Any]] = None,
) -> None:
    import mlflow  # lazy: mlflow is heavy and only the logging path needs it

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri or build_pg_uri())
    mlflow.set_experiment(AGENT_EVAL_EXPERIMENT)

    variants = sorted({row["instruction_variant"] for row in summary_rows})
    run_label = (identity or {}).get("run_label") or _run_label(strategy, thresholds)
    with mlflow.start_run(run_name=f"agent_kpi_{run_label}"):
        mlflow.log_param("input_strategy", strategy)
        mlflow.log_params(identity or {})
        # the full effective gate settings, so a sweep's runs are comparable
        mlflow.log_params(
            {f"agent__{f.name}": getattr(cfg.agent, f.name) for f in dataclasses.fields(cfg.agent)}
        )
        for variant in variants:
            with mlflow.start_run(run_name=variant, nested=True):
                mlflow.log_param("instruction_variant", variant)
                mlflow.log_param("input_strategy", strategy)
                # Only the "all" rollup rows go to MLflow (one metric per
                # language) -- queue-level breakdown stays CSV-only, see
                # compute_summary's docstring and src/schema/mlflow_naming.py's KPI_METRIC_BASES
                # comment for why.
                for row in summary_rows:
                    if row["instruction_variant"] != variant or row["group_dim"] not in (
                        "all",
                        "language",
                    ):
                        continue
                    lang = LANG_ALL if row["group_dim"] == "all" else row["group_value"]
                    metrics = {}
                    if row["kpi_completion_rate"] is not None:
                        metrics[kpi_metric_key("kpi_completion", "all", lang)] = row[
                            "kpi_completion_rate"
                        ]
                    if row["kpi_turns_median"] is not None:
                        metrics[kpi_metric_key("kpi_turns_median", "all", lang)] = row[
                            "kpi_turns_median"
                        ]
                    if row["kpi_turns_iqr"] is not None:
                        metrics[kpi_metric_key("kpi_turns_iqr", "all", lang)] = row["kpi_turns_iqr"]
                    # the row's own targets (_group_summary's kpi_accuracy__<head> keys)
                    heads = [
                        k.removeprefix("kpi_accuracy__")
                        for k in row
                        if k.startswith("kpi_accuracy__")
                    ]
                    for head in heads:
                        precision = row.get(f"kpi_precision_macro__{head}")
                        if precision is not None:
                            metrics[kpi_metric_key("kpi_precision_macro", head, lang)] = precision
                        accuracy = row.get(f"kpi_accuracy__{head}")
                        if accuracy is not None:
                            metrics[kpi_metric_key("kpi_accuracy", head, lang)] = accuracy
                    if metrics:
                        mlflow.log_metrics(metrics)
