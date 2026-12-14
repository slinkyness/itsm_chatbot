"""
tests/agent/bench_graph_latency.py
──────────────────────────────────────
Per-node and per-turn latency benchmarks for the compiled graph
(the agent MVP roadmap's latency-benchmarking item). Never calls a real LLM
provider (that item's explicit constraint): lib/llm_client.py::FakeLLMClient
stands in for whatever provider the LLM summarisation step wires in, and the existing
fixture-HTTP-backend fakes (tests/agent/conftest.py's
patched_predict_ticket_fixed/patched_knowledge_and_tickets) stand in for the
model-service/ITSM/knowledge HTTP calls, the same pattern the graph tests
already use.

Not a scale-ladder family (tests/conftest.py's scaling_guard/bench_ladder),
there's no natural "N" a conversation turn's latency scales with, so these
are plain fixed-size benchmarks, reported via pytest-benchmark's own
mean/stddev, following tests/README_TESTS.md's bench_*.py naming
convention.

Bridges async graph/node calls into pytest-benchmark's synchronous
benchmark() callable via a fresh asyncio.run() per round: the same pattern
tests/agent/conftest.py used to bridge predict_ticket's HTTP call before its
own async conversion. Test functions here are deliberately plain `def`, not
`async def`, so pytest-asyncio never wraps them in its own event loop (which
would make a nested asyncio.run() raise).
"""

import asyncio
from datetime import datetime, timezone

from langgraph.checkpoint.memory import MemorySaver

import agent.nodes as nodes
import agent.settings as settings
import agent.ticket_nodes as ticket_nodes
from agent.checkpointer import state_serde
from agent.graph import INTERRUPT_BEFORE, build_graph
from lib.llm_client import FakeLLMClient
from src.schema.app import ConversationTurn, HeadPrediction
from tests.agent._shared import CONFIDENT_SCORE, HIGH_CONFIDENCE, LONG_MESSAGE


def _turn(message: str) -> ConversationTurn:
    return ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message
    )


def _enable_llm_backed_strategies(monkeypatch):
    """Exercises the LLM-backed code paths (items 1-3) with a fake client
    standing in for the real provider: the point of this benchmark is to
    measure the agent's own overhead around an LLM call (prompt
    construction, strategy dispatch, response handling), not real provider
    latency, which is unmeasurable here by design (item 6's explicit "no
    real LLM provider" constraint)."""
    monkeypatch.setattr(settings, "DISTILLATION_STRATEGY", "llm_summarize")
    monkeypatch.setattr(settings, "CLARIFICATION_STRATEGY", "llm_question")
    monkeypatch.setattr(settings, "llm_client", FakeLLMClient("A short canned completion."))
    monkeypatch.setattr(nodes.cfg.llm, "provider", "local")


def test_bench_graph_full_turn_to_draft(
    benchmark, patched_predict_ticket_fixed, patched_knowledge_and_tickets, monkeypatch
):
    """Time from a fresh session's first message through to a completed
    draft (self-help declined): the end-to-end figure a production-
    readiness discussion actually needs."""
    _enable_llm_backed_strategies(monkeypatch)
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)

    counter = {"n": 0}

    async def _one_turn():
        counter["n"] += 1
        graph = build_graph().compile(
            checkpointer=MemorySaver(serde=state_serde()),
            interrupt_before=INTERRUPT_BEFORE,
        )
        config = {"configurable": {"thread_id": f"bench-turn-{counter['n']}"}}
        await graph.ainvoke(
            {"chat_log": [_turn(LONG_MESSAGE)], "session_id": config["configurable"]["thread_id"]},
            config,
        )
        # Decline self-help to reach a completed draft, same as a real user
        # who didn't get their answer from it.
        await graph.aupdate_state(config, {"self_help_resolved": False})
        return await graph.ainvoke(None, config)

    result = benchmark(lambda: asyncio.run(_one_turn()))
    assert result["draft_solution"], "sanity check: the benchmarked turn must actually reach a draft"


def test_bench_graph_clarification_node(benchmark, monkeypatch):
    """Isolates clarification_node's own cost (LLM-backed distillation +
    short_description generation), independent of classification/enrichment."""
    _enable_llm_backed_strategies(monkeypatch)
    state = {
        "chat_log": [_turn(LONG_MESSAGE)],
        "problem_description": "",
        "turn_count": 0,
    }

    result = benchmark(lambda: asyncio.run(nodes.clarification_node(dict(state))))
    assert result["fields_complete"] is True, (
        "the benchmarked clarification must complete the fields"
    )


def test_bench_graph_classification_node(benchmark, patched_predict_ticket_fixed):
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    state = {"problem_description": LONG_MESSAGE}

    result = benchmark(lambda: asyncio.run(nodes.classification_node(dict(state))))
    assert result["predictions"], "the benchmarked classification must produce predictions"


def test_bench_graph_enrichment_node(benchmark, patched_knowledge_and_tickets):
    state = {"problem_description": LONG_MESSAGE, "session_id": "bench-enrichment"}

    result = benchmark(lambda: asyncio.run(nodes.enrichment_node(dict(state))))
    assert result["kb_articles"], "the benchmarked enrichment must find articles"


def test_bench_graph_draft_node(benchmark, monkeypatch):
    _enable_llm_backed_strategies(monkeypatch)
    state = {
        "chat_log": [_turn(LONG_MESSAGE)],
        "problem_description": LONG_MESSAGE,
        "predictions": {"type": HeadPrediction(label="network", class_id=1, confidence=CONFIDENT_SCORE)},
        "resolution_snippets": ["Restart the VPN client."],
    }

    result = benchmark(lambda: asyncio.run(ticket_nodes.draft_node(dict(state))))
    assert result["draft_solution"], "the benchmarked draft must produce a solution"
