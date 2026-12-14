"""
tests/agent/test_self_help.py
────────────────────────────────
Graph-level tests for the self-help offer: offered when KB results are non-empty, skipped when empty or
already offered once, yes-path ends the session without dispatching, no-path
proceeds to the normal draft/human_review flow.
"""

from datetime import datetime, timezone

import agent.feedback_log as feedback_log
import agent.nodes as nodes
from src.schema.app import ConversationTurn
from tests.agent._shared import HIGH_CONFIDENCE, LONG_MESSAGE, _FakeTool
from tests.conftest import checked


def _turn(message: str) -> ConversationTurn:
    return ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message
    )


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


async def test_self_help_offered_when_results_non_empty(
    compiled_graph, patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    config = _config("self-help-offered")

    result = await compiled_graph.ainvoke(
        {"chat_log": [_turn(LONG_MESSAGE)], "session_id": "sess-1"}, config
    )
    state = await compiled_graph.aget_state(config)

    with checked(violations, "non_empty_kb_results_pause_at_self_help"):
        if not (state.next == ("self_help_review",)):
            violations.append("non_empty_kb_results_pause_at_self_help: non-empty KB results must pause at self_help_review before reaching human_review")
    with checked(violations, "self_help_offered_set_when_kb_results"):
        if not (result["self_help_offered"] is True):
            violations.append("self_help_offered_set_when_kb_results: self_help_offered must be set when KB results are non-empty")
    with checked(violations, "self_help_offer_prompt_present_agent"):
        if not ("Did any of these resolve your issue" in result["agent_message"]):
            violations.append("self_help_offer_prompt_present_agent: the self-help offer prompt must be present in agent_message")

    if violations:
        raise AssertionError(
            f"Validation def self_help_offered_when_results_non_empty failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_self_help_skipped_when_no_results(compiled_graph, patched_predict_ticket_fixed, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(nodes, "query_itsm_knowledge_base", _FakeTool(lambda p: []))
    monkeypatch.setattr(nodes, "query_external_rag", _FakeTool(lambda p: []))

    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    config = _config("self-help-empty")

    result = await compiled_graph.ainvoke(
        {"chat_log": [_turn(LONG_MESSAGE)], "session_id": "sess-2"}, config
    )
    state = await compiled_graph.aget_state(config)

    with checked(violations, "empty_kb_results_skip_self_help_entirely"):
        if not (state.next == ("human_review",)):
            violations.append("empty_kb_results_skip_self_help_entirely: empty KB results must skip self-help entirely and proceed straight to human_review")
    with checked(violations, "self_help_offered_not_set_when_kb"):
        if not (result.get("self_help_offered", False) is False):
            violations.append("self_help_offered_not_set_when_kb: self_help_offered must not be set when KB results are empty")

    if violations:
        raise AssertionError(
            f"Validation def self_help_skipped_when_no_results failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_self_help_yes_resolves_without_dispatch(
    compiled_graph, patched_predict_ticket_fixed, patched_knowledge_and_tickets, monkeypatch
):
    violations: list[str] = []
    logged = []
    async def _spy_append(event):
        logged.append(event)

    monkeypatch.setattr(feedback_log, "append_feedback_event", _spy_append)

    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    config = _config("self-help-yes")

    await compiled_graph.ainvoke({"chat_log": [_turn(LONG_MESSAGE)], "session_id": "sess-3"}, config)
    with checked(violations, "graph_pause_at_self_help_review_before"):
        if not ((await compiled_graph.aget_state(config)).next == ("self_help_review",)):
            violations.append("graph_pause_at_self_help_review_before: graph must pause at self_help_review before the yes/no answer is supplied")

    await compiled_graph.aupdate_state(config, {"self_help_resolved": True})
    result = await compiled_graph.ainvoke(None, config)

    with checked(violations, "session_end_not_proceed_draft"):
        if not ((await compiled_graph.aget_state(config)).next == ()):
            violations.append("session_end_not_proceed_draft: the session must end, not proceed to draft")
    with checked(violations, "self_help_yes_not_dispatch_incident"):
        if not (result.get("dispatched", False) is False):
            violations.append("self_help_yes_not_dispatch_incident: a self-help yes must not dispatch an incident")
    with checked(violations, "self_help_yes_log_self_help_resolved"):
        if not (any(e.event_type == "self_help_resolved" for e in logged)):
            violations.append("self_help_yes_log_self_help_resolved: a self-help yes must log a self_help_resolved FeedbackEvent")

    if violations:
        raise AssertionError(
            f"Validation def self_help_yes_resolves_without_dispatch failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_self_help_no_proceeds_to_draft_and_is_not_offered_again(
    compiled_graph, patched_predict_ticket_fixed, patched_knowledge_and_tickets, monkeypatch
):
    violations: list[str] = []
    logged = []
    async def _spy_append(event):
        logged.append(event)

    monkeypatch.setattr(feedback_log, "append_feedback_event", _spy_append)

    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    config = _config("self-help-no")

    await compiled_graph.ainvoke({"chat_log": [_turn(LONG_MESSAGE)], "session_id": "sess-4"}, config)
    with checked(violations, "graph_pause_at_self_help_review_before"):
        if not ((await compiled_graph.aget_state(config)).next == ("self_help_review",)):
            violations.append("graph_pause_at_self_help_review_before: graph must pause at self_help_review before the yes/no answer is supplied")

    await compiled_graph.aupdate_state(config, {"self_help_resolved": False})
    result = await compiled_graph.ainvoke(None, config)

    with checked(violations, "declining_self_help_proceed_normal_draft"):
        if not ((await compiled_graph.aget_state(config)).next == ("human_review",)):
            violations.append("declining_self_help_proceed_normal_draft: declining self-help must proceed to the normal draft -> human_review flow")
    with checked(violations, "self_help_no_log_self_help_declined"):
        if not (any(e.event_type == "self_help_declined" for e in logged)):
            violations.append("self_help_no_log_self_help_declined: a self-help no must log a self_help_declined FeedbackEvent")

    # Reject the draft; the customer's next message passes through enrichment a
    # second time, and self-help must not be offered again this session.
    await compiled_graph.aupdate_state(
        config, {"user_approved": False, "user_feedback": "wrong category"}
    )
    await compiled_graph.ainvoke(None, config)
    await compiled_graph.ainvoke({"chat_log": [_turn("It is the printer on floor 3, not the VPN.")]}, config)
    state_after_rejection = await compiled_graph.aget_state(config)

    with checked(violations, "rejection_loop_back_skip_self_help"):
        if not (state_after_rejection.next == ("human_review",)):
            violations.append("rejection_loop_back_skip_self_help: the message after a rejection must skip self_help_review (already offered) and "
                "land directly on the next human_review pause")

    if violations:
        raise AssertionError(
            f"Validation def self_help_no_proceeds_to_draft_and_is_not_offered_again failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
