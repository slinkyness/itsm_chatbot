"""
graph.py: LangGraph graph definition for the ITSM Orchestration Agent.

Wires all nodes and conditional edges directly from the workflow diagram:

  ┌───────────────────────────────────────────────────────────────────────┐
  │  clarification ──► classification ──► enrichment                     │
  │       ▲                  │                  │                        │
  │       │         confidence gate    KB results? / not yet offered?    │
  │       │         (per-head thresholds)         │                      │
  │       └──── low confidence ◄────┘   yes ─┐    │ no / already offered │
  │                                    self_help_present  draft_node     │
  │                                           │         ▲    │           │
  │                                    self_help_review  │  human_review │
  │                                       │        │     │      │       │
  │                                  resolved   declined  └──────┘      │
  │                                     │            │        approved/  │
  │                                    END           └──► draft rejected │
  │                                                            │    │    │
  │                                               dispatch  draft_rejected │
  │                                                         (asks, END; the │
  │                                                     next message starts │
  │                                                     at clarification)   │
  └───────────────────────────────────────────────────────────────────────┘

External invocation contract (interrupt_before=INTERRUPT_BEFORE, below):
  No node in this graph ever writes AgentState.user_approved/user_feedback, nor
  self_help_resolved: the graph pauses at "self_help_review"/"human_review"
  (no-op-or-near-no-op nodes) purely via interrupt_before, and whoever is
  driving the conversation (agent/chat.py, scripts/chat_repl.py) must inject
  the human's decision directly into the checkpointed state before resuming:

      graph.update_state(config, {"user_approved": True|False, "user_feedback": "..."})
      graph.update_state(config, {"self_help_resolved": True|False})
      graph.invoke(None, config)   # resumes past the interrupt, does NOT restart

  user_feedback is only meaningful (and only read, by draft_rejected_node's
  feedback-logging) when user_approved is False. An approval may also carry the
  customer's edit of the ticket text (agent/ticket_nodes.py::customer_edit), which
  the caller writes into incident_request/customer_edit the same way.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.checkpointer import build_checkpointer
from agent.nodes import (
    clarification_node,
    classification_node,
    enrichment_node,
    relevant_articles,
    self_help_present_node,
    self_help_review_node,
)
from agent.state import AgentState
from agent.ticket_nodes import (
    dispatch_node,
    draft_node,
    draft_rejected_node,
    escalation_node,
    human_review_node,
    manual_review_node,
)
from agent.timing import time_node
from agent.translation import with_translation
from src.config.app import cfg

# ---------------------------------------------------------------------------
# Conditional edge functions
# Each returns the name of the next node to route to.
# ---------------------------------------------------------------------------


def route_after_clarification(state: AgentState) -> str:
    """
    After clarification:
      - Turn limit reached → escalation (graceful handoff, not abort)
      - Fields complete    → classification
      - Otherwise          → "clarification" (mapped to END below, NOT a
        same-invoke self-loop, see build_graph()'s edge mapping for why)
    """
    if state["turn_count"] >= cfg.agent.max_clarification_turns:
        return "escalation"

    if state["fields_complete"]:
        return "classification"

    return "clarification"


def route_after_classification(state: AgentState) -> str:
    """
    After classification: check every head actually returned against its
    per-head threshold: the head set is corpus-dependent (multi_lang:
    type/priority/queue; linux_bugs: priority/l1/l2), not a fixed 3-tuple, so
    this iterates state["predictions"] rather than hardcoding head names.
    Any single failure routes back to clarification with a targeted
    low_confidence_reason already set by classification_node (the standard
    "node sets, router reads" pattern also used by route_after_human_review).

    classification_error (set only when predict_ticket itself raised: a
    technical failure, not a low-confidence result) is checked first and
    routes to escalation instead: this "escalation" edge already existed
    below without anything that could ever select it, until classification_node
    gained failure handling (agent-graph audit finding): another clarifying
    question can't fix a model-service outage the way it can fix genuine
    low confidence.
    """
    if state.get("classification_error"):
        return "escalation"

    predictions = state.get("predictions") or {}

    if not predictions:
        return "clarification"

    # classification_node is the single place that decides which targets are
    # open (threshold OR flat/near-tied distribution, minus the targets the
    # customer has settled) and whether there is anything left to ask; this
    # router only reads its result. Until 2026-10-11 the router re-derived the
    # decision from the threshold alone, so a target the node had flagged as
    # ambiguous was asked about in a message nobody saw, and the conversation
    # went on.
    if state.get("pending_heads") or state.get("awaiting_detail"):
        return "clarification"  # a question is out; wait for the reply
    if state.get("low_confidence_heads"):
        return "escalation"  # asked already and still open: manual submission
    return "enrichment"


def route_after_enrichment(state: AgentState) -> str:
    """
    After enrichment: if any KB results were found AND self-help hasn't
    already been offered this conversation, pause and offer them before
    creating a ticket (the self-help offer).
    Otherwise proceed straight to draft: no "no articles found" dead end,
    and never offered twice in the same conversation: after a rejected draft
    the customer's next message passes through enrichment a second time, but
    self_help_offered is already True by then, so this routes straight to
    draft on that pass.
    """
    if relevant_articles(state) and not state.get("self_help_offered"):
        return "self_help_present"
    return "draft"


def route_after_escalation(state: AgentState) -> str:
    """
    After escalation: when there is a ticket to submit, pause and let the
    customer decide (manual_review); with no usable description there is
    nothing to submit and the conversation ends.
    """
    return "manual_review" if state.get("partial_incident_request") is not None else "end"


def route_after_manual_review(state: AgentState) -> str:
    """
    After the manual-submission interrupt (same user_approved flag the draft
    review uses: the two pauses can never be open at the same time):
      - Yes  → dispatch (the ticket is created like any other, marked manual)
      - No   → end, no ticket
      - None → still waiting (should not reach graph routing, but guard)
    """
    approved = state.get("user_approved")

    if approved is True:
        return "dispatch"
    if approved is False:
        return "end"
    return "manual_review"


def route_after_self_help(state: AgentState) -> str:
    """
    After the self-help interrupt:
      - Resolved (True)  → session ends, no ticket created
      - Declined (False) → draft (normal flow: self-help already tried)
      - None             → still waiting (should not reach graph routing, but guard)
    """
    resolved = state.get("self_help_resolved")

    if resolved is True:
        return "resolved"
    if resolved is False:
        return "draft"
    return "self_help_review"


def route_after_human_review(state: AgentState) -> str:
    """
    After the human-in-the-loop interrupt:
      - Approved  → dispatch (with the customer's edit of the ticket text, if
        the caller wrote one into the state)
      - Rejected  → draft_rejected: the reason (user_feedback, injected by the
        caller resuming past the interrupt) is logged, the customer is asked
        what should change, and the turn ends; the next draft is written from
        the customer's next message, not from the same state
      - None      → still waiting (should not reach graph routing, but guard)
    """
    approved = state.get("user_approved")

    if approved is True:
        return "dispatch"
    if approved is False:
        return "draft_rejected"
    return "human_review"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------


def _unchanged(fn):
    """The node wrapper used when voice mode is off: returns the node itself."""
    return fn


def build_graph() -> StateGraph:
    """Wire the nodes (clarification -> classification -> enrichment ->
    [self_help_present -> self_help_review ->] draft -> human_review ->
    dispatch or draft_rejected, with an escalation branch) into the compiled
    LangGraph state machine, per the routing functions above."""
    builder = StateGraph(AgentState)

    # ── Nodes ────────────────────────────────────────────────────────────────
    # Each wrapped in time_node (per-node latency benchmarking) so per-node latency is captured uniformly without nodes.py
    # needing to know instrumentation exists. The four nodes that actually
    # set agent_message are additionally wrapped in with_translation
    # (agent/translation.py), innermost -- so time_node's latency measurement
    # includes the translation call, the same way it already includes every
    # other bit of work a node does.
    # Voice mode (cfg.voice.provider, agent/voice.py): only when a provider is
    # configured, clarification is wrapped to transcribe a voice turn first and
    # every node that sets agent_message to add the reply's audio reference
    # (outermost, so the reference is of the translated text). Otherwise both
    # wrappers are the identity and agent/voice.py is never imported: the text
    # graph is the one built before voice mode existed.
    voice_in = voice_out = _unchanged
    if cfg.voice.provider:
        from agent.voice import voice_wrappers  # pylint: disable=import-outside-toplevel

        voice_in, voice_out = voice_wrappers(cfg.voice)
    builder.add_node(
        "clarification",
        time_node("clarification", voice_out(with_translation(voice_in(clarification_node)))),
    )
    builder.add_node(
        "classification",
        time_node("classification", voice_out(with_translation(classification_node))),
    )
    builder.add_node("enrichment", time_node("enrichment", enrichment_node))
    builder.add_node(
        "self_help_present",
        time_node("self_help_present", voice_out(with_translation(self_help_present_node))),
    )
    builder.add_node("self_help_review", time_node("self_help_review", self_help_review_node))
    # draft_node translates its own message, all but the ticket text.
    builder.add_node("draft", time_node("draft", voice_out(draft_node)))
    builder.add_node("human_review", time_node("human_review", human_review_node))
    builder.add_node(
        "draft_rejected", time_node("draft_rejected", voice_out(with_translation(draft_rejected_node)))
    )
    builder.add_node("dispatch", time_node("dispatch", dispatch_node))
    builder.add_node(
        "escalation", time_node("escalation", voice_out(with_translation(escalation_node)))
    )
    builder.add_node("manual_review", time_node("manual_review", manual_review_node))

    builder.add_edge(START, "clarification")

    builder.add_conditional_edges(
        "clarification",
        route_after_clarification,
        {
            # NOT "clarification" (a same-invoke self-loop would just re-run
            # clarification_node against the SAME cached chat_log/last-user-
            # message with no new input, repeatedly re-appending the identical
            # text until it artificially crosses _MIN_DESCRIPTION_LENGTH by
            # sheer repetition - discovered the first time this graph was
            # ever actually invoked end-to-end).
            # Ending here instead returns control to the external caller
            # (agent/chat.py / scripts/chat_repl.py), which displays
            # agent_message and supplies the NEXT real user turn via a fresh
            # graph.invoke(...) call on the same thread_id - the checkpointer
            # preserves problem_description/turn_count/etc. across that call,
            # so the "loop" happens across real conversation turns, not
            # within one synchronous invoke().
            "clarification": END,
            "classification": "classification",
            "escalation": "escalation",
        },
    )
    builder.add_conditional_edges(
        "classification",
        route_after_classification,
        {
            # Same rationale as clarification's own "clarification": END
            # mapping above - routing back into "clarification" directly here
            # would re-run it same-invoke against the same cached chat_log
            # with turn_count incrementing multiple times for what the user
            # experiences as a single turn (corrupting the max_clarification_turns
            # accounting). Ending here lets clarification_node's
            # low_confidence-driven agent_message reach the caller, who
            # supplies the next real turn via a fresh invoke() call.
            "clarification": END,
            "enrichment": "enrichment",
            "escalation": "escalation",
        },
    )
    builder.add_conditional_edges(
        "enrichment",
        route_after_enrichment,
        {
            "self_help_present": "self_help_present",
            "draft": "draft",
        },
    )
    builder.add_edge("self_help_present", "self_help_review")
    builder.add_conditional_edges(
        "self_help_review",
        route_after_self_help,
        {
            "resolved": END,  # session closes without a ticket
            "draft": "draft",
            "self_help_review": "self_help_review",  # defensive, mirrors human_review's guard
        },
    )
    builder.add_edge("draft", "human_review")
    builder.add_conditional_edges(
        "escalation",
        route_after_escalation,
        {"manual_review": "manual_review", "end": END},
    )
    builder.add_conditional_edges(
        "manual_review",
        route_after_manual_review,
        {"dispatch": "dispatch", "end": END, "manual_review": "manual_review"},
    )
    builder.add_edge("dispatch", END)

    builder.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {
            "dispatch": "dispatch",
            "draft_rejected": "draft_rejected",
            "human_review": "human_review",
        },
    )
    builder.add_edge("draft_rejected", END)

    return builder


# The three points at which a compiled graph waits for the customer. Every
# caller that compiles its own graph (the KPI harness, the tests) passes this
# list, so that a pause added here cannot be missed there.
INTERRUPT_BEFORE = ["self_help_review", "human_review", "manual_review"]

checkpointer = build_checkpointer()  # memory | sqlite | postgres - see cfg.checkpointer.kind

graph = build_graph().compile(
    checkpointer=checkpointer,
    interrupt_before=INTERRUPT_BEFORE,
)
