"""
state.py: LangGraph shared state for the ITSM Orchestration Agent.

Each field maps directly to a stage or decision point in the workflow diagram:

  Input / Clarification  →  problem_description, chat_log, mandatory_fields
  Classification Service →  corpus, predictions, low_confidence_heads
  Enrichment Stage       →  incident_record, kb_articles, resolution_snippets
  Review / Approval      →  draft_solution, user_approved
  Dispatch               →  itsm_ticket_id, dispatched

Classification is stored as a head-keyed dict (`predictions`), not fixed
ticket_type/sub_queue/urgency fields: heads are corpus-dependent (multi_lang:
type/priority/queue; linux_bugs: priority/l1/l2, with l2 conditioned on l1),
see src/config/model.py's CORPUS_ENSEMBLE_HEADS/CORPUS_HEAD_MAP and the
model-serving contract. This is also why there is no schema/model.py
with fixed TicketType/Department/Urgency enums: src.schema.app.HeadPrediction/
PredictResponse (the model_service's own response contract) are reused
directly instead of a parallel, corpus-specific type hierarchy.
"""

from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from src.config.app import cfg
from src.schema.app import ConversationTurn, CreateIncidentRequest, HeadPrediction
from src.schema.kg import KBArticle


def _append_turns(
    left: list[ConversationTurn] | None, right: list[ConversationTurn] | None
) -> list[ConversationTurn]:
    """Reducer for chat_log: plain list-append, not langgraph.graph.message's
    add_messages. add_messages coerces entries into LangChain BaseMessage
    objects (via role/content dict keys or an actual BaseMessage instance),
    ConversationTurn is a plain Pydantic model with speaker/message fields, not
    a chat-message type, and this graph makes zero LLM calls that would need
    message-object semantics (tool-call merging, id-based upsert). Using
    add_messages here raised NotImplementedError the first time this graph
    was ever actually invoked (nothing invoked the compiled graph before
    agent/chat.py / scripts/chat_repl.py, so this was latent).

    One exception, for voice turns only (agent/voice.py::with_voice_input): a voice
    turn whose speaker, timestamp and audio_ref equal those of the last turn, while
    that turn has no text yet, replaces it (the transcript fills in the turn it was
    made from). A list without a voice turn is appended exactly as before."""
    left, right = list(left or []), list(right or [])
    if not any(getattr(turn, "modality", "text") == "voice" for turn in right):
        return [*left, *right]
    merged = left
    for turn in right:
        last = merged[-1] if merged else None
        fills_in = (
            last is not None
            and getattr(turn, "modality", "text") == "voice"
            and getattr(last, "modality", "text") == "voice"
            and not (getattr(last, "message", "") or "").strip()
            and (last.speaker, last.timestamp, last.audio_ref) == (turn.speaker, turn.timestamp, turn.audio_ref)
        )
        merged = [*merged[:-1], turn] if fills_in else [*merged, turn]
    return merged


# The clarification turn cap (route_after_clarification, agent/graph.py) and the
# per-head confidence gate below come from config.yaml's agent: block
# (src/config/app.py::AgentBehaviorConfig) and are read from cfg.agent on every
# call, not bound at import - src/evaluation/agent_kpi.py's --thresholds sweep
# changes cfg.agent between runs.


def confidence_threshold(head: str) -> float:
    """Per-head confidence gate (route_after_classification, classification_node),
    keyed by abstract head name (type/priority/queue/l1/l2: src.config.model.
    CORPUS_HEAD_MAP). Chow's cost rule, the only gate: 1 - c x factor for the
    head (agent.question_cost, agent.question_cost_factors), floored at 0 (never
    asked). Accepting a label of calibrated probability p costs 1 - p in
    expectation and asking costs c, so the expected cost per label is lowest at
    that threshold (Chow 1970)."""
    return max(0.0, 1.0 - cfg.agent.question_cost * cfg.agent.question_cost_factors.get(head, 1.0))


# Every non-builtin type a field of AgentState below holds. LangGraph's
# checkpoint serializer stores each as (module, class name, fields) and only
# rebuilds the types registered with it (agent/checkpointer.py::state_serde);
# an unregistered one is read back as a plain dict. A field typed with a new
# model has to be added here - tests/agent/test_graph_checkpointer.py fails
# until it is. Models nested inside these are stored as part of their parent
# and need no entry of their own.
STATE_MODELS: tuple[type, ...] = (
    ConversationTurn,
    CreateIncidentRequest,
    HeadPrediction,
    KBArticle,
)


class AgentState(TypedDict):
    """The LangGraph state of one conversation, checkpointed under its LangGraph thread_id
    (agent/chat.py passes the session id) after every node by the checkpointer
    (agent/checkpointer.py). Each node returns a partial dict that
    LangGraph merges in (chat_log appends through its reducer). The comments below give each
    field's meaning, grouped by layer."""

    # ------------------------------------------------------------------
    # 1. Conversation / input layer
    # ------------------------------------------------------------------
    # Full chat history - uses the _append_turns reducer (above) so nodes
    # append rather than overwrite. Typed against the existing ConversationTurn
    # model from app_schemas so the FastAPI layer and graph share one contract.
    chat_log: Annotated[list[ConversationTurn], _append_turns]

    # Progressively-built single-turn text passed to the classifier - NOT raw
    # chat history (the model is trained single-turn; see agent/tools.py's
    # predict_ticket docstring). clarification_node appends a short delta
    # summary each turn rather than re-deriving this from scratch
    # (single-turn distillation).
    problem_description: str

    # Append-only per-turn delta summaries - auditability only (lets a reviewer
    # see how problem_description was built without re-deriving it from
    # chat_log). Never read by routing logic.
    turn_summaries: list[str]
    # Parallel to turn_summaries (same length and order, empty entries
    # included): "reply" for a delta taken from a reply to closed questions
    # (agent/answers.py: Reading.detail), "message" otherwise. Lets the
    # feedback log tell text the customer wrote about the problem from answer
    # text that joined the description (FeedbackEvent.description_parts).
    turn_sources: list[str]

    # the fields the FastAPI layer already validates before ITSM dispatch.
    incident_request: Optional[CreateIncidentRequest]

    # Flag set once all required fields in incident_request are populated.
    # Gates the transition out of the input/clarification loop.
    fields_complete: bool

    # Incremented by clarification_node on every turn.
    # Checked against cfg.agent.max_clarification_turns in route_after_clarification,
    # exceeding the limit escalates to END.
    turn_count: int

    # ISO-639-1 code of the conversation (agent/tools.py::detect_language, via
    # clarification_node). Detected from the first message long enough to
    # detect reliably and then kept - language_locked below - so that a short
    # later reply ("ok", "I don't know") cannot switch the language the
    # assistant answers in. Read by agent/translation.py::with_translation;
    # "en" or None means no translation is attempted.
    detected_language: Optional[str]
    language_locked: bool

    # Session identity - used only for correlating durable FeedbackEvents
    # (agent/feedback_log.py) back to a conversation; the graph itself keys
    # conversations by the LangGraph thread_id passed in `config`, not this
    # field. Seeded once by the caller (agent/chat.py / scripts/chat_repl.py)
    # on the first invoke; no reducer, so later turns that don't re-pass it
    # leave the checkpointed value untouched.
    session_id: Optional[str]

    # The model-service backend this conversation is classified with (tfidf, mbert, xlmr,
    # byt5), chosen on the first message (agent/chat.py, config model.backends) and fixed for
    # the session. None: the service's default answers and the request names no backend.
    model_backend: Optional[str]

    # ------------------------------------------------------------------
    # 2. Classification
    # ------------------------------------------------------------------

    # Which corpus this conversation's tickets belong to ("multi_lang" |
    # "linux_bugs") - determines which heads to expect. One deployed
    # model_service instance serves one corpus (its manifest names one), so
    # this is filled in from the first classification_node response and is
    # None only before the first prediction.
    corpus: Optional[str]
    # Which model answered (PredictResponse.arch / .model_family) - the mock and a
    # promoted model_service artefact score very differently, so a KPI run must
    # record which one it measured (src/evaluation/agent_kpi.py).
    model_arch: Optional[str]
    model_family: Optional[str]

    # Head-keyed classification result - mirrors src.schema.app.PredictResponse's
    # own `predictions` field exactly (classification_node just copies it in).
    predictions: dict[str, HeadPrediction]

    # Heads that failed confidence_threshold() this round - computed by
    # classification_node, read by route_after_classification (the standard
    # "node sets, router reads" pattern already used by user_approved below).
    low_confidence_heads: list[str]

    # Surfaced to the user when confidence is below threshold.
    low_confidence_reason: Optional[str]

    # ── Closed questions (agent/questions.py::closed_questions) ──────────────
    # Every target below its gate is asked about once, all in one message,
    # each with the classifier's most probable labels as options.
    #
    # Before any closed question, a description too short to predict options
    # from is asked to be filled out, once (asked_for_detail); awaiting_detail
    # is True for the one turn in which that request is the open question.
    asked_for_detail: bool
    awaiting_detail: bool
    # Targets a question has been put for - never asked a second time, except
    # the routing dialogue's component question, which is put again once the
    # product changes (agent/routing.py, COMPONENT_TARGET).
    asked_heads: list[str]
    # Products the customer ruled out with "Another product" in the routing
    # dialogue; they are no longer offered or assumed.
    routing_excluded: list[str]
    # Targets asked in the last agent_message, whose answer the next user
    # message is read for (agent/answers.py). Empty when nothing is pending.
    pending_heads: list[str]
    # target -> the options offered, and target -> the question as worded.
    question_options: dict[str, list[str]]
    question_texts: dict[str, str]
    # target -> the option the customer chose. Takes the place of the
    # classifier's prediction for that target from then on (_final_labels).
    confirmed_labels: dict[str, str]
    # Targets the customer was asked about and could not settle.
    unconfirmed_heads: list[str]

    # The (l1, l2) routing check against Squid's routing table
    # (agent/routing.py::check_routing): plain dicts and lists only, so no
    # STATE_MODELS entry. Keys: status ("valid" | "open" | "unavailable"),
    # labels ({"l1", "l2"} the ticket is routed with, or {}), argmax
    # ({"l1", "l2"} of the model), changed (labels differ from argmax),
    # decided_by ("score" | "system_one" | None), valid_pairs (list of
    # {l1, l2, assignment_group, score}, best first), error.
    routing: dict

    # Set by classification_node when predict_ticket itself fails (model
    # service down/timeout/malformed response) - distinct from
    # low_confidence_reason, which means the call succeeded but confidence was
    # too low. Checked by route_after_classification (agent/graph.py) to route
    # to escalation rather than looping back to clarification, since a
    # technical failure isn't something another clarifying question can fix.
    classification_error: Optional[str]

    # ------------------------------------------------------------------
    # 3. Enrichment
    # ------------------------------------------------------------------

    # KB articles retrieved during enrichment.
    kb_articles: list[KBArticle]

    # Top-N resolution snippets shown in the draft.
    resolution_snippets: list[str]

    # ------------------------------------------------------------------
    # 3b. Self-help offer
    # ------------------------------------------------------------------

    # True once self-help has been offered in THIS conversation - checked by
    # route_after_enrichment (agent/graph.py) so it's never offered twice in
    # the same session, including on a human_review-rejection loop-back
    # through enrichment_node a second time.
    self_help_offered: bool

    # None = not yet offered / interrupt pending; True = user said the
    # articles resolved it (session ends, no ticket); False = user said no
    # (proceed to the normal draft/dispatch flow) - same tri-state pattern
    # as user_approved below.
    self_help_resolved: Optional[bool]

    # turn_count at the moment self-help was offered - logged on the
    # self_help_resolved/self_help_declined/session_abandoned FeedbackEvent
    # (feedback loop) so an analysis can tell how many turns it took to reach an
    # offer.
    self_help_offered_at_turn: Optional[int]

    # ------------------------------------------------------------------
    # 4. Review / human-in-the-loop
    # ------------------------------------------------------------------

    # Draft solution presented to the user for approval.
    draft_solution: Optional[str]

    # The single "what does the bot say next" channel - set by
    # clarification_node (the next clarifying question) or draft_node (the
    # final draft text, mirrored here too). Every external caller
    # (agent/chat.py, scripts/chat_repl.py) reads this one field regardless
    # of where the conversation currently is (clarification design).
    agent_message: Optional[str]

    # Audio reference of agent_message in a voice conversation (agent/voice.py's
    # output wrapper, only when cfg.voice names a provider); never set in a text one.
    agent_audio_ref: Optional[str]

    # None = interrupt pending (graph paused); True/False = user responded.
    user_approved: Optional[bool]

    # The customer's reason for rejecting the draft, recorded by draft_rejected_node
    # (FeedbackEvent "draft_rejected"); the next draft is written from the customer's next message.
    user_feedback: Optional[str]

    # The customer's own edit of the ticket text before approving it (agent/chat.py's review
    # route, agent/ticket_nodes.py::customer_edit): {"title", "description"} as submitted and
    # {"original_title", "original_description"} as the assistant drafted them. None = not edited.
    # incident_request then carries the edited text; problem_description stays what the
    # classifier read.
    customer_edit: Optional[dict]

    # ------------------------------------------------------------------
    # 5. Dispatch
    # ------------------------------------------------------------------

    # Ticket ID (incidentId) returned by ITSM after successful dispatch.
    itsm_ticket_id: Optional[str]

    # Terminal flag - True once the ticket is successfully dispatched.
    dispatched: bool

    # Set by dispatch_node when agent/tools.py::create_incident fails (ITSM
    # unreachable or rejected the payload) - dispatched stays False and
    # itsm_ticket_id stays None in that case, so callers can tell dispatch
    # was attempted but did not succeed, vs. never having run at all.
    dispatch_error: Optional[str]

    # ------------------------------------------------------------------
    # 6. Escalation (handoff when turn limit is reached)
    # ------------------------------------------------------------------

    # True when the agent could not complete the ticket on its own: the turn
    # limit was reached, the classifier failed, or a target stayed unsettled
    # after the customer was asked. The customer is then shown what the agent
    # has and may submit it manually (escalation_node -> manual_review ->
    # dispatch).
    escalated: bool

    # "agent" for a ticket the agent completed, "manual" for one submitted by
    # the customer after an escalation. Set by dispatch_node; None before.
    submission_mode: Optional[str]

    # Subset of MANDATORY_FIELDS that are still None at escalation time.
    # The UI uses this list to highlight exactly which fields the human
    # agent must fill before dispatch can be triggered.
    missing_fields_at_escalation: list[str]

    # Partial CreateIncidentRequest as built so far - contains whatever
    # the agent managed to collect before hitting the turn limit.
    # The human agent completes the remaining fields and dispatches manually.
    partial_incident_request: Optional[CreateIncidentRequest]
