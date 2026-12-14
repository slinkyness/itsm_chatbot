"""
src/schema/chat.py
────────────────
Request/response contracts for agent/chat.py's HTTP front door onto the
compiled LangGraph orchestrator (agent/graph.py). Kept as its own schema
module rather than folded into src/schema/app.py, matching the one-schema-
module-per-domain convention (src/schema/kg.py for KB articles,
src/schema/feedback.py for feedback events).
"""

from typing import Optional

from pydantic import BaseModel, Field

from src.schema.app import LabelCandidate

# ── Closed-question targets of the routing dialogue ───────────────────────────
#
# Besides the classifier's heads, a closed question can ask about the (l1, l2)
# routing pair (agent/routing.py). These are the target names that appear in
# pending_heads / question_options, and the option values with a meaning of
# their own. Defined here, in the chat contract, so evaluation code reads them
# without importing the agent.

ROUTING_TARGET = "routing"  # the earlier one-question form over pairs; its answers are still read
PRODUCT_TARGET = "routing_product"
COMPONENT_TARGET = "routing_component"
ROUTING_TARGETS = (ROUTING_TARGET, PRODUCT_TARGET, COMPONENT_TARGET)
# Joins the two labels of a routing-pair option: "<l1> > <l2>".
PAIR_SEPARATOR = " > "
# Option of a component question: the named product is wrong.
DIFFERENT_PRODUCT = "Another product"
# Option of a product question: none of the offered products.
NONE_OF_THESE = "None of these"


class ChatMessageRequest(BaseModel):
    """Body of POST /chat/{session_id}/message: the user's next message (a new session id
    starts a conversation)."""

    message: str = Field(..., examples=["I cannot connect to the VPN"])
    backend: Optional[str] = Field(
        None,
        examples=["xlmr"],
        description=(
            "Classifier backend for this conversation, one of config model.backends. Read on "
            "the first message and fixed for the session; left out, the model service's "
            "default answers."
        ),
    )


class ChatMessageResponse(BaseModel):
    """The graph's state after one turn (message, review or self-help route). At most one of
    awaiting_review / awaiting_self_help is true while the graph is paused.

    Attributes:
        draft_solution: The ticket draft shown for review, once classification is done.
        dispatched: True once the incident was created in the ticketing system.
        itsm_ticket_id: The ticketing system's incident id, when dispatched.
        dispatch_error: Why creating the incident failed, when it did.
        escalated: True when the agent gave up completing the ticket itself (a
            classification error, targets it could not settle, or the clarification turn
            cap); it then offers manual submission and pauses at manual_review.
    """

    session_id: str
    agent_message: Optional[str] = Field(
        None,
        description="What the bot says next — a clarifying question, a self-help offer, or the final draft.",
    )
    awaiting_review: bool = Field(
        False, description="True when the graph is paused at human_review awaiting approve/reject."
    )
    manual_submission: bool = Field(
        False,
        description=(
            "True when awaiting_review is about a ticket the assistant could not complete: "
            "approving submits what it has, marked as submitted manually."
        ),
    )
    awaiting_self_help: bool = Field(
        False,
        description=(
            "True when the graph is paused at self_help_review awaiting the user's yes/no on "
            "whether the shown KB articles resolved their issue."
        ),
    )
    resolved_without_ticket: bool = Field(
        False,
        description="True once the user confirmed self-help resolved their issue — no ticket was created.",
    )
    draft_solution: Optional[str] = None
    draft_title: Optional[str] = Field(
        None, description="While awaiting_review: the title of the ticket to be filed, for the customer to edit."
    )
    draft_description: Optional[str] = Field(
        None, description="While awaiting_review: the description of the ticket to be filed, for the customer to edit."
    )
    dispatched: bool = False
    itsm_ticket_id: Optional[str] = None
    dispatch_error: Optional[str] = None
    escalated: bool = False


class ChatReviewRequest(BaseModel):
    """Body of POST /chat/{session_id}/review: approve (dispatch) the draft, optionally with
    the customer's own edit of its title and description, or reject it."""

    approved: bool
    feedback: Optional[str] = Field(
        None, description="Why the draft was rejected (approved=False); recorded, not used to rewrite the draft."
    )
    title: Optional[str] = Field(
        None, description="With approved=True: the ticket title as the customer edited it (omit to keep the draft's)."
    )
    description: Optional[str] = Field(
        None,
        description="With approved=True: the ticket description as the customer edited it (omit to keep the draft's).",
    )


class ChatSelfHelpRequest(BaseModel):
    """Body of POST /chat/{session_id}/self-help: the user's answer to the self-help offer."""

    resolved: bool = Field(
        ..., description="True if the shown KB articles resolved the user's issue, False otherwise."
    )


# ── Trace (GET /chat/{id}/trace, gateway.demo_trace) ─────────────────────────────────────────
#
# What the graph decided and why, for the demo page's trace panel: the nodes it ran, and per
# head the classifier's candidates against the gates the routers apply.


class TraceHead(BaseModel):
    """One head's prediction against the gates: `head` is a head name of the served corpus
    (multi_lang: type, priority, queue; linux_bugs: priority, l1, l2, flattened), `label` the
    top-1 label, `confidence` its probability."""

    head: str
    label: str
    confidence: Optional[float] = None
    threshold: float = Field(..., description="The head's cost-rule gate (agent/state.py::confidence_threshold).")
    candidates: list[LabelCandidate] = Field(default_factory=list)
    status: str = Field(
        ...,
        description=(
            "accepted (cleared the gate), open (below the gate, not asked yet), asked (a closed "
            "question is waiting for the answer), confirmed (the customer chose an option) or "
            "unconfirmed (asked, still open)."
        ),
    )
    options: list[str] = Field(default_factory=list, description="The options the question offered.")
    confirmed_label: Optional[str] = None


class ChatTraceResponse(BaseModel):
    """GET /chat/{session_id}/trace: the session's path through the graph and, per head, the
    candidates against the gates (only served with gateway.demo_trace on). `model_family` /
    `model_arch` name the classifier that answered, `low_confidence_reason` why a head was
    asked about, `kb_articles` how many self-help articles were found, `submission_mode`
    how the ticket was (or will be) submitted."""

    session_id: str
    node_path: list[str] = Field(..., description="Graph nodes run so far, in order, across turns.")
    waiting_at: Optional[str] = Field(None, description="The node the paused graph resumes at, if any.")
    turn_count: int = 0
    description: str = Field("", description="The distilled description the classifier reads.")
    language: Optional[str] = None
    backend: Optional[str] = None
    model_family: Optional[str] = None
    model_arch: Optional[str] = None
    low_confidence_reason: Optional[str] = None
    heads: list[TraceHead] = Field(default_factory=list)
    kb_articles: int = 0
    self_help_offered: bool = False
    submission_mode: Optional[str] = None
    escalated: bool = False
    dispatched: bool = False
    itsm_ticket_id: Optional[str] = None
    ticket: Optional[dict] = Field(
        None, description="The incident request sent to the ticketing system, once dispatched."
    )


class CompareRequest(BaseModel):
    """Body of POST /chat/compare: one ticket text to classify with every configured backend
    (served only with gateway.demo_trace on, like the trace route)."""

    text: str = Field(..., max_length=50_000, examples=["Since this morning I cannot log in to the billing portal"])


class CompareResponse(BaseModel):
    """The same text classified by every configured backend (config model.backends)."""

    text: str
    results: dict[str, list[TraceHead]] = Field(
        default_factory=dict, description="backend -> per-head candidates and gates."
    )
    errors: dict[str, str] = Field(default_factory=dict, description="backend -> why it did not answer.")
