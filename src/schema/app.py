"""src/schema/app.py: the gateway's wire contracts.

- Pydantic models (request/response bodies of the FastAPI routers in agent/ and app/main.py,
  and of the model service's /predict): these define the Swagger UI contract, and their
  docstrings and `Field(description=...)` texts are what the OpenAPI page shows.
  Incidents mirror the ticketing system's Incident REST API; predictions are the one
  head-keyed contract every architecture (tfidf/shared/independent, System One) answers in.
The typed sections of config.yaml (`*Config`) are in src/schema/app_config.py.

Which field(s) need a GlideDateTime-aware type (vs. the plain `str` timestamps used today) is an
open question.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

# ── Shared ────────────────────────────────────────────────────────────────────

# Anticipates a future voice-to-voice mode (see agent/voice.py - currently
# NotImplementedError stubs). Additive/backward-compatible: both fields
# default such that every existing text-only ConversationTurn is unaffected.
Modality = Literal["text", "voice"]


class ConversationTurn(BaseModel):
    """One message of a conversation: the element type of the agent's chat_log
    (agent/state.py) and of PredictRequest/CreateIncidentRequest.conversation_history.
    Worknotes store a formatted text rendering of these, not the objects."""

    timestamp: str = Field(..., examples=["2024-04-23 14:30:00"])
    speaker: str = Field(..., examples=["user"], description='"user" or "bot"')
    message: str = Field(
        ...,
        examples=["I cannot connect to the VPN"],
        description="Always text — the transcript, even for voice turns.",
    )
    modality: Modality = Field(
        "text",
        description=(
            "Input/output channel this turn came from. 'voice' turns still carry a text "
            "transcript in `message`."
        ),
    )
    audio_ref: Optional[str] = Field(
        None,
        description=(
            "Reference (URL/storage key) to the turn's audio, when modality='voice'. "
            "Never raw audio bytes."
        ),
    )


class APIResponse(BaseModel):
    """Envelope of every non-chat gateway route (/incidents, /knowledge, /prediction, /squid,
    /support). `result` is what the route returns: usually the upstream body's
    `data` record (create_incident: the worknote record when history was attached; the
    status route: a status-only summary)."""

    result: Any


# ── Incidents ─────────────────────────────────────────────────────────────────
#
# Shaped against the ticketing system's own Incident REST API specification,
# not a generic ServiceNow Table API.


class Attachment(BaseModel):
    """Wire field names kept literal (fileName, not file_name) to match
    the Incident REST API's request schema exactly; this file uses no
    Pydantic aliasing elsewhere, so this stays consistent with that."""

    fileName: str = Field(..., examples=["picture_of_the_problem.png"])
    content_type: str = Field(..., examples=["image/png"])
    content: str = Field(..., description="Base64-encoded file content.", examples=["c25lYWt5"])


class CreateIncidentRequest(BaseModel):
    """Body of a new incident: the gateway's POST /incidents/ takes it and sends it on as the
    ticketing API's POST /incident. Serialise it with `to_create_payload`, never a bare
    model_dump(): the wire names partnerId/partnerIncidentId are camelCase."""

    partner_id: str = Field(
        ..., examples=["SystemX"], description="Agreed upon with the ticketing-system team."
    )
    partner_incident_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        examples=["1234567890"],
        description=(
            "Our own internal id of the incident, for our reference. Must be unique "
            "while the incident is open; freed once closed. Auto-generated if omitted."
        ),
    )
    channel: Literal["monitoring", "vendor"] = Field(
        "vendor", description="'vendor' for an external-style integration partner (this bot)."
    )
    # NOTE: the contract's own examples read as semantically swapped versus what the
    # field names suggest -- `description`'s example is the SHORT phrase ("Some
    # problem with something"), `short_description`'s example is the LONG detailed
    # sentence. Match the contract literally, not the field names' intuitive meaning.
    description: str = Field(..., examples=["Some problem with something"])
    short_description: str = Field(
        ...,
        min_length=5,
        examples=["There is a complicated problem with the incident rest api - HELP!"],
    )
    location: Optional[str] = Field(None, examples=["afeeadcb8776c6103efc00000000"])
    cmdb_ci: Optional[str] = Field(None, examples=["w010xq"])
    causing_ci: Optional[str] = Field(
        None,
        description="Mandatory only for systems of channel 'monitoring' (not enforced here).",
        examples=["w010xq"],
    )
    attachments: Optional[list[Attachment]] = None
    conversation_history: Optional[list[ConversationTurn]] = Field(
        None,
        description=(
            "Not sent on create -- the ticketing system's contract has no "
            "work_notes-equivalent field here. Folded into a follow-up add_worknote() "
            "call instead (worknotes are "
            "internal-only; never sent as a customer-visible comment)."
        ),
    )

    def to_create_payload(self) -> dict:
        """POST /incident's wire body: partnerId/partnerIncidentId are
        camelCase per the Incident REST API even though this model's own
        attribute names are snake_case (this file uses no Pydantic aliasing
        elsewhere, see Attachment's docstring), so callers must not build
        this payload via a bare model_dump(). conversation_history is left out."""
        payload = self.model_dump(
            exclude_none=True,
            exclude={"conversation_history", "partner_id", "partner_incident_id"},
        )
        payload["partnerId"] = self.partner_id
        payload["partnerIncidentId"] = self.partner_incident_id
        return payload


class UpdateIncidentFieldsRequest(BaseModel):
    """PATCH /incident: generic field update body. Identity fields
    (partnerId + incidentId/partnerIncidentId) are supplied by the route from
    the URL + config, not this body."""

    short_description: Optional[str] = None
    description: Optional[str] = None
    location: Optional[str] = None
    cmdb_ci: Optional[str] = None
    causing_ci: Optional[str] = None


class AddWorknoteRequest(BaseModel):
    """Worknotes are internal-only: visible to the ticket handler, never the
    end customer. This is where conversation history / bot context always
    goes; never AddCommentRequest."""

    worknote: str = Field(..., examples=["External system:\nthis is a worknote"])


class AddCommentRequest(BaseModel):
    """Comments are client-visible. No flow of the agent posts one yet; the route exists for
    a bot posting something the requester should see."""

    comment: str = Field(..., examples=["External system:\nthis is a comment"])


class AddAttachmentRequest(BaseModel):
    """Body of POST .../attachments: one or more base64-encoded files."""

    attachments: list[Attachment]


class ResolveOrReopenRequest(BaseModel):
    """Body of the resolve and reopen routes: the worknote explaining the state change."""

    worknote: str = Field(..., description="Required by contract for both resolve and reopen.")


# ── Prediction ────────────────────────────────────────────────────────────────


class PredictRequest(BaseModel):
    """Body of the model service's POST /predict: one ticket text to classify on every head
    of the served corpus. Only `text` is required. The gateway's POST /prediction/predict
    takes the same body but forwards only text (plus history and session id in a `context`
    the service ignores); the agent sends it directly (agent/tools.py::predict_ticket)."""

    text: str = Field(
        ...,
        max_length=50_000,
        examples=["My Outlook keeps crashing on startup"],
    )
    conversation_history: Optional[list[ConversationTurn]] = None
    session_id: Optional[str] = Field(None, examples=["bot-session-abc123"])
    language: Optional[str] = Field(
        None,
        examples=["en"],
        description=(
            "ISO-639-1 code detected by the caller. The model service prefixes "
            "'<{language}> ' to the text "
            "only for a model trained with the language tag (manifest language_tag); "
            "every other model ignores it."
        ),
    )
    return_probs: bool = Field(
        False,
        description=(
            "When true, fill each HeadPrediction's `probs` (the full class-probability "
            "vector) and `candidates` (the top labels); pipelines without predict_proba "
            "leave both null. The agent sets it for its uncertainty check and its "
            "closed questions."
        ),
    )
    backend: Optional[str] = Field(
        None,
        examples=["xlmr"],
        description=(
            "Which backend to answer with, for a model service that serves several "
            "(MODEL_MANIFEST_DIR mode, GET /backends lists them). Left out, the service's "
            "default answers; a single-manifest service refuses a named backend with 422."
        ),
    )


class LabelCandidate(BaseModel):
    """One of a head's most probable labels: what the agent offers as an option
    when it asks the customer about a head it is not sure of."""

    label: str
    prob: float


class HeadPrediction(BaseModel):
    """One classification head's result: head names match src.config.model's
    CORPUS_HEAD_MAP keys (type/priority/queue/l1/l2), not the *_encoded DB columns."""

    label: str = Field(..., examples=["Incident"])
    class_id: int = Field(..., examples=[3])
    confidence: Optional[float] = Field(
        None,
        description="max(softmax(logits)); null when the underlying pipeline has no predict_proba.",
    )
    probs: Optional[list[float]] = Field(
        None, description="Full class-probability vector — only set when the request asks for it."
    )
    candidates: Optional[list[LabelCandidate]] = Field(
        None,
        description=(
            "The most probable labels with their names, highest first — set together with "
            "`probs`. `probs` alone is indexed by class id, which a caller without the "
            "vocabulary cannot turn into label names."
        ),
    )
    conditioned_on: Optional[dict[str, int]] = Field(
        None,
        description=(
            "For a cascade child head (e.g. l2), the parent head's predicted class_id "
            "it was conditioned on."
        ),
    )


class PredictResponse(BaseModel):
    """Unified prediction contract across tf/sh/uh architectures and both corpora."""

    # Backward-compat top-level fields - kept for mock-model / gateway parity.
    # Derived from `predictions` via a fixed primary/routing-head rule, not hardcoded
    # (the primary/routing-head backward-compat rule).
    predicted_category: Optional[str] = None
    predicted_assignment_group: Optional[str] = None
    confidence: Optional[float] = None
    matched_keyword: Optional[str] = None

    # Generalized, head-keyed contract - the real payload.
    corpus: str = Field(..., examples=["multi_lang"])
    arch: str = Field(
        ...,
        examples=["shared"],
        description=(
            "'tfidf' | 'shared' | 'independent' for a fine-tuned classifier; 'system_one' "
            "when src/model/system_one_service.py answers with a System One model."
        ),
    )
    model_family: str = Field(..., examples=["byt5"])
    backend: Optional[str] = Field(
        None,
        examples=["xlmr"],
        description=(
            "The backend that answered, when the model service serves several "
            "(docker/model_service MODEL_MANIFEST_DIR mode); None for a single-manifest service."
        ),
    )
    cascade: dict[str, str] = Field(
        default_factory=dict, description="child_head -> parent_head, e.g. {'l2': 'l1'}"
    )
    predictions: dict[str, HeadPrediction]
    detected_language: Optional[str] = None
    latency_ms: Optional[float] = Field(
        None, description="Wall-clock time of the model call (predict_logits), in milliseconds."
    )
    input_tokens: Optional[int] = Field(
        None,
        description=(
            "Length of `text` in the model's own tokens, before truncation. Null when the "
            "pipeline has no token window (tfidf, the mock)."
        ),
    )
    max_input_tokens: Optional[int] = Field(
        None,
        description=(
            "The model's token window. `input_tokens` above it means the end of `text` was "
            "not read — the agent uses the pair to keep a customer's later answers inside "
            "the window (agent/description.py::fit_description)."
        ),
    )


# ── Knowledge ─────────────────────────────────────────────────────────────────


class KnowledgeSearchRequest(BaseModel):
    """Body of the knowledge search route: free-text query and how many hits (1-20)."""

    query: str = Field(..., examples=["VPN not connecting after update"])
    top_k: int = Field(5, ge=1, le=20)
