"""
src/schema/feedback.py
────────────────────
Durable feedback-event contract for the offline continuous-improvement loop.

agent/feedback_log.py writes one FeedbackEvent per outcome (JSONL file or Postgres);
`scripts/feedback_events.py reconcile` adds routing corrections, `scripts/feedback_events.py sweep`
abandonment events, and `scripts/feedback_export.py candidates` turns schema-version-2
dispatch_succeeded events into labelled training rows. HeadPrediction is reused from
src/schema/app.py so a feedback event and a /predict response compare without a mapping.
"""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel

from src.schema.app import HeadPrediction
from src.schema.kg import KBArticle

# "dispatch_succeeded" extends the original 3-value literal: the
# reconciliation job needs *something* durable to diff a
# ticket's later state against, and reusing this one schema for that
# baseline snapshot (rather than inventing an untyped second log format)
# keeps the JSONL log to one shape.
#
# "self_help_resolved"/"self_help_declined"/"session_abandoned" log the
# outcome of a self-help offer, kept as three distinct values rather than
# collapsing "declined" and "abandoned" into one "did not resolve" bucket: a
# user who says no and a user who simply stops responding are different
# signals, and merging them would misstate which one the data actually
# supports.
FeedbackEventType = Literal[
    "draft_rejected",
    "dispatch_failed",
    "routing_corrected",
    "dispatch_succeeded",
    "self_help_resolved",
    "self_help_declined",
    "session_abandoned",
    "classification_failed",
    # The agent could not settle every target and handed the ticket to the
    # customer for manual submission (agent/ticket_nodes.py::escalation_node).
    "agent_failed",
]

# Distinguishes what populated `reason` below, since it's a single free-text
# field reused for two unrelated kinds of content: an exception message from
# a failed external call ("technical" - dispatch_failed, classification_failed)
# vs. a human's own typed explanation ("human" - draft_rejected's
# user_feedback). Without this, "reason" collapses into one undifferentiated
# bucket of strings and a later analysis can't tell "what fraction of
# failures are timeouts vs. rejected payloads" apart from "what are users
# actually saying no to" - see the agent-graph audit finding this closes.
ReasonKind = Literal["technical", "human"]


# Version of the retraining-relevant fields below (dispatch_succeeded and
# manual submission). Events written before the fields existed carry no
# `schema_version` and read back as 1 (= none of those fields); an event is
# a training candidate only from version 2. Bump on any change of meaning.
FEEDBACK_SCHEMA_VERSION = 2

# Where a final label came from. "reconciled" is written only by
# `scripts/feedback_events.py reconcile` from the ITSM platform's final routing;
# "customer_confirmed" is an option the customer chose in a closed question;
# "model" is the classifier's own answer (including a routing-table-adjusted
# l1/l2 pair, which is still derived from the model's probabilities).
LabelSource = Literal["customer_confirmed", "model", "reconciled"]


class LabelProvenance(BaseModel):
    """A target's final label string and where it came from (`LabelSource`)."""

    label: str
    source: LabelSource


# Where one piece of problem_description came from: the customer's own
# description of the problem ("message"), or the part of a reply to closed
# questions that the reply reader judged to add detail ("reply"). A reply can
# carry the chosen option's wording ("priority: medium"), which would put the
# label into the training text; the export leaves "reply" pieces out by
# default. None = the agent did not record the source.
DescriptionSource = Literal["message", "reply"]


class DescriptionPart(BaseModel):
    """One piece of the classified description, with its `DescriptionSource`."""

    text: str  # PII-redacted, like classified_text
    source: Optional[DescriptionSource] = None


class ModelIdentity(BaseModel):
    """Which classifier answered: corpus ("multi_lang"), arch ("tfidf" | "shared" |
    "independent" | "system_one") and family ("tfidf" | "mbert" | "xlmr" | "byt5", or the
    System One model), as the model service's PredictResponse reported them."""

    corpus: Optional[str] = None
    arch: Optional[str] = None
    family: Optional[str] = None


class FeedbackEvent(BaseModel):
    """One outcome of one conversation (`event_type`), with the prediction snapshot it
    concerns. Fields beyond the first block are optional and populated per event type, as
    the comments below state; one JSON line per event."""

    session_id: str
    timestamp: datetime
    event_type: FeedbackEventType
    # Snapshot of what the agent predicted at the time, head-keyed - same shape
    # as PredictResponse.predictions, so a feedback event and a classification
    # response are directly comparable without a separate mapping.
    original_predictions: dict[str, HeadPrediction]
    # Populated for routing_corrected once a human-corrected value is known;
    # None for draft_rejected/dispatch_failed/dispatch_succeeded.
    corrected_labels: Optional[dict[str, str]] = None
    reason: Optional[str] = None
    # Set alongside `reason` whenever it's populated -- see ReasonKind above
    # for why this exists. None only for event types that never set `reason`
    # in the first place (dispatch_succeeded, self_help_*, session_abandoned).
    reason_kind: Optional[ReasonKind] = None
    itsm_ticket_id: Optional[str] = None
    # Ties a dispatch_succeeded baseline (and any later routing_corrected
    # event) back to CreateIncidentRequest.partner_incident_id (src/schema/app.py)
    # - "our own internal id of the incident, for our reference" is exactly a
    # correlation id, even though it isn't named that on the request model.
    # itsm_ticket_id (incidentId) is what `scripts/feedback_events.py reconcile` actually
    # keys its ITSM lookup on; this field is auxiliary cross-reference metadata.
    correlation_id: Optional[str] = None

    # ── self_help_* fields (self-help outcome logging) ──────────────────────
    # The merged, source-tagged KB results shown at the self-help offer,
    # lets a later analysis tell not just which articles deflect tickets and
    # which get shown but ignored, but which *source* (itsm_kb/external_rag)
    # is actually worth its integration cost.
    articles_shown: Optional[list[KBArticle]] = None
    # state["turn_count"] at the moment self-help was offered.
    turn_count_at_offer: Optional[int] = None
    # The user's last message text after the offer, if any - raw text, not a
    # scored sentiment. Populated by the offline abandonment sweep for
    # session_abandoned events.
    last_message_text: Optional[str] = None
    # A small fixed keyword check applied to last_message_text (e.g.
    # "likely_resolved"/"likely_unresolved"/None) - a placeholder only, never
    # a real sentiment model, and never merged into event_type itself so a
    # reader can always tell a keyword guess apart from an actual user
    # confirmation (self_help_resolved/self_help_declined).
    heuristic_signal: Optional[str] = None

    # ── retraining fields (dispatch_succeeded, schema_version >= 2) ─────────
    # All optional: an event without them is still valid and simply not a
    # training candidate. `original_predictions` above is the prediction
    # snapshot; the fields below add what is needed to turn the conversation
    # into a labelled row.
    schema_version: int = 1
    # "agent" | "manual" (AgentState.submission_mode): a manual submission is
    # a ticket the customer sent after the agent could not settle every target.
    submission_mode: Optional[str] = None
    # The description exactly as the classifier saw it, PII-redacted
    # (src/tracking/pii.py) before it is written here; the raw text stays in
    # the conversation checkpoint only. `pii` records the redaction version
    # ("off" = redaction was disabled, the text is raw and must not be
    # exported) and per-category counts, never the matched values.
    classified_text: Optional[str] = None
    pii: Optional[dict] = None
    # target -> final label and where it came from.
    labels: Optional[dict[str, LabelProvenance]] = None
    # Detected language (ISO 639-1, AgentState.detected_language) and the same
    # language as the cleaned corpus' language label (GLOBAL_LANG_VOCAB), or
    # None when the detected code is not one of the corpus languages.
    detected_language: Optional[str] = None
    language_label: Optional[str] = None
    model: Optional[ModelIdentity] = None
    # classified_text piece by piece, in order (AgentState.turn_summaries, with
    # AgentState.turn_sources where the agent records them). Optional within
    # schema_version 2: an event without it reads as "source unknown".
    description_parts: Optional[list[DescriptionPart]] = None
    # The title and description the customer submitted after editing the drafted ticket text
    # (AgentState.customer_edit), PII-redacted like classified_text; None = not edited.
    # classified_text stays what the classifier read. Optional within schema_version 2.
    customer_edited_text: Optional[str] = None
