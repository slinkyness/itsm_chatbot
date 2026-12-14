"""
agent/trace.py
──────────────
What the graph decided in a conversation and why, read back from the checkpointer: the nodes it
ran and, per head, the classifier's candidates against the gate route_after_classification
applies (Chow's cost rule on the calibrated top probability). It feeds the demo page's trace panel
through GET /chat/{id}/trace (agent/chat.py, gated by gateway.demo_trace), and the backend
comparison through POST /chat/compare.

Pure projections: no graph, no HTTP. The node path is taken from the checkpoint history (each
snapshot's `next` names the node about to run), so nothing here scrapes the timing log.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

from agent import settings
from agent.state import confidence_threshold
from src.schema.app import HeadPrediction, LabelCandidate
from src.schema.chat import ChatTraceResponse, TraceHead


def node_path(history_next: Iterable[Sequence[str]]) -> tuple[list[str], Optional[str]]:
    """(nodes run, node the paused graph resumes at) from the `next` tuples of the checkpoint
    history in chronological order. The last snapshot's `next` has not run yet; LangGraph's own
    entry markers (`__start__`) are left out."""
    steps = [list(n) for n in history_next]
    pending = steps.pop() if steps else []
    ran = [name for step in steps for name in step if not name.startswith("__")]
    waiting = next((name for name in pending if not name.startswith("__")), None)
    return ran, waiting


def head_status(head: str, values: Mapping[str, Any]) -> str:
    """Where a head stands in the closed-question workflow (agent/nodes.py)."""
    if head in (values.get("confirmed_labels") or {}):
        return "confirmed"
    if head in (values.get("unconfirmed_heads") or []):
        return "unconfirmed"
    if head in (values.get("pending_heads") or []):
        return "asked"
    if head in (values.get("low_confidence_heads") or []):
        return "open"
    return "accepted"


def trace_head(head: str, prediction: HeadPrediction, values: Optional[Mapping[str, Any]] = None) -> TraceHead:
    """One head's candidates and gate value; `values` (the graph state) adds the workflow
    status, without it (a comparison outside any conversation) the status is what the gate
    alone says."""
    threshold = confidence_threshold(head)
    if values is not None:
        status = head_status(head, values)
    else:
        below = prediction.confidence is None or prediction.confidence < threshold
        status = "open" if below else "accepted"
    candidates = list(prediction.candidates or [])[: settings.TRACE_CANDIDATES]
    if not candidates and prediction.confidence is not None:
        candidates = [LabelCandidate(label=prediction.label, prob=prediction.confidence)]
    values = values or {}
    return TraceHead(
        head=head,
        label=prediction.label,
        confidence=prediction.confidence,
        threshold=threshold,
        candidates=candidates,
        status=status,
        options=list((values.get("question_options") or {}).get(head, [])),
        confirmed_label=(values.get("confirmed_labels") or {}).get(head),
    )


def build_trace(session_id: str, values: Mapping[str, Any], history_next: Iterable[Sequence[str]]) -> ChatTraceResponse:
    """The trace of one conversation from its current state values and checkpoint history."""
    ran, waiting = node_path(history_next)
    predictions: Mapping[str, HeadPrediction] = values.get("predictions") or {}
    request = values.get("incident_request") if values.get("dispatched") else None
    ticket = None
    if request is not None:
        ticket = request.model_dump(mode="json", exclude_none=True) if hasattr(request, "model_dump") else dict(request)
    return ChatTraceResponse(
        session_id=session_id,
        node_path=ran,
        waiting_at=waiting,
        turn_count=int(values.get("turn_count") or 0),
        description=values.get("problem_description") or "",
        ticket=ticket,
        language=values.get("detected_language"),
        backend=values.get("model_backend"),
        model_family=values.get("model_family"),
        model_arch=values.get("model_arch"),
        low_confidence_reason=values.get("low_confidence_reason"),
        heads=[trace_head(head, pred, values) for head, pred in predictions.items()],
        kb_articles=len(values.get("kb_articles") or []),
        self_help_offered=bool(values.get("self_help_offered")),
        submission_mode=values.get("submission_mode"),
        escalated=bool(values.get("escalated")),
        dispatched=bool(values.get("dispatched")),
        itsm_ticket_id=values.get("itsm_ticket_id"),
    )
