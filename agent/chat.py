"""
agent/chat.py
─────────────
Thin FastAPI wrapper over agent.graph.graph's ainvoke/aget_state/aupdate_state
sequence: the "production-shaped" front door onto the compiled orchestrator
graph (a chat HTTP endpoint rather than a local REPL). `session_id`
is used directly as the LangGraph `thread_id`, so the checkpointer keys
conversations correctly.

Uses the async graph API throughout: enrichment_node/dispatch_node are async
(the concurrent enrichment fan-out), and this installed langgraph version raises
TypeError ("No synchronous function provided") if a graph containing an
async-only node is driven via the sync invoke()/get_state()/update_state()
methods at all: ainvoke()/aget_state()/aupdate_state() are required, not just
preferred, once any node lacks a sync implementation.
"""

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException

from agent import settings, tools
from agent.graph import graph
from agent.ticket_nodes import customer_edit, draft_ticket_fields
from agent.timing import current_node_path
from agent.timing_log import append_timing_event
from agent.trace import build_trace, trace_head
from agent.uncertainty import calibrated_response
from lib.llm_client import LLMCallStats, current_llm_calls
from lib.system_one_client import SystemOneCallStats, current_system_one_calls
from src.config.app import cfg
from src.schema.app import ConversationTurn
from src.schema.chat import (
    ChatMessageRequest,
    ChatMessageResponse,
    ChatReviewRequest,
    ChatSelfHelpRequest,
    ChatTraceResponse,
    CompareRequest,
    CompareResponse,
)
from src.schema.timing import TimingEvent

router = APIRouter()


def _require_demo_trace() -> None:
    if not cfg.gateway.demo_trace:
        raise HTTPException(404, detail="Not found.")


@router.get("/backends", summary="Classifier backends a conversation may choose")
async def list_backends() -> dict:
    """config model.backends, plus the model service's own listing (which are loaded) when it
    answers. An empty list means the deployment offers no choice."""
    service: dict | None = None
    if cfg.model.backends:
        try:
            response = await tools.model_http().get("/backends", timeout=settings.BACKENDS_TIMEOUT_SECONDS)
            response.raise_for_status()
            service = response.json()
        except httpx.HTTPError:
            service = None
    return {"backends": cfg.model.backends, "service": service}


@router.post(
    "/compare",
    response_model=CompareResponse,
    summary="Classify one text with every configured backend (demo)",
)
async def compare_backends(body: CompareRequest) -> CompareResponse:
    """The same text through every backend in config model.backends, one after the other
    (the model service keeps only a few backends resident, so parallel calls would only make
    it swap). Enabled with gateway.demo_trace."""
    _require_demo_trace()
    out = CompareResponse(text=body.text)
    for backend in cfg.model.backends:
        try:
            response = await tools.predict_ticket.ainvoke({"user_message": body.text, "backend": backend})
        except httpx.HTTPError as exc:
            out.errors[backend] = f"{type(exc).__name__}: {exc}"
            continue
        # The same temperature scaling as the conversation's gate (agent/nodes.py).
        response = calibrated_response(response)
        out.results[backend] = [trace_head(head, pred) for head, pred in response.predictions.items()]
    return out


async def _invoke_with_deadline(
    payload: dict | None, config: dict, session_id: str
) -> dict[str, Any]:
    """Wraps graph.ainvoke in a hard wall-clock budget
    (cfg.gateway.turn_deadline_seconds): the backstop for a hang the
    circuit breaker/retry layer (lib/resilience.py) didn't catch. Every node
    in this graph already catches its own I/O failures and degrades
    gracefully (see agent/nodes.py's module docstring), so a genuine
    asyncio.TimeoutError here means something is stuck well beyond that,
    not a case to retry from inside this request. LangGraph's checkpointer
    persists after each node that DID complete, so the same session_id is
    safe to retry via a fresh request.

    Also logs one end-to-end TimingEvent (node="__turn__") per call, the
    KPI harness's end-to-end latency at the HTTP layer. agent/timing.py's
    per-node TimingEvents already cover individual node latency; this is the
    HTTP-layer number nothing else captures (the whole request, including
    LangGraph's own dispatch/checkpoint overhead between nodes). The
    node_path/LLM-call/System-One-call ContextVars are set to fresh objects at the top of
    every call, so a timeout or exception here still leaves whatever was
    recorded up to that point queryable in the `finally` -- and never leaks
    into the NEXT request on this task (a fresh object every call is what
    actually resets it; reusing one would keep accumulating across requests
    that share a task)."""
    node_path_token = current_node_path.set([])
    llm_calls_token = current_llm_calls.set(LLMCallStats())
    system_one_calls_token = current_system_one_calls.set(SystemOneCallStats())
    start = time.perf_counter()
    try:
        return await asyncio.wait_for(
            graph.ainvoke(payload, config), timeout=cfg.gateway.turn_deadline_seconds
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            504,
            detail=(
                "The request took too long to process. Your session was not lost — "
                "please try again."
            ),
        ) from exc
    finally:
        duration_ms = (time.perf_counter() - start) * 1000
        node_path = current_node_path.get()
        llm_calls = current_llm_calls.get()
        system_one_calls = current_system_one_calls.get()
        current_node_path.reset(node_path_token)
        current_llm_calls.reset(llm_calls_token)
        current_system_one_calls.reset(system_one_calls_token)
        await append_timing_event(
            TimingEvent(
                node="__turn__",
                session_id=session_id,
                duration_ms=duration_ms,
                timestamp=datetime.now(timezone.utc),
                node_path=node_path,
                llm_call_count=llm_calls.calls if llm_calls else None,
                system_one_call_count=system_one_calls.calls if system_one_calls else None,
            )
        )


async def _to_response(session_id: str, result: dict) -> ChatMessageResponse:
    """The turn's ChatMessageResponse: graph outputs from `result`, paused-at flags from
    the checkpointed state's next node."""
    state = await graph.aget_state({"configurable": {"thread_id": session_id}})
    awaiting_review = state.next in (("human_review",), ("manual_review",))
    draft_title, draft_description = draft_ticket_fields(state.values) if awaiting_review else (None, None)
    return ChatMessageResponse(
        session_id=session_id,
        agent_message=result.get("agent_message"),
        # The draft review and the manual submission after an escalation are the
        # same yes/no to the caller, answered through the same endpoint.
        awaiting_review=awaiting_review,
        draft_title=draft_title,
        draft_description=draft_description,
        manual_submission=state.next == ("manual_review",),
        awaiting_self_help=state.next == ("self_help_review",),
        resolved_without_ticket=result.get("self_help_resolved") is True,
        draft_solution=result.get("draft_solution"),
        dispatched=result.get("dispatched", False),
        itsm_ticket_id=result.get("itsm_ticket_id"),
        dispatch_error=result.get("dispatch_error"),
        escalated=result.get("escalated", False),
    )


@router.post(
    "/{session_id}/message",
    response_model=ChatMessageResponse,
    summary="Send a chat message to the orchestrator",
)
async def send_message(session_id: str, body: ChatMessageRequest):
    """Run one user turn through the agent (a new session id starts a conversation). 409
    while the session awaits a review or self-help answer, or when `backend` differs from the
    one the session started with; 422 for a backend this deployment does not offer; 504 when
    the turn exceeds the gateway's deadline (the session is kept, retry)."""
    config = {"configurable": {"thread_id": session_id}}
    # review_draft/answer_self_help both check state.next before resuming a
    # paused thread; this endpoint didn't, so a plain message sent while the
    # graph is paused at human_review/self_help_review would resume execution
    # with no approval/decision ever injected -- exactly the "should not
    # reach graph routing, but guard" case route_after_human_review/
    # route_after_self_help's own defensive None-branches call out
    # (agent/graph.py). Reject the same way the sibling endpoints do instead.
    state = await graph.aget_state(config)
    if state.next in (("human_review",), ("self_help_review",), ("manual_review",)):
        raise HTTPException(
            409,
            detail=(
                "This session is awaiting a review/self-help response, not a new message. "
                "Use POST .../review or POST .../self-help instead."
            ),
        )
    payload: dict[str, Any] = {"session_id": session_id}
    if body.backend is not None:
        if body.backend not in cfg.model.backends:
            raise HTTPException(
                422,
                detail=f"Unknown backend {body.backend!r}; this deployment offers {cfg.model.backends}.",
            )
        chosen = (state.values or {}).get("model_backend")
        if (state.values or {}).get("chat_log") and chosen != body.backend:
            raise HTTPException(
                409, detail=f"This session is classified with {chosen!r}; start a new session to change it."
            )
        payload["model_backend"] = body.backend
    turn = ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(),
        speaker="user",
        message=body.message,
    )
    payload["chat_log"] = [turn]
    result = await _invoke_with_deadline(payload, config, session_id)
    return await _to_response(session_id, result)


@router.get(
    "/{session_id}/trace",
    response_model=ChatTraceResponse,
    summary="What the graph ran and decided in this session (demo)",
)
async def trace(session_id: str) -> ChatTraceResponse:
    """The node path and per-head gates of one conversation, read from the checkpointer.
    Enabled with gateway.demo_trace; 404 otherwise and for an unknown session."""
    _require_demo_trace()
    config = {"configurable": {"thread_id": session_id}}
    state = await graph.aget_state(config)
    if not state.values:
        raise HTTPException(404, detail="Unknown session.")
    # aget_state_history yields newest first; the path reads oldest first.
    history = [snapshot.next async for snapshot in graph.aget_state_history(config)]
    return build_trace(session_id, state.values, reversed(history))


@router.post(
    "/{session_id}/review",
    response_model=ChatMessageResponse,
    summary="Approve (optionally edited) or reject the current draft (human-in-the-loop)",
)
async def review_draft(session_id: str, body: ChatReviewRequest):
    """Answer the pending draft review (or manual-submission review) and continue the
    conversation. An approval may carry the customer's edit of the ticket's title and
    description, which is then filed instead of the draft (and logged with the dispatch); a
    rejection carries the reason, and the assistant asks what should change and waits for the
    next message. 409 when nothing awaits review; 422 for an edited description left empty;
    504 when the turn exceeds the gateway's deadline."""
    config = {"configurable": {"thread_id": session_id}}
    state = await graph.aget_state(config)
    if state.next not in (("human_review",), ("manual_review",)):
        raise HTTPException(409, detail="No draft is currently awaiting review for this session.")
    update: dict[str, Any] = {"user_approved": body.approved, "user_feedback": body.feedback}
    if body.approved and (body.title is not None or body.description is not None):
        try:
            update |= customer_edit(state.values, body.title, body.description)
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
    await graph.aupdate_state(config, update)
    result = await _invoke_with_deadline(None, config, session_id)
    return await _to_response(session_id, result)


@router.post(
    "/{session_id}/self-help",
    response_model=ChatMessageResponse,
    summary="Answer whether the shown self-help articles resolved the issue",
)
async def answer_self_help(session_id: str, body: ChatSelfHelpRequest):
    """Answers the self-help offer; parallels review_draft
    exactly, pausing/resuming at self_help_review instead of human_review."""
    config = {"configurable": {"thread_id": session_id}}
    state = await graph.aget_state(config)
    if state.next != ("self_help_review",):
        raise HTTPException(
            409, detail="No self-help offer is currently awaiting a response for this session."
        )
    await graph.aupdate_state(config, {"self_help_resolved": body.resolved})
    result = await _invoke_with_deadline(None, config, session_id)
    return await _to_response(session_id, result)
