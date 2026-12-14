"""
agent/incidents.py
────────────────────
Thin FastAPI router for the incident domain, shaped against the ticketing
system's own Incident REST API, as set by the ITSM-integration contract
migration.

Responsibilities:
  - Input validation via Pydantic schema
  - Calling TicketsClient methods via Depends()
  - Mapping httpx errors to HTTP responses
  - Presentation helpers (_format_conversation): pure functions, live here
    because they are presentation logic, not client logic

Incidents are addressed by partner_incident_id (our own id) in the URL, not
the ticketing system's internal incidentId/number; cfg.tickets.partner_id supplies the
partnerId identity every call needs.
"""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Depends, HTTPException

from agent.http_utils import http_error
from app.dependencies import get_tickets_client
from lib.tickets_client import TicketsClient
from src.config.app import cfg
from src.schema.app import (
    AddAttachmentRequest,
    AddCommentRequest,
    AddWorknoteRequest,
    APIResponse,
    CreateIncidentRequest,
    ResolveOrReopenRequest,
    UpdateIncidentFieldsRequest,
)

router = APIRouter()


# ── Presentation helpers ──────────────────────────────────────────────────────


def _format_conversation(turns: list, prefix: str) -> str:
    lines = [prefix]
    for t in turns:
        label = "👤 User" if t.speaker == "user" else "🤖 Bot"
        lines.append(f"  [{t.timestamp}] {label}: {t.message}")
    return "\n".join(lines)


# ── POST / ────────────────────────────────────────────────────────────────────


@router.post("/", status_code=201, response_model=APIResponse, summary="Create Incident (Req 1)")
async def create_incident(
    body: CreateIncidentRequest,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Create the incident, then fold conversation_history (if any) into a
    follow-up worknote -- the ticketing system's contract has no work_notes field on create."""
    payload = body.to_create_payload()
    try:
        record = (await sn.create_incident(payload))["data"]
        if body.conversation_history:
            note = _format_conversation(body.conversation_history, "[Bot Conversation]")
            record = (
                await sn.add_worknote(
                    partner_id=body.partner_id,
                    incident_id=record["incidentId"],
                    worknote=note,
                )
            )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record}


# ── GET /{partner_incident_id}/status ─────────────────────────────────────────


@router.get(
    "/{partner_incident_id}/status",
    response_model=APIResponse,
    summary="Get Ticket Status (Req 4)",
)
async def get_status(
    partner_incident_id: str,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Look up an incident by our own partner_incident_id and return a
    status-only summary; 404s if not found."""
    try:
        record = (
            await sn.get_incident(
                partner_id=cfg.tickets.partner_id, partner_incident_id=partner_incident_id
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    if not record:
        raise HTTPException(404, detail=f"Incident '{partner_incident_id}' not found")
    # assignment_group is a plain string on the incident record (set via
    # update_incident's category/assignment_group extension fields - see
    # docker/mock-tickets/app.py and scripts/feedback_events.py reconcile, which
    # compares it directly against a HeadPrediction.label string), not a
    # ServiceNow-style {name: ...} reference object.
    assignment_group = record.get("assignment_group")
    return {
        "result": {
            "incidentId": record.get("incidentId"),
            "number": record.get("number"),
            "state": record.get("state"),
            "assignment_group": assignment_group,
            "short_description": record.get("short_description"),
            "sys_updated_on": record.get("sys_updated_on"),
            "resolved_at": record.get("resolved_at"),
        }
    }


# ── GET /{partner_incident_id} ────────────────────────────────────────────────


@router.get("/{partner_incident_id}", response_model=APIResponse, summary="Get Full Incident")
async def get_incident(
    partner_incident_id: str,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Look up an incident by our own partner_incident_id and return the full
    ticketing-system record."""
    try:
        record = (
            await sn.get_incident(
                partner_id=cfg.tickets.partner_id, partner_incident_id=partner_incident_id
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record}


# ── PATCH /{partner_incident_id} ──────────────────────────────────────────────


@router.patch("/{partner_incident_id}", response_model=APIResponse, summary="Update Incident")
async def update_incident(
    partner_incident_id: str,
    body: UpdateIncidentFieldsRequest,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Apply only the fields set on body to the incident identified by
    partner_incident_id."""
    fields = body.model_dump(exclude_none=True)
    if not fields:
        raise HTTPException(400, detail="No fields to update")
    try:
        record = (
            await sn.update_incident(
                partner_id=cfg.tickets.partner_id,
                partner_incident_id=partner_incident_id,
                fields=fields,
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record}


# ── POST /{partner_incident_id}/worknotes ─────────────────────────────────────


@router.post(
    "/{partner_incident_id}/worknotes",
    response_model=APIResponse,
    summary="Add Worknote (Req 6)",
)
async def add_worknote(
    partner_incident_id: str,
    body: AddWorknoteRequest,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Worknotes are internal-only -- visible to the ticket handler, never the
    end customer."""
    try:
        record = (
            await sn.add_worknote(
                partner_id=cfg.tickets.partner_id,
                partner_incident_id=partner_incident_id,
                worknote=body.worknote,
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record}


# ── POST /{partner_incident_id}/comments ──────────────────────────────────────


@router.post(
    "/{partner_incident_id}/comments",
    response_model=APIResponse,
    summary="Add Comment",
)
async def add_comment(
    partner_incident_id: str,
    body: AddCommentRequest,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Comments are client-visible -- distinct from worknotes."""
    try:
        record = (
            await sn.add_comment(
                partner_id=cfg.tickets.partner_id,
                partner_incident_id=partner_incident_id,
                comment=body.comment,
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record}


# ── POST /{partner_incident_id}/attachments ───────────────────────────────────


@router.post(
    "/{partner_incident_id}/attachments",
    response_model=APIResponse,
    summary="Add Attachment",
)
async def add_attachment(
    partner_incident_id: str,
    body: AddAttachmentRequest,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Attach base64-encoded files to the incident with this partner incident id (the
    caller's own id); returns the updated incident record. Upstream errors keep their HTTP
    status."""
    try:
        record = (
            await sn.add_attachment(
                partner_id=cfg.tickets.partner_id,
                partner_incident_id=partner_incident_id,
                attachments=[a.model_dump() for a in body.attachments],
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record}


# ── POST /{partner_incident_id}/resolve ───────────────────────────────────────


@router.post(
    "/{partner_incident_id}/resolve",
    response_model=APIResponse,
    summary="Resolve Incident",
)
async def resolve_incident(
    partner_incident_id: str,
    body: ResolveOrReopenRequest,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Resolve the incident with this partner incident id, with the required worknote;
    returns the updated incident record."""
    try:
        record = (
            await sn.resolve_incident(
                partner_id=cfg.tickets.partner_id,
                partner_incident_id=partner_incident_id,
                worknote=body.worknote,
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record}


# ── POST /{partner_incident_id}/reopen ────────────────────────────────────────


@router.post(
    "/{partner_incident_id}/reopen",
    response_model=APIResponse,
    summary="Reopen Incident",
)
async def reopen_incident(
    partner_incident_id: str,
    body: ResolveOrReopenRequest,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Reopen the resolved incident with this partner incident id, with the required
    worknote; returns the updated incident record."""
    try:
        record = (
            await sn.reopen_incident(
                partner_id=cfg.tickets.partner_id,
                partner_incident_id=partner_incident_id,
                worknote=body.worknote,
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record}


# ── GET /{partner_incident_id}/worknotes ──────────────────────────────────────


@router.get(
    "/{partner_incident_id}/worknotes",
    response_model=APIResponse,
    summary="Retrieve Worknotes (Req 6)",
)
async def get_worknotes(
    partner_incident_id: str,
    sn: TicketsClient = Depends(get_tickets_client),
) -> dict:
    """Fetch the incident's worknotes -- folded into the incident record
    itself under the real contract, not a separate journal endpoint."""
    try:
        record = (
            await sn.get_incident(
                partner_id=cfg.tickets.partner_id, partner_incident_id=partner_incident_id
            )
        )["data"]
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    return {"result": record.get("worknotes", [])}
