"""
docker/mock-tickets/app.py
──────────────────────
MongoDB-backed mock of the ticketing system's Incident REST API, not a
generic ServiceNow Table API. Reads/writes the MONGO_DB database (default db_tickets,
seeded by docker/seed/) via pymongo; MONGO_URL is required.

Routes (the /incident routes after create identify the incident by partnerId plus incidentId
or partnerIncidentId, in the query for GET and in the JSON body otherwise; errors are
TicketsRestException-shaped):
  POST  /incident                   create (needs partnerId, partnerIncidentId, channel,
                                    description, short_description)
  GET   /incident                   one incident
  PATCH /incident                   update fields
  PATCH /incident/addWorknote       internal note        PATCH /incident/addComment  public
  PATCH /incident/addAttachment     base64 files         PATCH /incident/resolve | /reopen
  GET   /api/tickets/table/kb       knowledge search (LIKE terms of `query`, `limit` hits)
"""

import base64
import binascii
import os
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from pymongo import MongoClient

# ── DB connection ─────────────────────────────────────────────────────────────

MONGO_URL = os.environ["MONGO_URL"]
MONGO_DB = os.environ.get("MONGO_DB", "db_tickets")

_mongo = MongoClient(MONGO_URL)
db = _mongo[MONGO_DB]

app = FastAPI(title="Mock Ticket System", version="1.0.0")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex


def _clean(doc: dict) -> dict:
    """Remove MongoDB _id before returning to client."""
    doc.pop("_id", None)
    return doc


def _next_incident_number() -> str:
    count = db["incidents"].count_documents({})
    return f"INC{str(count + 10001).zfill(7)}"


# ── Incidents (ticketing-system Incident REST API) ──────────────────────────


def _metadata(partner_id: str | None) -> dict:
    return {"config": partner_id, "partnerId": partner_id, "server_system_time": _now()}


def _error(status: int, message: str) -> HTTPException:
    return HTTPException(status, detail={"name": "TicketsRestException", "message": message, "status": status})


def _require(body: dict, *fields: str) -> None:
    for field in fields:
        if not body.get(field):
            raise _error(400, f"'{field}' not specified")


def _find_incident(partner_id: str | None, incident_id: str | None, partner_incident_id: str | None) -> dict:
    if not partner_id:
        raise _error(400, "'partnerId' not specified")
    if not incident_id and not partner_incident_id:
        raise _error(400, "'incidentId' or 'partnerIncidentId' not specified")

    or_clauses = []
    if incident_id:
        or_clauses.append({"incidentId": incident_id})
    if partner_incident_id:
        or_clauses.append({"partnerIncidentId": partner_incident_id})

    record = db["incidents"].find_one({"partnerId": partner_id, "$or": or_clauses})
    if not record:
        raise HTTPException(404, detail={"name": "TicketsRestException", "message": "Incident not found", "status": 404})
    return record


@app.post("/incident", status_code=201)
async def create_incident(req: Request):
    """Create an incident. 400 unless partnerId, partnerIncidentId, channel, description and
    short_description are set, or when an attachment's content is not base64. The record gets a
    new incidentId and INC number, state 1 (New), and no category or assignment_group (only
    update_incident sets those). Returns 201 with the {metadata, message, data} envelope."""
    body = await req.json()
    _require(body, "partnerId", "partnerIncidentId", "channel", "description", "short_description")

    incident_id = _new_id()
    record = {
        "incidentId": incident_id,
        "number": _next_incident_number(),
        "partnerId": body["partnerId"],
        "partnerIncidentId": body["partnerIncidentId"],
        "channel": body["channel"],
        "description": body["description"],
        "short_description": body["short_description"],
        "location": body.get("location"),
        "cmdb_ci": body.get("cmdb_ci"),
        "causing_ci": body.get("causing_ci"),
        "state": 1,  # New
        "opened_at": _now(),
        "sys_updated_on": _now(),
        "resolved_at": None,
        "opened_by": {"first_name": "Integration", "last_name": "Bot", "user_name": "integration.bot"},
        # Not part of the Incident REST API's create payload -- the ticketing system has
        # no category/assignment_group field on create, so these start unset
        # and are only ever populated via update_incident (see that route's
        # `updatable` set below), standing in for a human categorizing the
        # ticket -- `scripts/feedback_events.py reconcile` diffs against these.
        "category": None,
        "assignment_group": None,
        "attachments": [],
        "worknotes": [],
    }

    for attachment in body.get("attachments") or []:
        try:
            base64.b64decode(attachment["content"], validate=True)
        except (binascii.Error, KeyError):
            raise _error(400, f"content of attachment {attachment.get('fileName')} is not valid base64.")
        record["attachments"].append(
            {
                "filename": attachment["fileName"],
                "content_type": attachment["content_type"],
                "download_url": f"/incident/{incident_id}/attachments/{_new_id()}",
                "sys_id": _new_id(),
            }
        )

    db["incidents"].insert_one(record)
    return {
        "metadata": _metadata(record["partnerId"]),
        "message": f"Incident {incident_id} created.",
        "data": _clean(record),
    }


@app.get("/incident")
async def get_incident(partnerId: str = "", incidentId: str = "", partnerIncidentId: str = ""):
    """One incident by partnerId plus incidentId or partnerIncidentId, given as query parameters;
    400 when they are missing, 404 when nothing matches."""
    record = _find_incident(partnerId or None, incidentId or None, partnerIncidentId or None)
    return {"metadata": _metadata(partnerId), "data": _clean(record)}


@app.patch("/incident")
async def update_incident(req: Request):
    """Set the body's fields among short_description, description, location, cmdb_ci, causing_ci and
    the extension fields category and assignment_group; other keys are ignored. Returns the updated
    incident."""
    body = await req.json()
    record = _find_incident(body.get("partnerId"), body.get("incidentId"), body.get("partnerIncidentId"))

    updatable = (
        "short_description",
        "description",
        "location",
        "cmdb_ci",
        "causing_ci",
        # Extension fields, not in the Incident REST API's base set --
        # see the create route's comment above.
        "category",
        "assignment_group",
    )
    updates = {k: v for k, v in body.items() if k in updatable}
    updates["sys_updated_on"] = _now()
    db["incidents"].update_one({"incidentId": record["incidentId"]}, {"$set": updates})

    record = db["incidents"].find_one({"incidentId": record["incidentId"]})
    return {
        "metadata": _metadata(body.get("partnerId")),
        "message": f"Incident {record['incidentId']} updated.",
        "data": _clean(record),
    }


@app.patch("/incident/addWorknote")
async def add_worknote(req: Request):
    """Append the body's `worknote` (required, 400 otherwise) as an internal work note."""
    body = await req.json()
    record = _find_incident(body.get("partnerId"), body.get("incidentId"), body.get("partnerIncidentId"))
    if not body.get("worknote"):
        raise _error(400, "No worknote found in request body.")

    entry = {
        "element": "work_notes",
        "sys_created_by": "integration.bot",
        "sys_created_on": _now(),
        "sys_id": _new_id(),
        "value": body["worknote"],
    }
    db["incidents"].update_one(
        {"incidentId": record["incidentId"]},
        {"$push": {"worknotes": entry}, "$set": {"sys_updated_on": _now()}},
    )
    record = db["incidents"].find_one({"incidentId": record["incidentId"]})
    return {
        "metadata": _metadata(body.get("partnerId")),
        "message": f"Incident {record['incidentId']} updated.",
        "data": _clean(record),
    }


@app.patch("/incident/addComment")
async def add_comment(req: Request):
    """Append the body's `comment` (required, 400 otherwise) as a customer-visible comment. It is
    stored in the same worknotes array as the work notes, with element "comments"."""
    body = await req.json()
    record = _find_incident(body.get("partnerId"), body.get("incidentId"), body.get("partnerIncidentId"))
    if not body.get("comment"):
        raise _error(400, "No comment found in request body.")

    entry = {
        "element": "comments",
        "sys_created_by": "integration.bot",
        "sys_created_on": _now(),
        "sys_id": _new_id(),
        "value": body["comment"],
    }
    db["incidents"].update_one(
        {"incidentId": record["incidentId"]},
        {"$push": {"worknotes": entry}, "$set": {"sys_updated_on": _now()}},
    )
    record = db["incidents"].find_one({"incidentId": record["incidentId"]})
    return {
        "metadata": _metadata(body.get("partnerId")),
        "message": f"Incident {record['incidentId']} updated.",
        "data": _clean(record),
    }


@app.patch("/incident/addAttachment")
async def add_attachment(req: Request):
    """Append the body's `attachments` (each {fileName, content_type, content in base64}); 400 when
    a
    content is not valid base64. Only the metadata is stored, not the file."""
    body = await req.json()
    record = _find_incident(body.get("partnerId"), body.get("incidentId"), body.get("partnerIncidentId"))

    new_attachments = []
    for attachment in body.get("attachments") or []:
        try:
            base64.b64decode(attachment["content"], validate=True)
        except (binascii.Error, KeyError):
            raise _error(400, f"content of attachment {attachment.get('fileName')} is not valid base64.")
        new_attachments.append(
            {
                "filename": attachment["fileName"],
                "content_type": attachment["content_type"],
                "download_url": f"/incident/{record['incidentId']}/attachments/{_new_id()}",
                "sys_id": _new_id(),
            }
        )

    db["incidents"].update_one(
        {"incidentId": record["incidentId"]},
        {"$push": {"attachments": {"$each": new_attachments}}, "$set": {"sys_updated_on": _now()}},
    )
    record = db["incidents"].find_one({"incidentId": record["incidentId"]})
    return {
        "metadata": _metadata(body.get("partnerId")),
        "message": f"Incident {record['incidentId']} updated.",
        "data": _clean(record),
    }


@app.patch("/incident/resolve")
async def resolve_incident(req: Request):
    """Set state 6 (Resolved) and resolved_at, and append the body's `worknote` (required)."""
    body = await req.json()
    record = _find_incident(body.get("partnerId"), body.get("incidentId"), body.get("partnerIncidentId"))
    if not body.get("worknote"):
        raise _error(400, "No worknote found in request body.")

    entry = {
        "element": "work_notes",
        "sys_created_by": "integration.bot",
        "sys_created_on": _now(),
        "sys_id": _new_id(),
        "value": body["worknote"],
    }
    db["incidents"].update_one(
        {"incidentId": record["incidentId"]},
        {
            "$push": {"worknotes": entry},
            "$set": {"state": 6, "resolved_at": _now(), "sys_updated_on": _now()},
        },
    )
    record = db["incidents"].find_one({"incidentId": record["incidentId"]})
    return {
        "metadata": _metadata(body.get("partnerId")),
        "message": f"Incident {record['incidentId']} resolved.",
        "data": _clean(record),
    }


@app.patch("/incident/reopen")
async def reopen_incident(req: Request):
    """Set state 2 and clear resolved_at, and append the body's `worknote` (required). The
    contract's
    precondition, that the incident is currently Resolved, is not enforced."""
    body = await req.json()
    record = _find_incident(body.get("partnerId"), body.get("incidentId"), body.get("partnerIncidentId"))
    if not body.get("worknote"):
        raise _error(400, "No worknote found in request body.")

    # Contract precondition: incident must currently be Resolved (state=6).
    # Not enforced here, a settled decision (full behavioral fidelity isn't
    # worth building while this stays a permanent mock).
    entry = {
        "element": "work_notes",
        "sys_created_by": "integration.bot",
        "sys_created_on": _now(),
        "sys_id": _new_id(),
        "value": body["worknote"],
    }
    db["incidents"].update_one(
        {"incidentId": record["incidentId"]},
        {"$push": {"worknotes": entry}, "$set": {"state": 2, "resolved_at": None, "sys_updated_on": _now()}},
    )
    record = db["incidents"].find_one({"incidentId": record["incidentId"]})
    return {
        "metadata": _metadata(body.get("partnerId")),
        "message": f"Incident {record['incidentId']} reopened.",
        "data": _clean(record),
    }


# ── Knowledge Base ────────────────────────────────────────────────────────────


@app.get("/api/tickets/table/kb")
async def search_kb(query: str = "", limit: int = 5):
    """Search of the ticketing system's own KB table. Each term of `query` of the form
    <field>LIKE<text> (terms separated by ^ or spaces) adds <text> to one case-insensitive regex
    over the short_description and text of published, active articles; at most `limit` hits. A
    query without LIKE terms returns the first published, active articles."""
    # Extract LIKE terms from query
    terms = []
    for part in query.replace("^", " ").split():
        if "LIKE" in part:
            terms.append(part.split("LIKE")[-1].lower())

    if terms:
        regex = "|".join(terms)
        results = list(
            db["kb_articles"]
            .find(
                {
                    "$and": [
                        {"workflow_state": "published"},
                        {"active": True},
                        {
                            "$or": [
                                {
                                    "short_description": {
                                        "$regex": regex,
                                        "$options": "i",
                                    }
                                },
                                {"text": {"$regex": regex, "$options": "i"}},
                            ]
                        },
                    ]
                }
            )
            .limit(limit)
        )
    else:
        results = list(
            db["kb_articles"]
            .find({"workflow_state": "published", "active": True})
            .limit(limit)
        )

    return {"result": [_clean(doc) for doc in results]}
