"""
tests/agent/test_incidents_router.py
────────────────────────────────────
FastAPI-level coverage for agent/incidents.py's rewritten ticketing-system-shaped
incident routes, with get_tickets_client
overridden to an ASGI-transported TicketsClient pointed at
tests/agent/conftest.py's tickets_service_app (a real docker/mock-tickets/app.py
FastAPI app backed by mongomock) -- no real Tickets service, no live MongoDB.
"""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_tickets_client
from app.main import app
from lib.tickets_client import TicketsClient
from src.config.app import cfg
from tests.conftest import checked


@pytest.fixture
def test_client(tickets_service_app, monkeypatch):
    # The routes look incidents up by cfg.tickets.partner_id, which
    # config.yaml.example leaves empty; pin it to the partnerId the
    # incidents below are created with.
    monkeypatch.setattr(cfg.tickets, "partner_id", "SystemX")

    def _override():
        return TicketsClient(cfg.tickets, transport=httpx.ASGITransport(app=tickets_service_app))

    app.dependency_overrides[get_tickets_client] = _override
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_tickets_client, None)


def _create_payload(**overrides):
    payload = {
        "partner_id": "SystemX",
        "channel": "vendor",
        "description": "d",
        "short_description": "sd long enough",
    }
    payload.update(overrides)
    return payload


def test_create_incident_with_conversation_history_appends_worknote(test_client):
    violations: list[str] = []
    body = _create_payload(
        conversation_history=[
            {"timestamp": "2024-01-01 00:00:00", "speaker": "user", "message": "cannot log in"},
        ]
    )
    resp = test_client.post("/incidents/", json=body)
    with checked(violations, "incident_creation_succeed"):
        if not (resp.status_code == 201):
            violations.append(f"incident_creation_succeed: incident creation must succeed, got {resp.status_code}")
    data = resp.json()["result"]
    with checked(violations, "conversation_history_produce_exactly_one"):
        if not (len(data["worknotes"]) == 1):
            violations.append("conversation_history_produce_exactly_one: conversation_history must produce exactly one worknote")
    with checked(violations, "worknote_contain_conversation_history"):
        if not ("cannot log in" in data["worknotes"][0]["value"]):
            violations.append("worknote_contain_conversation_history: the worknote must contain the conversation history's message text")

    if violations:
        raise AssertionError(
            f"Validation def create_incident_with_conversation_history_appends_worknote failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_get_incident_by_partner_incident_id(test_client):
    violations: list[str] = []
    created = test_client.post("/incidents/", json=_create_payload()).json()["result"]
    resp = test_client.get(f"/incidents/{created['partnerIncidentId']}")
    with checked(violations, "lookup_by_partnerincidentid_succeed"):
        if not (resp.status_code == 200):
            violations.append(f"lookup_by_partnerincidentid_succeed: lookup by partnerIncidentId must succeed, got {resp.status_code}")
    with checked(violations, "looked_up_incident_one_just_created"):
        if not (resp.json()["result"]["incidentId"] == created["incidentId"]):
            violations.append("looked_up_incident_one_just_created: the looked-up incident must be the one just created")

    if violations:
        raise AssertionError(
            f"Validation def get_incident_by_partner_incident_id failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_get_status_trims_fields(test_client):
    violations: list[str] = []
    created = test_client.post("/incidents/", json=_create_payload()).json()["result"]
    resp = test_client.get(f"/incidents/{created['partnerIncidentId']}/status")
    with checked(violations, "status_lookup_succeed"):
        if not (resp.status_code == 200):
            violations.append(f"status_lookup_succeed: status lookup must succeed, got {resp.status_code}")
    result = resp.json()["result"]
    with checked(violations, "status_payload_trimmed_exactly"):
        if not (set(result) == {
                "incidentId",
                "number",
                "state",
                "assignment_group",
                "short_description",
                "sys_updated_on",
                "resolved_at",
            }):
            violations.append(f"status_payload_trimmed_exactly: status payload must be trimmed to exactly the documented field set, got {set(result)!r}")

    if violations:
        raise AssertionError(
            f"Validation def get_status_trims_fields failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_incident_flips_state(test_client):
    violations: list[str] = []
    created = test_client.post("/incidents/", json=_create_payload()).json()["result"]
    resp = test_client.post(
        f"/incidents/{created['partnerIncidentId']}/resolve", json={"worknote": "fixed"}
    )
    with checked(violations, "resolve_succeed"):
        if not (resp.status_code == 200):
            violations.append(f"resolve_succeed: resolve must succeed, got {resp.status_code}")
    with checked(violations, "resolving_incident_set_state_6_resolved"):
        if not (resp.json()["result"]["state"] == 6):
            violations.append("resolving_incident_set_state_6_resolved: resolving an incident must set state to 6 (resolved)")

    if violations:
        raise AssertionError(
            f"Validation def resolve_incident_flips_state failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_incident_missing_worknote_propagates_400(test_client):
    created = test_client.post("/incidents/", json=_create_payload()).json()["result"]
    # Pydantic requires the `worknote` key but not a non-empty string -- an
    # empty string clears Pydantic validation and reaches the mock's own
    # body-content check, exercising the httpx.HTTPStatusError -> http_error()
    # propagation path.
    resp = test_client.post(f"/incidents/{created['partnerIncidentId']}/resolve", json={"worknote": ""})
    assert resp.status_code == 400, (
        f"an empty worknote must propagate the mock's HTTPStatusError as a 400, got {resp.status_code}"
    )


def test_worknotes_route_reads_from_incident_record(test_client):
    violations: list[str] = []
    created = test_client.post("/incidents/", json=_create_payload()).json()["result"]
    test_client.post(f"/incidents/{created['partnerIncidentId']}/worknotes", json={"worknote": "context"})
    resp = test_client.get(f"/incidents/{created['partnerIncidentId']}/worknotes")
    with checked(violations, "worknotes_lookup_succeed"):
        if not (resp.status_code == 200):
            violations.append(f"worknotes_lookup_succeed: worknotes lookup must succeed, got {resp.status_code}")
    with checked(violations, "worknote_just_posted_appear_worknotes"):
        if not (any(w["value"] == "context" for w in resp.json()["result"])):
            violations.append("worknote_just_posted_appear_worknotes: the worknote just posted must appear in the worknotes list")

    if violations:
        raise AssertionError(
            f"Validation def worknotes_route_reads_from_incident_record failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
