"""
tests/lib/test_tickets_client.py
──────────────────────────────────
TicketsClient after the ITSM-integration contract migration.

Knowledge-base slice: verifies TicketsClient.search_kb() has been retired
(KnowledgeClient is now the sole KB path -- see agent/knowledge.py) and that
the new `transport` test seam on __init__ actually routes requests through an
injected transport instead of a real socket.

Incident slice: one test per new incident method, against a stub app that
mimics docker/mock-tickets/app.py's shapes closely enough to exercise
TicketsClient's request construction without needing live Mongo (full
route-table behavior is covered separately by tests/docker/test_mock_tickets.py).
"""

import asyncio
import json

import httpx

from lib.tickets_client import TicketsClient
from src.schema.app_config import AuthConfig, TicketsConfig
from tests.conftest import checked

_CFG = TicketsConfig(
    base_url="http://tickets.test",
    auth=AuthConfig(type="basic", username="bot", password="secret", token=""),
    partner_id="SystemX",
)


def _client(handler) -> TicketsClient:
    return TicketsClient(_CFG, transport=httpx.MockTransport(handler))


def test_search_kb_removed():
    """search_kb() is retired -- TicketsClient is not the KB path anymore,
    KnowledgeClient is."""
    assert not hasattr(TicketsClient, "search_kb"), "search_kb() is retired; KnowledgeClient is the KB path"


def test_get_groups_removed():
    """get_groups()/get_group_members() are retired outright -- group listing
    is now Squid-backed (agent/support.py), member-roster lookup has no
    replacement at all (a settled decision of the contract migration)."""
    violations: list[str] = []
    for method in ("get_groups", "get_group_members"):
        with checked(violations, method):
            if hasattr(TicketsClient, method):
                violations.append(f"{method}: the retired group method must not exist on TicketsClient anymore")

    if violations:
        raise AssertionError(
            f"Validation def TicketsClient (retired group methods) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_transport_seam_routes_requests_in_process():
    """The transport= kwarg added to __init__ actually reaches httpx.AsyncClient
    -- every later phase's tests depend on this to point the client at an
    in-process mock app instead of a real socket."""
    violations: list[str] = []
    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"metadata": {}, "data": {}})

    client = _client(handler)
    try:
        result = asyncio.run(client.get_incident(partner_id="SystemX", partner_incident_id="pid-1"))
    finally:
        asyncio.run(client.aclose())

    with checked(violations, "stub_transport_response_come_back"):
        if not (result == {"metadata": {}, "data": {}}):
            violations.append(f"stub_transport_response_come_back: the stub transport's response must come back, got {result!r}")
    with checked(violations, "request_go_through_injected_transport"):
        if not (seen_urls and seen_urls[0].startswith(f"{_CFG.base_url}/incident")):
            violations.append(f"request_go_through_injected_transport: the request must go through the injected transport to the incident route, got {seen_urls!r}")

    if violations:
        raise AssertionError(
            f"Validation def transport_seam_routes_requests_in_process failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_basic_auth_header_sent():
    """__init__'s auth-header construction (Basic-only, as all three
    integration contracts specify) reaches the outgoing request headers."""
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"metadata": {}, "data": {}})

    client = _client(handler)
    try:
        asyncio.run(client.get_incident(partner_id="SystemX", partner_incident_id="pid-1"))
    finally:
        asyncio.run(client.aclose())

    assert captured["authorization"] and captured["authorization"].startswith("Basic "), (
        f"auth type 'basic' must send a Basic Authorization header, got {captured['authorization']!r}"
    )


# ── Incident methods ─────────────────────────────────────────────────────────


def test_create_incident_sends_all_required_fields():
    violations: list[str] = []
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content)
        return httpx.Response(
            201,
            json={
                "metadata": {"config": "SystemX", "partnerId": "SystemX", "server_system_time": "now"},
                "message": "Incident inc123 created.",
                "data": {"incidentId": "inc123", "number": "INC0000123"},
            },
        )

    client = _client(handler)
    payload = {
        "partnerId": "SystemX",
        "partnerIncidentId": "pid-1",
        "channel": "vendor",
        "description": "d",
        "short_description": "sd long enough",
    }
    try:
        response = asyncio.run(client.create_incident(payload))
    finally:
        asyncio.run(client.aclose())

    with checked(violations, "create_incident_post_incident"):
        if not (captured["url"].endswith("/incident")):
            violations.append(f"create_incident_post_incident: create_incident must POST to /incident, got {captured['url']!r}")
    with checked(violations, "payload_sent_unchanged"):
        if not (captured["json"] == payload):
            violations.append(f"payload_sent_unchanged: the payload must be sent unchanged, got {captured['json']!r}")
    with checked(violations, "service_response_come_back"):
        if not (response["data"]["incidentId"] == "inc123"):
            violations.append(f"service_response_come_back: the service's response must come back, got {response!r}")

    if violations:
        raise AssertionError(
            f"Validation def create_incident_sends_all_required_fields failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_get_incident_missing_partner_id_yields_400():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"name": "TicketsRestException", "message": "'partnerId' not specified", "status": 400},
        )

    violations: list[str] = []
    client = _client(handler)
    try:
        with checked(violations, "service_400_surfaces"):
            try:
                asyncio.run(client.get_incident(partner_id="", partner_incident_id="pid-1"))
            except httpx.HTTPStatusError as raised:
                if raised.response.status_code != 400:
                    violations.append(f"service_400_surfaces: a missing partnerId 400 must surface on the raised error, got {raised.response.status_code}")
            else:
                violations.append("service_400_surfaces: a 400 must raise httpx.HTTPStatusError, returned normally")
    finally:
        asyncio.run(client.aclose())

    if violations:
        raise AssertionError(
            f"Validation def TicketsClient (400 status) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_incident_happy_path():
    violations: list[str] = []
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "metadata": {},
                "message": "Incident inc123 resolved.",
                "data": {"incidentId": "inc123", "state": 6},
            },
        )

    client = _client(handler)
    try:
        response = asyncio.run(
            client.resolve_incident(partner_id="SystemX", incident_id="inc123", worknote="fixed it")
        )
    finally:
        asyncio.run(client.aclose())

    with checked(violations, "resolve_incident_post_incident_resolve"):
        if not (captured["url"].endswith("/incident/resolve")):
            violations.append(f"resolve_incident_post_incident_resolve: resolve_incident must POST to /incident/resolve, got {captured['url']!r}")
    with checked(violations, "worknote_sent"):
        if not (captured["json"]["worknote"] == "fixed it"):
            violations.append(f"worknote_sent: the worknote must be sent, got {captured['json']!r}")
    with checked(violations, "service_response_come_back"):
        if not (response["data"]["state"] == 6):
            violations.append(f"service_response_come_back: the service's response must come back, got {response!r}")

    if violations:
        raise AssertionError(
            f"Validation def resolve_incident_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_incident_missing_worknote_yields_400():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"name": "TicketsRestException", "message": "No worknote found in request body.", "status": 400},
        )

    violations: list[str] = []
    client = _client(handler)
    try:
        with checked(violations, "service_400_surfaces"):
            try:
                asyncio.run(
                    client.resolve_incident(partner_id="SystemX", incident_id="inc123", worknote="")
                )
            except httpx.HTTPStatusError as raised:
                if raised.response.status_code != 400:
                    violations.append(f"service_400_surfaces: a missing-worknote 400 must surface on the raised error, got {raised.response.status_code}")
            else:
                violations.append("service_400_surfaces: a 400 must raise httpx.HTTPStatusError, returned normally")
    finally:
        asyncio.run(client.aclose())

    if violations:
        raise AssertionError(
            f"Validation def TicketsClient (400 status) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_reopen_incident_hits_reopen_path():
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200, json={"metadata": {}, "message": "reopened", "data": {"incidentId": "inc123", "state": 2}}
        )

    violations: list[str] = []
    response = None
    with checked(violations, "call_succeeds"):
        client = _client(handler)
        try:
            response = asyncio.run(
                client.reopen_incident(partner_id="SystemX", incident_id="inc123", worknote="reopening")
            )
        finally:
            asyncio.run(client.aclose())
    with checked(violations, "posts_to_reopen_path"):
        if len(seen_urls) != 1 or not seen_urls[0].endswith("/incident/reopen"):
            violations.append(
                f"posts_to_reopen_path: reopen_incident must POST once to /incident/reopen, "
                f"got {seen_urls!r}"
            )
    with checked(violations, "returns_service_response"):
        if response is None or response["data"]["state"] != 2:
            violations.append(
                f"returns_service_response: the service's response must come back, got {response!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def TicketsClient.reopen_incident failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_add_attachment_invalid_base64_yields_400():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "name": "TicketsRestException",
                "message": "content of attachment bad.png is not valid base64.",
                "status": 400,
            },
        )

    violations: list[str] = []
    client = _client(handler)
    try:
        with checked(violations, "service_400_surfaces"):
            try:
                asyncio.run(
                    client.add_attachment(
                        partner_id="SystemX",
                        incident_id="inc123",
                        attachments=[{"fileName": "bad.png", "content_type": "image/png", "content": "not-base64!!"}],
                    )
                )
            except httpx.HTTPStatusError as raised:
                if raised.response.status_code != 400:
                    violations.append(f"service_400_surfaces: an invalid-base64 400 must surface on the raised error, got {raised.response.status_code}")
            else:
                violations.append("service_400_surfaces: a 400 must raise httpx.HTTPStatusError, returned normally")
    finally:
        asyncio.run(client.aclose())

    if violations:
        raise AssertionError(
            f"Validation def TicketsClient (400 status) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
