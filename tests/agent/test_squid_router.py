"""tests/agent/test_squid_router.py
────────────────────────────────────
Light smoke test for agent/squid.py -- confirms the DI wiring (get_squid_client
-> SquidClient -> mock-squid) is reachable end to end. No deeper behavioral
test: the query construction itself is a placeholder pending
cfg.squid.routing_config_name being a real value (the routing configuration name is
not specified yet). Requires a live Mongo -- skips cleanly if docker-compose mongo isn't
running.

Also covers: routes against a stub client.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_squid_client
from app.main import app
from lib.squid_client import SquidClient
from src.config.app import cfg
from tests.conftest import checked


# ── routes against the Mongo-backed mock ──────────────────────────────────────────────────────


@pytest.fixture
def test_client(mock_squid_app):
    def _override():
        return SquidClient(cfg.squid, transport=httpx.ASGITransport(app=mock_squid_app.app))

    app.dependency_overrides[get_squid_client] = _override
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_squid_client, None)


@pytest.mark.requires_mongo
def test_routing_check_reaches_squid_and_returns_200(mock_squid_app, test_client):
    mock_squid_app.db[cfg.squid.routing_config_name].insert_one(
        {"sys_id": "rt001", "l1": "Network", "l2": "VPN", "assignment_group": "Network Operations"}
    )
    resp = test_client.get("/squid/routing-check", params={"l1": "Network", "l2": "VPN"})
    assert resp.status_code == 200, f"routing-check must reach squid and return 200, got {resp.status_code}"


# ── routes against a stub client ──────────────────────────────────────────────────────────────
#
# Unit-level tests for agent/squid.py's GET /squid/routing-check against a
# stubbed SquidClient (httpx.MockTransport) -- no live Mongo needed, unlike
# test_squid_router.py's end-to-end mock-squid-service test (requires_mongo,
# skipped in an environment with no docker-compose mongo running). Covers the
# query-construction and error-mapping branches those end-to-end tests never
# reach when skipped. mock_squid_app and squid_client_with come from tests/agent/conftest.py.


def test_routing_check_builds_combined_l1_l2_query(squid_client_with):
    violations: list[str] = []
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["encodedQuery"] = dict(request.url.params).get("encodedQuery")
        return httpx.Response(200, json={"data": [{"assignment_group": "Network Operations"}]})

    resp = squid_client_with(handler).get("/squid/routing-check", params={"l1": "Network", "l2": "VPN"})
    with checked(violations, "successful_routing_check_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"successful_routing_check_answer_200: a successful routing check must answer 200, got {resp.status_code}: {resp.text}")
    with checked(violations, "matching_rows_returned_as_result"):
        if not (resp.json() == {"result": [{"assignment_group": "Network Operations"}]}):
            violations.append(f"matching_rows_returned_as_result: the matching rows must be returned as result, got {resp.json()!r}")
    with checked(violations, "l1_l2_combined_into_one_encodedquery"):
        if not (captured["encodedQuery"] == "l1=Network^l2=VPN"):
            violations.append(f"l1_l2_combined_into_one_encodedquery: l1 and l2 must be combined into one encodedQuery, got {captured['encodedQuery']!r}")

    if violations:
        raise AssertionError(
            f"Validation def routing_check_builds_combined_l1_l2_query failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_routing_check_omits_l2_from_query_when_not_given(squid_client_with):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json={"data": []})

    squid_client_with(handler).get("/squid/routing-check", params={"l1": "Network"})
    encoded_query = captured["params"].get("encodedQuery", "")
    assert encoded_query == "l1=Network", "with no l2, the query must be l1=<value> alone, no trailing l2 clause"


def test_routing_check_maps_upstream_http_error_to_same_status_code(squid_client_with):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    resp = squid_client_with(handler).get("/squid/routing-check", params={"l1": "Network"})
    assert resp.status_code == 500, (
        f"an upstream 500 must be passed through as 500, got {resp.status_code}"
    )
