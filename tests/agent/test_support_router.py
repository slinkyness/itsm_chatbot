"""tests/agent/test_support_router.py
────────────────────────────────────
A settled decision of the ITSM-integration contract migration:
agent/support.py's GET /groups is now Squid-backed (was TicketsClient-backed);
GET /groups/{group_name}/members was deleted outright, not migrated. Requires
a live Mongo -- skips cleanly if docker-compose mongo isn't running.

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
def test_client(mock_squid_app, monkeypatch):
    # config.yaml.example leaves squid.group_config_name empty (the real
    # collection name is deployment-specific); pin a test collection.
    monkeypatch.setattr(cfg.squid, "group_config_name", "groups")

    def _override():
        return SquidClient(cfg.squid, transport=httpx.ASGITransport(app=mock_squid_app.app))

    app.dependency_overrides[get_squid_client] = _override
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_squid_client, None)


@pytest.mark.requires_mongo
def test_list_groups_resolves_through_squid(mock_squid_app, test_client):
    violations: list[str] = []
    mock_squid_app.db[cfg.squid.group_config_name].insert_one(
        {"sys_id": "g001", "name": "Network Operations", "active": True}
    )
    resp = test_client.get("/support/groups")
    with checked(violations, "support_groups_resolve_through_squid"):
        if not (resp.status_code == 200):
            violations.append(f"support_groups_resolve_through_squid: /support/groups must resolve through squid and return 200, got {resp.status_code}")
    names = [g["name"] for g in resp.json()["result"]]
    with checked(violations, "expected_seeded_group_result"):
        if not ("Network Operations" in names):
            violations.append(f"expected_seeded_group_result: expected the seeded group in the result, got {names}")

    if violations:
        raise AssertionError(
            f"Validation def list_groups_resolves_through_squid failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.requires_mongo
def test_group_members_route_no_longer_exists(test_client):
    resp = test_client.get("/support/groups/Network Operations/members")
    assert resp.status_code == 404, "GET /groups/{group_name}/members was deleted, not migrated"


# ── routes against a stub client ──────────────────────────────────────────────────────────────
#
# Unit-level tests for agent/support.py's GET /support/groups against a stubbed
# SquidClient (httpx.MockTransport) -- no live Mongo needed, unlike
# test_support_router.py's end-to-end mock-squid-service tests (requires_mongo,
# skipped in an environment with no docker-compose mongo running). Covers the
# try/except error-mapping branches those end-to-end tests never reach when
# skipped. mock_squid_app and squid_client_with come from tests/agent/conftest.py.


def test_list_groups_happy_path_returns_data(squid_client_with):
    violations: list[str] = []
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"sys_id": "g001", "name": "Network Operations"}]})

    resp = squid_client_with(handler).get("/support/groups")
    with checked(violations, "successful_group_listing_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"successful_group_listing_answer_200: a successful group listing must answer 200, got {resp.status_code}: {resp.text}")
    with checked(violations, "groups_returned_as_result"):
        if not (resp.json() == {"result": [{"sys_id": "g001", "name": "Network Operations"}]}):
            violations.append(f"groups_returned_as_result: the groups must be returned as result, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def list_groups_happy_path_returns_data failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_list_groups_maps_upstream_http_error_to_same_status_code(squid_client_with):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    resp = squid_client_with(handler).get("/support/groups")
    assert resp.status_code == 500, (
        f"an upstream 500 must be passed through as 500, got {resp.status_code}"
    )
