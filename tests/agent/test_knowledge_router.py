"""Tests for agent/knowledge.py's POST /knowledge/external -- the thin wrapper
over KnowledgeClient. get_knowledge_client is overridden to a KnowledgeClient
pointed at an httpx.MockTransport stub, no live knowledge service needed.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_knowledge_client
from app.main import app
from lib.knowledge_client import KnowledgeClient
from src.config.app import cfg
from tests.conftest import checked


@pytest.fixture
def test_client_with(request):
    def _make(handler):
        def _override():
            return KnowledgeClient(cfg.knowledge, transport=httpx.MockTransport(handler))

        app.dependency_overrides[get_knowledge_client] = _override
        return TestClient(app)

    yield _make
    app.dependency_overrides.pop(get_knowledge_client, None)


def _payload(**overrides):
    body = {"query": "VPN not connecting after update"}
    body.update(overrides)
    return body


def test_query_external_happy_path_unwraps_and_rewraps_result(test_client_with):
    violations: list[str] = []
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "result": {
                    "meta": {"start": 0, "end": 1, "count": 1},
                    "articles": [{"id": "kb1", "title": "t", "snippet": "s", "link": "l", "score": 0.9}],
                }
            },
        )

    resp = test_client_with(handler).post("/knowledge/external", json=_payload())
    with checked(violations, "successful_upstream_call_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"successful_upstream_call_answer_200: a successful upstream call must answer 200, got {resp.status_code}: {resp.text}")
    with checked(violations, "upstream_result_unwrapped_re_wrapped"):
        if not (resp.json() == {
                "result": {
                    "meta": {"start": 0, "end": 1, "count": 1},
                    "articles": [{"id": "kb1", "title": "t", "snippet": "s", "link": "l", "score": 0.9}],
                }
            }):
            violations.append(f"upstream_result_unwrapped_re_wrapped: the upstream result must be unwrapped and re-wrapped unchanged, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def query_external_happy_path_unwraps_and_rewraps_result failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_query_external_maps_upstream_http_error_to_same_status_code(test_client_with):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "not found"})

    resp = test_client_with(handler).post("/knowledge/external", json=_payload())
    assert resp.status_code == 404, (
        f"an upstream 404 must be passed through as 404, got {resp.status_code}"
    )


def test_query_external_maps_connect_error_to_503(test_client_with):
    violations: list[str] = []
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused (test)")

    resp = test_client_with(handler).post("/knowledge/external", json=_payload())
    with checked(violations, "unreachable_upstream_answer_503"):
        if not (resp.status_code == 503):
            violations.append(f"unreachable_upstream_answer_503: an unreachable upstream must answer 503, got {resp.status_code}")
    with checked(violations, "503_name_config_key_check"):
        if not ("knowledge.base_url" in resp.json()["detail"]):
            violations.append(f"503_name_config_key_check: the 503 must name the config key to check, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def query_external_maps_connect_error_to_503 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
