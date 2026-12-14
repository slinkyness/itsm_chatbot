"""
tests/lib/test_knowledge_client.py
──────────────────────────────────
ITSM-integration contract migration: KnowledgeClient migrated
from the ad hoc POST /query / bare-list shape to ServiceNow's real sn_km_api
GET /api/sn_km_api/knowledge/articles contract. Stub-transport tests only
(exercises the client's own request construction) -- full mock-service route
coverage is tests/docker/test_mock_knowledge.py.
"""

import asyncio
import dataclasses

import httpx
import pytest

from lib.knowledge_client import KnowledgeClient
from lib.resilience import CircuitBreakerOpen
from src.schema.app_config import AuthConfig, KnowledgeConfig
from tests.conftest import checked

_CFG = KnowledgeConfig(
    base_url="http://knowledge.test",
    auth=AuthConfig(type="basic", username="bot", password="secret", token=""),
    circuit_breaker_max_failures=5,
    circuit_breaker_cooldown_seconds=30.0,
)


def _client(handler) -> KnowledgeClient:
    return KnowledgeClient(_CFG, transport=httpx.MockTransport(handler))


def test_search_articles_sends_query_string_params():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = request.url
        return httpx.Response(
            200,
            json={
                "result": {
                    "meta": {"start": 0, "end": 1, "count": 1},
                    "articles": [{"id": "kb1", "title": "t", "snippet": "s", "link": "l", "score": 0.9}],
                }
            },
        )

    client = _client(handler)
    try:
        response = asyncio.run(client.search_articles("vpn issue", limit=3, offset=1, kb="kb0001"))
    finally:
        asyncio.run(client.aclose())

    violations: list[str] = []
    with checked(violations, "articles_route"):
        if not str(captured["url"]).startswith("http://knowledge.test/api/sn_km_api/knowledge/articles"):
            violations.append(
                f"articles_route: search_articles must GET ServiceNow's sn_km_api articles route, got {captured['url']!s}"
            )
    params = dict(captured["url"].params)
    for key, want in (("query", "vpn issue"), ("limit", "3"), ("offset", "1"), ("kb", "kb0001")):
        with checked(violations, key):
            if params.get(key) != want:
                violations.append(f"{key}: must be sent as a query-string param {want!r}, got {params.get(key)!r}")
    with checked(violations, "unset_filter_omitted"):
        if "filter" in params:
            violations.append("unset_filter_omitted: an unset filter must be omitted, not sent as an empty string")
    with checked(violations, "result_unchanged"):
        if response["result"]["articles"][0]["id"] != "kb1":
            violations.append(f"result_unchanged: search_articles must return the service's result unchanged, got {response!r}")

    if violations:
        raise AssertionError(
            f"Validation def KnowledgeClient.search_articles failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_basic_auth_header_sent():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"result": {"meta": {}, "articles": []}})

    client = _client(handler)
    try:
        asyncio.run(client.search_articles("x"))
    finally:
        asyncio.run(client.aclose())

    assert captured["authorization"] and captured["authorization"].startswith("Basic "), (
        f"auth type 'basic' must send a Basic Authorization header, got {captured['authorization']!r}"
    )


def test_pagination_params_round_trip_into_meta():
    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        start = int(params.get("offset", 0))
        return httpx.Response(
            200,
            json={"result": {"meta": {"start": start, "end": start + 2, "count": 10}, "articles": []}},
        )

    violations: list[str] = []
    client = _client(handler)
    try:
        for label, offset in (("first_page", 0), ("second_page", 2)):
            with checked(violations, label):
                page = asyncio.run(client.search_articles("x", limit=2, offset=offset))
                start = page["result"]["meta"]["start"]
                if start != offset:
                    violations.append(
                        f"{label}: offset={offset} must reach the service and come back as meta.start, got {start!r}"
                    )
    finally:
        asyncio.run(client.aclose())

    if violations:
        raise AssertionError(
            f"Validation def KnowledgeClient.search_articles (pagination) failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


def test_server_error_raises_http_status_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = _client(handler)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(client.search_articles("x"))
    finally:
        asyncio.run(client.aclose())


def test_transient_connect_error_is_retried_then_succeeds():
    violations: list[str] = []
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise httpx.ConnectError("connection refused (test)")
        return httpx.Response(200, json={"result": {"meta": {}, "articles": []}})

    client = _client(handler)
    try:
        response = asyncio.run(client.search_articles("x"))
    finally:
        asyncio.run(client.aclose())

    with checked(violations, "transient_connecterror_retried_eventual"):
        if not (response == {"result": {"meta": {}, "articles": []}}):
            violations.append("transient_connecterror_retried_eventual: a transient ConnectError must be retried and the eventual success returned")
    with checked(violations, "expected_exactly_one_retry_two_attempts"):
        if not (call_count["n"] == 2):
            violations.append("expected_exactly_one_retry_two_attempts: expected exactly one retry (two attempts total)")
    with checked(violations, "eventual_success_leave_circuit_breaker"):
        if not (client._breaker.state == "closed"):
            violations.append("eventual_success_leave_circuit_breaker: an eventual success must leave the circuit breaker closed")

    if violations:
        raise AssertionError(
            f"Validation def transient_connect_error_is_retried_then_succeeds failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_circuit_breaker_opens_and_short_circuits_further_calls():
    violations: list[str] = []
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        raise httpx.ConnectError("connection refused (test)")

    cfg = dataclasses.replace(_CFG, circuit_breaker_max_failures=1)
    client = KnowledgeClient(cfg, transport=httpx.MockTransport(handler))
    try:
        with checked(violations, "raises_connecterror"):
            try:
                asyncio.run(client.search_articles("x"))
            except httpx.ConnectError as raised:
                pass
            else:
                violations.append("raises_connecterror: must raise httpx.ConnectError, returned normally")
        calls_after_first_failure = call_count["n"]
        with checked(violations, "one_search_articles_failure_open_breaker"):
            if not (client._breaker.state == "open"):
                violations.append("one_search_articles_failure_open_breaker: one search_articles() failure must open the breaker (max_failures=1)")

        with checked(violations, "raises_circuitbreakeropen"):
            try:
                asyncio.run(client.search_articles("x"))
            except CircuitBreakerOpen as raised:
                pass
            else:
                violations.append("raises_circuitbreakeropen: must raise CircuitBreakerOpen, returned normally")
        with checked(violations, "open_breaker_short_circuit_transport_not"):
            if not (call_count["n"] == calls_after_first_failure):
                violations.append("open_breaker_short_circuit_transport_not: an open breaker must short-circuit — the transport must not be hit again")
    finally:
        asyncio.run(client.aclose())

    if violations:
        raise AssertionError(
            f"Validation def circuit_breaker_opens_and_short_circuits_further_calls failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
