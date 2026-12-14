"""
tests/lib/test_external_rag_client.py
────────────────────────────────────────
Stub-transport tests for lib/external_rag_client.py::ExternalRagClient's
request construction (the external knowledge source behind the self-help offer).
Full mock-service route coverage is tests/docker/test_mock_external_rag.py.
"""

import asyncio
import dataclasses
import json

import httpx
import pytest

from lib.external_rag_client import ExternalRagClient
from lib.resilience import CircuitBreakerOpen
from src.schema.app_config import AuthConfig, ExternalRagConfig
from tests.conftest import checked

_CFG = ExternalRagConfig(
    base_url="http://external-rag.test",
    auth=AuthConfig(type="basic", username="bot", password="secret", token=""),
    circuit_breaker_max_failures=5,
    circuit_breaker_cooldown_seconds=30.0,
)


def _client(handler) -> ExternalRagClient:
    return ExternalRagClient(_CFG, transport=httpx.MockTransport(handler))


def test_search_sends_querytext_and_rowlimit():
    violations: list[str] = []
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "PrimaryQueryResult": {
                    "RelevantResults": {
                        "RowCount": 1,
                        "Table": {
                            "Rows": [
                                {
                                    "Title": "t",
                                    "Path": "https://example.com/doc",
                                    "HitHighlightedSummary": "s",
                                    "Rank": 1,
                                    "Score": 0.9,
                                }
                            ]
                        },
                    }
                }
            },
        )

    client = _client(handler)
    try:
        response = asyncio.run(client.search("vpn issue", top_k=3))
    finally:
        asyncio.run(client.aclose())

    with checked(violations, "search_post_sharepoint_api_search_query"):
        if not (captured["url"].endswith("/_api/search/query")):
            violations.append(f"search_post_sharepoint_api_search_query: search must POST to SharePoint's /_api/search/query route, got {captured['url']!r}")
    with checked(violations, "body_carry_query_as_querytext_top_as"):
        if not (captured["json"] == {"querytext": "vpn issue", "rowlimit": 3}):
            violations.append(f"body_carry_query_as_querytext_top_as: the body must carry the query as querytext and top_k as rowlimit, got {captured['json']!r}")
    rows = response["PrimaryQueryResult"]["RelevantResults"]["Table"]["Rows"]
    with checked(violations, "search_return_service_result_rows"):
        if not (rows[0]["Title"] == "t"):
            violations.append(f"search_return_service_result_rows: search must return the service's result rows unchanged, got {rows!r}")

    if violations:
        raise AssertionError(
            f"Validation def search_sends_querytext_and_rowlimit failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_basic_auth_header_sent():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={"PrimaryQueryResult": {"RelevantResults": {"RowCount": 0, "Table": {"Rows": []}}}},
        )

    client = _client(handler)
    try:
        asyncio.run(client.search("x"))
    finally:
        asyncio.run(client.aclose())

    assert captured["authorization"] and captured["authorization"].startswith("Basic "), (
        f"auth type 'basic' must send a Basic Authorization header, got {captured['authorization']!r}"
    )


def test_server_error_raises_http_status_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = _client(handler)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(client.search("x"))
    finally:
        asyncio.run(client.aclose())


def test_transient_connect_error_is_retried_then_succeeds():
    violations: list[str] = []
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise httpx.ConnectError("connection refused (test)")
        return httpx.Response(
            200,
            json={"PrimaryQueryResult": {"RelevantResults": {"RowCount": 0, "Table": {"Rows": []}}}},
        )

    client = _client(handler)
    try:
        response = asyncio.run(client.search("x"))
    finally:
        asyncio.run(client.aclose())

    with checked(violations, "transient_connecterror_retried_eventual"):
        if not (response["PrimaryQueryResult"]["RelevantResults"]["RowCount"] == 0):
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
    client = ExternalRagClient(cfg, transport=httpx.MockTransport(handler))
    try:
        with checked(violations, "raises_connecterror"):
            try:
                asyncio.run(client.search("x"))
            except httpx.ConnectError as raised:
                pass
            else:
                violations.append("raises_connecterror: must raise httpx.ConnectError, returned normally")
        calls_after_first_failure = call_count["n"]
        with checked(violations, "one_search_failure_open_breaker_max"):
            if not (client._breaker.state == "open"):
                violations.append("one_search_failure_open_breaker_max: one search() failure must open the breaker (max_failures=1)")

        with checked(violations, "raises_circuitbreakeropen"):
            try:
                asyncio.run(client.search("x"))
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
