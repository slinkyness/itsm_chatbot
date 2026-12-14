"""
tests/lib/test_llm_client.py
─────────────────────────────
Stub-transport tests for lib/llm_client.py::LLMClient's two wire adapters,
Anthropic's Messages API and the OpenAI-compatible chat/completions shape
shared by local/openai/gemini/copilot providers.
"""

import asyncio
import json

import httpx
import pytest

from lib.llm_client import FakeLLMClient, LLMClient
from lib.resilience import CircuitBreakerOpen
from src.schema.app_config import LLMConfig
from tests.conftest import checked


def _cfg(provider: str, **overrides) -> LLMConfig:
    base = dict(
        provider=provider,
        base_url="http://llm.test",
        api_key="secret",
        model="test-model",
        timeout=30.0,
        circuit_breaker_max_failures=5,
        circuit_breaker_cooldown_seconds=30.0,
    )
    base.update(overrides)
    return LLMConfig(**base)


def _client(provider: str, handler, **overrides) -> LLMClient:
    return LLMClient(_cfg(provider, **overrides), transport=httpx.MockTransport(handler))


def test_openai_compatible_sends_chat_completions_request():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content)
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "summarized text"}}]})

    client = _client("local", handler)
    try:
        result = asyncio.run(client.complete(system="sys prompt", user="user prompt", max_tokens=50))
    finally:
        asyncio.run(client.aclose())

    violations: list[str] = []
    cfg = _cfg("local")
    expected = [
        ("route", captured["url"].endswith("/chat/completions"), True, "must POST to /chat/completions"),
        ("model", captured["json"]["model"], cfg.model, "must send the configured model"),
        (
            "messages",
            captured["json"]["messages"],
            [{"role": "system", "content": "sys prompt"}, {"role": "user", "content": "user prompt"}],
            "the system prompt must be the first chat message, the user prompt the second",
        ),
        ("max_tokens", captured["json"]["max_tokens"], 50, "must forward max_tokens"),
        ("authorization", captured["authorization"], f"Bearer {cfg.api_key}", "must send the api_key as a Bearer token"),
        ("result", result, "summarized text", "must return choices[0].message.content"),
    ]
    for label, got, want, invariant in expected:
        with checked(violations, label):
            if got != want:
                violations.append(f"{label}: the OpenAI-compatible adapter {invariant}, expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def LLMClient.complete (openai-compatible) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_openai_compatible_sends_reasoning_effort_only_when_configured():
    sent: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent[request.headers["x-case"]] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "2"}}]})

    for case, effort in (("unset", ""), ("none", "none")):
        client = _client("local", handler, reasoning_effort=effort)
        client._http.headers["x-case"] = case
        try:
            asyncio.run(client.complete(system="s", user="u", max_tokens=20))
        finally:
            asyncio.run(client.aclose())

    violations: list[str] = []
    with checked(violations, "unset"):
        if "reasoning_effort" in sent["unset"]:
            violations.append(
                f"unset: an empty reasoning_effort must leave the request unchanged, got {sent['unset']['reasoning_effort']!r}"
            )
    with checked(violations, "none"):
        if sent["none"].get("reasoning_effort") != "none":
            violations.append(
                f"none: a configured reasoning_effort must be sent as given, expected 'none', got {sent['none'].get('reasoning_effort')!r}"
            )
    if violations:
        raise AssertionError(
            f"Validation def LLMClient.complete (reasoning_effort) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_anthropic_sends_messages_api_request():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content)
        captured["x_api_key"] = request.headers.get("x-api-key")
        captured["anthropic_version"] = request.headers.get("anthropic-version")
        return httpx.Response(200, json={"content": [{"type": "text", "text": "summarized text"}]})

    client = _client("anthropic", handler)
    try:
        result = asyncio.run(client.complete(system="sys prompt", user="user prompt"))
    finally:
        asyncio.run(client.aclose())

    violations: list[str] = []
    cfg = _cfg("anthropic")
    expected = [
        ("route", captured["url"].endswith("/v1/messages"), True, "must POST to /v1/messages"),
        ("system", captured["json"]["system"], "sys prompt", "must send the system prompt as the top-level system field"),
        (
            "messages",
            captured["json"]["messages"],
            [{"role": "user", "content": "user prompt"}],
            "must send only the user prompt as a message",
        ),
        ("x_api_key", captured["x_api_key"], cfg.api_key, "must send the api_key in x-api-key"),
        # inline literal in lib/llm_client.py, no constant to import
        ("anthropic_version", captured["anthropic_version"], "2023-06-01", "must pin the anthropic-version header"),
        ("result", result, "summarized text", "must return the first text content block"),
    ]
    for label, got, want, invariant in expected:
        with checked(violations, label):
            if got != want:
                violations.append(f"{label}: the Anthropic adapter {invariant}, expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def LLMClient.complete (anthropic) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_openai_compatible_no_api_key_omits_authorization_header():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    client = _client("openai", handler, api_key="")
    try:
        asyncio.run(client.complete(system="s", user="u"))
    finally:
        asyncio.run(client.aclose())

    assert captured["authorization"] is None, "no api_key configured must mean no Authorization header sent"


def test_server_error_raises_http_status_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = _client("local", handler)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(client.complete(system="s", user="u"))
    finally:
        asyncio.run(client.aclose())


async def test_fake_llm_client_returns_canned_response_and_records_calls():
    violations: list[str] = []
    fake = FakeLLMClient("canned text")
    result = await fake.complete(system="s", user="u")
    with checked(violations, "fakellmclient_return_canned_response"):
        if not (result == "canned text"):
            violations.append(f"fakellmclient_return_canned_response: FakeLLMClient must return its canned response, got {result!r}")
    with checked(violations, "fakellmclient_record_each_call_prompts"):
        if not (fake.calls == [{"system": "s", "user": "u"}]):
            violations.append(f"fakellmclient_record_each_call_prompts: FakeLLMClient must record each call's prompts, got {fake.calls!r}")

    if violations:
        raise AssertionError(
            f"Validation def fake_llm_client_returns_canned_response_and_records_calls failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_transient_connect_error_is_retried_then_succeeds():
    """lib/resilience.py::with_retry, wired at LLMClient's own call site,
    the first attempt fails transiently, the retry succeeds within the same
    complete() call."""
    violations: list[str] = []
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise httpx.ConnectError("connection refused (test)")
        return httpx.Response(200, json={"choices": [{"message": {"content": "recovered"}}]})

    client = _client("local", handler)
    try:
        result = await client.complete(system="s", user="u")
    finally:
        await client.aclose()

    with checked(violations, "transient_connecterror_retried_eventual"):
        if not (result == "recovered"):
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


async def test_circuit_breaker_opens_and_short_circuits_further_calls():
    """After circuit_breaker_max_failures consecutive complete() failures,
    the breaker opens and stops attempting the call entirely: proven here
    by the transport's own call count no longer increasing."""
    violations: list[str] = []
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        raise httpx.ConnectError("connection refused (test)")

    client = _client("local", handler, circuit_breaker_max_failures=1)
    try:
        with checked(violations, "raises_connecterror"):
            try:
                await client.complete(system="s", user="u")
            except httpx.ConnectError as raised:
                pass
            else:
                violations.append("raises_connecterror: must raise httpx.ConnectError, returned normally")
        calls_after_first_failure = call_count["n"]
        with checked(violations, "one_complete_failure_open_breaker_max"):
            if not (client._breaker.state == "open"):
                violations.append("one_complete_failure_open_breaker_max: one complete() failure must open the breaker (max_failures=1)")

        with checked(violations, "raises_circuitbreakeropen"):
            try:
                await client.complete(system="s", user="u")
            except CircuitBreakerOpen as raised:
                pass
            else:
                violations.append("raises_circuitbreakeropen: must raise CircuitBreakerOpen, returned normally")
        with checked(violations, "open_breaker_short_circuit_transport_not"):
            if not (call_count["n"] == calls_after_first_failure):
                violations.append("open_breaker_short_circuit_transport_not: an open breaker must short-circuit — the transport must not be hit again")
    finally:
        await client.aclose()

    if violations:
        raise AssertionError(
            f"Validation def circuit_breaker_opens_and_short_circuits_further_calls failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
