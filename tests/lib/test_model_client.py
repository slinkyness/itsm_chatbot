"""Tests for lib/model_client.py's ModelClient -- the prediction-model HTTP client.

Stub-transport tests only (exercises the client's own request construction),
matching tests/lib/test_knowledge_client.py's convention. ModelClient previously
had no `transport=` constructor param (unlike every sibling client in lib/), which
made it untestable this way -- added alongside this file.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from lib.model_client import ModelClient
from src.schema.app_config import ModelConfig
from tests.conftest import checked

_CFG = ModelConfig(base_url="http://model.test", api_key="")


def _client(handler, cfg: ModelConfig = _CFG) -> ModelClient:
    return ModelClient(cfg, transport=httpx.MockTransport(handler))


def _capture(call, cfg: ModelConfig = _CFG, response: dict | None = None) -> tuple[httpx.Request, object]:
    """Run ``call(client)`` against a stub transport; return the one request it sent and the result."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=response if response is not None else {})

    client = _client(handler, cfg)
    try:
        result = asyncio.run(call(client))
    finally:
        asyncio.run(client.aclose())
    return seen[0], result


def test_predict_payload_shape():
    violations: list[str] = []

    with checked(violations, "text_only_when_no_context"):
        prediction = {"predicted_category": "vpn", "confidence": 0.9}
        request, result = _capture(lambda c: c.predict("cannot connect to VPN"), response=prediction)
        if request.url.path != "/predict":
            violations.append(f"text_only_when_no_context: predict must POST to /predict, got {request.url.path!r}")
        body = json.loads(request.content)
        if body != {"text": "cannot connect to VPN"}:
            violations.append(f"text_only_when_no_context: no context means a text-only payload, got {body!r}")
        if result != prediction:
            violations.append(f"text_only_when_no_context: predict must return the service's JSON, got {result!r}")

    with checked(violations, "includes_context_when_given"):
        request, _ = _capture(lambda c: c.predict("hello", context={"session_id": "s1"}))
        body = json.loads(request.content)
        if body != {"text": "hello", "context": {"session_id": "s1"}}:
            violations.append(f"includes_context_when_given: a given context must be sent as-is, got {body!r}")

    with checked(violations, "omits_context_key_when_empty"):
        request, _ = _capture(lambda c: c.predict("hello", context={}))
        body = json.loads(request.content)
        if "context" in body:
            violations.append(
                f"omits_context_key_when_empty: a falsy (empty) context must not add a context key at all, got {body!r}"
            )

    with checked(violations, "history_wrapped_into_context"):
        history = [{"speaker": "user", "message": "hi", "timestamp": "t0"}]
        request, _ = _capture(lambda c: c.predict_with_history("bye", history))
        body = json.loads(request.content)
        if body != {"text": "bye", "context": {"conversation_history": history}}:
            violations.append(
                f"history_wrapped_into_context: predict_with_history must send the history as "
                f"context.conversation_history, got {body!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def ModelClient.predict failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_predict_raises_on_http_error_status():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = _client(handler)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(client.predict("hello"))
    finally:
        asyncio.run(client.aclose())


def test_constructor_auth_header():
    violations: list[str] = []

    with checked(violations, "bearer_when_api_key_set"):
        cfg = ModelConfig(base_url="http://model.test", api_key="secret-token")
        request, _ = _capture(lambda c: c.predict("hello"), cfg=cfg)
        got = request.headers.get("Authorization")
        if got != f"Bearer {cfg.api_key}":
            violations.append(f"bearer_when_api_key_set: a set api_key must be sent as a Bearer token, got {got!r}")

    with checked(violations, "no_header_when_api_key_empty"):
        request, _ = _capture(lambda c: c.predict("hello"))
        got = request.headers.get("Authorization")
        if got is not None:
            violations.append(f"no_header_when_api_key_empty: an empty api_key must send no Authorization header, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def ModelClient.__init__ (auth) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_aclose_closes_the_underlying_http_client():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    client = _client(handler)
    asyncio.run(client.aclose())
    assert client._http.is_closed, "aclose() must close the underlying httpx.AsyncClient"
