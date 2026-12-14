"""Tests for agent/prediction.py's POST /prediction/predict -- the thin wrapper
over ModelClient. get_model_client is overridden to a ModelClient pointed at an
httpx.MockTransport stub, no live model service needed.
"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_model_client
from app.main import app
from lib.model_client import ModelClient
from src.config.app import cfg
from tests.conftest import checked


@pytest.fixture
def test_client_with(request):
    """Parametrized-by-handler override, so each test controls the stub model's response."""

    def _make(handler):
        def _override():
            return ModelClient(cfg.model, transport=httpx.MockTransport(handler))

        app.dependency_overrides[get_model_client] = _override
        return TestClient(app)

    yield _make
    app.dependency_overrides.pop(get_model_client, None)


def _payload(**overrides):
    body = {"text": "cannot connect to VPN"}
    body.update(overrides)
    return body


def test_predict_topic_happy_path_returns_result(test_client_with):
    violations: list[str] = []
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"predicted_category": "vpn", "confidence": 0.9})

    resp = test_client_with(handler).post("/prediction/predict", json=_payload())
    with checked(violations, "successful_prediction_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"successful_prediction_answer_200: a successful prediction must answer 200, got {resp.status_code}: {resp.text}")
    with checked(violations, "model_response_wrapped_result_unchanged"):
        if not (resp.json() == {"result": {"predicted_category": "vpn", "confidence": 0.9}}):
            violations.append(f"model_response_wrapped_result_unchanged: the model's response must be wrapped in result unchanged, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def predict_topic_happy_path_returns_result failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_topic_forwards_session_id_and_conversation_history_as_context(test_client_with):
    violations: list[str] = []
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.content
        return httpx.Response(200, json={})

    body = _payload(
        session_id="s1",
        conversation_history=[
            {"timestamp": "2024-04-23 14:30:00", "speaker": "user", "message": "hi"}
        ],
    )
    test_client_with(handler).post("/prediction/predict", json=body)

    sent = json.loads(captured["body"])
    with checked(violations, "session_id_forwarded_as_context"):
        if not (sent["context"]["session_id"] == "s1"):
            violations.append(f"session_id_forwarded_as_context: the session_id must be forwarded as context, got {sent!r}")
    with checked(violations, "conversation_history_forwarded_as"):
        if not (sent["context"]["conversation_history"][0]["message"] == "hi"):
            violations.append(f"conversation_history_forwarded_as: the conversation history must be forwarded as context, got {sent!r}")

    if violations:
        raise AssertionError(
            f"Validation def predict_topic_forwards_session_id_and_conversation_history_as_context failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_topic_omits_context_when_no_history_or_session_id(test_client_with):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.content
        return httpx.Response(200, json={})

    test_client_with(handler).post("/prediction/predict", json=_payload())

    assert "context" not in json.loads(captured["body"]), (
        f"without history or session_id no context may be sent, got {captured['body']!r}"
    )


def test_predict_topic_maps_upstream_http_error_to_same_status_code(test_client_with):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"error": "bad request"})

    resp = test_client_with(handler).post("/prediction/predict", json=_payload())
    assert resp.status_code == 422, (
        f"an upstream 422 must be passed through as 422, got {resp.status_code}"
    )


def test_predict_topic_maps_connect_error_to_503(test_client_with):
    violations: list[str] = []
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused (test)")

    resp = test_client_with(handler).post("/prediction/predict", json=_payload())
    with checked(violations, "unreachable_model_answer_503"):
        if not (resp.status_code == 503):
            violations.append(f"unreachable_model_answer_503: an unreachable model must answer 503, got {resp.status_code}")
    with checked(violations, "503_name_config_key_check"):
        if not ("model.base_url" in resp.json()["detail"]):
            violations.append(f"503_name_config_key_check: the 503 must name the config key to check, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def predict_topic_maps_connect_error_to_503 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
