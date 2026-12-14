"""Tests for app/main.py's unauthenticated root endpoints and startup/shutdown
lifespan.

"/" and "/health" carry no `dependencies=_auth`, unlike every other router
mounted in app/main.py, so they're exercised directly here without an API key.
Using `with TestClient(app) as client:` (rather than a bare TestClient(app), the
pattern test_chat_endpoint.py uses) runs the ASGI lifespan protocol on enter/exit,
which is what actually constructs/closes the four client singletons (app/main.py's
`lifespan()`) -- otherwise never exercised by a test that only overrides
app.dependency_overrides for those clients.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from src.config.app import cfg
from tests.conftest import checked


def test_root_reports_configured_service_urls():
    violations: list[str] = []
    with TestClient(app) as client:
        resp = client.get("/")
    with checked(violations, "endpoint_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"endpoint_answer_200: the endpoint must answer 200, got {resp.status_code}: {resp.text}")
    body = resp.json()
    with checked(violations, "root_name_gateway"):
        if not (body["service"] == "Tickets Integration Gateway"):
            violations.append(f"root_name_gateway: the root must name the gateway, got {body.get('service')!r}")
    with checked(violations, "configured_tickets_url_reported"):
        if not (body["tickets"] == cfg.tickets.base_url):
            violations.append(f"configured_tickets_url_reported: the configured tickets URL must be reported, got {body.get('tickets')!r}")
    with checked(violations, "configured_model_url_reported"):
        if not (body["model"] == cfg.model.base_url):
            violations.append(f"configured_model_url_reported: the configured model URL must be reported, got {body.get('model')!r}")
    with checked(violations, "configured_knowledge_url_reported"):
        if not (body["knowledge"] == cfg.knowledge.base_url):
            violations.append(f"configured_knowledge_url_reported: the configured knowledge URL must be reported, got {body.get('knowledge')!r}")
    with checked(violations, "root_point_at_openapi_docs"):
        if not (body["docs"] == "/docs"):
            violations.append(f"root_point_at_openapi_docs: the root must point at the OpenAPI docs, got {body.get('docs')!r}")

    if violations:
        raise AssertionError(
            f"Validation def root_reports_configured_service_urls failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_health_reports_status_ok_and_auth_type():
    violations: list[str] = []
    with TestClient(app) as client:
        resp = client.get("/health")
    with checked(violations, "endpoint_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"endpoint_answer_200: the endpoint must answer 200, got {resp.status_code}: {resp.text}")
    body = resp.json()
    with checked(violations, "health_report_ok"):
        if not (body["status"] == "ok"):
            violations.append(f"health_report_ok: health must report ok, got {body.get('status')!r}")
    with checked(violations, "health_report_tickets_auth_type"):
        if not (body["auth_type"] == cfg.tickets.auth.type):
            violations.append(f"health_report_tickets_auth_type: health must report the tickets auth type, got {body.get('auth_type')!r}")
    with checked(violations, "configured_tickets_url_reported"):
        if not (body["tickets"] == cfg.tickets.base_url):
            violations.append(f"configured_tickets_url_reported: the configured tickets URL must be reported, got {body.get('tickets')!r}")

    if violations:
        raise AssertionError(
            f"Validation def health_reports_status_ok_and_auth_type failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_lifespan_creates_and_closes_all_four_client_singletons():
    violations: list[str] = []
    with TestClient(app) as client:
        state = client.app.state
        for attr in ("tickets_client", "model_client", "knowledge_client", "squid_client"):
            with checked(violations, attr):
                if getattr(state, attr, None) is None:
                    violations.append(f"{attr}: lifespan startup must create the {attr} singleton on app.state")
    if violations:
        raise AssertionError(
            f"Validation def app.main lifespan failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
    # Exiting the `with` block runs lifespan's shutdown half (the four aclose()
    # calls) -- nothing left to assert on directly, but a raised exception there
    # (e.g. calling aclose() on an already-closed client) would fail this test.
