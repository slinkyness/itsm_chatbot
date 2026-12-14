"""Tests for app/dependencies.py's get_*_client() FastAPI dependency providers.

Every router test elsewhere (test_incidents_router.py, test_squid_router.py,
test_support_router.py) overrides these via app.dependency_overrides, which
means the real function bodies (request.app.state.<client>) never actually run
in those tests. Tested directly here against a minimal duck-typed stand-in for
FastAPI's Request (only `.app.state` is ever read).
"""

from __future__ import annotations

from types import SimpleNamespace

from app.dependencies import (
    get_knowledge_client,
    get_model_client,
    get_squid_client,
    get_tickets_client,
)
from tests.conftest import checked


def _fake_request(**state_attrs) -> SimpleNamespace:
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(**state_attrs)))


def test_get_client_reads_app_state():
    violations: list[str] = []
    providers = [
        ("tickets_client", get_tickets_client),
        ("model_client", get_model_client),
        ("knowledge_client", get_knowledge_client),
        ("squid_client", get_squid_client),
    ]
    for attr, provider in providers:
        with checked(violations, attr):
            sentinel = object()
            got = provider(_fake_request(**{attr: sentinel}))
            if got is not sentinel:
                violations.append(
                    f"{attr}: {provider.__name__} must return request.app.state.{attr} itself, got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def app.dependencies get_*_client failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
