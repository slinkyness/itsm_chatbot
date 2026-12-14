"""Fixtures for tests of scripts/.

The retraining-export, reconciliation and abandonment scripts read and write the agent's feedback
log and some drive the compiled agent graph, so their tests need the same isolation and stubs as
tests/agent. They are re-exported from tests/agent/conftest.py rather than copied, the way that
conftest itself re-exports the docker and model_service fixtures.
"""

from tests.agent.conftest import (  # noqa: F401  (pytest fixtures, used by name)
    _isolate_feedback_and_timing_logs,
    _no_real_llm_calls_by_default,
    _no_routing_check_by_default,
    patched_knowledge_and_tickets,
    patched_predict_ticket_fixed,
    tickets_client_asgi,
    tickets_service_app,
)
