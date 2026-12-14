"""
tests/agent/conftest.py
────────────────────────
Fixtures for agent/replay.py's classification-only smoke test: a real
docker/model_service app (backed by the same offline tiny ByT5 fixture
tests/model_service/ uses), reached in-process via an ASGI transport so
agent/tools.py::predict_ticket's real (async) HTTP call never touches a real
socket. mlflow_scratch/vocab_dir/tiny_byt5_dir come from tests/conftest.py; the
constants and stubs test modules import by name live in tests/agent/_shared.py.
"""

import importlib.util
import sys
from pathlib import Path

import httpx
import mlflow
import mlflow.pytorch
import mongomock
import pymongo
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import agent.feedback_log as feedback_log
import agent.nodes as nodes
import agent.routing as routing
import agent.settings as settings
import agent.system_one_log as system_one_log
import agent.ticket_nodes as ticket_nodes
import agent.timing_log as timing_log
import agent.tools as tools
from agent.checkpointer import state_serde
from agent.graph import INTERRUPT_BEFORE, build_graph
from app.dependencies import get_squid_client
from app.main import app
from lib.knowledge_client import KnowledgeClient
from lib.squid_client import SquidClient
from lib.tickets_client import TicketsClient
from src.config.app import cfg
from src.schema.app import HeadPrediction, PredictResponse
from tests.agent._shared import _ASGIAsyncClient, _FakeTool
from tests.docker.conftest import mongo_test_db, reload_mock_app_module
from tests.model_service.conftest import reload_app_module, write_manifest


@pytest.fixture(autouse=True)
def _isolate_feedback_and_timing_logs(monkeypatch, tmp_path):
    """agent/nodes.py's dispatch/enrichment/self-help/classification nodes
    call append_feedback_event(event)/append_timing_event(event) with no
    explicit path, so every full-graph test (test_graph_e2e.py,
    test_self_help.py, test_dispatch_node.py, ...) would otherwise write
    real rows into data/feedback_events.jsonl and data/timing_events.jsonl on
    every run -- those files were pytest-only pollution even before this
    fixture existed. Both modules resolve their unset-path default from the
    module-level _LOG_PATH global at call time (not bound at import), so
    monkeypatching it here redirects every caller in this test session
    without touching agent/nodes.py or any test body. Tests that pass an
    explicit path= (tests/agent/test_feedback_log.py, test_timing.py) are
    unaffected."""
    monkeypatch.setattr(feedback_log, "_LOG_PATH", tmp_path / "feedback_events.jsonl")
    monkeypatch.setattr(timing_log, "_LOG_PATH", tmp_path / "timing_events.jsonl")
    # Same call-time resolution in agent/system_one_log.py, same redirect.
    monkeypatch.setattr(system_one_log, "_LOG_PATH", tmp_path / "system_one_events.jsonl")


@pytest.fixture(autouse=True)
def _no_routing_check_by_default(monkeypatch):
    """config.yaml.example sets squid.routing_config_name, which would make
    classification_node call Squid (agent/routing.py::check_routing) in every
    test with l1/l2 heads. Off for the whole suite (cfg itself is left alone:
    agent/squid.py's gateway route reads the same value), with an empty
    per-session cache; tests/agent/test_routing_check.py switches it back on
    with a stub transport."""

    async def _no_check(*_args, **_kwargs):
        return None

    monkeypatch.setattr(routing, "check_routing", _no_check)
    monkeypatch.setattr(routing, "_ROUTING_CACHE", type(routing._ROUTING_CACHE)())


@pytest.fixture(autouse=True)
def _no_real_llm_calls_by_default(monkeypatch):
    """config.yaml.example configures a real llm.provider ("local"), which
    would otherwise make every clarification_node/draft_node call in every
    test attempt a real network connection, and connecting to an unused
    local port doesn't fail fast in every environment (observed: ~30s per
    attempt under WSL, since it hits the full configured timeout rather than
    an immediate connection-refused), which would make the suite
    catastrophically slow. Pin the same deterministic defaults this whole
    suite was already designed around ("no test may call a real LLM
    provider"): individual tests that DO want to exercise the LLM path
    (tests/agent/test_clarification.py's/
    test_draft.py's Tier-2 tests) explicitly re-monkeypatch these same names
    within their own body, which simply overrides this default for that one
    test."""
    monkeypatch.setattr(settings, "DISTILLATION_STRATEGY", "raw_append")
    monkeypatch.setattr(settings, "CLARIFICATION_STRATEGY", "templated")
    monkeypatch.setattr(nodes.cfg.llm, "provider", "")


@pytest.fixture
def model_service_app(monkeypatch, tmp_path, mlflow_scratch, vocab_dir, tiny_byt5_dir):
    """A real docker/model_service FastAPI app, serving a tiny (randomly
    initialized, meaningless-predictions) multi_lang ByT5 model: enough to
    exercise agent/replay.py's wiring end to end without a real trained
    checkpoint or network access."""
    # Lazy: the model modules import torch and transformers.
    import src.model.byt5_model as byt5_model
    import src.model.model_helpers as model_helpers
    from src.schema.training import TransformerEncoderConfig

    monkeypatch.setattr(model_helpers, "ensure_local_model", lambda name: str(tiny_byt5_dir))
    encoder_cfg = TransformerEncoderConfig(
        corpus="multi_lang", model_name="byt5", max_seq_length=128
    )
    model = byt5_model.ByT5Classifier(encoder_cfg).eval()

    with mlflow.start_run() as run:
        # serialization_format="pickle" - mlflow's newer "pt2" default (torch.export
        # graph tracing) can't handle this model's Dict[str, Tensor] forward()
        # output without a lot more work; see src/hpo/hpo_stage_transformer.py's SH4Stage.
        mlflow.pytorch.log_model(model, name="final_model", serialization_format="pickle")
        run_id = run.info.run_id

    manifest_path = write_manifest(
        tmp_path,
        arch="shared",
        corpus="multi_lang",
        family="byt5",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(vocab_dir),
        shared={"run_id": run_id},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))

    app_module = reload_app_module()
    monkeypatch.setattr(app_module, "ensure_local_model", lambda name: str(tiny_byt5_dir))
    return app_module.app


@pytest.fixture
def patched_predict_ticket(monkeypatch, model_service_app):
    """Points agent/tools.py's predict_ticket at model_service_app in-process,
    so agent/replay.py::replay_classification can run without any real
    network call or running server."""
    monkeypatch.setattr(tools, "_model_http", _ASGIAsyncClient(model_service_app))


@pytest.fixture
def patched_predict_ticket_fixed(monkeypatch):
    """Deterministic predict_ticket stub: returns caller-controlled
    confidence per head, for tests that need to force a specific
    route_after_classification outcome without depending on the real
    (randomly-initialized) tiny-ByT5 fixture's meaningless confidence."""

    def _make(confidences: dict[str, float]):
        def _fake_predict(payload):
            predictions = {
                head: HeadPrediction(label=f"label_{head}", class_id=0, confidence=conf)
                for head, conf in confidences.items()
            }
            return PredictResponse(
                corpus="multi_lang",
                arch="tfidf",
                model_family="test",
                predictions=predictions,
                detected_language="en",
            )

        monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(_fake_predict))

    return _make


@pytest.fixture
def patched_knowledge_and_tickets(monkeypatch):
    """Stubs query_itsm_knowledge_base/query_external_rag (enrichment_node's
    two-source fan-out, item 4) and create_incident (as agent.nodes binds
    them) to canned results: most full-graph tests care about routing/state
    transitions, not re-verifying the KB/ITSM contract shapes (covered by
    step 1's mock-level fixes)."""

    def _fake_itsm_kb(payload):
        return [
            {
                "article_id": "kb001",
                "title": "Test SN KB",
                "snippet": "Do X then Y.",
                "url": "http://example.com/kb001",
                "relevance_score": 1.0,
                "source": "itsm_kb",
            }
        ]

    def _fake_external_rag(payload):
        return [
            {
                "article_id": "doc001",
                "title": "Test RAG doc",
                "snippet": "Do A then B.",
                "url": "http://example.com/doc001",
                "relevance_score": 0.9,
                "source": "external_rag",
            }
        ]

    monkeypatch.setattr(nodes, "query_itsm_knowledge_base", _FakeTool(_fake_itsm_kb))
    monkeypatch.setattr(nodes, "query_external_rag", _FakeTool(_fake_external_rag))

    created = {"count": 0}

    def _fake_create_incident(payload):
        created["count"] += 1
        return {"incidentId": f"test-inc-{created['count']}", "number": f"INC000{created['count']:04d}"}

    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(_fake_create_incident))
    return created


@pytest.fixture
def patched_create_incident_failure(monkeypatch):
    """Variant of patched_knowledge_and_tickets's create_incident stub that
    raises, for the dispatch-failure test case."""

    def _raise(payload):
        raise httpx.ConnectError("connection refused (test)")

    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(_raise))


@pytest.fixture
def tickets_service_app(monkeypatch):
    """A real docker/mock-tickets/app.py FastAPI app, backed by mongomock
    instead of a live MongoDB: needed by step 8's offline
    routing-reconciliation job tests, which seed/read incident records
    without a running Mongo instance. Loaded via
    importlib.util.spec_from_file_location under a synthetic module name,
    mirroring tests/model_service/conftest.py::reload_app_module's pattern
    (docker/mock-tickets isn't a normal importable package: hyphenated
    directory name, and this sidesteps any sys.modules "app" collision with
    this repo's own app/ package, same rationale as that helper's docstring)."""
    monkeypatch.setattr(pymongo, "MongoClient", mongomock.MongoClient)
    monkeypatch.setenv("MONGO_URL", "mongodb://localhost:27017")

    mock_tickets_dir = Path(__file__).resolve().parents[2] / "docker" / "mock-tickets"
    module_name = "_mock_tickets_app_under_test"
    sys.modules.pop(module_name, None)

    spec = importlib.util.spec_from_file_location(module_name, mock_tickets_dir / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.app


@pytest.fixture
def tickets_client_asgi(tickets_service_app):
    """A real lib/tickets_client.py::TicketsClient wired to tickets_service_app
    via an in-process ASGI transport (no real socket): reused by step 8's
    reconciliation-job tests to seed/read incidents through the same client
    `scripts/feedback_events.py reconcile` itself uses."""
    client = TicketsClient(cfg.tickets)
    client._http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=tickets_service_app),
        base_url="http://testserver",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        timeout=30.0,
    )
    return client


@pytest.fixture
def compiled_graph():
    """A FRESH compiled graph per test (own build_graph() call, own
    MemorySaver instance), not the shared agent.graph.graph module-level
    singleton, so state from one test can never leak into another via a
    shared checkpointer."""
    return build_graph().compile(
        checkpointer=MemorySaver(serde=state_serde()),
        interrupt_before=INTERRUPT_BEFORE,
    )


# ── Squid-backed gateway routes, shared by test_squid_router.py and test_support_router.py ──


@pytest.fixture
def mock_squid_app(mongo_test_db):
    """docker/mock-squid's app on the test Mongo database (requires_mongo tests only)."""
    return reload_mock_app_module("mock-squid", "_mock_squid_app_under_test", mongo_test_db)


@pytest.fixture
def squid_client_with():
    """A gateway TestClient factory whose SquidClient goes through an httpx.MockTransport
    stub, so each test controls Squid's response and no live Mongo is needed."""

    def _make(handler):
        def _override():
            return SquidClient(cfg.squid, transport=httpx.MockTransport(handler))

        app.dependency_overrides[get_squid_client] = _override
        return TestClient(app)

    yield _make
    app.dependency_overrides.pop(get_squid_client, None)
