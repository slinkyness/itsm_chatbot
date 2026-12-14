"""
tests/agent/_shared.py
───────────────────────
Constants, stubs and builders that test modules import by name, kept apart from
tests/agent/conftest.py so an importer (tests/scripts, bench_graph_latency.py, the
agent KPI tests) loads only these light modules, not the gateway, the graph and Mongo
that the conftest's fixtures need.
"""

from datetime import datetime, timezone

import httpx

from agent.feedback_log import retraining_fields
from src.schema.app import HeadPrediction
from src.schema.feedback import FeedbackEvent

# ── shared conversation inputs ────────────────────────────────────────────────────────────────

# A first message long enough to pass clarification_node's description gate.
LONG_MESSAGE = "My VPN client fails to connect after the latest Windows update."
# Per-head confidences for patched_predict_ticket_fixed that clear every routing threshold.
HIGH_CONFIDENCE = {"type": 0.95, "queue": 0.95}
# The confidence of a hand-built HeadPrediction whose value the test does not inspect.
CONFIDENT_SCORE = 0.9


class RaisingLLMClient:
    """An LLM client whose `complete` raises `error`, for the fallback-on-failure tests."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    async def complete(self, **kwargs):
        raise self._error


class FailIfCalledLLM:
    """An LLM client that fails the test if `complete` is called at all."""

    def __init__(self, reason: str = "must not call the LLM client when no provider is configured") -> None:
        self._reason = reason

    async def complete(self, **kwargs):
        raise AssertionError(self._reason)


class _ASGIAsyncClient:
    """Drop-in stand-in for agent/tools.py's _model_http (an
    httpx.AsyncClient): routes .post(path, json=...) through an in-process
    ASGI transport to a FastAPI app instead of a real socket. Only `.post` is
    implemented since that's the only method predict_ticket calls."""

    def __init__(self, app) -> None:
        self._app = app

    async def post(self, url: str, **kwargs):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self._app), base_url="http://testserver"
        ) as client:
            return await client.post(url, **kwargs)


class _FakeTool:
    """StructuredTool (a langchain @tool-decorated pydantic model) rejects
    `setattr(tool, "invoke", ...)`: its schema has no `invoke` field.
    Rebinding the module-level name in agent.nodes to a plain stand-in with
    `.invoke`/`.ainvoke` methods sidesteps that restriction (a name rebind,
    not a pydantic attribute set). `fn` is a plain sync callable in both
    cases: `.ainvoke` just awaits nothing extra around it, since the fake
    doesn't need to actually perform I/O."""

    def __init__(self, fn):
        self._fn = fn

    def invoke(self, payload):
        return self._fn(payload)

    async def ainvoke(self, payload):
        return self._fn(payload)


# ── FeedbackEvent builders, shared by tests/agent/test_feedback_log.py and ──────────────
# ── tests/scripts/test_feedback_export_candidates.py ─────────────────────────────────

_TEXT = "Hallo Hans Muster, VPN client fails, mail hans@example.ch"


def _preds() -> dict:
    return {
        "type": HeadPrediction(label="network", class_id=1, confidence=CONFIDENT_SCORE),
        "queue": HeadPrediction(label="Network Ops", class_id=2, confidence=CONFIDENT_SCORE),
    }


def _fields(confirmed=None, labels=None, text=_TEXT, lang="de") -> dict:
    return retraining_fields(
        text=text,
        final_labels=labels or {"type": "network", "queue": "Network Ops"},
        confirmed=confirmed or {},
        detected_language=lang,
        corpus="multi_lang",
        arch="shared",
        family="xlmr",
        submission_mode="agent",
    )


def _dispatch(ticket="T1", session="s1", **kw) -> FeedbackEvent:
    return FeedbackEvent(
        session_id=session,
        timestamp=datetime.now(timezone.utc),
        event_type="dispatch_succeeded",
        original_predictions=_preds(),
        itsm_ticket_id=ticket,
        **_fields(**kw),
    )
