"""
tests/agent/test_tools.py
──────────────────────────
Unit tests for agent/tools.py::_create_incident_async's own failure-handling
logic (the create_incident @tool's implementation) -- distinct from
tests/agent/test_dispatch_node.py, which exercises dispatch_node with
create_incident replaced wholesale by a _FakeTool. Here the real
_create_incident_async runs against a real TicketsClient wired to an
httpx.MockTransport (no real socket), so create_incident's own two-call
sequence (create_incident, then add_worknote) is genuinely exercised.
"""

import json

import httpx
from langdetect import DetectorFactory
from langdetect.language import Language

import agent.tools as tools
from agent.tools import _create_incident_async
from lib.tickets_client import TicketsClient
from src.schema.app import ConversationTurn, CreateIncidentRequest
from tests.conftest import checked


def _client_factory(handler):
    def _make(cfg):
        return TicketsClient(cfg, transport=httpx.MockTransport(handler))

    return _make


def _request(**overrides) -> CreateIncidentRequest:
    fields = dict(
        partner_id="SystemX",
        channel="vendor",
        description="VPN broken",
        short_description="VPN broken",
        conversation_history=[
            ConversationTurn(timestamp="2024-04-23 14:30:00", speaker="user", message="hi")
        ],
    )
    fields.update(overrides)
    return CreateIncidentRequest(**fields)


async def test_create_incident_async_keeps_ticket_id_when_worknote_fails(monkeypatch):
    """The ticket already exists in ITSM once create_incident succeeds -- a
    follow-up add_worknote failure must not lose the incidentId, or any retry
    keyed off a lost incidentId would create a duplicate ticket
    (agent-graph audit finding)."""
    violations: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/incident" and request.method == "POST":
            return httpx.Response(200, json={"data": {"incidentId": "inc-1"}})
        if request.url.path == "/incident/addWorknote":
            return httpx.Response(500, json={"error": "boom"})
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    monkeypatch.setattr(tools, "TicketsClient", _client_factory(handler))

    record = await _create_incident_async(_request())

    with checked(violations, "ticket_id_survive_worknote_failure"):
        if not (record["incidentId"] == "inc-1"):
            violations.append("ticket_id_survive_worknote_failure: the ticket ID must survive a worknote failure")
    with checked(violations, "failed_add_worknote_call_flagged_on"):
        if not (record["_worknote_failed"] is True):
            violations.append("failed_add_worknote_call_flagged_on: a failed add_worknote call must be flagged on the record")
    with checked(violations, "worknote_failure_reason_captured"):
        if not (record["_worknote_error"]):
            violations.append("worknote_failure_reason_captured: the worknote failure reason must be captured")

    if violations:
        raise AssertionError(
            f"Validation def create_incident_async_keeps_ticket_id_when_worknote_fails failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_create_incident_async_succeeds_when_both_calls_succeed(monkeypatch):
    violations: list[str] = []
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/incident" and request.method == "POST":
            return httpx.Response(200, json={"data": {"incidentId": "inc-2"}})
        if request.url.path == "/incident/addWorknote":
            return httpx.Response(200, json={"data": {"incidentId": "inc-2", "worknoteAdded": True}})
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    monkeypatch.setattr(tools, "TicketsClient", _client_factory(handler))

    record = await _create_incident_async(_request())

    with checked(violations, "ticket_id_returned_when_both_calls"):
        if not (record["incidentId"] == "inc-2"):
            violations.append("ticket_id_returned_when_both_calls: the ticket ID must be returned when both calls succeed")
    with checked(violations, "no_failure_flag_set_when_add_worknote"):
        if not ("_worknote_failed" not in record):
            violations.append("no_failure_flag_set_when_add_worknote: no failure flag must be set when add_worknote succeeds")

    if violations:
        raise AssertionError(
            f"Validation def create_incident_async_succeeds_when_both_calls_succeed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_create_incident_async_raises_when_create_itself_fails(monkeypatch):
    """No ticket exists yet if create_incident fails -- this must still raise
    (nothing to preserve), unlike the add_worknote case above."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    monkeypatch.setattr(tools, "TicketsClient", _client_factory(handler))

    try:
        await _create_incident_async(_request())
    except httpx.HTTPStatusError:
        pass
    else:
        raise AssertionError("create_incident failing must still raise, not be swallowed")


async def test_predict_ticket_sends_the_backend_only_when_one_is_chosen(monkeypatch):
    """A session's backend (agent/chat.py, config model.backends) travels in the /predict body;
    without one the body names none, so a single-manifest model service keeps working."""
    violations: list[str] = []
    bodies: list[dict] = []
    answer = {
        "corpus": "multi_lang",
        "arch": "shared",
        "model_family": "xlmr",
        "predictions": {"type": {"label": "Incident", "class_id": 1, "confidence": 0.9}},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=answer)

    monkeypatch.setattr(tools, "_model_http", httpx.AsyncClient(base_url="http://model", transport=httpx.MockTransport(handler)))
    cases = [("chosen_backend_sent", "xlmr", "xlmr"), ("no_backend_no_field", None, "<absent>")]
    for label, backend, want in cases:
        with checked(violations, label):
            await tools.predict_ticket.ainvoke({"user_message": "vpn issue", "backend": backend})
            got = bodies[-1].get("backend", "<absent>")
            if got != want:
                violations.append(f"{label}: expected backend {want!r} in the /predict body, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def predict_ticket backend field failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )

# ── detect_language: restricted to the supported languages ───────────────────


def test_detect_language_keeps_the_most_probable_supported_candidate(monkeypatch):
    violations: list[str] = []
    cases = [
        ("supported_first", [Language("de", 0.9), Language("nl", 0.1)], "de"),
        ("unsupported_first_supported_next", [Language("nl", 0.6), Language("de", 0.4)], "de"),
        ("none_supported_is_english", [Language("af", 0.99)], "en"),
        ("italian_is_supported", [Language("it", 0.95)], "it"),
    ]
    for label, candidates, want in cases:
        with checked(violations, label):
            monkeypatch.setattr(tools, "detect_langs", lambda text, c=candidates: c)
            got = tools.detect_language.invoke({"text": "any text"})
            if got != want:
                violations.append(f"{label}: candidates {candidates} must give {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def detect_language candidates failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_detect_language_is_english_when_detection_fails():
    got = tools.detect_language.invoke({"text": "12345 !!!"})
    assert got == "en", f"text without letters cannot be detected and must fall back to English, got {got!r}"


def test_detect_language_on_real_text_stays_in_the_supported_set(monkeypatch):
    """The short line that langdetect read as Afrikaans, and one ticket per supported language (seeded, as
    the corpus language-label check is, so the result does not vary between runs)."""
    monkeypatch.setattr(DetectorFactory, "seed", 0)
    violations: list[str] = []
    cases = [
        ("short_english_line", "Printer not working.", "en"),
        ("german", "Seit dem Update kann ich mich nicht mehr im Kundenportal anmelden.", "de"),
        ("french", "Depuis ce matin, l'application de messagerie se ferme dès que j'ouvre une pièce jointe.", "fr"),
        ("italian", "Da questa mattina la stampante di rete non funziona e non riusciamo a stampare le fatture.", "it"),
        ("spanish", "Desde la actualización de ayer no puedo iniciar sesión en el portal de clientes.", "es"),
        ("portuguese", "Desde a atualização de ontem não consigo entrar no portal de clientes.", "pt"),
    ]
    for label, text, want in cases:
        with checked(violations, label):
            got = tools.detect_language.invoke({"text": text})
            if got != want:
                violations.append(f"{label}: {text!r} must be read as {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def detect_language real text failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
