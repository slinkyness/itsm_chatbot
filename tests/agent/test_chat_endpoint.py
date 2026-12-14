"""
tests/agent/test_chat_endpoint.py
────────────────────────────────────
Exercises agent/chat.py's HTTP front door against the real
app.main.app via FastAPI's TestClient: the same pattern
tests/model_service/test_predict_shared.py already establishes. Classifier/
knowledge/ITSM calls are stubbed via tests/agent/conftest.py's
patched_predict_ticket_fixed/patched_knowledge_and_tickets fixtures (the true
I/O boundary); this file is about session/routing behavior at the HTTP
layer, not re-verifying contract shapes covered elsewhere.

patched_knowledge_and_tickets returns non-empty results for both KB sources,
so every long-message turn now pauses at self_help_review before
human_review (the self-help offer): tests that
only care about the review/dispatch mechanics decline it first via
_decline_self_help, matching what a user who didn't get their answer from
self-help would do.
"""

import asyncio

from fastapi.testclient import TestClient

import agent.chat as chat_module
import agent.nodes as nodes
import agent.ticket_nodes as ticket_nodes
from agent import prompts
from agent.state import confidence_threshold
from app.main import app
from src.config.app import cfg
from src.schema.app import HeadPrediction, LabelCandidate, PredictResponse
from tests.agent._shared import HIGH_CONFIDENCE, LONG_MESSAGE, _FakeTool
from tests.conftest import checked

client = TestClient(app)


def _decline_self_help(session_id: str) -> None:
    resp = client.post(f"/chat/{session_id}/self-help", json={"resolved": False})
    assert resp.status_code == 200, "expected a pending self-help offer to decline"


def test_send_message_returns_agent_message_and_awaiting_self_help(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    session_id = "session-turn1"

    resp = client.post(f"/chat/{session_id}/message", json={"message": LONG_MESSAGE})

    with checked(violations, "normal_message_not_error"):
        if not (resp.status_code == 200):
            violations.append("normal_message_not_error: a normal message must not error")
    body = resp.json()
    with checked(violations, "response_echo_session_id"):
        if not (body["session_id"] == session_id):
            violations.append("response_echo_session_id: the response must echo the session_id")
    with checked(violations, "long_high_confidence_message_on_turn_1"):
        if not (body["awaiting_self_help"] is True):
            violations.append("long_high_confidence_message_on_turn_1: a long, high-confidence message on turn 1 with non-empty KB results must "
                "pause at self_help_review before human_review")
    with checked(violations, "paused_self_help_offer_come_before"):
        if not (body["awaiting_review"] is False):
            violations.append("paused_self_help_offer_come_before: a paused self-help offer must come before review, so review is not awaited yet")

    if violations:
        raise AssertionError(
            f"Validation def send_message_returns_agent_message_and_awaiting_self_help failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_message_then_review_approve_dispatches(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    session_id = "session-approve"

    client.post(f"/chat/{session_id}/message", json={"message": LONG_MESSAGE})
    _decline_self_help(session_id)
    resp = client.post(f"/chat/{session_id}/review", json={"approved": True})

    with checked(violations, "endpoint_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"endpoint_answer_200: the endpoint must answer 200, got {resp.status_code}: {resp.text}")
    body = resp.json()
    with checked(violations, "approving_draft_dispatch_ticket"):
        if not (body["dispatched"] is True):
            violations.append("approving_draft_dispatch_ticket: approving the draft must dispatch the ticket")
    with checked(violations, "dispatched_ticket_carry_itsm_ticket_id"):
        if not (body["itsm_ticket_id"] is not None):
            violations.append("dispatched_ticket_carry_itsm_ticket_id: a dispatched ticket must carry an itsm_ticket_id")
    with checked(violations, "successful_dispatch_not_set_dispatch"):
        if not (body["dispatch_error"] is None):
            violations.append("successful_dispatch_not_set_dispatch: a successful dispatch must not set dispatch_error")

    if violations:
        raise AssertionError(
            f"Validation def message_then_review_approve_dispatches failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_self_help_yes_resolves_without_review(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    session_id = "session-self-help-yes"

    client.post(f"/chat/{session_id}/message", json={"message": LONG_MESSAGE})
    resp = client.post(f"/chat/{session_id}/self-help", json={"resolved": True})

    with checked(violations, "endpoint_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"endpoint_answer_200: the endpoint must answer 200, got {resp.status_code}: {resp.text}")
    body = resp.json()
    with checked(violations, "yes_that_solved_self_help_answer_resolve"):
        if not (body["resolved_without_ticket"] is True):
            violations.append(f"yes_that_solved_self_help_answer_resolve: a 'yes, that solved it' self-help answer must resolve without a ticket, got {body!r}")
    with checked(violations, "self_help_resolution_not_dispatch_ticket"):
        if not (body["dispatched"] is False):
            violations.append(f"self_help_resolution_not_dispatch_ticket: a self-help resolution must not dispatch a ticket, got {body!r}")
    with checked(violations, "paused_self_help_offer_come_before"):
        if not (body["awaiting_review"] is False):
            violations.append("paused_self_help_offer_come_before: a paused self-help offer must come before review, so review is not awaited yet")
    with checked(violations, "after_self_help_answer_no_self_help"):
        if not (body["awaiting_self_help"] is False):
            violations.append("after_self_help_answer_no_self_help: after the self-help answer no self-help offer may be pending")

    if violations:
        raise AssertionError(
            f"Validation def self_help_yes_resolves_without_review failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_review_rejected_waits_for_next_message_before_a_new_draft(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    session_id = "session-reject"

    client.post(f"/chat/{session_id}/message", json={"message": LONG_MESSAGE})
    _decline_self_help(session_id)
    resp = client.post(
        f"/chat/{session_id}/review", json={"approved": False, "feedback": "wrong category"}
    )

    with checked(violations, "endpoint_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"endpoint_answer_200: the endpoint must answer 200, got {resp.status_code}: {resp.text}")
    body = resp.json()
    with checked(violations, "rejected_draft_not_dispatched"):
        if not (body["dispatched"] is False):
            violations.append("rejected_draft_not_dispatched: a rejected draft must not be dispatched")
    with checked(violations, "rejection_waits_for_a_message"):
        if body["awaiting_review"] is not False or body["agent_message"] != prompts.DRAFT_REJECTED:
            violations.append(
                "rejection_waits_for_a_message: a rejection must ask what should change and wait for the next "
                f"message, not offer another draft at once, got awaiting_review={body['awaiting_review']!r}, "
                f"agent_message={body['agent_message']!r}"
            )
    with checked(violations, "rejected_draft_withdrawn"):
        if body.get("draft_solution") is not None or body.get("draft_description") is not None:
            violations.append(
                "rejected_draft_withdrawn: the response to a rejection must not carry the rejected draft, got "
                f"draft_solution={body.get('draft_solution')!r}, draft_description={body.get('draft_description')!r}"
            )
    with checked(violations, "next_message_brings_new_draft"):
        resp = client.post(f"/chat/{session_id}/message", json={"message": "It is the printer on floor 3, not the VPN."})
        if resp.status_code != 200 or resp.json()["awaiting_review"] is not True:
            violations.append(
                "next_message_brings_new_draft: the customer's next message must lead to a new draft awaiting review "
                f"(self-help is not offered twice), got {resp.status_code}: {resp.text}"
            )
        elif "printer on floor 3" not in (resp.json()["draft_description"] or ""):
            violations.append(
                "next_message_brings_new_draft: the new draft must include the customer's new message, got "
                f"{resp.json()['draft_description']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def review_rejected_waits_for_next_message_before_a_new_draft failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_review_approved_with_edit_files_the_edited_ticket(
    monkeypatch, patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    filed: list[dict] = []
    stub = ticket_nodes.create_incident

    def _recording(payload):
        filed.append(payload["request"])
        return stub.invoke(payload)

    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(_recording))
    session_id = "session-edit"

    client.post(f"/chat/{session_id}/message", json={"message": LONG_MESSAGE})
    _decline_self_help(session_id)
    with checked(violations, "empty_description_refused"):
        resp = client.post(f"/chat/{session_id}/review", json={"approved": True, "description": "   "})
        if resp.status_code != 422 or filed:
            violations.append(f"empty_description_refused: an empty edited description must be 422 and file nothing, got {resp.status_code}, {len(filed)} filed")
    edited = "The VPN client on my laptop drops every ten minutes since the update on Monday."
    resp = client.post(
        f"/chat/{session_id}/review", json={"approved": True, "title": "VPN drops every ten minutes", "description": edited}
    )
    with checked(violations, "edited_ticket_dispatched"):
        if resp.status_code != 200 or resp.json()["dispatched"] is not True:
            violations.append(f"edited_ticket_dispatched: approving with an edit must dispatch, got {resp.status_code}: {resp.text}")
    with checked(violations, "edited_text_filed"):
        request = filed[-1] if filed else {}
        if request.get("short_description") != "VPN drops every ten minutes" or not str(request.get("description", "")).startswith(edited):
            violations.append(f"edited_text_filed: the filed ticket must carry the customer's title and description, got {request!r}")

    if violations:
        raise AssertionError(
            f"Validation def review_approved_with_edit_files_the_edited_ticket failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_pending_review_offers_the_ticket_text_for_editing(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    session_id = "session-draft-fields"

    client.post(f"/chat/{session_id}/message", json={"message": LONG_MESSAGE})
    body = client.post(f"/chat/{session_id}/self-help", json={"resolved": False}).json()
    with checked(violations, "draft_fields_while_awaiting_review"):
        if body["awaiting_review"] is not True or not body["draft_description"] or body["draft_title"] is None:
            violations.append(f"draft_fields_while_awaiting_review: a pending review must carry the ticket's title and description, got {body!r}")
    with checked(violations, "draft_text_is_the_ticket_text"):
        if body["draft_description"] and body["draft_description"] not in (body["agent_message"] or ""):
            violations.append("draft_text_is_the_ticket_text: the editable description must be the ticket text the review message shows")

    if violations:
        raise AssertionError(
            f"Validation def pending_review_offers_the_ticket_text_for_editing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_review_without_pending_draft_returns_409():
    resp = client.post("/chat/session-never-started/review", json={"approved": True})
    assert resp.status_code == 409, (
        "reviewing a session that never reached human_review must be rejected, "
        "not silently no-op or crash"
    )


def test_message_while_awaiting_review_returns_409(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    """agent/chat.py's send_message must guard against a pending human_review
    the same way review_draft/answer_self_help already guard their own entry
    points -- otherwise a plain message sent while paused would resume the
    graph past the interrupt with no user_approved decision ever injected,
    landing on route_after_human_review's defensive None-guard (agent/graph.py)
    instead of a real approve/reject."""
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    session_id = "session-message-during-review"

    client.post(f"/chat/{session_id}/message", json={"message": LONG_MESSAGE})
    _decline_self_help(session_id)  # now paused at human_review

    resp = client.post(f"/chat/{session_id}/message", json={"message": "actually, wait"})

    assert resp.status_code == 409, (
        "a plain message must not be allowed to silently resume a session "
        "paused at human_review"
    )


def test_message_while_awaiting_self_help_returns_409(
    patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    """Same guard as test_message_while_awaiting_review_returns_409, for the
    self_help_review pause instead of human_review."""
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    session_id = "session-message-during-self-help"

    client.post(f"/chat/{session_id}/message", json={"message": LONG_MESSAGE})  # pauses at self_help_review

    resp = client.post(f"/chat/{session_id}/message", json={"message": "actually, wait"})

    assert resp.status_code == 409, (
        "a plain message must not be allowed to silently resume a session "
        "paused at self_help_review"
    )


def test_two_sessions_do_not_share_state(patched_predict_ticket_fixed, patched_knowledge_and_tickets):
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    violations: list[str] = []

    resp_a = client.post("/chat/session-a/message", json={"message": LONG_MESSAGE})
    resp_b = client.post("/chat/session-b/message", json={"message": "short"})

    with checked(violations, "session_a_reaches_self_help"):
        body_a = resp_a.json()
        if body_a["session_id"] != "session-a":
            violations.append(f"session_a_reaches_self_help: expected session_id 'session-a', got {body_a['session_id']!r}")
        if body_a["awaiting_self_help"] is not True:
            violations.append(
                "session_a_reaches_self_help: session-a's long message with non-empty KB results "
                f"must reach self_help_review, got awaiting_self_help={body_a['awaiting_self_help']!r}"
            )

    with checked(violations, "session_b_unaffected_by_session_a"):
        body_b = resp_b.json()
        if body_b["session_id"] != "session-b":
            violations.append(f"session_b_unaffected_by_session_a: expected session_id 'session-b', got {body_b['session_id']!r}")
        if body_b["awaiting_review"] is not False:
            violations.append(
                "session_b_unaffected_by_session_a: session-b's short message must still be in "
                "clarification, unaffected by session-a's state — regression guard for thread_id "
                f"keying, got awaiting_review={body_b['awaiting_review']!r}"
            )
        if body_b["awaiting_self_help"] is not False:
            violations.append(
                f"session_b_unaffected_by_session_a: expected awaiting_self_help False, got {body_b['awaiting_self_help']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def send_message (session isolation) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_empty_message_does_not_crash(patched_predict_ticket_fixed, patched_knowledge_and_tickets):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    resp = client.post("/chat/session-empty/message", json={"message": ""})
    with checked(violations, "empty_message_not_500_should_just_stay"):
        if not (resp.status_code == 200):
            violations.append("empty_message_not_500_should_just_stay: an empty message must not 500 — it should just stay incomplete")
    with checked(violations, "empty_message_not_reach_review"):
        if not (resp.json()["awaiting_review"] is False):
            violations.append(f"empty_message_not_reach_review: an empty message must not reach review, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def empty_message_does_not_crash failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_oversized_message_is_handled(patched_predict_ticket_fixed, patched_knowledge_and_tickets):
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    huge_message = "cannot connect " * 5_000  # ~75KB
    resp = client.post("/chat/session-huge/message", json={"message": huge_message})
    assert resp.status_code == 200, (
        "an oversized message must not 500 — _merge_description's "
        "_MAX_DESCRIPTION_CHARS cap must handle it gracefully"
    )


def test_hung_graph_invoke_returns_504_within_the_configured_deadline(monkeypatch):
    """agent/chat.py::_invoke_with_deadline is the backstop for a hang the
    circuit breaker/retry layer (lib/resilience.py) didn't catch -- this
    proves the HTTP request itself is bounded, not just the individual
    client calls inside the graph. graph.ainvoke is replaced with something
    that never resolves; a tiny turn_deadline_seconds keeps this test itself
    fast rather than actually waiting out a real deadline."""
    monkeypatch.setattr(cfg.gateway, "turn_deadline_seconds", 0.05)

    async def _hang(*args, **kwargs):
        await asyncio.Event().wait()  # never set -- simulates a stuck call

    monkeypatch.setattr(chat_module.graph, "ainvoke", _hang)

    resp = client.post("/chat/session-hung/message", json={"message": "vpn is broken"})

    assert resp.status_code == 504, "a graph invoke exceeding the turn deadline must return 504, not hang"


# ── classifier backend per conversation ───────────────────────────────────────────────────────
#
# config model.backends lists what a session may choose; the first message's choice is sent with
# every /predict of that session and cannot change later.


def _recording_predict(monkeypatch, seen: list, confidences=None):
    def _fake_predict(payload):
        seen.append(payload.get("backend"))
        predictions = {
            head: HeadPrediction(
                label=f"label_{head}",
                class_id=0,
                confidence=conf,
                probs=[conf, 1 - conf],
                candidates=[LabelCandidate(label=f"label_{head}", prob=conf), LabelCandidate(label="other", prob=1 - conf)],
            )
            for head, conf in (confidences or HIGH_CONFIDENCE).items()
        }
        return PredictResponse(corpus="multi_lang", arch="tfidf", model_family="test", predictions=predictions)

    monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(_fake_predict))
    monkeypatch.setattr(chat_module.tools, "predict_ticket", _FakeTool(_fake_predict))


def test_chosen_backend_reaches_predict_and_is_fixed_for_the_session(monkeypatch, patched_knowledge_and_tickets):
    violations: list[str] = []
    monkeypatch.setattr(cfg.model, "backends", ["tfidf", "xlmr"])
    seen: list = []
    # Unsure on every head: the agent asks and ends the turn without pausing, so the next
    # message is a normal one and only the backend change can refuse it.
    _recording_predict(monkeypatch, seen, confidences={"type": 0.3, "queue": 0.3})

    with checked(violations, "chosen_backend_forwarded"):
        resp = client.post("/chat/session-backend/message", json={"message": LONG_MESSAGE, "backend": "xlmr"})
        if resp.status_code != 200 or seen != ["xlmr"]:
            violations.append(f"chosen_backend_forwarded: expected one /predict with backend xlmr, got {resp.status_code} {seen}")
    with checked(violations, "same_backend_accepted_later"):
        resp = client.post("/chat/session-backend/message", json={"message": "It started on Monday.", "backend": "xlmr"})
        if resp.status_code != 200 or seen[-1] != "xlmr":
            violations.append(f"same_backend_accepted_later: repeating the session's backend must be accepted, got {resp.status_code} {seen}")
    with checked(violations, "changing_backend_refused"):
        resp = client.post("/chat/session-backend/message", json={"message": "more", "backend": "tfidf"})
        if resp.status_code != 409 or "classified with" not in resp.text:
            violations.append(f"changing_backend_refused: a later message naming another backend must be 409, got {resp.status_code} {resp.text}")
    with checked(violations, "unlisted_backend_refused"):
        resp = client.post("/chat/session-other/message", json={"message": LONG_MESSAGE, "backend": "byt5"})
        if resp.status_code != 422:
            violations.append(f"unlisted_backend_refused: a backend outside model.backends must be 422, got {resp.status_code}")
    with checked(violations, "no_backend_sends_none"):
        seen.clear()
        client.post("/chat/session-default/message", json={"message": LONG_MESSAGE})
        if seen != [None]:
            violations.append(f"no_backend_sends_none: a session without a choice must send no backend, got {seen}")

    if violations:
        raise AssertionError(
            f"Validation def chat backend choice failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── trace and comparison (gateway.demo_trace) ─────────────────────────────────────────────────


def test_trace_is_off_by_default_and_reports_path_and_gates_when_on(monkeypatch, patched_knowledge_and_tickets):
    violations: list[str] = []
    monkeypatch.setattr(cfg.model, "backends", ["tfidf"])
    _recording_predict(monkeypatch, [])
    client.post("/chat/session-trace/message", json={"message": LONG_MESSAGE, "backend": "tfidf"})

    with checked(violations, "off_by_default"):
        monkeypatch.setattr(cfg.gateway, "demo_trace", False)
        if client.get("/chat/session-trace/trace").status_code != 404:
            violations.append("off_by_default: /trace must be 404 while gateway.demo_trace is false")
    monkeypatch.setattr(cfg.gateway, "demo_trace", True)
    body = client.get("/chat/session-trace/trace").json()
    with checked(violations, "path_runs_classification"):
        if "classification" not in body["node_path"] or body["waiting_at"] != "self_help_review":
            violations.append(
                f"path_runs_classification: expected classification on the path and a pause at self_help_review, "
                f"got {body['node_path']} waiting at {body['waiting_at']}"
            )
    with checked(violations, "heads_carry_gates"):
        heads = {h["head"]: h for h in body["heads"]}
        want = {head: (confidence_threshold(head), "accepted") for head in HIGH_CONFIDENCE}
        got = {head: (h["threshold"], h["status"]) for head, h in heads.items()}
        if got != want:
            violations.append(f"heads_carry_gates: expected (threshold, status) {want}, got {got}")
    with checked(violations, "backend_recorded"):
        if body["backend"] != "tfidf":
            violations.append(f"backend_recorded: the trace must name the session's backend, got {body['backend']}")
    with checked(violations, "unknown_session_404"):
        if client.get("/chat/never-seen/trace").status_code != 404:
            violations.append("unknown_session_404: a session with no state must be 404")

    if violations:
        raise AssertionError(
            f"Validation def chat trace failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_compare_runs_every_configured_backend(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(cfg.model, "backends", ["tfidf", "xlmr"])
    seen: list = []
    _recording_predict(monkeypatch, seen)

    with checked(violations, "off_by_default"):
        monkeypatch.setattr(cfg.gateway, "demo_trace", False)
        if client.post("/chat/compare", json={"text": LONG_MESSAGE}).status_code != 404:
            violations.append("off_by_default: /compare must be 404 while gateway.demo_trace is false")
    monkeypatch.setattr(cfg.gateway, "demo_trace", True)
    with checked(violations, "one_result_per_backend"):
        body = client.post("/chat/compare", json={"text": LONG_MESSAGE}).json()
        if seen != ["tfidf", "xlmr"] or sorted(body["results"]) != ["tfidf", "xlmr"]:
            violations.append(f"one_result_per_backend: expected calls and results for tfidf and xlmr, got {seen} / {body}")
    with checked(violations, "backends_listing"):
        listing = client.get("/chat/backends").json()
        if listing["backends"] != ["tfidf", "xlmr"]:
            violations.append(f"backends_listing: /chat/backends must list model.backends, got {listing}")

    if violations:
        raise AssertionError(
            f"Validation def chat backend comparison failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
