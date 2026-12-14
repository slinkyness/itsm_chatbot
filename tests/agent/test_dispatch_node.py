"""tests/agent/test_dispatch_node.py
────────────────────────────────────
dispatch_node (agent/ticket_nodes.py) unit tests, called directly (not through the
compiled graph). dispatch_node is async: create_incident is an async tool,
awaited inside the graph's own running event loop (see dispatch_node's own
docstring), so these are async test functions (pyproject.toml's
asyncio_mode="auto" runs them without per-test decorators), with
create_incident rebound to a _FakeTool stand-in (a StructuredTool won't
accept an arbitrary `.invoke`/`.ainvoke` override, so the name binding in
agent.nodes's namespace is replaced instead: same pattern
tests/agent/conftest.py's patched_knowledge_and_tickets fixture uses).

Covers the dispatch_node rewrite for the ticketing system's incident-creation
contract: itsm_ticket_id must read `incidentId` (not the
now-nonexistent `sys_id`), and the predicted category/assignment_group must
be fused into the outgoing `description` as marked informational text rather
than written to now-removed structured fields.

Also covers: feedback events.
"""

import httpx
import pytest

import agent.feedback_log as feedback_log
import agent.nodes as nodes
import agent.ticket_nodes as ticket_nodes
import agent.tools as tools
from agent import prompts
from agent.description import truncated_title
from agent.graph import route_after_classification
from agent.ticket_nodes import dispatch_node
from src.schema.app import CreateIncidentRequest, HeadPrediction
from tests.agent._shared import CONFIDENT_SCORE, _FakeTool
from tests.conftest import checked


# ── failure handling ──────────────────────────────────────────────────────────────────────────


def _state(**overrides):
    state = {
        "problem_description": "cannot connect to vpn",
        "predictions": {
            "type": HeadPrediction(label="Incident", class_id=0, confidence=CONFIDENT_SCORE),
            "queue": HeadPrediction(label="Network Operations", class_id=1, confidence=CONFIDENT_SCORE),
        },
        "incident_request": None,
        "session_id": "sess-1",
    }
    state.update(overrides)
    return state


async def test_dispatch_success_reads_incident_id(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(ticket_nodes, "create_incident",
        _FakeTool(lambda payload: {"incidentId": "inc-123", "number": "INC0000123"}),
    )

    result = await dispatch_node(_state())

    with checked(violations, "created_incident_mark_ticket_dispatched"):
        if not (result["dispatched"] is True):
            violations.append(f"created_incident_mark_ticket_dispatched: a created incident must mark the ticket dispatched, got {result!r}")
    with checked(violations, "successful_dispatch_not_set_dispatch"):
        if not (result["dispatch_error"] is None):
            violations.append(f"successful_dispatch_not_set_dispatch: a successful dispatch must not set dispatch_error, got {result['dispatch_error']!r}")
    with checked(violations, "ticket_id_read_from_response_incidentid"):
        if not (result["itsm_ticket_id"] == "inc-123"):
            violations.append(f"ticket_id_read_from_response_incidentid: the ticket id must be read from the response's incidentId, got {result['itsm_ticket_id']!r}")

    if violations:
        raise AssertionError(
            f"Validation def dispatch_success_reads_incident_id failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_dispatch_appends_informational_classification_block(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(ticket_nodes, "create_incident",
        _FakeTool(lambda payload: {"incidentId": "inc-123", "number": "INC0000123"}),
    )

    result = await dispatch_node(_state())

    description = result["incident_request"].description
    with checked(violations, "description_carry_informational"):
        if not ("[ML-predicted classification" in description):
            violations.append(f"description_carry_informational: the description must carry the informational classification block, got {description!r}")
    with checked(violations, "block_name_predicted_category"):
        if not ("Predicted category: Incident" in description):
            violations.append(f"block_name_predicted_category: the block must name the predicted category, got {description!r}")
    with checked(violations, "block_name_predicted_assignment_group"):
        if not ("Predicted assignment group: Network Operations" in description):
            violations.append(f"block_name_predicted_assignment_group: the block must name the predicted assignment group, got {description!r}")

    if violations:
        raise AssertionError(
            f"Validation def dispatch_appends_informational_classification_block failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_dispatch_worknote_failure_still_reports_dispatched_true(monkeypatch):
    """agent/tools.py::_create_incident_async folds an add_worknote failure into
    the returned record as _worknote_failed rather than raising (the ticket
    already exists). dispatch_node must report dispatched=True/itsm_ticket_id
    set for this case -- treating it as dispatched=False would make retry
    logic create a duplicate ticket for one that already exists
    (agent-graph audit finding)."""
    violations: list[str] = []
    monkeypatch.setattr(ticket_nodes, "create_incident",
        _FakeTool(
            lambda payload: {
                "incidentId": "inc-123",
                "number": "INC0000123",
                "_worknote_failed": True,
                "_worknote_error": "timed out",
            }
        ),
    )

    result = await dispatch_node(_state())

    with checked(violations, "ticket_was_created_this_not_read_as"):
        if not (result["dispatched"] is True):
            violations.append("ticket_was_created_this_not_read_as: the ticket was created -- this must not read as a failure")
    with checked(violations, "ticket_id_read_from_response_incidentid"):
        if not (result["itsm_ticket_id"] == "inc-123"):
            violations.append(f"ticket_id_read_from_response_incidentid: the ticket id must be read from the response's incidentId, got {result['itsm_ticket_id']!r}")
    with checked(violations, "partial_failure_still_surfaced_not"):
        if not (result["dispatch_error"]):
            violations.append("partial_failure_still_surfaced_not: the partial failure must still be surfaced, not hidden")

    if violations:
        raise AssertionError(
            f"Validation def dispatch_worknote_failure_still_reports_dispatched_true failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_dispatch_failure_sets_error_not_dispatched(monkeypatch):
    """A 500 from the ITSM side is caught, not propagated -- dispatched stays
    False and dispatch_error is set (existing except-branch, unchanged)."""
    violations: list[str] = []

    def _raise(payload):
        response = httpx.Response(500, request=httpx.Request("POST", "http://x/incident"))
        raise httpx.HTTPStatusError("boom", request=response.request, response=response)

    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(_raise))

    result = await dispatch_node(_state())

    with checked(violations, "failed_create_not_mark_ticket_dispatched"):
        if not (result["dispatched"] is False):
            violations.append(f"failed_create_not_mark_ticket_dispatched: a failed create must not mark the ticket dispatched, got {result!r}")
    with checked(violations, "failed_create_leave_no_ticket_id"):
        if not (result["itsm_ticket_id"] is None):
            violations.append(f"failed_create_leave_no_ticket_id: a failed create must leave no ticket id, got {result['itsm_ticket_id']!r}")
    with checked(violations, "failed_create_record_dispatch_error"):
        if not (result["dispatch_error"]):
            violations.append(f"failed_create_record_dispatch_error: a failed create must record dispatch_error, got {result.get('dispatch_error')!r}")

    if violations:
        raise AssertionError(
            f"Validation def dispatch_failure_sets_error_not_dispatched failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── feedback events ───────────────────────────────────────────────────────────────────────────
#
# tests/agent/test_dispatch_node.py
# ────────────────────────────────────────
# Unit tests for dispatch_node/enrichment_node's feedback-logging hooks (dispatch
# and enrichment events) - calls the node functions directly (not through the compiled
# graph), with agent.feedback_log.append_feedback_event patched to a spy. This
# verifies node logic (which event_type fires, with which fields), not the
# JSONL log's own correctness (covered by test_feedback_log.py) - mocking the
# log-append call itself is the correct I/O-boundary seam per the test
# conventions.
#
# enrichment_node/dispatch_node are async (the concurrent enrichment fan-out made both
# async - see agent/ticket_nodes.py), so these are async test functions
# (pyproject.toml's asyncio_mode="auto" runs them without per-test decorators).


@pytest.fixture
def spy_append(monkeypatch):
    calls = []

    async def _spy(event):
        calls.append(event)

    monkeypatch.setattr(feedback_log, "append_feedback_event", _spy)
    return calls


def _predictions() -> dict:
    return {
        "type": HeadPrediction(label="network", class_id=1, confidence=CONFIDENT_SCORE),
        "queue": HeadPrediction(label="Network Operations", class_id=2, confidence=CONFIDENT_SCORE),
    }


async def test_dispatch_node_logs_dispatch_failed_on_connect_error(monkeypatch, spy_append):
    violations: list[str] = []
    def _raise(payload):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(_raise))
    state = {
        "problem_description": "vpn issue",
        "predictions": _predictions(),
        "incident_request": CreateIncidentRequest(
            partner_id="SystemX", channel="vendor", description="VPN broken", short_description="VPN broken"
        ),
        "session_id": "sess-1",
    }
    result = await ticket_nodes.dispatch_node(state)

    with checked(violations, "connecterror_not_treated_as_successful"):
        if not (result["dispatched"] is False):
            violations.append("connecterror_not_treated_as_successful: a ConnectError must not be treated as a successful dispatch")
    with checked(violations, "exactly_one_feedbackevent_logged_on"):
        if not (len(spy_append) == 1):
            violations.append("exactly_one_feedbackevent_logged_on: exactly one FeedbackEvent must be logged on dispatch failure")
    with checked(violations, "logged_event_dispatch_failed"):
        if not (spy_append[0].event_type == "dispatch_failed"):
            violations.append("logged_event_dispatch_failed: the logged event must be dispatch_failed")
    with checked(violations, "exception_driven_dispatch_failure_tagged"):
        if not (spy_append[0].reason_kind == "technical"):
            violations.append("exception_driven_dispatch_failure_tagged: an exception-driven dispatch failure must be tagged reason_kind='technical', "
                "distinct from a human's own draft_rejected feedback text")

    if violations:
        raise AssertionError(
            f"Validation def dispatch_node_logs_dispatch_failed_on_connect_error failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_dispatch_node_catches_read_timeout(monkeypatch, spy_append):
    """httpx.ReadTimeout is a distinct exception family from ConnectError --
    a slow-but-connected ITSM call, the more realistic failure mode under
    load than an outright connection refusal. Previously uncaught (agent-graph
    audit finding)."""
    violations: list[str] = []

    def _raise(payload):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(_raise))
    state = {
        "problem_description": "vpn issue",
        "predictions": _predictions(),
        "incident_request": CreateIncidentRequest(
            partner_id="SystemX", channel="vendor", description="VPN broken", short_description="VPN broken"
        ),
        "session_id": "sess-1",
    }
    result = await ticket_nodes.dispatch_node(state)

    with checked(violations, "readtimeout_not_crash_node_or_count_as"):
        if not (result["dispatched"] is False):
            violations.append("readtimeout_not_crash_node_or_count_as: a ReadTimeout must not crash the node or count as dispatched")
    with checked(violations, "dispatch_timeout_recorded_as_dispatch"):
        if not (result["dispatch_error"] is not None):
            violations.append("dispatch_timeout_recorded_as_dispatch: a dispatch timeout must be recorded as dispatch_error")
    with checked(violations, "exactly_one_feedback_event_logged"):
        if not (len(spy_append) == 1):
            violations.append(f"exactly_one_feedback_event_logged: exactly one feedback event must be logged, got {len(spy_append)}")
    with checked(violations, "failed_dispatch_log_dispatch_failed"):
        if not (spy_append[0].event_type == "dispatch_failed"):
            violations.append(f"failed_dispatch_log_dispatch_failed: a failed dispatch must log dispatch_failed, got {spy_append[0].event_type!r}")
    with checked(violations, "transport_failure_technical_reason"):
        if not (spy_append[0].reason_kind == "technical"):
            violations.append(f"transport_failure_technical_reason: a transport failure is a technical reason, got {spy_append[0].reason_kind!r}")

    if violations:
        raise AssertionError(
            f"Validation def dispatch_node_catches_read_timeout failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_dispatch_node_logs_dispatch_succeeded_on_success(monkeypatch, spy_append):
    violations: list[str] = []
    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(lambda payload: {"incidentId": "sys-123"}))
    state = {
        "problem_description": "vpn issue",
        "predictions": _predictions(),
        "incident_request": CreateIncidentRequest(
            partner_id="SystemX", channel="vendor", description="VPN broken", short_description="VPN broken"
        ),
        "session_id": "sess-1",
    }
    result = await ticket_nodes.dispatch_node(state)

    with checked(violations, "successful_create_incident_call_set"):
        if not (result["dispatched"] is True):
            violations.append("successful_create_incident_call_set: a successful create_incident call must set dispatched=True")
    with checked(violations, "exactly_one_feedbackevent_logged_on"):
        if not (len(spy_append) == 1):
            violations.append("exactly_one_feedbackevent_logged_on: exactly one FeedbackEvent must be logged on dispatch success")
    with checked(violations, "logged_event_dispatch_succeeded"):
        if not (spy_append[0].event_type == "dispatch_succeeded"):
            violations.append("logged_event_dispatch_succeeded: the logged event must be dispatch_succeeded")
    with checked(violations, "itsm_ticket_id_match_created_record"):
        if not (spy_append[0].itsm_ticket_id == "sys-123"):
            violations.append("itsm_ticket_id_match_created_record: itsm_ticket_id must match the created record")

    if violations:
        raise AssertionError(
            f"Validation def dispatch_node_logs_dispatch_succeeded_on_success failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_enrichment_node_logs_nothing_on_its_own(monkeypatch, spy_append):
    """The rejection is logged by draft_rejected_node; enrichment, which the next message
    passes through, must not log it a second time."""
    monkeypatch.setattr(nodes, "query_itsm_knowledge_base", _FakeTool(lambda payload: []))
    monkeypatch.setattr(nodes, "query_external_rag", _FakeTool(lambda payload: []))
    state = {"problem_description": "vpn issue", "predictions": _predictions(), "user_approved": False, "session_id": "sess-1"}
    await nodes.enrichment_node(state)
    assert not [e.event_type for e in spy_append], (
        f"enrichment must log no feedback event, got {[e.event_type for e in spy_append]}"
    )


async def test_draft_rejected_node_logs_the_reason_and_asks(spy_append):
    violations: list[str] = []
    state = {
        "problem_description": "vpn issue",
        "predictions": _predictions(),
        "user_approved": False,
        "user_feedback": "wrong category, this is hardware",
        "session_id": "sess-1",
    }
    result = await ticket_nodes.draft_rejected_node(state)

    with checked(violations, "asks_what_should_change"):
        if result.get("agent_message") != prompts.DRAFT_REJECTED:
            violations.append(f"asks_what_should_change: the node must ask what should change, got {result!r}")
    with checked(violations, "rejection_re_entry_log_exactly_one"):
        if not (len(spy_append) == 1):
            violations.append("rejection_re_entry_log_exactly_one: a rejection must log exactly one FeedbackEvent")
    with checked(violations, "logged_event_draft_rejected"):
        if not (spy_append[0].event_type == "draft_rejected"):
            violations.append("logged_event_draft_rejected: the logged event must be draft_rejected")
    with checked(violations, "reason_carry_externally_injected_user"):
        if not (spy_append[0].reason == "wrong category, this is hardware"):
            violations.append("reason_carry_externally_injected_user: reason must carry the externally-injected user_feedback text")
    with checked(violations, "human_own_typed_rejection_text_tagged"):
        if not (spy_append[0].reason_kind == "human"):
            violations.append("human_own_typed_rejection_text_tagged: a human's own typed rejection text must be tagged reason_kind='human', "
                "distinct from an exception-driven technical failure")

    if violations:
        raise AssertionError(
            f"Validation def draft_rejected_node_logs_the_reason_and_asks failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_customer_edit_replaces_the_ticket_text_and_keeps_the_draft():
    violations: list[str] = []
    drafted = CreateIncidentRequest(
        partner_id="SystemX", channel="vendor", description="VPN broken since Monday", short_description="VPN broken"
    )
    state = {"problem_description": "vpn issue", "incident_request": drafted}

    with checked(violations, "unchanged_text_no_update"):
        if ticket_nodes.customer_edit(state, "VPN broken", "VPN broken since Monday") != {}:
            violations.append("unchanged_text_no_update: submitting the drafted text unchanged must not count as an edit")
    with checked(violations, "empty_description_refused"):
        try:
            ticket_nodes.customer_edit(state, None, "  ")
            violations.append("empty_description_refused: an empty description must raise ValueError")
        except ValueError:
            pass
    with checked(violations, "edit_replaces_text_keeps_original"):
        update = ticket_nodes.customer_edit(state, None, "The VPN client drops every ten minutes")
        request, edit = update.get("incident_request"), update.get("customer_edit") or {}
        if (
            request is None
            or request.description != "The VPN client drops every ten minutes"
            or request.short_description != "VPN broken"
            or edit.get("original_description") != "VPN broken since Monday"
        ):
            violations.append(
                "edit_replaces_text_keeps_original: the edit must replace the description, keep a title the "
                f"customer did not touch, and record the drafted text, got {update!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def customer_edit_replaces_the_ticket_text_and_keeps_the_draft failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_dispatch_logs_the_customer_edited_text_for_the_export(monkeypatch, spy_append):
    violations: list[str] = []
    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(lambda payload: {"incidentId": "sys-9"}))
    drafted = CreateIncidentRequest(
        partner_id="SystemX", channel="vendor", description="VPN broken since Monday", short_description="VPN broken"
    )
    state = {"problem_description": "vpn issue", "predictions": _predictions(), "incident_request": drafted, "session_id": "sess-9"}
    await ticket_nodes.dispatch_node({**state, **ticket_nodes.customer_edit(state, "VPN drops", "The VPN drops every ten minutes")})
    await ticket_nodes.dispatch_node(state)
    cut = CreateIncidentRequest(
        partner_id="SystemX", channel="vendor", description="VPN broken since Monday",
        short_description=truncated_title("VPN broken since Monday"),
    )
    cut_state = {**state, "incident_request": cut}
    await ticket_nodes.dispatch_node({**cut_state, **ticket_nodes.customer_edit(cut_state, None, "The VPN drops hourly")})

    with checked(violations, "edited_text_logged"):
        text = (spy_append[0].customer_edited_text or "").lower() if spy_append else ""
        if "the vpn drops every ten minutes" not in text or not text.startswith("vpn drops"):
            violations.append(f"edited_text_logged: dispatch_succeeded must carry the title and description the customer submitted, got {text!r}")
    with checked(violations, "classified_text_unchanged"):
        if spy_append and "drops" in (spy_append[0].classified_text or ""):
            violations.append(f"classified_text_unchanged: classified_text must stay what the classifier read, got {spy_append[0].classified_text!r}")
    with checked(violations, "no_edit_no_text"):
        if len(spy_append) < 2 or spy_append[1].customer_edited_text is not None:
            violations.append("no_edit_no_text: a ticket the customer did not edit must log no customer_edited_text")
    with checked(violations, "cut_title_not_repeated"):
        text = (spy_append[2].customer_edited_text or "") if len(spy_append) > 2 else ""
        if text.lower().count("the vpn drops hourly") != 1:
            violations.append(
                "cut_title_not_repeated: a title cut from the edited description must not be logged in front of it, "
                f"got {text!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def dispatch_logs_the_customer_edited_text_for_the_export failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_classification_node_logs_classification_failed_on_connect_error(
    monkeypatch, spy_append
):
    """classification_node had no failure handling at all before this fix --
    an uncaught exception here crashed the whole graph.ainvoke() call. Mirrors
    dispatch_node's catch shape (agent-graph audit finding)."""
    violations: list[str] = []

    def _raise(payload):
        raise httpx.ConnectError("model service unreachable")

    monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(_raise))
    state = {"problem_description": "vpn issue", "session_id": "sess-1"}

    result = await nodes.classification_node(state)

    with checked(violations, "failed_predict_ticket_call_set"):
        if not (result["classification_error"] is not None):
            violations.append("failed_predict_ticket_call_set: a failed predict_ticket call must set classification_error, not raise")
    with checked(violations, "failed_classification_leave_no"):
        if not (result["predictions"] == {}):
            violations.append(f"failed_classification_leave_no: a failed classification must leave no predictions, got {result['predictions']!r}")
    with checked(violations, "caller_get_some_message_not_silence_on"):
        if not (result["agent_message"]):
            violations.append("caller_get_some_message_not_silence_on: the caller must get some message, not silence, on failure")
    with checked(violations, "exactly_one_feedback_event_logged"):
        if not (len(spy_append) == 1):
            violations.append(f"exactly_one_feedback_event_logged: exactly one feedback event must be logged, got {len(spy_append)}")
    with checked(violations, "failed_classification_log_classification"):
        if not (spy_append[0].event_type == "classification_failed"):
            violations.append(f"failed_classification_log_classification: a failed classification must log classification_failed, got {spy_append[0].event_type!r}")
    with checked(violations, "transport_failure_technical_reason"):
        if not (spy_append[0].reason_kind == "technical"):
            violations.append(f"transport_failure_technical_reason: a transport failure is a technical reason, got {spy_append[0].reason_kind!r}")

    if violations:
        raise AssertionError(
            f"Validation def classification_node_logs_classification_failed_on_connect_error failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_route_after_classification_escalates_on_classification_error():
    """route_after_classification must send a technical failure to escalation,
    not loop back to clarification -- another clarifying question can't fix a
    model-service outage the way it can fix genuine low confidence."""
    state = {"classification_error": "model service unreachable", "predictions": {}}
    assert route_after_classification(state) == "escalation", (
        "a classification error must route to escalation"
    )


async def test_enrichment_node_does_not_log_on_first_pass(monkeypatch, spy_append):
    monkeypatch.setattr(nodes, "query_itsm_knowledge_base", _FakeTool(lambda payload: []))
    monkeypatch.setattr(nodes, "query_external_rag", _FakeTool(lambda payload: []))
    state = {
        "problem_description": "vpn issue",
        "session_id": "sess-1",
        # user_approved absent entirely - first-ever enrichment call, not a
        # rejection loop-back.
    }
    await nodes.enrichment_node(state)

    assert spy_append == [], "the first enrichment pass (no prior rejection) must not log anything"


async def test_classification_node_degrades_on_a_dropped_connection(monkeypatch, spy_append):
    """A connection the server drops mid-request raises httpx.RemoteProtocolError,
    which is neither a ConnectError nor a timeout. It must be handled like any
    other failed predict_ticket call, not raise out of the graph."""
    violations: list[str] = []

    def _raise(payload):
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(_raise))

    result = await nodes.classification_node({"problem_description": "vpn issue"})

    with checked(violations, "dropped_connection_recorded_as"):
        if not (result["classification_error"] is not None):
            violations.append("dropped_connection_recorded_as: a dropped connection must be recorded as classification_error, not raised")
    with checked(violations, "failed_classification_log_classification"):
        if not (spy_append[0].event_type == "classification_failed"):
            violations.append(f"failed_classification_log_classification: a failed classification must log classification_failed, got {spy_append[0].event_type!r}")

    if violations:
        raise AssertionError(
            f"Validation def classification_node_degrades_on_a_dropped_connection failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_predict_ticket_retries_once_on_a_dropped_connection(monkeypatch):
    """/predict has no side effects, so a keep-alive connection closed in the
    instant it is reused is retried once; a second drop is not retried again."""
    violations: list[str] = []
    body = {
        "corpus": "multi_lang",
        "arch": "shared",
        "model_family": "xlmr",
        "predictions": {"type": {"label": "Incident", "class_id": 1, "confidence": CONFIDENT_SCORE}},
    }

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return body

    class _FlakyClient:
        def __init__(self, drops):
            self.drops, self.posts = drops, 0

        async def post(self, path, json):
            self.posts += 1
            if self.posts <= self.drops:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
            return _Response()

    once = _FlakyClient(drops=1)
    monkeypatch.setattr(tools, "_model_http", once)
    response = await tools.predict_ticket.ainvoke({"user_message": "vpn issue"})
    with checked(violations, "one_dropped_connection_retried_once_then"):
        if not (once.posts == 2 and response.predictions["type"].label == "Incident"):
            violations.append(f"one_dropped_connection_retried_once_then: one dropped connection must be retried once and then succeed, got {once.posts} posts")

    twice = _FlakyClient(drops=2)
    monkeypatch.setattr(tools, "_model_http", twice)
    with checked(violations, "raises_remoteprotocolerror"):
        try:
            await tools.predict_ticket.ainvoke({"user_message": "vpn issue"})
        except httpx.RemoteProtocolError as raised:
            pass
        else:
            violations.append("raises_remoteprotocolerror: must raise httpx.RemoteProtocolError, returned normally")
    with checked(violations, "connection_dropped_twice_tried_exactly"):
        if not (twice.posts == 2):
            violations.append(f"connection_dropped_twice_tried_exactly: a connection dropped twice must be tried exactly twice, got {twice.posts} posts")

    if violations:
        raise AssertionError(
            f"Validation def predict_ticket_retries_once_on_a_dropped_connection failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
