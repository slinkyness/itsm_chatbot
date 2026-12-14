"""tests/scripts/test_feedback_events_reconcile.py
──────────────────────────────────────────────
Tests for scripts/feedback_events.py `reconcile`: the offline routing-reconciliation
job. Fully dry-testable against a fixture ITSM backend: seed a
ticket via the real TicketsClient (wired to tests/agent/conftest.py's
tickets_service_app over an in-process ASGI transport), simulate a human
correction via update_incident, and assert the diff is detected.

The ticketing system's real Incident REST API has no
category/assignment_group field on create: agent/ticket_nodes.py::dispatch_node
only ever writes the bot's predicted category/group as informational text in
the description, never as a structured field. A human correcting the
routing therefore means setting category/assignment_group for the first time
via update_incident, not editing a bot-set value: docker/mock-tickets/app.py
and lib/tickets_client.py::update_incident treat these as extension fields on
top of the documented base set (short_description/description/location/
cmdb_ci/causing_ci) specifically so this reconciliation flow has something to
diff against; the real ticketing system would need the equivalent custom fields
provisioned for this to work outside the mock.
"""

import uuid
from datetime import datetime, timezone

import pytest

from agent.feedback_log import append_feedback_event, read_feedback_events
from scripts.feedback_events import reconcile
from src.config.app import cfg
from src.schema.app import HeadPrediction
from src.schema.feedback import FeedbackEvent
from tests.agent._shared import CONFIDENT_SCORE
from tests.conftest import checked


# ── routing reconciliation ────────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _partner_id(monkeypatch):
    """Incidents are seeded and looked up under cfg.tickets.partner_id, which
    config.yaml.example leaves empty (the mock rejects an empty partnerId)."""
    monkeypatch.setattr(cfg.tickets, "partner_id", "SystemX")


def _baseline_event(itsm_ticket_id: str, *, type_label="network", queue_label="Network Operations"):
    return FeedbackEvent(
        session_id="sess-1",
        timestamp=datetime.now(timezone.utc),
        event_type="dispatch_succeeded",
        original_predictions={
            "type": HeadPrediction(label=type_label, class_id=1, confidence=CONFIDENT_SCORE),
            "queue": HeadPrediction(label=queue_label, class_id=2, confidence=CONFIDENT_SCORE),
        },
        itsm_ticket_id=itsm_ticket_id,
        correlation_id="corr-1",
    )


async def _seed_incident(tickets_client_asgi, category="network", assignment_group="Network Operations"):
    """Creates a bare incident (no category/assignment_group: the ticketing system's create
    payload has no such field), then sets them via update_incident, standing
    in for a human categorizing the ticket for the first time."""
    partner_id = cfg.tickets.partner_id
    created = (
        await tickets_client_asgi.create_incident(
            {
                "partnerId": partner_id,
                "partnerIncidentId": uuid.uuid4().hex,
                "channel": "vendor",
                "description": "VPN broken",
                "short_description": "VPN broken",
            }
        )
    )["data"]
    incident_id = created["incidentId"]
    await tickets_client_asgi.update_incident(
        partner_id=partner_id,
        incident_id=incident_id,
        fields={"category": category, "assignment_group": assignment_group},
    )
    return incident_id


async def test_reconcile_detects_category_change(tickets_client_asgi, tmp_path):
    violations: list[str] = []
    incident_id = await _seed_incident(tickets_client_asgi, category="network")
    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(_baseline_event(incident_id, type_label="network"), path=log_path)

    # Simulate a human later re-categorizing the ticket in the ITSM system.
    await tickets_client_asgi.update_incident(
        partner_id=cfg.tickets.partner_id, incident_id=incident_id, fields={"category": "software"}
    )

    corrections = await reconcile(client=tickets_client_asgi, feedback_log_path=log_path)

    with checked(violations, "category_change_detected_as_one_routing"):
        if not (len(corrections) == 1):
            violations.append("category_change_detected_as_one_routing: the category change must be detected as one routing_corrected event")
    with checked(violations, "corrected_labels_reflect_ticket_current"):
        if not (corrections[0].corrected_labels == {"type": "software"}):
            violations.append("corrected_labels_reflect_ticket_current: corrected_labels must reflect the ticket's current category")
    logged = await read_feedback_events(path=log_path)
    with checked(violations, "routing_corrected_event_also_durably"):
        if not (any(e.event_type == "routing_corrected" for e in logged)):
            violations.append("routing_corrected_event_also_durably: the routing_corrected event must also be durably appended to the log")

    if violations:
        raise AssertionError(
            f"Validation def reconcile_detects_category_change failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_reconcile_no_diff_when_category_unchanged(tickets_client_asgi, tmp_path):
    incident_id = await _seed_incident(tickets_client_asgi, category="network")
    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(_baseline_event(incident_id, type_label="network"), path=log_path)

    corrections = await reconcile(client=tickets_client_asgi, feedback_log_path=log_path)

    assert corrections == [], "no diff must mean no routing_corrected event is logged"


async def test_reconcile_skips_already_corrected_tickets(tickets_client_asgi, tmp_path):
    incident_id = await _seed_incident(tickets_client_asgi, category="network")
    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(_baseline_event(incident_id, type_label="network"), path=log_path)
    await tickets_client_asgi.update_incident(
        partner_id=cfg.tickets.partner_id, incident_id=incident_id, fields={"category": "software"}
    )

    violations: list[str] = []

    with checked(violations, "first_pass_detects_diff"):
        first_pass = await reconcile(client=tickets_client_asgi, feedback_log_path=log_path)
        if len(first_pass) != 1:
            violations.append(f"first_pass_detects_diff: expected 1 correction, got {len(first_pass)}")

    with checked(violations, "second_pass_idempotent"):
        second_pass = await reconcile(client=tickets_client_asgi, feedback_log_path=log_path)
        if second_pass != []:
            violations.append(
                "second_pass_idempotent: a ticket already covered by a routing_corrected "
                f"event must not be re-processed on a later run, got {second_pass!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def reconcile failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_reconcile_skips_unreachable_ticket_without_crashing(tickets_client_asgi, tmp_path):
    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(_baseline_event("nonexistent-sys-id"), path=log_path)

    corrections = await reconcile(client=tickets_client_asgi, feedback_log_path=log_path)

    assert corrections == [], "an unreachable ticket must be skipped, not crash the whole batch"


async def test_reconcile_diffs_both_type_and_queue_independently(tickets_client_asgi, tmp_path):
    violations: list[str] = []
    incident_id = await _seed_incident(
        tickets_client_asgi, category="network", assignment_group="Network Operations"
    )
    log_path = tmp_path / "events.jsonl"
    await append_feedback_event(
        _baseline_event(incident_id, type_label="network", queue_label="Network Operations"),
        path=log_path,
    )
    await tickets_client_asgi.update_incident(
        partner_id=cfg.tickets.partner_id,
        incident_id=incident_id,
        fields={"category": "hardware", "assignment_group": "Hardware Support"},
    )

    corrections = await reconcile(client=tickets_client_asgi, feedback_log_path=log_path)

    with checked(violations, "expected_exactly_one_correction"):
        if not (len(corrections) == 1):
            violations.append(f"expected_exactly_one_correction: expected exactly one correction, got {len(corrections)}")
    with checked(violations, "both_independently_changed_heads_appear"):
        if not (corrections[0].corrected_labels == {"type": "hardware", "queue": "Hardware Support"}):
            violations.append("both_independently_changed_heads_appear: both independently-changed heads must appear in corrected_labels")

    if violations:
        raise AssertionError(
            f"Validation def reconcile_diffs_both_type_and_queue_independently failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_reconcile_with_empty_feedback_log(tickets_client_asgi, tmp_path):
    log_path = tmp_path / "events.jsonl"
    corrections = await reconcile(client=tickets_client_asgi, feedback_log_path=log_path)
    assert corrections == [], "no dispatch_succeeded events at all must return cleanly, not raise"


async def test_reconcile_with_missing_itsm_ticket_id_on_baseline(tickets_client_asgi, tmp_path):
    log_path = tmp_path / "events.jsonl"
    malformed = FeedbackEvent(
        session_id="sess-1",
        timestamp=datetime.now(timezone.utc),
        event_type="dispatch_succeeded",
        original_predictions={"type": HeadPrediction(label="network", class_id=1, confidence=CONFIDENT_SCORE)},
        itsm_ticket_id=None,
    )
    await append_feedback_event(malformed, path=log_path)

    corrections = await reconcile(client=tickets_client_asgi, feedback_log_path=log_path)

    assert corrections == [], "a baseline with no itsm_ticket_id must be skipped, not raise"
