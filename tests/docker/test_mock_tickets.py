"""
tests/docker/test_mock_tickets.py
────────────────────────────────────
Route-table coverage for docker/mock-tickets/app.py's rewritten
ticketing-system-shaped Incident REST API. Requires a live Mongo (tests/docker/conftest.py's mongo_test_db fixture)
-- skips cleanly if docker-compose mongo isn't running.
"""

import base64

import pytest

from tests.conftest import checked
from tests.docker.conftest import SyncASGIClient, reload_mock_app_module

pytestmark = pytest.mark.requires_mongo


@pytest.fixture
def app(mongo_test_db):
    return reload_mock_app_module("mock-tickets", "_mock_tickets_app_under_test", mongo_test_db)


@pytest.fixture
def client(app):
    return SyncASGIClient(app.app)


def _create_payload(**overrides):
    payload = {
        "partnerId": "SystemX",
        "partnerIncidentId": "pid-001",
        "channel": "vendor",
        "description": "d",
        "short_description": "sd long enough",
    }
    payload.update(overrides)
    return payload


def test_create_incident_happy_path(client):
    violations: list[str] = []
    resp = client.post("/incident", json=_create_payload())
    with checked(violations, "creating_valid_incident_answer_201"):
        if not (resp.status_code == 201):
            violations.append(f"creating_valid_incident_answer_201: creating a valid incident must answer 201, got {resp.status_code}: {resp.text}")
    body = resp.json()
    with checked(violations, "create_message_name_incident"):
        if not (body["message"].startswith("Incident")):
            violations.append(f"create_message_name_incident: the create message must name the incident, got {body['message']!r}")
    with checked(violations, "stored_incident_keep_partnerid"):
        if not (body["data"]["partnerId"] == "SystemX"):
            violations.append(f"stored_incident_keep_partnerid: the stored incident must keep its partnerId, got {body['data']!r}")
    with checked(violations, "new_incident_start_state_1_new"):
        if not (body["data"]["state"] == 1):
            violations.append(f"new_incident_start_state_1_new: a new incident must start in state 1 (New), got {body['data']['state']!r}")
    with checked(violations, "new_incident_have_no_worknotes"):
        if not (body["data"]["worknotes"] == []):
            violations.append(f"new_incident_have_no_worknotes: a new incident must have no worknotes, got {body['data']['worknotes']!r}")

    if violations:
        raise AssertionError(
            f"Validation def create_incident_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_create_incident_missing_required_field_yields_400(client):
    violations: list[str] = []
    payload = _create_payload()
    del payload["short_description"]
    resp = client.post("/incident", json=payload)
    with checked(violations, "invalid_request_answer_400"):
        if not (resp.status_code == 400):
            violations.append(f"invalid_request_answer_400: an invalid request must answer 400, got {resp.status_code}: {resp.text}")
    with checked(violations, "400_name_missing_field"):
        if not ("short_description" in resp.json()["detail"]["message"]):
            violations.append(f"400_name_missing_field: the 400 must name the missing field, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def create_incident_missing_required_field_yields_400 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_get_incident_by_partner_incident_id(client):
    violations: list[str] = []
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-002"))
    resp = client.get("/incident", params={"partnerId": "SystemX", "partnerIncidentId": "pid-002"})
    with checked(violations, "valid_request_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"valid_request_answer_200: a valid request must answer 200, got {resp.status_code}: {resp.text}")
    with checked(violations, "get_by_partnerincidentid_return_that"):
        if not (resp.json()["data"]["partnerIncidentId"] == "pid-002"):
            violations.append(f"get_by_partnerincidentid_return_that: GET by partnerIncidentId must return that incident, got {resp.json()['data']!r}")

    if violations:
        raise AssertionError(
            f"Validation def get_incident_by_partner_incident_id failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_update_incident_field(client):
    violations: list[str] = []
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-003"))
    resp = client.patch(
        "/incident",
        json={"partnerId": "SystemX", "partnerIncidentId": "pid-003", "location": "Building A"},
    )
    with checked(violations, "valid_request_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"valid_request_answer_200: a valid request must answer 200, got {resp.status_code}: {resp.text}")
    with checked(violations, "patch_update_field"):
        if not (resp.json()["data"]["location"] == "Building A"):
            violations.append(f"patch_update_field: PATCH must update the field, got {resp.json()['data'].get('location')!r}")

    if violations:
        raise AssertionError(
            f"Validation def update_incident_field failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_add_worknote_missing_worknote_yields_400(client):
    violations: list[str] = []
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-004"))
    resp = client.patch(
        "/incident/addWorknote",
        json={"partnerId": "SystemX", "partnerIncidentId": "pid-004"},
    )
    with checked(violations, "invalid_request_answer_400"):
        if not (resp.status_code == 400):
            violations.append(f"invalid_request_answer_400: an invalid request must answer 400, got {resp.status_code}: {resp.text}")
    with checked(violations, "400_say_worknote_missing"):
        if not ("worknote" in resp.json()["detail"]["message"].lower()):
            violations.append(f"400_say_worknote_missing: the 400 must say the worknote is missing, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def add_worknote_missing_worknote_yields_400 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_add_worknote_happy_path(client):
    violations: list[str] = []
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-005"))
    resp = client.patch(
        "/incident/addWorknote",
        json={"partnerId": "SystemX", "partnerIncidentId": "pid-005", "worknote": "internal note"},
    )
    with checked(violations, "valid_request_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"valid_request_answer_200: a valid request must answer 200, got {resp.status_code}: {resp.text}")
    worknotes = resp.json()["data"]["worknotes"]
    with checked(violations, "one_addworknote_call_add_one_entry"):
        if not (len(worknotes) == 1):
            violations.append(f"one_addworknote_call_add_one_entry: one addWorknote call must add one entry, got {worknotes!r}")
    with checked(violations, "worknote_stored_as_element_work_notes"):
        if not (worknotes[0]["element"] == "work_notes"):
            violations.append(f"worknote_stored_as_element_work_notes: a worknote must be stored as element work_notes, got {worknotes[0]!r}")
    with checked(violations, "worknote_text_stored"):
        if not (worknotes[0]["value"] == "internal note"):
            violations.append(f"worknote_text_stored: the worknote text must be stored, got {worknotes[0]!r}")

    if violations:
        raise AssertionError(
            f"Validation def add_worknote_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_add_comment_happy_path(client):
    violations: list[str] = []
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-006"))
    resp = client.patch(
        "/incident/addComment",
        json={"partnerId": "SystemX", "partnerIncidentId": "pid-006", "comment": "visible to customer"},
    )
    with checked(violations, "valid_request_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"valid_request_answer_200: a valid request must answer 200, got {resp.status_code}: {resp.text}")
    worknotes = resp.json()["data"]["worknotes"]
    with checked(violations, "comment_stored_as_element_comments"):
        if not (worknotes[0]["element"] == "comments"):
            violations.append(f"comment_stored_as_element_comments: a comment must be stored as element comments, got {worknotes[0]!r}")

    if violations:
        raise AssertionError(
            f"Validation def add_comment_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_add_attachment_invalid_base64_yields_400(client):
    violations: list[str] = []
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-007"))
    resp = client.patch(
        "/incident/addAttachment",
        json={
            "partnerId": "SystemX",
            "partnerIncidentId": "pid-007",
            "attachments": [{"fileName": "bad.png", "content_type": "image/png", "content": "not-base64!!"}],
        },
    )
    with checked(violations, "invalid_request_answer_400"):
        if not (resp.status_code == 400):
            violations.append(f"invalid_request_answer_400: an invalid request must answer 400, got {resp.status_code}: {resp.text}")
    with checked(violations, "400_say_content_isn_base64"):
        if not ("base64" in resp.json()["detail"]["message"]):
            violations.append(f"400_say_content_isn_base64: the 400 must say the content isn't base64, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def add_attachment_invalid_base64_yields_400 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_add_attachment_happy_path(client):
    violations: list[str] = []
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-008"))
    content = base64.b64encode(b"hello").decode()
    resp = client.patch(
        "/incident/addAttachment",
        json={
            "partnerId": "SystemX",
            "partnerIncidentId": "pid-008",
            "attachments": [{"fileName": "note.txt", "content_type": "text/plain", "content": content}],
        },
    )
    with checked(violations, "valid_request_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"valid_request_answer_200: a valid request must answer 200, got {resp.status_code}: {resp.text}")
    attachments = resp.json()["data"]["attachments"]
    with checked(violations, "attachment_keep_file_name"):
        if not (attachments[0]["filename"] == "note.txt"):
            violations.append(f"attachment_keep_file_name: the attachment must keep its file name, got {attachments[0]!r}")
    with checked(violations, "stored_attachment_get_download_url"):
        if not (attachments[0]["download_url"]):
            violations.append(f"stored_attachment_get_download_url: a stored attachment must get a download_url, got {attachments[0]!r}")

    if violations:
        raise AssertionError(
            f"Validation def add_attachment_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_incident_requires_worknote(client):
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-009"))
    resp = client.patch(
        "/incident/resolve", json={"partnerId": "SystemX", "partnerIncidentId": "pid-009"}
    )
    assert resp.status_code == 400, (
        f"an invalid request must answer 400, got {resp.status_code}: {resp.text}"
    )


def test_resolve_then_reopen_incident(client):
    violations: list[str] = []
    client.post("/incident", json=_create_payload(partnerIncidentId="pid-010"))

    with checked(violations, "resolve_with_worknote_answer_200"):
        resolved = client.patch(
            "/incident/resolve",
            json={"partnerId": "SystemX", "partnerIncidentId": "pid-010", "worknote": "fixed it"},
        )
        if resolved.status_code != 200:
            violations.append(f"resolve_with_worknote_answer_200: a resolve with a worknote must answer 200, got {resolved.status_code}")
        else:
            data = resolved.json()["data"]
            if data["state"] != 6:
                violations.append(f"resolve: a resolved incident must be in state 6 (Resolved), got {data['state']!r}")
            if data["resolved_at"] is None:
                violations.append("resolve: resolving must stamp resolved_at, got None")

    with checked(violations, "reopening_resolved_incident_answer_200"):
        reopened = client.patch(
            "/incident/reopen",
            json={"partnerId": "SystemX", "partnerIncidentId": "pid-010", "worknote": "not actually fixed"},
        )
        if reopened.status_code != 200:
            violations.append(f"reopening_resolved_incident_answer_200: reopening a resolved incident must answer 200, got {reopened.status_code}")
        elif reopened.json()["data"]["state"] != 2:
            violations.append(
                f"reopen: a reopened incident must be in state 2 (In Progress), got {reopened.json()['data']['state']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def mock-tickets resolve/reopen failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_cancelled_state_roundtrips_as_int(client, app):
    """Regression guard for the state=8 (Cancelled) fixture the contract
    migration called for -- state must be an int end to end, not a string."""
    violations: list[str] = []
    app.db["incidents"].insert_one(
        {
            "incidentId": "inc-cancelled",
            "number": "INC9999999",
            "partnerId": "SystemX",
            "partnerIncidentId": "pid-cancelled",
            "channel": "vendor",
            "description": "d",
            "short_description": "cancelled ticket",
            "location": None,
            "cmdb_ci": None,
            "causing_ci": None,
            "state": 8,
            "opened_at": "now",
            "sys_updated_on": "now",
            "resolved_at": None,
            "opened_by": {"first_name": "A", "last_name": "B", "user_name": "a.b"},
            "assignment_group": None,
            "attachments": [],
            "worknotes": [],
        }
    )
    resp = client.get("/incident", params={"partnerId": "SystemX", "partnerIncidentId": "pid-cancelled"})
    with checked(violations, "valid_request_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"valid_request_answer_200: a valid request must answer 200, got {resp.status_code}: {resp.text}")
    state = resp.json()["data"]["state"]
    with checked(violations, "cancelled_8_incident_read_back_as_state"):
        if not (state == 8):
            violations.append(f"cancelled_8_incident_read_back_as_state: a Cancelled (8) incident must read back as state 8, got {state!r}")
    with checked(violations, "state_int_end_end_not_string"):
        if not (isinstance(state, int)):
            violations.append(f"state_int_end_end_not_string: state must be an int end to end, not a string, got {type(state).__name__}")

    if violations:
        raise AssertionError(
            f"Validation def cancelled_state_roundtrips_as_int failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
