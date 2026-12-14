"""
tests/agent/test_routing_check.py
───────────────────────────────────
The (l1, l2) routing check against Squid's routing table
(agent/routing.py::check_routing, lib/squid_client.py::routing_pairs):

  - a valid, confident argmax pair passes unchanged;
  - an argmax pair the table does not list is replaced by the most probable
    valid pair, and asked about as one target whose options are valid pairs;
  - no valid candidate pair: the question offers the table's pairs under the
    candidate products;
  - Squid unreachable: a warning, the argmax labels, no question about it;
  - the customer's chosen pair settles both l1 and l2, and the dispatch note
    names the table's assignment group;
  - a pair Squid validated becomes the ticket's causing_ci (the row's sys_id,
    or its name without one); no causing_ci when Squid was unreachable, and
    the predicted routing stays in the ticket text either way;
  - System One's ROUTING_PAIR battery breaks a tie in mode "decide" only,
    with both option orders agreeing;
  - the mock's seed lists exactly the corpus's 83 product/component pairs.
"""

import importlib.util
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

import agent.nodes as nodes
import agent.prompts as prompts
import agent.routing as agent_routing
import agent.settings as settings
import agent.ticket_nodes as ticket_nodes
from agent.answers import read_by_match
from agent.graph import route_after_classification
from agent.system_one import REPLY_CANNOT_TELL, ROUTING_PAIR
from lib.squid_client import SquidClient
from src.schema.app import ConversationTurn, HeadPrediction, LabelCandidate, PredictResponse
from src.schema.app_config import AuthConfig, SquidConfig
from src.schema.system_one import ChoiceAnswer
from tests.agent._shared import _FakeTool
from tests.conftest import checked

_REPO = Path(__file__).resolve().parents[2]
# Bound before any fixture runs: tests/agent/conftest.py replaces it with a
# no-op for the rest of the suite.
_CHECK_ROUTING = agent_routing.check_routing
_TICKET = "The USB keyboard stops responding after resume from suspend on my laptop with kernel 6.1."

# A slice of docker/seed/data_squid.py's routing table.
_ROWS = [
    {"sys_id": "r1", "l1": "Drivers", "l2": "USB", "assignment_group": "Drivers"},
    {"sys_id": "r2", "l1": "Drivers", "l2": "Input Devices", "assignment_group": "Drivers"},
    {"sys_id": "r3", "l1": "Power Management", "l2": "Hibernation/Suspend", "assignment_group": "Power Management"},
    {"sys_id": "r4", "l1": "ACPI", "l2": "Power-Sleep-Wake", "assignment_group": "ACPI"},
    {"sys_id": "r5", "l1": "ACPI", "l2": "EC", "assignment_group": "ACPI"},
]
# A product below the l1 gate (agent/state.py::confidence_threshold, 0.5 with
# config.yaml.example's question cost), so the product is not settled.
_UNSURE_DRIVERS = {"Drivers": 0.45, "ACPI": 0.35, "Tools": 0.2}


def _squid_handler(requests: list[httpx.Request]):
    """A stub of mock-squid's encodedQuery filter: `l1INa,b` or `l1=a`."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        query = request.url.params.get("encodedQuery", "")
        if query.startswith("l1IN"):
            wanted = set(query[len("l1IN") :].split(","))
        elif query.startswith("l1="):
            wanted = {query[len("l1=") :]}
        else:
            wanted = {row["l1"] for row in _ROWS}
        data = [row for row in _ROWS if row["l1"] in wanted]
        return httpx.Response(200, json={"metadata": {}, "data": data, "relations": {}, "referenced": {}})

    return handler


def _squid(handler) -> SquidClient:
    cfg = SquidConfig(
        base_url="http://squid.test",
        auth=AuthConfig(type="basic", username="bot", password="secret", token=""),
        routing_config_name="routing_table",
        group_config_name="groups",
    )
    return SquidClient(cfg, transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _routing_check_on(monkeypatch):
    monkeypatch.setattr(agent_routing, "check_routing", _CHECK_ROUTING)
    monkeypatch.setattr(nodes.cfg.squid, "routing_config_name", "")


@pytest.fixture
def squid(monkeypatch):
    """Routing check on, against _ROWS; returns the requests Squid received."""
    requests: list[httpx.Request] = []
    monkeypatch.setattr(nodes.cfg.squid, "routing_config_name", "routing_table")
    monkeypatch.setattr(settings, "squid_client", _squid(_squid_handler(requests)))
    monkeypatch.setattr(nodes.cfg.agent, "min_words_before_options", 0)
    return requests


def _head(scores: dict[str, float]) -> HeadPrediction:
    labels = list(scores)
    return HeadPrediction(
        label=labels[0],
        class_id=0,
        confidence=scores[labels[0]],
        probs=list(scores.values()),
        candidates=[LabelCandidate(label=label, prob=p) for label, p in scores.items()],
    )


def _bugs(l1: dict[str, float], l2: dict[str, float]) -> PredictResponse:
    return PredictResponse(
        corpus="linux_bugs",
        arch="shared",
        model_family="test",
        predictions={"l1": _head(l1), "l2": _head(l2)},
    )


def _predict(monkeypatch, response: PredictResponse) -> None:
    monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(lambda payload: response))


async def _classify(**state) -> dict:
    return await nodes.classification_node({"problem_description": _TICKET, "session_id": "s1", **state})


# ── classification_node ───────────────────────────────────────────────────────


async def test_a_valid_confident_argmax_pair_passes_unchanged(squid, monkeypatch):
    violations: list[str] = []
    _predict(monkeypatch, _bugs({"Drivers": 0.95, "ACPI": 0.05}, {"USB": 0.9, "EC": 0.1}))

    result = await _classify()

    routing = result["routing"]
    with checked(violations, "confident_argmax_pair_table_lists_valid"):
        if not (routing["status"] == "valid"):
            violations.append(f"confident_argmax_pair_table_lists_valid: a confident argmax pair the table lists must be valid, got {routing['status']!r}")
    with checked(violations, "valid_argmax_pair_kept_unchanged"):
        if not (routing["labels"] == {"l1": "Drivers", "l2": "USB"}):
            violations.append(f"valid_argmax_pair_kept_unchanged: a valid argmax pair must be kept unchanged, got {routing['labels']!r}")
    with checked(violations, "kept_argmax_pair_not_marked_changed"):
        if not (routing["changed"] is False):
            violations.append("kept_argmax_pair_not_marked_changed: a kept argmax pair must not be marked changed")
    with checked(violations, "matching_table_row_recorded"):
        if not (routing["valid_pairs"][0]["sys_id"] == "r1"):
            violations.append(f"matching_table_row_recorded: the matching table row must be recorded, got {routing['valid_pairs']!r}")
    with checked(violations, "confident_valid_pair_leaves_no_low"):
        if not (result["low_confidence_heads"] == []):
            violations.append(f"confident_valid_pair_leaves_no_low: a confident valid pair leaves no low-confidence head, got {result['low_confidence_heads']!r}")
    with checked(violations, "confident_valid_pair_leaves_nothing_ask"):
        if not (result["pending_heads"] == []):
            violations.append(f"confident_valid_pair_leaves_nothing_ask: a confident valid pair leaves nothing to ask, got {result['pending_heads']!r}")
    with checked(violations, "assignment_group_come_from_table_row"):
        if not (agent_routing.assignment_group({**result}) == "Drivers"):
            violations.append(f"assignment_group_come_from_table_row: the assignment group must come from the table row, got {agent_routing.assignment_group({**result})!r}")
    with checked(violations, "settled_routing_go_straight_on"):
        if not (route_after_classification({**result}) == "enrichment"):
            violations.append("settled_routing_go_straight_on: a settled routing must go straight on to enrichment")
    with checked(violations, "one_squid_call_for_all_l1_candidates"):
        if not (len(squid) == 1):
            violations.append("one_squid_call_for_all_l1_candidates: one Squid call for all l1 candidates")
    with checked(violations, "every_l1_candidate_asked_for_one_query"):
        if not (squid[0].url.params["encodedQuery"] == "l1INDrivers,ACPI"):
            violations.append(f"every_l1_candidate_asked_for_one_query: every l1 candidate must be asked for in one IN query, got {squid[0].url.params['encodedQuery']!r}")

    if violations:
        raise AssertionError(
            f"Validation def a_valid_confident_argmax_pair_passes_unchanged failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_an_invalid_argmax_pair_is_replaced_by_the_best_valid_pair_and_asked(squid, monkeypatch):
    # Drivers > EC is not in the table. Valid: ACPI > EC (0.40 * 0.70 = 0.28),
    # Drivers > USB (0.45 * 0.25 = 0.1125), ACPI > Power-Sleep-Wake (0.02).
    violations: list[str] = []
    _predict(
        monkeypatch,
        _bugs({"Drivers": 0.45, "ACPI": 0.40, "Tools": 0.15}, {"EC": 0.70, "USB": 0.25, "Power-Sleep-Wake": 0.05}),
    )

    result = await _classify()

    routing = result["routing"]
    with checked(violations, "original_argmax_pair_recorded"):
        if not (routing["argmax"] == {"l1": "Drivers", "l2": "EC"}):
            violations.append(f"original_argmax_pair_recorded: the original argmax pair must be recorded, got {routing['argmax']!r}")
    with checked(violations, "neither_head_assumed_wrong"):
        if not (routing["labels"] == {"l1": "ACPI", "l2": "EC"}):
            violations.append("neither_head_assumed_wrong: neither head is assumed wrong")
    with checked(violations, "replaced_argmax_pair_marked_changed"):
        if not (routing["changed"] is True):
            violations.append("replaced_argmax_pair_marked_changed: a replaced argmax pair must be marked changed")
    with checked(violations, "0_28_below_l2_threshold"):
        if not (routing["status"] == "open"):
            violations.append("0_28_below_l2_threshold: 0.28 is below the l2 threshold")
    # l1 0.45 is below its gate, so the product is not settled: the routing
    # dialogue asks the product first.
    with checked(violations, "asked_as_one_target_not_as_l1_l2"):
        if not (result["pending_heads"] == [agent_routing.PRODUCT_TARGET]):
            violations.append(f"asked_as_one_target_not_as_l1_l2: an unsettled product is asked as the product target, got {result['pending_heads']!r}")
    with checked(violations, "options_products_of_valid_pairs_best_first"):
        if not (result["question_options"][agent_routing.PRODUCT_TARGET] == ["ACPI", "Drivers", agent_routing.NONE_OF_THESE]):
            violations.append(f"options_products_of_valid_pairs_best_first: the options must be the products of the valid pairs, best first, got {result['question_options'][agent_routing.PRODUCT_TARGET]!r}")
    with checked(violations, "products_shown_with_their_components"):
        if "ACPI (for example EC, Power-Sleep-Wake)" not in result["agent_message"]:
            violations.append(f"products_shown_with_their_components: each product must be shown with its likeliest components, got {result['agent_message']!r}")
    with checked(violations, "pair_table_does_not_list_never_offered"):
        if not ("Drivers > EC" not in result["agent_message"]):
            violations.append(f"pair_table_does_not_list_never_offered: a pair the table does not list must never be offered to the customer, got {result['agent_message']!r}")
    with checked(violations, "until_answered_final_labels_best_valid"):
        if not (agent_routing.final_labels({**result}) == {"l1": "ACPI", "l2": "EC"}):
            violations.append(f"until_answered_final_labels_best_valid: until answered, the final labels must be the best valid pair, got {agent_routing.final_labels({**result})!r}")

    if violations:
        raise AssertionError(
            f"Validation def an_invalid_argmax_pair_is_replaced_by_the_best_valid_pair_and_asked failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_no_valid_candidate_pair_asks_with_the_tables_pairs(squid, monkeypatch):
    violations: list[str] = []
    _predict(monkeypatch, _bugs({"Drivers": 0.45, "Tools": 0.35, "Firmware": 0.2}, {"EC": 0.9, "XFS": 0.1}))

    result = await _classify()

    routing = result["routing"]
    with checked(violations, "with_no_valid_candidate_pair_routing"):
        if not (routing["status"] == "open"):
            violations.append(f"with_no_valid_candidate_pair_routing: with no valid candidate pair the routing must stay open, got {routing['status']!r}")
    with checked(violations, "nothing_valid_replace_argmax_with"):
        if not (routing["labels"] == {}):
            violations.append("nothing_valid_replace_argmax_with: nothing valid to replace the argmax with")
    with checked(violations, "unsettled_routing_asked_as_single"):
        if not (result["pending_heads"] == [agent_routing.PRODUCT_TARGET]):
            violations.append(f"unsettled_routing_asked_as_single: an unsettled routing must be asked as the product target, got {result['pending_heads']!r}")
    with checked(violations, "with_no_valid_candidate_options_table"):
        if not (result["question_options"][agent_routing.PRODUCT_TARGET] == ["Drivers", agent_routing.NONE_OF_THESE]):
            violations.append(f"with_no_valid_candidate_options_table: with no valid candidate, the options must be the table's products among the candidates, got {result['question_options'][agent_routing.PRODUCT_TARGET]!r}")
    with checked(violations, "with_nothing_valid_switch_final_labels"):
        if not (agent_routing.final_labels({**result}) == {"l1": "Drivers", "l2": "EC"}):
            violations.append(f"with_nothing_valid_switch_final_labels: with nothing valid to switch to, the final labels must fall back to the argmax pair, got {agent_routing.final_labels({**result})!r}")

    if violations:
        raise AssertionError(
            f"Validation def no_valid_candidate_pair_asks_with_the_tables_pairs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_an_unsettled_product_with_valid_pairs_is_asked_as_the_product(squid, monkeypatch):
    # Drivers > USB 0.45 * 0.5 = 0.225 is the best valid pair, below the l2 gate, and the
    # product is below the l1 gate: the customer is asked the product.
    violations: list[str] = []
    _predict(
        monkeypatch,
        _bugs(_UNSURE_DRIVERS, {"USB": 0.5, "Input Devices": 0.45, "EC": 0.05}),
    )

    result = await _classify()

    with checked(violations, "unsettled_pair_choice_stay_open_for"):
        if not (result["routing"]["status"] == "open"):
            violations.append(f"unsettled_pair_choice_stay_open_for: an unsettled pair choice must stay open for the customer, got {result['routing']['status']!r}")
    with checked(violations, "unsettled_routing_asked_as_single"):
        if not (result["pending_heads"] == [agent_routing.PRODUCT_TARGET]):
            violations.append(f"unsettled_routing_asked_as_single: an unsettled product is asked as the product target, got {result['pending_heads']!r}")

    if violations:
        raise AssertionError(
            f"Validation def an_unsettled_product_with_valid_pairs_is_asked_as_the_product failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_squid_unreachable_keeps_the_argmax_and_warns(monkeypatch, caplog):
    violations: list[str] = []
    def _down(request):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(nodes.cfg.squid, "routing_config_name", "routing_table")
    monkeypatch.setattr(settings, "squid_client", _squid(_down))
    _predict(monkeypatch, _bugs({"Drivers": 0.95, "ACPI": 0.05}, {"EC": 0.9, "USB": 0.1}))

    with caplog.at_level(logging.WARNING, logger="agent"):
        result = await _classify()

    with checked(violations, "squid_failure_mark_routing_unavailable"):
        if not (result["routing"]["status"] == "unavailable"):
            violations.append(f"squid_failure_mark_routing_unavailable: a Squid failure must mark the routing unavailable, got {result['routing']['status']!r}")
    with checked(violations, "unchecked_routing_not_asked_about"):
        if not ("routing" not in result["low_confidence_heads"]):
            violations.append(f"unchecked_routing_not_asked_about: an unchecked routing must not be asked about, got {result['low_confidence_heads']!r}")
    with checked(violations, "with_nothing_valid_switch_final_labels"):
        if not (agent_routing.final_labels({**result}) == {"l1": "Drivers", "l2": "EC"}):
            violations.append(f"with_nothing_valid_switch_final_labels: with nothing valid to switch to, the final labels must fall back to the argmax pair, got {agent_routing.final_labels({**result})!r}")
    with checked(violations, "never_blocks_ticket"):
        if not (route_after_classification({**result}) == "enrichment"):
            violations.append("never_blocks_ticket: never blocks the ticket")
    with checked(violations, "squid_failure_logged_as_warning"):
        if not (any("Squid routing check failed" in r.getMessage() for r in caplog.records)):
            violations.append("squid_failure_logged_as_warning: a Squid failure must be logged as a warning")

    if violations:
        raise AssertionError(
            f"Validation def squid_unreachable_keeps_the_argmax_and_warns failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_no_routing_table_configured_means_no_check(monkeypatch):
    _predict(monkeypatch, _bugs({"Drivers": 0.95, "ACPI": 0.05}, {"EC": 0.9, "USB": 0.1}))

    result = await _classify()

    assert "routing" not in result, (
        f"no configured routing table means no routing check, got {result.get('routing')!r}"
    )


async def test_routing_rows_are_fetched_once_per_conversation(squid, monkeypatch):
    _predict(monkeypatch, _bugs({"Drivers": 0.95, "ACPI": 0.05}, {"USB": 0.9, "EC": 0.1}))

    await _classify()
    await _classify()

    assert len(squid) == 1, (
        f"the routing rows must be fetched once per conversation, got {len(squid)} requests"
    )


# ── The routing dialogue ───────────────────────────────────────────────────────

# A product well above the l1 gate, so it is settled.
_SURE_DRIVERS = {"Drivers": 0.9, "ACPI": 0.05, "Power Management": 0.05}


def _reply(message: str, **state) -> dict:
    turn = ConversationTurn(timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message)
    return {"chat_log": [turn], "problem_description": _TICKET, **state}


def test_derived_heads_are_the_system_one_classifiers():
    from src.model.system_one_classifier import DERIVED_HEADS

    assert tuple(settings.DERIVED_HEADS) == tuple(DERIVED_HEADS), (
        f"agent/settings.py's derived heads {settings.DERIVED_HEADS!r} must equal the System One classifier's {DERIVED_HEADS!r}"
    )


async def test_the_pair_head_is_neither_a_target_nor_a_label(squid, monkeypatch):
    violations: list[str] = []
    for l2, case in (({"USB": 0.9, "EC": 0.1}, "valid pair"), ({"EC": 0.9, "XFS": 0.1}, "no valid pair")):
        response = _bugs(_SURE_DRIVERS, l2)
        response.predictions["flattened"] = _head({"Drivers[CONCAT]USB": 0.2, "ACPI[CONCAT]EC": 0.15})
        _predict(monkeypatch, response)
        result = await _classify()
        with checked(violations, f"pair_head_not_gated_{case}"):
            if "flattened" in result["low_confidence_heads"] or "flattened" in result["pending_heads"]:
                violations.append(f"pair_head_not_gated ({case}): got {result['low_confidence_heads']!r}")
        with checked(violations, f"pair_head_not_a_label_{case}"):
            if "flattened" in result["predictions"] or "flattened" in agent_routing.final_labels({**result}):
                violations.append(f"pair_head_not_a_label ({case}): the ticket must not carry it, got {sorted(result['predictions'])!r}")
    assert not violations, "\n".join(violations)


async def test_a_settled_product_is_named_and_its_components_offered(squid, monkeypatch):
    # Drivers > USB 0.9 * 0.3 = 0.27 is the best valid pair, below the l2 threshold.
    violations: list[str] = []
    _predict(monkeypatch, _bugs(_SURE_DRIVERS, {"EC": 0.5, "USB": 0.3, "Input Devices": 0.2}))
    result = await _classify()
    with checked(violations, "component_target_asked"):
        if result["pending_heads"] != [agent_routing.COMPONENT_TARGET]:
            violations.append(f"component_target_asked: got {result['pending_heads']!r}")
    with checked(violations, "components_of_the_product_with_a_way_out"):
        expected = ["Drivers > USB", "Drivers > Input Devices", agent_routing.DIFFERENT_PRODUCT]
        if result["question_options"][agent_routing.COMPONENT_TARGET] != expected:
            violations.append(f"components_of_the_product_with_a_way_out: expected {expected!r}, got {result['question_options'][agent_routing.COMPONENT_TARGET]!r}")
    with checked(violations, "product_named_components_shown"):
        message = result["agent_message"]
        if "This looks like a Drivers issue" not in message or f"USB / Input Devices / {agent_routing.DIFFERENT_PRODUCT}" not in message:
            violations.append(f"product_named_components_shown: got {message!r}")
    with checked(violations, "until_answered_best_pair_under_the_product"):
        if agent_routing.final_labels({**result}) != {"l1": "Drivers", "l2": "USB"}:
            violations.append(f"until_answered_best_pair_under_the_product: got {agent_routing.final_labels({**result})!r}")
    assert not violations, "\n".join(violations)


async def test_another_product_excludes_it_and_asks_the_product(squid, monkeypatch):
    violations: list[str] = []
    _predict(monkeypatch, _bugs(_SURE_DRIVERS, {"EC": 0.5, "USB": 0.3, "Input Devices": 0.2}))
    first = await _classify()
    reply = await nodes.clarification_node(_reply(agent_routing.DIFFERENT_PRODUCT, **{k: first[k] for k in (
        "pending_heads", "question_options", "question_texts", "routing", "asked_heads")}))
    with checked(violations, "product_excluded"):
        if reply.get("routing_excluded") != ["Drivers"]:
            violations.append(f"product_excluded: got {reply.get('routing_excluded')!r}")
    with checked(violations, "component_question_reopened"):
        if agent_routing.COMPONENT_TARGET in reply.get("asked_heads", first["asked_heads"]):
            violations.append(f"component_question_reopened: got {reply.get('asked_heads')!r}")
    with checked(violations, "no_label_settled"):
        if "l1" in reply["confirmed_labels"]:
            violations.append(f"no_label_settled: got {reply['confirmed_labels']!r}")
    second = await _classify(**{**first, **reply, "problem_description": _TICKET})
    with checked(violations, "product_asked_without_the_excluded_one"):
        options = second["question_options"].get(agent_routing.PRODUCT_TARGET, [])
        if second["pending_heads"] != [agent_routing.PRODUCT_TARGET] or "Drivers" in options:
            violations.append(f"product_asked_without_the_excluded_one: pending {second['pending_heads']!r}, options {options!r}")
    assert not violations, "\n".join(violations)


async def test_a_chosen_product_settles_l1_and_asks_its_components(squid, monkeypatch):
    violations: list[str] = []
    _predict(monkeypatch, _bugs(_UNSURE_DRIVERS, {"USB": 0.5, "Input Devices": 0.45, "EC": 0.05}))
    first = await _classify()
    reply = await nodes.clarification_node(_reply("ACPI", **{k: first[k] for k in (
        "pending_heads", "question_options", "question_texts", "routing", "asked_heads")}))
    with checked(violations, "product_settled"):
        if reply["confirmed_labels"].get("l1") != "ACPI":
            violations.append(f"product_settled: got {reply['confirmed_labels']!r}")
    second = await _classify(**{**first, **reply, "problem_description": _TICKET})
    with checked(violations, "its_components_without_a_way_out"):
        options = second["question_options"].get(agent_routing.COMPONENT_TARGET, [])
        if second["pending_heads"] != [agent_routing.COMPONENT_TARGET] or agent_routing.DIFFERENT_PRODUCT in options \
                or not options or not all(o.startswith("ACPI > ") for o in options):
            violations.append(f"its_components_without_a_way_out: pending {second['pending_heads']!r}, options {options!r}")
    assert not violations, "\n".join(violations)


async def test_none_of_these_leaves_the_product_open_for_manual_submission(squid, monkeypatch):
    violations: list[str] = []
    _predict(monkeypatch, _bugs(_UNSURE_DRIVERS, {"USB": 0.5, "Input Devices": 0.45, "EC": 0.05}))
    first = await _classify()
    reply = await nodes.clarification_node(_reply(agent_routing.NONE_OF_THESE, **{k: first[k] for k in (
        "pending_heads", "question_options", "question_texts", "routing", "asked_heads")}))
    with checked(violations, "product_not_settled"):
        if "l1" in reply["confirmed_labels"] or agent_routing.PRODUCT_TARGET not in reply["unconfirmed_heads"]:
            violations.append(f"product_not_settled: confirmed {reply['confirmed_labels']!r}, unconfirmed {reply['unconfirmed_heads']!r}")
    second = await _classify(**{**first, **reply, "problem_description": _TICKET})
    with checked(violations, "asked_once_then_manual"):
        if second["pending_heads"] or route_after_classification({**second}) != "escalation":
            violations.append(f"asked_once_then_manual: pending {second['pending_heads']!r}, route {route_after_classification({**second})!r}")
    assert not violations, "\n".join(violations)


async def test_a_chosen_but_unlisted_pair_is_asked_again_under_its_product(squid, monkeypatch):
    violations: list[str] = []
    _predict(monkeypatch, _bugs(_SURE_DRIVERS, {"USB": 0.9, "EC": 0.1}))
    result = await _classify(confirmed_labels={"l1": "Drivers", "l2": "EC"})
    with checked(violations, "component_asked_again"):
        if result["pending_heads"] != [agent_routing.COMPONENT_TARGET]:
            violations.append(f"component_asked_again: got {result['pending_heads']!r}")
    with checked(violations, "customers_product_kept_no_way_out"):
        options = result["question_options"].get(agent_routing.COMPONENT_TARGET, [])
        if agent_routing.DIFFERENT_PRODUCT in options or not all(o.startswith("Drivers > ") for o in options):
            violations.append(f"customers_product_kept_no_way_out: got {options!r}")
    assert not violations, "\n".join(violations)


# ── The customer's answer, and dispatch ───────────────────────────────────────


async def test_a_chosen_pair_settles_l1_and_l2():
    violations: list[str] = []
    routing = {
        "status": "open",
        "labels": {"l1": "ACPI", "l2": "EC"},
        "argmax": {"l1": "Drivers", "l2": "EC"},
        "changed": True,
        "decided_by": "score",
        "valid_pairs": [
            {"l1": "ACPI", "l2": "EC", "assignment_group": "ACPI", "score": 0.21},
            {"l1": "Drivers", "l2": "USB", "assignment_group": "Drivers", "score": 0.17},
        ],
        "error": None,
    }
    result = await nodes.clarification_node(
        {
            "chat_log": [
                ConversationTurn(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    speaker="user",
                    message="It is the USB one",
                )
            ],
            "problem_description": _TICKET,
            "pending_heads": ["routing"],
            "question_options": {"routing": ["ACPI > EC", "Drivers > USB"]},
            "question_texts": {"routing": prompts.CLOSED_QUESTIONS["routing"]},
            "routing": routing,
        }
    )

    with checked(violations, "customer_chosen_pair_settle_both_l1_l2"):
        if not (result["confirmed_labels"] == {"l1": "Drivers", "l2": "USB"}):
            violations.append(f"customer_chosen_pair_settle_both_l1_l2: the customer's chosen pair must settle both l1 and l2, got {result['confirmed_labels']!r}")
    with checked(violations, "customer_answer_recorded_as_decider"):
        if not (result["routing"]["decided_by"] == "customer"):
            violations.append(f"customer_answer_recorded_as_decider: a customer answer must be recorded as the decider, got {result['routing']['decided_by']!r}")
    with checked(violations, "chosen_pair_table_row_give_assignment"):
        if not (agent_routing.assignment_group({**result, "predictions": {}}) == "Drivers"):
            violations.append("chosen_pair_table_row_give_assignment: the chosen pair's table row must give the assignment group")

    if violations:
        raise AssertionError(
            f"Validation def a_chosen_pair_settles_l1_and_l2 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_match_reads_a_pair_from_one_of_its_parts():
    violations: list[str] = []
    options = {"routing": ["ACPI > EC", "Drivers > USB", "Drivers > Input Devices"]}
    cases = [
        ("component_part", "the usb one", {"routing": "Drivers > USB"}, "a unique component must select its pair"),
        ("product_part", "ACPI", {"routing": "ACPI > EC"}, "a product with one pair must select that pair"),
        ("ambiguous_product", "Drivers", {}, "a product two pairs share must not select either"),
    ]
    for label, reply, want, invariant in cases:
        with checked(violations, label):
            got = read_by_match(reply, options).labels
            if got != want:
                violations.append(f"{label}: {invariant}, reply {reply!r} gave {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def read_by_match (routing pairs) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_the_dispatch_note_names_the_assignment_group_and_the_adjustment(monkeypatch):
    violations: list[str] = []
    captured = {}

    def _create(payload):
        captured["request"] = payload["request"]
        return {"incidentId": "INC1"}

    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(_create))
    state = {
        "problem_description": _TICKET,
        "predictions": _bugs({"Drivers": 0.70, "ACPI": 0.30}, {"EC": 0.70}).predictions,
        "routing": {
            "status": "valid",
            "labels": {"l1": "ACPI", "l2": "EC"},
            "argmax": {"l1": "Drivers", "l2": "EC"},
            "changed": True,
            "decided_by": "system_one",
            "valid_pairs": [{"l1": "ACPI", "l2": "EC", "assignment_group": "ACPI", "score": 0.21}],
            "error": None,
        },
    }

    await ticket_nodes.dispatch_node(state)

    description = captured["request"]["description"]
    with checked(violations, "dispatch_note_name_table_assignment"):
        if not ("Assignment group (Squid routing table): ACPI" in description):
            violations.append(f"dispatch_note_name_table_assignment: the dispatch note must name the table's assignment group, got {description!r}")
    with checked(violations, "dispatch_note_keep_predicted_l2"):
        if not ("Predicted l2: EC" in description):
            violations.append(f"dispatch_note_keep_predicted_l2: the dispatch note must keep the predicted l2, got {description!r}")
    with checked(violations, "dispatch_note_explain_adjustment"):
        if not ("Drivers > EC is not in the Squid routing table" in description):
            violations.append(f"dispatch_note_explain_adjustment: the dispatch note must explain the adjustment, got {description!r}")
    with checked(violations, "dispatch_note_say_system_one_decided"):
        if not ("typed decision model" in description):
            violations.append(f"dispatch_note_say_system_one_decided: the dispatch note must say System One decided the pair, got {description!r}")

    if violations:
        raise AssertionError(
            f"Validation def the_dispatch_note_names_the_assignment_group_and_the_adjustment failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── System One tie-break (ROUTING_PAIR) ───────────────────────────────────────


class _Response:
    def __init__(self, choice: str):
        self.answers = {
            "choice": ChoiceAnswer(type="choice", choice=choice, probabilities={choice: 0.8})
        }


@pytest.fixture
def routing_battery(monkeypatch):
    """A System One that answers `answer(offered)`; records the orders asked."""
    calls: list[list[str]] = []
    state = {"answer": lambda offered: "Drivers > USB"}

    async def _fake(battery, **kwargs):
        assert battery is ROUTING_PAIR, "the routing tie-break must ask the ROUTING_PAIR battery"
        calls.append(list(kwargs["offered"]))
        return _Response(state["answer"](kwargs["offered"]))

    monkeypatch.setattr(agent_routing, "system_one_evaluate", _fake)
    monkeypatch.setattr(nodes.cfg.system_one, "provider", "ollama")
    monkeypatch.setattr(nodes.cfg.system_one, "mode", "decide")
    return calls, state


async def test_system_one_breaks_a_tie_when_both_orders_agree(squid, routing_battery, monkeypatch):
    violations: list[str] = []
    calls, _ = routing_battery
    _predict(
        monkeypatch,
        _bugs({"Drivers": 0.6, "ACPI": 0.4}, {"Input Devices": 0.5, "USB": 0.45, "EC": 0.05}),
    )

    result = await _classify()

    with checked(violations, "system_one_agreeing_both_orders_settle"):
        if not (result["routing"]["status"] == "valid"):
            violations.append(f"system_one_agreeing_both_orders_settle: System One agreeing in both orders must settle the routing, got {result['routing']['status']!r}")
    with checked(violations, "system_one_chosen_pair_become_labels"):
        if not (result["routing"]["labels"] == {"l1": "Drivers", "l2": "USB"}):
            violations.append(f"system_one_chosen_pair_become_labels: System One's chosen pair must become the labels, got {result['routing']['labels']!r}")
    with checked(violations, "decider_recorded_as_system_one"):
        if not (result["routing"]["decided_by"] == "system_one"):
            violations.append(f"decider_recorded_as_system_one: the decider must be recorded as system_one, got {result['routing']['decided_by']!r}")
    with checked(violations, "settled_without_asking_customer"):
        if not (result["pending_heads"] == []):
            violations.append("settled_without_asking_customer: settled without asking the customer")
    with checked(violations, "asked_both_orders"):
        if not (calls[1] == list(reversed(calls[0]))):
            violations.append("asked_both_orders: asked in both orders")

    if violations:
        raise AssertionError(
            f"Validation def system_one_breaks_a_tie_when_both_orders_agree failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_system_one_that_follows_the_order_does_not_decide(squid, routing_battery, monkeypatch):
    violations: list[str] = []
    _, state = routing_battery
    state["answer"] = lambda offered: offered[0]
    _predict(
        monkeypatch,
        _bugs(_UNSURE_DRIVERS, {"Input Devices": 0.5, "USB": 0.45, "EC": 0.05}),
    )

    result = await _classify()

    with checked(violations, "unsettled_pair_choice_stay_open_for"):
        if not (result["routing"]["status"] == "open"):
            violations.append(f"unsettled_pair_choice_stay_open_for: an unsettled pair choice must stay open for the customer, got {result['routing']['status']!r}")
    with checked(violations, "unsettled_routing_asked_as_single"):
        if not (result["pending_heads"] == [agent_routing.PRODUCT_TARGET]):
            violations.append(f"unsettled_routing_asked_as_single: an unsettled routing with an unsettled product must be asked as the product target, got {result['pending_heads']!r}")

    if violations:
        raise AssertionError(
            f"Validation def system_one_that_follows_the_order_does_not_decide failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_system_one_is_only_recorded_in_mode_observe(squid, routing_battery, monkeypatch):
    violations: list[str] = []
    calls, _ = routing_battery
    monkeypatch.setattr(nodes.cfg.system_one, "mode", "observe")
    _predict(
        monkeypatch,
        _bugs({"Drivers": 0.6, "ACPI": 0.4}, {"Input Devices": 0.5, "USB": 0.45, "EC": 0.05}),
    )

    result = await _classify()

    with checked(violations, "mode_observe_still_ask_system_one_both"):
        if not (len(calls) == 2):
            violations.append(f"mode_observe_still_ask_system_one_both: mode observe must still ask System One in both orders, got {calls!r}")
    with checked(violations, "unsettled_pair_choice_stay_open_for"):
        if not (result["routing"]["status"] == "open"):
            violations.append(f"unsettled_pair_choice_stay_open_for: an unsettled pair choice must stay open for the customer, got {result['routing']['status']!r}")
    with checked(violations, "mode_observe_system_one_not_decide"):
        if not (result["routing"]["decided_by"] == "score"):
            violations.append(f"mode_observe_system_one_not_decide: in mode observe System One must not decide, got {result['routing']['decided_by']!r}")

    if violations:
        raise AssertionError(
            f"Validation def system_one_is_only_recorded_in_mode_observe failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_routing_pair_battery_lists_cannot_tell_first_and_needs_two_options():
    violations: list[str] = []

    with checked(violations, "cannot_tell_lead_then_offered_pairs"):
        questions = ROUTING_PAIR.build_questions(offered=["ACPI > EC", "Drivers > USB"])
        got = list(questions["choice"].criteria)
        if got != [REPLY_CANNOT_TELL, "ACPI > EC", "Drivers > USB"]:
            violations.append(f"cannot_tell_lead_then_offered_pairs: 'cannot tell' must lead, then the offered pairs in order, got {got!r}")

    with checked(violations, "tie_break_needs_two_options"):
        got = ROUTING_PAIR.build_questions(offered=["ACPI > EC"])
        if got != {}:
            violations.append(f"tie_break_needs_two_options: a tie-break needs two options, got {got!r}")

    with checked(violations, "build_state_pass_only_ticket_text"):
        got = ROUTING_PAIR.build_state(problem_description="x", offered=[])
        if got != {"problem_description": "x"}:
            violations.append(f"build_state_pass_only_ticket_text: build_state must pass only the ticket text, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def ROUTING_PAIR battery failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── Mock seed ─────────────────────────────────────────────────────────────────


def test_mock_seed_lists_every_corpus_pair_with_its_product_as_group():
    violations: list[str] = []
    vocab_path = _REPO / "data" / "cleaned" / "linux_bugs" / "label_encoded_vocab.json"
    if not vocab_path.exists():
        pytest.skip("linux_bugs vocab not present")
    spec = importlib.util.spec_from_file_location("data_squid", _REPO / "docker" / "seed" / "data_squid.py")
    data_squid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data_squid)

    expected = {tuple(v.split("[CONCAT]")) for v in json.loads(vocab_path.read_text(encoding="utf-8")).values()}
    seeded = {(r["l1"], r["l2"]): r["assignment_group"] for r in data_squid.ROUTING_TABLE}

    with checked(violations, "linux_bugs_vocab_hold_83_product"):
        if not (len(expected) == 83):
            violations.append(f"linux_bugs_vocab_hold_83_product: the linux_bugs vocab must hold 83 product/component pairs, got {len(expected)}")
    with checked(violations, "every_corpus_pair_seeded_missing"):
        if not (expected <= set(seeded)):
            violations.append(f"every_corpus_pair_seeded_missing: every corpus pair must be seeded, missing {sorted(expected - set(seeded))}")
    with checked(violations, "each_corpus_pair_assignment_group"):
        if not (all(seeded[pair] == pair[0] for pair in expected)):
            violations.append("each_corpus_pair_assignment_group: each corpus pair's assignment group must be its product (l1)")
    with checked(violations, "five_illustrative_rows_stay"):
        if not (("Network", "VPN") in seeded):
            violations.append("five_illustrative_rows_stay: the five illustrative rows stay")
    with checked(violations, "table_83_corpus_pairs_plus_5"):
        if not (len(data_squid.ROUTING_TABLE) == 88):
            violations.append(f"table_83_corpus_pairs_plus_5: the table must be the 83 corpus pairs plus the 5 illustrative rows, got {len(data_squid.ROUTING_TABLE)}")
    with checked(violations, "every_seeded_row_have_own_sys_id"):
        if not (len({r["sys_id"] for r in data_squid.ROUTING_TABLE}) == 88):
            violations.append("every_seeded_row_have_own_sys_id: every seeded row must have its own sys_id")

    if violations:
        raise AssertionError(
            f"Validation def mock_seed_lists_every_corpus_pair_with_its_product_as_group failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _dispatch_capture(monkeypatch) -> dict:
    captured: dict = {}

    def _create(payload):
        captured["request"] = payload["request"]
        return {"incidentId": "INC1"}

    monkeypatch.setattr(ticket_nodes, "create_incident", _FakeTool(_create))
    return captured


async def test_a_validated_routing_is_the_tickets_causing_ci_and_stays_in_the_text(
    squid, monkeypatch
):
    violations: list[str] = []
    _predict(monkeypatch, _bugs({"Drivers": 0.95, "ACPI": 0.05}, {"USB": 0.9, "EC": 0.1}))
    state = {"problem_description": _TICKET, "session_id": "s1"}
    state.update(await nodes.classification_node(state))
    captured = _dispatch_capture(monkeypatch)

    await ticket_nodes.dispatch_node(state)

    request = captured["request"]
    with checked(violations, "routing_row_sys_id"):
        if not (request["causing_ci"] == "r1"):
            violations.append("routing_row_sys_id: the routing row's sys_id")
    with checked(violations, "ticket_text_name_table_assignment_group"):
        if not ("Assignment group (Squid routing table): Drivers" in request["description"]):
            violations.append(f"ticket_text_name_table_assignment_group: the ticket text must name the table's assignment group, got {request['description']!r}")
    with checked(violations, "predicted_routing_stay_ticket_text"):
        if not ("Predicted category: Drivers" in request["description"]):
            violations.append(f"predicted_routing_stay_ticket_text: the predicted routing must stay in the ticket text, got {request['description']!r}")
    with checked(violations, "predicted_l2_stay_ticket_text"):
        if not ("Predicted l2: USB" in request["description"]):
            violations.append(f"predicted_l2_stay_ticket_text: the predicted l2 must stay in the ticket text, got {request['description']!r}")

    if violations:
        raise AssertionError(
            f"Validation def a_validated_routing_is_the_tickets_causing_ci_and_stays_in_the_text failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_a_routing_row_without_sys_id_gives_its_name(monkeypatch):
    captured = _dispatch_capture(monkeypatch)
    pair = {"l1": "Drivers", "l2": "USB", "assignment_group": "Drivers", "sys_id": None, "name": "drivers-usb", "score": 0.9}

    await ticket_nodes.dispatch_node(
        {
            "problem_description": _TICKET,
            "predictions": _bugs({"Drivers": 0.95}, {"USB": 0.9}).predictions,
            "routing": {"status": "valid", "labels": {"l1": "Drivers", "l2": "USB"}, "valid_pairs": [pair]},
        }
    )

    assert captured["request"]["causing_ci"] == "drivers-usb", (
        f"a row without sys_id must give its name as causing_ci, got {captured['request'].get('causing_ci')!r}"
    )


async def test_no_causing_ci_when_squid_was_unreachable(monkeypatch):
    violations: list[str] = []
    def _down(request):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(nodes.cfg.squid, "routing_config_name", "routing_table")
    monkeypatch.setattr(settings, "squid_client", _squid(_down))
    monkeypatch.setattr(nodes.cfg.agent, "min_words_before_options", 0)
    _predict(monkeypatch, _bugs({"Drivers": 0.95, "ACPI": 0.05}, {"USB": 0.9, "EC": 0.1}))
    state = {"problem_description": _TICKET, "session_id": "s1"}
    state.update(await nodes.classification_node(state))
    captured = _dispatch_capture(monkeypatch)

    await ticket_nodes.dispatch_node(state)

    request = captured["request"]
    with checked(violations, "no_causing_ci_may_set_when_squid_was"):
        if not (request.get("causing_ci") is None):
            violations.append(f"no_causing_ci_may_set_when_squid_was: no causing_ci may be set when Squid was unreachable, got {request.get('causing_ci')!r}")
    with checked(violations, "prediction_stays_text"):
        if not ("Predicted category: Drivers" in request["description"]):
            violations.append("prediction_stays_text: the prediction stays in the text")
    with checked(violations, "ticket_text_say_routing_was_not_checked"):
        if not ("Routing not checked" in request["description"]):
            violations.append(f"ticket_text_say_routing_was_not_checked: the ticket text must say the routing was not checked, got {request['description']!r}")

    if violations:
        raise AssertionError(
            f"Validation def no_causing_ci_when_squid_was_unreachable failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_a_pair_squid_does_not_list_sets_no_causing_ci(squid, monkeypatch):
    # No candidate pair is in _ROWS, so the final pair is the argmax.
    violations: list[str] = []
    _predict(monkeypatch, _bugs({"Drivers": 0.8, "Tools": 0.2}, {"EC": 0.9, "XFS": 0.1}))
    state = {"problem_description": _TICKET, "session_id": "s1"}
    state.update(await nodes.classification_node(state))
    captured = _dispatch_capture(monkeypatch)

    await ticket_nodes.dispatch_node(state)

    with checked(violations, "pair_squid_does_not_list_set_no_causing"):
        if not (captured["request"].get("causing_ci") is None):
            violations.append(f"pair_squid_does_not_list_set_no_causing: a pair Squid does not list must set no causing_ci, got {captured['request'].get('causing_ci')!r}")
    with checked(violations, "unvalidated_pair_marked_as_not_settled"):
        if not ("Predicted assignment group: EC (not settled" in captured["request"]["description"]):
            violations.append("unvalidated_pair_marked_as_not_settled: an unvalidated pair must be marked as not settled in the ticket text")

    if violations:
        raise AssertionError(
            f"Validation def a_pair_squid_does_not_list_sets_no_causing_ci failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
