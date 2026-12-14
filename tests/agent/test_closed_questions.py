"""
tests/agent/test_closed_questions.py
──────────────────────────────────────
The question round and what follows from it (agent/nodes.py, agent/answers.py,
agent/graph.py):

  - every target the classifier is unsure of is asked about once, all in one
    message, each with the classifier's most probable labels as options;
  - the customer's reply is read as an answer: a chosen option becomes the
    label, an "I don't know" leaves the target open, and only what the reply
    adds about the problem joins the classified text;
  - a target that is still open after the reply ends in manual submission,
    through dispatch_node, recorded as the agent having failed;
  - the conversation's language is fixed by the first substantial message;
  - self-help is offered only for articles above the relevance gate;
  - a description that exceeds the classifier's token window is shortened at
    its oldest part, never at the customer's later messages.
"""

from datetime import datetime, timezone

import pytest

import agent.answers as answers
import agent.nodes as nodes
import agent.prompts as prompts
import agent.routing as routing
import agent.settings as settings
import agent.ticket_nodes as ticket_nodes
from agent.answers import CANNOT_TELL, label_from_choice, read_by_match, read_reply
from agent.feedback_log import read_feedback_events
from agent.graph import route_after_classification, route_after_enrichment
from agent.system_one import REPLY, REPLY_CANNOT_TELL
from lib.llm_client import FakeLLMClient
from src.evaluation.agent_simulated_user import NOTHING_LEFT_RESPONSE, SimulatedUser
from src.schema.agent_eval import AgentScenario, InstructionVariant
from src.schema.app import ConversationTurn, HeadPrediction, LabelCandidate, PredictResponse
from src.schema.kg import KBArticle
from src.schema.system_one import ChoiceAnswer, NoulAnswer
from tests.agent._shared import _FakeTool
from tests.conftest import checked

_TICKET = "My VPN client fails to connect after the latest Windows update on my laptop."
_OPTIONS = {
    "priority": ["high", "medium", "low"],
    "queue": ["IT Support", "Technical Support", "Product Support"],
}


def _turn(message: str) -> ConversationTurn:
    return ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message
    )


def _head(label: str, confidence: float, others: list[str]) -> HeadPrediction:
    rest = (1.0 - confidence) / len(others)
    return HeadPrediction(
        label=label,
        class_id=0,
        confidence=confidence,
        probs=[confidence] + [rest] * len(others),
        candidates=[LabelCandidate(label=label, prob=confidence)]
        + [LabelCandidate(label=o, prob=rest) for o in others],
    )


def _response(priority: float = 0.9, queue: float = 0.9, type_: float = 0.9, **extra) -> PredictResponse:
    return PredictResponse(
        corpus="multi_lang",
        arch="shared",
        model_family="test",
        predictions={
            "priority": _head("medium", priority, ["high", "low"]),
            "type": _head("Incident", type_, ["Request", "Problem"]),
            "queue": _head("IT Support", queue, ["Technical Support", "Product Support"]),
        },
        **extra,
    )


@pytest.fixture(autouse=True)
def _options_for_any_description(monkeypatch):
    """_TICKET is one sentence. These tests are about the closed questions, so
    the step that first asks for a fuller description is switched off here and
    tested on its own below."""
    monkeypatch.setattr(nodes.cfg.agent, "min_words_before_options", 0)


@pytest.fixture
def predict(monkeypatch):
    """Sets what predict_ticket returns; records the texts it was called with."""
    seen: list[str] = []

    def _set(response: PredictResponse | list[PredictResponse]):
        queue = list(response) if isinstance(response, list) else None

        def _fake(payload):
            seen.append(payload["user_message"])
            return queue.pop(0) if queue else response

        monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(_fake))
        return seen

    return _set


# ── classification_node: what is asked ───────────────────────────────────────


async def test_every_open_target_is_asked_in_one_message_with_options(predict):
    violations: list[str] = []
    predict(_response(priority=0.45, queue=0.40))

    result = await nodes.classification_node({"problem_description": _TICKET})

    with checked(violations, "every_target_under_threshold_asked_about"):
        if not (sorted(result["pending_heads"]) == ["priority", "queue"]):
            violations.append(f"every_target_under_threshold_asked_about: every target under its threshold must be asked about, got {result['pending_heads']!r}")
    with checked(violations, "target_options_most_probable_labels_best"):
        if not (result["question_options"]["queue"] == ["IT Support", "Technical Support", "Product Support"]):
            violations.append(f"target_options_most_probable_labels_best: a target's options must be its most probable labels, best first, got {result['question_options']['queue']!r}")
    message = result["agent_message"]
    with checked(violations, "two_open_targets_two_numbered_questions"):
        if not ("1. " in message and "2. " in message):
            violations.append("two_open_targets_two_numbered_questions: two open targets are two numbered questions")
    with checked(violations, "each_question_list_options"):
        if not ("Options: medium / high / low" in message):
            violations.append(f"each_question_list_options: each question must list its options, got {message!r}")
    with checked(violations, "question_out"):
        if not (route_after_classification({**result}) == "clarification"):
            violations.append("question_out: a question is out")

    if violations:
        raise AssertionError(
            f"Validation def every_open_target_is_asked_in_one_message_with_options failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_cost_rule_asks_by_one_minus_c_and_drops_the_checks(predict, monkeypatch):
    # Chow's cost rule, the only gate: a target is open when its top probability is below
    # 1 - c x factor. The queue's factor prices a wrong queue at twice a
    # wrong type, so a queue label as probable as an accepted type label is still asked.
    violations: list[str] = []
    monkeypatch.setattr(nodes.cfg.agent, "question_cost", 0.5)
    monkeypatch.setattr(nodes.cfg.agent, "question_cost_factors", {"queue": 0.5})
    monkeypatch.setattr(nodes.cfg.agent, "calibration_temperatures", {})
    type_gate, queue_gate = nodes.confidence_threshold("type"), nodes.confidence_threshold("queue")
    between = (type_gate + queue_gate) / 2
    response = _response(type_=between, queue=between)
    # Flat beyond its top label: only the top probability counts.
    response.predictions["priority"] = _head("medium", type_gate + 0.05, ["high", "low", "none", "other"])
    predict(response)

    result = await nodes.classification_node({"problem_description": _TICKET})

    with checked(violations, "gate_is_one_minus_c_times_factor"):
        if not (queue_gate > type_gate):
            violations.append(f"gate_is_one_minus_c_times_factor: the queue's gate must be stricter, got type {type_gate}, queue {queue_gate}")
    with checked(violations, "queue_open_type_accepted"):
        if "queue" not in result["low_confidence_heads"] or "type" in result["low_confidence_heads"]:
            violations.append(f"queue_open_type_accepted: at the same probability the queue must be asked and the type accepted, got {result['low_confidence_heads']!r}")
    with checked(violations, "no_distribution_check"):
        if "priority" in result["low_confidence_heads"]:
            violations.append(f"no_distribution_check: a flat distribution above its gate must be accepted under the cost rule, got {result['low_confidence_heads']!r}")

    if violations:
        raise AssertionError(
            f"Validation def cost_rule_asks_by_one_minus_c_and_drops_the_checks failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_cost_rule_queue_only_variant_never_asks_type_or_priority(predict, monkeypatch):
    # Under the cost rule a factor of 1 / c gives threshold 0: type and priority are taken
    # as predicted however low their probability, and only the queue can be asked.
    violations: list[str] = []
    cost = 0.5
    monkeypatch.setattr(nodes.cfg.agent, "question_cost", cost)
    monkeypatch.setattr(nodes.cfg.agent, "question_cost_factors", {"type": 1 / cost, "priority": 1 / cost, "queue": 0.5})
    monkeypatch.setattr(nodes.cfg.agent, "calibration_temperatures", {})
    queue_gate = nodes.confidence_threshold("queue")
    predict(_response(priority=0.34, type_=0.34, queue=queue_gate - 0.05))

    result = await nodes.classification_node({"problem_description": _TICKET})

    with checked(violations, "zero_gates"):
        gates = {h: nodes.confidence_threshold(h) for h in ("type", "priority")}
        if any(g != 0.0 for g in gates.values()):
            violations.append(f"zero_gates: a factor of 1 / c must give threshold 0, got {gates}")
    with checked(violations, "only_queue_asked"):
        if result["pending_heads"] != ["queue"]:
            violations.append(f"only_queue_asked: only the queue may be asked, got {result['pending_heads']!r}")

    if violations:
        raise AssertionError(
            f"Validation def cost_rule_queue_only_variant_never_asks_type_or_priority failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_a_target_is_asked_once_then_handed_over(predict):
    violations: list[str] = []
    predict(_response(queue=0.40))
    state = {"problem_description": _TICKET, "asked_heads": ["queue"], "unconfirmed_heads": ["queue"]}

    result = await nodes.classification_node(state)

    with checked(violations, "target_already_asked_once_not_asked"):
        if not (result["pending_heads"] == [] and result["agent_message"] is None):
            violations.append(f"target_already_asked_once_not_asked: a target already asked once must not be asked again, got pending {result['pending_heads']!r}")
    with checked(violations, "still_open_target_stay_low_confidence"):
        if not (result["low_confidence_heads"] == ["queue"]):
            violations.append(f"still_open_target_stay_low_confidence: the still-open target must stay low-confidence, got {result['low_confidence_heads']!r}")
    with checked(violations, "target_still_open_after_one_question"):
        if not (route_after_classification({**state, **result}) == "escalation"):
            violations.append("target_still_open_after_one_question: a target still open after its one question must hand over to escalation")

    if violations:
        raise AssertionError(
            f"Validation def a_target_is_asked_once_then_handed_over failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_a_target_the_customer_settled_is_not_open(predict):
    violations: list[str] = []
    predict(_response(queue=0.40))
    state = {"problem_description": _TICKET, "asked_heads": ["queue"], "confirmed_labels": {"queue": "Technical Support"}}

    result = await nodes.classification_node(state)

    with checked(violations, "target_customer_settled_not_open"):
        if not (result["low_confidence_heads"] == []):
            violations.append(f"target_customer_settled_not_open: a target the customer settled is not open, got {result['low_confidence_heads']!r}")
    with checked(violations, "with_every_target_settled_graph_go_on"):
        if not (route_after_classification({**state, **result}) == "enrichment"):
            violations.append("with_every_target_settled_graph_go_on: with every target settled the graph must go on to enrichment")
    with checked(violations, "customer_answer_final_label"):
        if not (routing.final_labels({**state, **result})["queue"] == "Technical Support"):
            violations.append("customer_answer_final_label: the customer's answer must be the final label")

    if violations:
        raise AssertionError(
            f"Validation def a_target_the_customer_settled_is_not_open failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_a_prediction_without_candidates_is_asked_as_an_open_question(predict):
    violations: list[str] = []
    response = _response()
    response.predictions["queue"] = HeadPrediction(label="IT Support", class_id=0, confidence=0.3)
    predict(response)

    result = await nodes.classification_node({"problem_description": _TICKET})

    with checked(violations, "prediction_without_candidates_asked"):
        if not (result["question_options"] == {"queue": []}):
            violations.append(f"prediction_without_candidates_asked: a prediction without candidates must be asked without options, got {result['question_options']!r}")
    with checked(violations, "open_question_use_target_clarification"):
        if not (prompts.CLARIFICATION_TEMPLATES["queue"] in result["agent_message"]):
            violations.append(f"open_question_use_target_clarification: an open question must use the target's clarification template, got {result['agent_message']!r}")

    if violations:
        raise AssertionError(
            f"Validation def a_prediction_without_candidates_is_asked_as_an_open_question failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_a_thin_description_is_asked_to_be_filled_out_once_before_any_option(
    predict, monkeypatch
):
    monkeypatch.setattr(nodes.cfg.agent, "min_words_before_options", 30)
    predict(_response(queue=0.40))

    violations: list[str] = []
    first: dict = {}

    with checked(violations, "first_round_asks_for_detail"):
        first = await nodes.classification_node({"problem_description": _TICKET})
        if first["agent_message"] != prompts.MORE_DETAIL_QUESTION:
            violations.append(
                f"first_round_asks_for_detail: a thin description must first be asked to be filled out, "
                f"got {first['agent_message']!r}"
            )
        if not (first["pending_heads"] == [] and first["asked_heads"] == []):
            violations.append(
                f"first_round_asks_for_detail: no target may be asked about yet, got pending "
                f"{first['pending_heads']!r}, asked {first['asked_heads']!r}"
            )
        if route_after_classification(first) != "clarification":
            violations.append("first_round_asks_for_detail: the graph must wait for the fuller description")

    with checked(violations, "second_round_offers_options"):
        again = await nodes.classification_node({"problem_description": _TICKET, **first})
        if again["pending_heads"] != ["queue"]:
            violations.append(
                f"second_round_offers_options: asked for detail once, the options must follow, "
                f"got pending {again['pending_heads']!r}"
            )
        if "Options:" not in again["agent_message"]:
            violations.append(
                f"second_round_offers_options: the second question must list options, got {again['agent_message']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def classification_node (thin description) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_i_dont_know_to_an_open_question_is_not_added_to_the_description():
    result = await nodes.clarification_node(
        {"chat_log": [_turn(_TICKET), _turn("I don't know")], "problem_description": _TICKET, "turn_count": 1}
    )
    assert result["problem_description"] == _TICKET, (
        f"a non-answer must not be added to the description, got {result['problem_description']!r}"
    )


# ── clarification_node: how the reply is read ────────────────────────────────


async def _reply(message: str, **state) -> dict:
    return await nodes.clarification_node(
        {
            "chat_log": [_turn(_TICKET), _turn(message)],
            "problem_description": _TICKET,
            "turn_count": 1,
            "pending_heads": ["priority", "queue"],
            "question_options": _OPTIONS,
            "question_texts": {"priority": "How urgent is this for you?", "queue": "Which area?"},
            **state,
        }
    )


async def test_a_chosen_option_becomes_the_label_and_is_not_classified_text():
    violations: list[str] = []
    result = await _reply("priority: high. queue: I am not sure.")

    with checked(violations, "chosen_option_become_label"):
        if not (result["confirmed_labels"] == {"priority": "high"}):
            violations.append(f"chosen_option_become_label: the chosen option must become the label, got {result['confirmed_labels']!r}")
    with checked(violations, "target_answered_with_not_sure_stay"):
        if not (result["unconfirmed_heads"] == ["queue"]):
            violations.append(f"target_answered_with_not_sure_stay: a target answered with 'not sure' must stay unconfirmed, got {result['unconfirmed_heads']!r}")
    with checked(violations, "answer_not_ticket_text"):
        if not (result["problem_description"] == _TICKET):
            violations.append("answer_not_ticket_text: an answer is not ticket text")
    with checked(violations, "after_reply_nothing_may_still_pending"):
        if not (result["pending_heads"] == []):
            violations.append(f"after_reply_nothing_may_still_pending: after the reply nothing may still be pending, got {result['pending_heads']!r}")

    if violations:
        raise AssertionError(
            f"Validation def a_chosen_option_becomes_the_label_and_is_not_classified_text failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_i_dont_know_settles_nothing_and_adds_nothing():
    violations: list[str] = []
    result = await _reply("I don't know")

    with checked(violations, "reply_that_names_no_option_settle"):
        if not (result["confirmed_labels"] == {}):
            violations.append(f"reply_that_names_no_option_settle: a reply that names no option must settle nothing, got {result['confirmed_labels']!r}")
    with checked(violations, "don_know_leave_every_asked_target"):
        if not (sorted(result["unconfirmed_heads"]) == ["priority", "queue"]):
            violations.append(f"don_know_leave_every_asked_target: 'I don't know' must leave every asked target unconfirmed, got {result['unconfirmed_heads']!r}")
    with checked(violations, "non_answer_not_added_description"):
        if not (result["problem_description"] == _TICKET):
            violations.append(f"non_answer_not_added_description: a non-answer must not be added to the description, got {result['problem_description']!r}")

    if violations:
        raise AssertionError(
            f"Validation def i_dont_know_settles_nothing_and_adds_nothing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_a_reply_that_describes_the_problem_is_added_to_the_description():
    violations: list[str] = []
    result = await _reply("The router also shows a red light since yesterday evening.")

    with checked(violations, "reply_that_names_no_option_settle"):
        if not (result["confirmed_labels"] == {}):
            violations.append(f"reply_that_names_no_option_settle: a reply that names no option must settle nothing, got {result['confirmed_labels']!r}")
    with checked(violations, "reply_describing_problem_added"):
        if not (result["problem_description"].endswith("red light since yesterday evening.")):
            violations.append(f"reply_describing_problem_added: a reply describing the problem must be added to the description, got {result['problem_description']!r}")

    if violations:
        raise AssertionError(
            f"Validation def a_reply_that_describes_the_problem_is_added_to_the_description failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_language_is_fixed_by_the_first_substantial_message():
    violations: list[str] = []
    german = "Mein VPN-Client verbindet sich seit dem letzten Windows-Update nicht mehr."

    with checked(violations, "first_message_locks_language"):
        first = await nodes.clarification_node({"chat_log": [_turn(german)], "problem_description": ""})
        got = (first["detected_language"], first["language_locked"])
        if got != ("de", True):
            violations.append(
                f"first_message_locks_language: a substantial German first message must set and lock 'de', got {got!r}"
            )

    with checked(violations, "later_reply_does_not_switch"):
        second = await nodes.clarification_node(
            {
                "chat_log": [_turn(german), _turn("I don't know, sorry, no idea at all about that")],
                "problem_description": german,
                "detected_language": "de",
                "language_locked": True,
            }
        )
        if second["detected_language"] != "de":
            violations.append(
                f"later_reply_does_not_switch: a later English reply must not switch the language, "
                f"got {second['detected_language']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def clarification_node (language lock) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── agent/answers.py: the readers ────────────────────────────────────────────


def test_match_reads_an_option_only_when_it_is_the_only_one_named():
    violations: list[str] = []
    cases = [
        ("target_prefixed", "queue: IT Support", {"queue": "IT Support"}, "a 'target: option' reply selects it"),
        ("option_named_alone", "Technical Support please", {"queue": "Technical Support"}, "one named option selects it"),
        ("two_options_named", "high or medium, hard to say", {}, "two named options of one target select neither"),
        ("substring_is_not_a_choice", "it is slow", {}, "'low' inside 'slow' is not a choice"),
    ]
    for label, reply, want, invariant in cases:
        with checked(violations, label):
            got = read_by_match(reply, _OPTIONS).labels
            if got != want:
                violations.append(f"{label}: {invariant}, reply {reply!r} gave {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def read_by_match failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


@pytest.mark.parametrize(
    "reply", ["I don't know", "keine Ahnung", "Das weiß ich nicht", "no sé", "Je ne sais pas.", "não sei"]
)
def test_match_treats_a_non_answer_as_no_detail(reply):
    reading = read_by_match(reply, _OPTIONS)
    assert reading.labels == {} and reading.detail == "", (
        f"a non-answer must give no label and no detail, got {reading!r}"
    )


@pytest.mark.parametrize(
    ("reply", "model_detail", "want", "case"),
    [
        ("Je ne sais pas", "I don't know", "", "a translated non-answer adds nothing"),
        ("Je ne sais pas", "Je ne sais pas", "", "a non-answer in the customer's words adds nothing"),
        (
            "not sure, but the scanner also shows error 0x5 since Monday",
            "The scanner has shown error 0x5 since Monday after an update",
            "not sure, but the scanner also shows error 0x5 since Monday",
            "a detail with words the customer did not write gives way to the reply, as the match reader keeps it",
        ),
        (
            "not sure, but the scanner also shows error 0x5 since Monday",
            "scanner also shows error 0x5 since Monday",
            "scanner also shows error 0x5 since Monday",
            "a detail in the customer's own words is kept as the model gave it",
        ),
    ],
)
async def test_llm_reader_detail_is_the_customers_own(monkeypatch, reply, model_detail, want, case):
    raw = '{"answers": {"priority": null}, "new_detail": "%s"}' % model_detail
    monkeypatch.setattr(settings, "llm_client", FakeLLMClient(raw))

    reading = await answers.read_by_llm(reply, {"priority": _OPTIONS["priority"]}, {})

    assert reading.detail == want, f"{case}: reply {reply!r}, model detail {model_detail!r}, got {reading.detail!r}"


def test_system_one_label_needs_half_probability_and_a_real_option():
    def _choice(label: str, probability: float) -> ChoiceAnswer:
        return ChoiceAnswer(type="choice", choice=label, probabilities={label: probability})

    violations: list[str] = []
    cases = [
        ("confident_option", _choice("high", 0.7), "high", "an option at >= half probability is the label"),
        ("cannot_tell", _choice(CANNOT_TELL, 0.9), None, "'cannot tell' is never a label, however confident"),
        ("below_half", _choice("low", 0.48), None, "an option below half probability is not a label"),
        ("no_answer", None, None, "a missing answer is no label"),
    ]
    for label, answer, want, invariant in cases:
        with checked(violations, label):
            got = label_from_choice(answer)
            if got != want:
                violations.append(f"{label}: {invariant}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def label_from_choice failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


class _SystemOneResponse:
    def __init__(self, answers_: dict):
        self.answers = answers_


@pytest.fixture
def system_one(monkeypatch):
    """A System One that answers "high" for the priority whatever the order of
    the options, and for the queue whichever label is listed FIRST: the bias
    measured on tev1. Records each request as (battery, options in order)."""
    calls: list[tuple[str, list[str] | None]] = []

    async def _fake_evaluate(battery, **kwargs):
        calls.append((battery.name, kwargs.get("offered")))
        if battery.name == "reply_detail":
            return _SystemOneResponse({"adds_detail": NoulAnswer(type="noul", noul=0.1)})
        offered = kwargs["offered"]
        choice = "high" if "high" in offered else offered[0]
        return _SystemOneResponse(
            {"choice": ChoiceAnswer(type="choice", choice=choice, probabilities={choice: 0.8})}
        )

    monkeypatch.setattr(answers, "system_one_evaluate", _fake_evaluate)
    monkeypatch.setattr(answers.cfg.system_one, "provider", "ollama")
    monkeypatch.setattr(answers.cfg.system_one, "mode", "decide")
    return calls


async def test_system_one_asks_one_target_per_request_and_needs_both_orders_to_agree(system_one):
    violations: list[str] = []
    reading = await read_reply("priority: high. queue: I am not sure.", _OPTIONS, {}, {})

    with checked(violations, "mode_decide_system_one_read_reply"):
        if not (reading.reader == "system_one"):
            violations.append(f"mode_decide_system_one_read_reply: in mode decide System One must read the reply, got {reading.reader!r}")
    with checked(violations, "queue_came_back_as_first_listed_label"):
        if not (reading.labels == {"priority": "high"}):
            violations.append("queue_came_back_as_first_listed_label: the queue came back as the first listed label in each order — two different "
                "labels, so neither is accepted")
    with checked(violations, "queue_stay_unclear_when_two_orders"):
        if not (reading.unclear == ("queue",)):
            violations.append(f"queue_stay_unclear_when_two_orders: the queue must stay unclear when the two orders disagree, got {reading.unclear!r}")
    with checked(violations, "one_target_per_request_each_both_orders"):
        if not (system_one == [
                ("reply", ["high", "medium", "low"]),
                ("reply", ["low", "medium", "high"]),
                ("reply", ["IT Support", "Technical Support", "Product Support"]),
                ("reply", ["Product Support", "Technical Support", "IT Support"]),
                ("reply_detail", None),
            ]):
            violations.append("one_target_per_request_each_both_orders: one target per request, each in both orders, then the detail question on its own")

    if violations:
        raise AssertionError(
            f"Validation def system_one_asks_one_target_per_request_and_needs_both_orders_to_agree failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_system_one_is_recorded_but_does_not_decide_in_mode_observe(system_one, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(answers.cfg.system_one, "mode", "observe")

    reading = await read_reply("priority: medium", _OPTIONS, {}, {})

    with checked(violations, "mode_observe_system_one_not_decide_match"):
        if not ((reading.reader, reading.labels) == ("match", {"priority": "medium"})):
            violations.append(f"mode_observe_system_one_not_decide_match: in mode observe System One must not decide; the match reader reads the reply, got {(reading.reader, reading.labels)!r}")
    with checked(violations, "asked_recorded_all_same"):
        if not (len(system_one) == 5):
            violations.append("asked_recorded_all_same: asked and recorded all the same")

    if violations:
        raise AssertionError(
            f"Validation def system_one_is_recorded_but_does_not_decide_in_mode_observe failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_system_one_that_fails_twice_leaves_the_reply_to_the_next_reader(monkeypatch):
    violations: list[str] = []
    attempts = []

    async def _failed(battery, **kwargs):
        attempts.append(battery.name)
        return None  # what system_one_evaluate returns when the call failed

    monkeypatch.setattr(settings, "ANSWER_RETRY_PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(answers, "system_one_evaluate", _failed)
    monkeypatch.setattr(answers.cfg.system_one, "provider", "ollama")
    monkeypatch.setattr(answers.cfg.system_one, "mode", "decide")

    reading = await read_reply("priority: medium", _OPTIONS, {}, {})

    with checked(violations, "system_one_that_fails_twice_leave_reply"):
        if not ((reading.reader, reading.labels) == ("match", {"priority": "medium"})):
            violations.append(f"system_one_that_fails_twice_leave_reply: a System One that fails twice must leave the reply to the match reader, got {(reading.reader, reading.labels)!r}")
    with checked(violations, "one_repeat_then_reader_gives_up"):
        if not (attempts == ["reply", "reply"]):
            violations.append("one_repeat_then_reader_gives_up: one repeat, then the reader gives up")

    if violations:
        raise AssertionError(
            f"Validation def system_one_that_fails_twice_leaves_the_reply_to_the_next_reader failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_system_one_call_that_fails_once_is_repeated(system_one, monkeypatch):
    real = answers.system_one_evaluate
    dropped = {"n": 0}

    async def _drops_the_first(battery, **kwargs):
        if dropped["n"] == 0:
            dropped["n"] += 1
            return None
        return await real(battery, **kwargs)

    monkeypatch.setattr(settings, "ANSWER_RETRY_PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(answers, "system_one_evaluate", _drops_the_first)

    reading = await read_reply("priority: high. queue: I am not sure.", _OPTIONS, {}, {})

    assert (reading.reader, reading.labels) == ("system_one", {"priority": "high"}), (
        f"a call that failed once must be repeated and then decide, got {(reading.reader, reading.labels)!r}"
    )


def test_reply_question_lists_cannot_tell_first():
    violations: list[str] = []
    question = REPLY.build_questions(offered=["IT Support", "Technical Support"])["choice"]
    with checked(violations, "model_leans_towards_first_listed_option"):
        if not (list(question.criteria) == [REPLY_CANNOT_TELL, "IT Support", "Technical Support"]):
            violations.append("model_leans_towards_first_listed_option: the model leans towards the first listed option; that lean must favour abstaining")
    with checked(violations, "open_question_has_nothing_choose_among"):
        if not (REPLY.build_questions(offered=[]) == {}):
            violations.append("open_question_has_nothing_choose_among: an open question has nothing to choose among")

    if violations:
        raise AssertionError(
            f"Validation def reply_question_lists_cannot_tell_first failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── self-help gate ───────────────────────────────────────────────────────────


def _article(score: float) -> KBArticle:
    return KBArticle(
        article_id="kb1", title="VPN", snippet="Reinstall the client.", url="u", relevance_score=score, source="itsm_kb"
    )


def test_self_help_is_offered_only_above_the_relevance_gate(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(nodes.cfg.agent, "self_help_min_relevance", 0.5)

    with checked(violations, "articles_under_gate_offer_no_self_help"):
        got = route_after_enrichment({"kb_articles": [_article(0.49)]})
        if got != "draft":
            violations.append(f"articles_under_gate_offer_no_self_help: articles under the gate offer no self-help, got {got!r}")

    with checked(violations, "one_article_over_gate_offers_self_help"):
        got = route_after_enrichment({"kb_articles": [_article(0.49), _article(0.51)]})
        if got != "self_help_present":
            violations.append(f"one_article_over_gate_offers_self_help: one article over the gate offers self-help, got {got!r}")

    with checked(violations, "only_article_over_gate_shown_shown"):
        shown = nodes.self_help_present_node({"kb_articles": [_article(0.49), _article(0.51)]})
        n = shown["agent_message"].count("Reinstall the client.")
        if n != 1:
            violations.append(f"only_article_over_gate_shown_shown: only the article over the gate is shown, shown {n}x")

    if violations:
        raise AssertionError(
            f"Validation def self-help relevance gate failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_the_draft_does_not_repeat_articles_the_customer_turned_down():
    violations: list[str] = []
    state = {
        "resolution_snippets": ["Reinstall the client."],
        "predictions": {},
        "problem_description": "the client crashes on start",
    }

    with checked(violations, "snippet_not_yet_offered_appear_draft"):
        if "Reinstall the client." not in ticket_nodes._templated_draft(state):
            violations.append("snippet_not_yet_offered_appear_draft: a snippet not yet offered must appear in the draft")

    with checked(violations, "snippet_customer_turned_down_not"):
        if "Reinstall the client." in ticket_nodes._templated_draft({**state, "self_help_offered": True}):
            violations.append("snippet_customer_turned_down_not: a snippet the customer turned down must not be repeated")

    if violations:
        raise AssertionError(
            f"Validation def _templated_draft failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── the token window ─────────────────────────────────────────────────────────


async def test_a_description_over_the_window_loses_its_oldest_part_not_the_answers(predict):
    violations: list[str] = []
    long_ticket = "The export fails with error 0x80070005. " * 30
    addition = "It started after the server migration last Friday."
    seen = predict([_response(input_tokens=400, max_input_tokens=256), _response()])
    state = {
        "problem_description": f"{long_ticket}. {addition}",
        "turn_summaries": [long_ticket, addition],
    }

    result = await nodes.classification_node(state)

    with checked(violations, "classified_once_more_after_fitting"):
        if not (len(seen) == 2):
            violations.append("classified_once_more_after_fitting: classified once more after fitting")
    with checked(violations, "what_customer_added_later_kept_word_for"):
        if not (seen[1].endswith(addition)):
            violations.append("what_customer_added_later_kept_word_for: what the customer added later is kept word for word")
    with checked(violations, "refit_text_shorter_than_over_window_text"):
        if not (len(seen[1]) < len(seen[0])):
            violations.append(f"refit_text_shorter_than_over_window_text: the refit text must be shorter than the over-window text, got {len(seen[1])} vs {len(seen[0])}")
    with checked(violations, "fitted_description_what_was_classified"):
        if not (result["problem_description"] == seen[1]):
            violations.append("fitted_description_what_was_classified: the fitted description must be what was classified")

    if violations:
        raise AssertionError(
            f"Validation def a_description_over_the_window_loses_its_oldest_part_not_the_answers failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── end to end ───────────────────────────────────────────────────────────────


async def _drive(graph, thread: str, first: str, reply: str):
    config = {"configurable": {"thread_id": thread}}
    asked = await graph.ainvoke({"chat_log": [_turn(first)], "session_id": thread}, config)
    await graph.ainvoke({"chat_log": [_turn(reply)], "session_id": thread}, config)
    return config, asked


async def test_an_answered_question_ends_in_a_ticket_with_the_customers_label(
    compiled_graph, predict, patched_knowledge_and_tickets, monkeypatch
):
    violations: list[str] = []
    monkeypatch.setattr(nodes.cfg.agent, "self_help_min_relevance", 2.0)  # no self-help pause
    predict(_response(queue=0.40))

    config, asked = await _drive(compiled_graph, "answered", _TICKET, "queue: Technical Support")
    with checked(violations, "question_offer_queue_options"):
        if not ("Options: IT Support / Technical Support / Product Support" in asked["agent_message"]):
            violations.append(f"question_offer_queue_options: the question must offer the queue options, got {asked['agent_message']!r}")
    state = await compiled_graph.aget_state(config)
    with checked(violations, "settled_by_customer_on_draft"):
        if not (state.next == ("human_review",)):
            violations.append("settled_by_customer_on_draft: settled by the customer: on to the draft")

    await compiled_graph.aupdate_state(config, {"user_approved": True})
    final = await compiled_graph.ainvoke(None, config)

    with checked(violations, "fully_answered_conversation_dispatched"):
        if not (final["dispatched"] is True and final["submission_mode"] == "agent"):
            violations.append(f"fully_answered_conversation_dispatched: a fully answered conversation must be dispatched by the agent, got {final.get('submission_mode')!r}")
    with checked(violations, "ticket_mark_customer_choice"):
        if not ("Technical Support (chosen by the customer)" in final["incident_request"].description):
            violations.append(f"ticket_mark_customer_choice: the ticket must mark the customer's choice, got {final['incident_request'].description!r}")

    if violations:
        raise AssertionError(
            f"Validation def an_answered_question_ends_in_a_ticket_with_the_customers_label failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_an_unanswered_question_ends_in_manual_submission_through_dispatch(
    compiled_graph, predict, patched_knowledge_and_tickets
):
    violations: list[str] = []
    predict(_response(queue=0.40))

    config, _ = await _drive(compiled_graph, "unanswered", _TICKET, "I don't know")
    state = await compiled_graph.aget_state(config)
    with checked(violations, "unanswered_question_end_manual_review"):
        if not (state.next == ("manual_review",)):
            violations.append(f"unanswered_question_end_manual_review: an unanswered question must end in manual review, got {state.next!r}")
    with checked(violations, "manual_review_record_conversation_as"):
        if not (state.values["escalated"] is True):
            violations.append("manual_review_record_conversation_as: manual review must record the conversation as escalated")
    with checked(violations, "customer_told_agent_could_not_complete"):
        if not ("I could not complete this ticket" in state.values["agent_message"]):
            violations.append(f"customer_told_agent_could_not_complete: the customer must be told the agent could not complete the ticket, got {state.values['agent_message']!r}")

    await compiled_graph.aupdate_state(config, {"user_approved": True})
    final = await compiled_graph.ainvoke(None, config)

    with checked(violations, "approved_manual_submission_dispatched_as"):
        if not (final["dispatched"] is True and final["submission_mode"] == "manual"):
            violations.append(f"approved_manual_submission_dispatched_as: an approved manual submission must be dispatched as manual, got {final.get('submission_mode')!r}")
    with checked(violations, "created_through_dispatch_node_once"):
        if not (patched_knowledge_and_tickets["count"] == 1):
            violations.append("created_through_dispatch_node_once: created through dispatch_node, once")
    with checked(violations, "unsettled_label_marked_for_checking"):
        if not ("IT Support (not settled — please check)" in final["incident_request"].description):
            violations.append(f"unsettled_label_marked_for_checking: an unsettled label must be marked for checking in the ticket, got {final['incident_request'].description!r}")
    events = [e.event_type for e in await read_feedback_events()]
    with checked(violations, "manual_submission_log_agent_failed"):
        if not ("agent_failed" in events and "dispatch_succeeded" in events):
            violations.append(f"manual_submission_log_agent_failed: manual submission must log agent_failed and dispatch_succeeded, got {events!r}")

    if violations:
        raise AssertionError(
            f"Validation def an_unanswered_question_ends_in_manual_submission_through_dispatch failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_declining_manual_submission_creates_no_ticket(
    compiled_graph, predict, patched_knowledge_and_tickets
):
    predict(_response(queue=0.40))
    config, _ = await _drive(compiled_graph, "declined", _TICKET, "I don't know")

    await compiled_graph.aupdate_state(config, {"user_approved": False})
    final = await compiled_graph.ainvoke(None, config)

    assert not final.get("dispatched") and patched_knowledge_and_tickets["count"] == 0, (
        f"declining manual submission must create no ticket, got {patched_knowledge_and_tickets['count']} created"
    )


# ── the scripted customer ────────────────────────────────────────────────────


def _customer(answers: str, style: str = "label") -> SimulatedUser:
    scenario = AgentScenario(
        scenario_id="multi_lang-1",
        corpus="multi_lang",
        language="en",
        text=_TICKET,
        gold={"type": "Incident", "priority": "high", "queue": "Billing and Payments"},
    )
    return SimulatedUser(scenario, InstructionVariant.COMPLETE, answers, style)


def test_scripted_customer_answers_what_it_knows_and_what_is_offered():
    violations: list[str] = []
    heads = ["priority", "queue"]
    cases = [
        ("answers_none", "none", NOTHING_LEFT_RESPONSE, "a customer who knows nothing says so"),
        (
            "answers_knows",
            "knows",
            "priority: high. queue: none of these.",
            "the correct queue was not among the options, so it cannot be chosen",
        ),
        ("answers_partial", "partial", "priority: high. queue: I am not sure.", "a partial customer answers one target"),
    ]
    for label, answers_, want, invariant in cases:
        with checked(violations, label):
            got = _customer(answers_).reply_to_questions(heads, _OPTIONS)
            if got != want:
                violations.append(f"{label}: {invariant}, expected {want!r}, got {got!r}")

    with checked(violations, "natural_style_paraphrases"):
        natural = _customer("knows", "natural").reply_to_questions(["priority"], _OPTIONS)
        if not ("high" not in natural and "urgent" in natural):
            violations.append(
                f"natural_style_paraphrases: the natural style must describe the priority, not name the label, "
                f"got {natural!r}"
            )

    with checked(violations, "label_reply_reads_back"):
        reading = read_by_match(_customer("knows").reply_to_questions(heads, _OPTIONS), _OPTIONS)
        if not (reading.labels == {"priority": "high"} and reading.unclear == ("queue",)):
            violations.append(
                f"label_reply_reads_back: the match reader must read the scripted reply back, "
                f"got labels {reading.labels!r}, unclear {reading.unclear!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def SimulatedUser.reply_to_questions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
