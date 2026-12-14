"""
tests/agent/test_system_one_model_service.py
──────────────────────────────────────────────
The agent classifying through src/model/system_one_service.py instead of a
fine-tuned model service: the substitution the serving contract allows
without any change to the agent. agent/tools.py::predict_ticket is pointed at
the service in-process (tests/agent/conftest.py's _ASGIAsyncClient, the same
stand-in the real model_service tests use), with a FakeSystemOneClient behind
the classifier: no socket, no provider.

What is held here: the response satisfies predict_ticket as it is, the
agent's confidence gates act on the System One probabilities, and a provider
outage reaches the graph as an ordinary classifier outage.
"""

import httpx

import agent.tools as tools
from agent.graph import route_after_classification
from agent.nodes import classification_node
from agent.state import confidence_threshold
from agent.tools import predict_ticket
from lib.system_one_client import FakeSystemOneClient
from src.model.system_one_classifier import ARCH, SystemOneClassifier
from src.model.system_one_service import create_app
from tests.agent._shared import _ASGIAsyncClient
from tests.conftest import SYSTEM_ONE_VOCAB, checked

_MESSAGE = "My VPN client fails to connect after the latest Windows update."
_CONFIDENT = 0.95  # top-class probability used where a prediction should pass every gate


def _choice(key: str, options: list[str], top: float) -> dict:
    rest = (1 - top) / (len(options) - 1)
    return {
        "type": "choice",
        "choice": key,
        "probabilities": {option: (top if option == key else rest) for option in options},
    }


def _answers(top: float) -> dict:
    return {
        "type": _choice("c0", ["c0", "c1"], top),
        "priority": _choice("c1", ["c0", "c1"], top),
        "queue": _choice("c1", ["c0", "c1", "c2"], top),
    }


def _serve(monkeypatch, client) -> None:
    """Points predict_ticket at a System One model service built on `client`."""
    app = create_app(SystemOneClassifier("multi_lang", client, SYSTEM_ONE_VOCAB))
    monkeypatch.setattr(tools, "_model_http", _ASGIAsyncClient(app))


def _state() -> dict:
    return {"problem_description": _MESSAGE, "session_id": "sess-system-one-model"}


async def test_predict_ticket_is_answered_by_the_system_one_service(monkeypatch):
    violations: list[str] = []
    client = FakeSystemOneClient(_answers(0.9), model="served-1.0")
    _serve(monkeypatch, client)

    response = await predict_ticket.ainvoke({"user_message": _MESSAGE})

    with checked(violations, "identity"):
        identity = (response.corpus, response.arch, response.model_family)
        if identity != ("multi_lang", ARCH, "served-1.0"):
            violations.append(
                f"identity: the response must say which kind of model answered, got {identity!r}"
            )

    with checked(violations, "predictions"):
        queue = response.predictions["queue"]
        if set(response.predictions) != {"type", "priority", "queue"}:
            violations.append(
                f"predictions: every head must be predicted, got {sorted(response.predictions)!r}"
            )
        if queue.label != SYSTEM_ONE_VOCAB["label_encoded"][1]:
            violations.append(
                f"predictions: the queue must be decoded to its label, got {queue.label!r}"
            )
        if queue.probs is None or len(queue.probs) != len(SYSTEM_ONE_VOCAB["label_encoded"]):
            violations.append(
                "predictions: predict_ticket asks for the full distribution, which the "
                f"uncertainty gate needs, got {queue.probs!r}"
            )

    with checked(violations, "text_reaches_the_model"):
        if client.calls[0]["state"] != {"ticket": _MESSAGE}:
            violations.append(
                f"text_reaches_the_model: the problem description must be what is classified, "
                f"got {client.calls[0]['state']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def predict_ticket failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_confidence_gates_act_on_system_one_probabilities(monkeypatch):
    violations: list[str] = []

    with checked(violations, "confident"):
        # _CONFIDENT is checked against every head's cost-rule gate before it is used.
        if _CONFIDENT < max(confidence_threshold(head) for head in ("type", "priority", "queue")):
            violations.append("confident: _CONFIDENT must clear every per-head threshold")
        _serve(monkeypatch, FakeSystemOneClient(_answers(_CONFIDENT), model="served-1.0"))
        result = await classification_node(_state())
        if result["low_confidence_heads"]:
            violations.append(
                f"confident: probabilities above every threshold must pass the gate, "
                f"got {result['low_confidence_heads']!r}"
            )
        if (result["model_arch"], result["model_family"]) != (ARCH, "served-1.0"):
            violations.append(
                "confident: the state must record which model answered, got "
                f"{(result['model_arch'], result['model_family'])!r}"
            )
        if route_after_classification({**_state(), **result}) != "enrichment":
            violations.append("confident: a confident classification must proceed to enrichment")

    with checked(violations, "undecided"):
        # No scripted answer: FakeSystemOneClient spreads probability evenly, so a head is
        # open exactly where 1 / its number of labels is below its cost-rule gate.
        _serve(monkeypatch, FakeSystemOneClient())
        result = await classification_node(_state())
        want = {
            head for head, pred in result["predictions"].items()
            if pred.confidence is None or pred.confidence < confidence_threshold(head)
        }
        if not want or set(result["low_confidence_heads"]) != want:
            violations.append(
                f"undecided: an even distribution must fail the gate wherever it is below the gate "
                f"({sorted(want)}), got {result['low_confidence_heads']!r}"
            )
        if route_after_classification({**_state(), **result}) != "clarification":
            violations.append(
                "undecided: an undecided classification must go back to clarification"
            )
        if not result["agent_message"]:
            violations.append("undecided: a clarifying question must be asked")

    if violations:
        raise AssertionError(
            f"Validation def classification_node failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_provider_outage_escalates_like_any_classifier_outage(monkeypatch):
    violations: list[str] = []
    _serve(monkeypatch, FakeSystemOneClient(error=httpx.ConnectError("unreachable (test)")))

    result = await classification_node(_state())

    with checked(violations, "provider_outage_reach_graph_as"):
        if not (result[
                "classification_error"
            ]):
            violations.append("provider_outage_reach_graph_as: a provider outage must reach the graph as a classification error, not as a crash")
    with checked(violations, "failed_classification_has_no_predictions"):
        if not (result["predictions"] == {}):
            violations.append("failed_classification_has_no_predictions: a failed classification has no predictions")
    with checked(violations, "classifier_outage_hand_over_person"):
        if not (route_after_classification({**_state(), **result}) == "escalation"):
            violations.append("classifier_outage_hand_over_person: a classifier outage must hand over to a person rather than ask another question")

    if violations:
        raise AssertionError(
            f"Validation def provider_outage_escalates_like_any_classifier_outage failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
