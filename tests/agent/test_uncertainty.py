"""
tests/agent/test_uncertainty.py
───────────────────────────────────
Unit tests for agent/uncertainty.py's temperature scaling and for Chow's cost
rule (agent/state.py::confidence_threshold), the agent's only gate, plus its
integration into agent/nodes.py::classification_node's low_confidence_heads
computation. Fail-complete style (tests/conftest.py::checked) throughout, per
tests/README_TESTS.md.
"""

import math

import agent.nodes as nodes
from agent.nodes import classification_node
from agent.state import confidence_threshold
from agent.uncertainty import calibrate_probs, calibrated_response, head_temperature
from src.config.app import cfg
from src.schema.app import HeadPrediction, LabelCandidate, PredictResponse
from tests.agent._shared import _FakeTool
from tests.conftest import checked


def test_calibrate_probs():
    violations: list[str] = []
    probs = [0.7, 0.2, 0.1, 0.0]

    with checked(violations, "temperature_one_is_identity"):
        got = calibrate_probs(probs, 1.0)
        if any(abs(a - b) > 1e-12 for a, b in zip(got, probs)):
            violations.append(f"temperature_one_is_identity: T = 1 must return a normalised vector unchanged, got {got}")

    with checked(violations, "equals_softmax_of_log_p_over_t"):
        t = 1.7
        logits = [math.log(p) / t for p in probs if p > 0]
        z = sum(math.exp(v) for v in logits)
        want = [math.exp(v) / z for v in logits] + [0.0]
        got = calibrate_probs(probs, t)
        if any(abs(a - b) > 1e-12 for a, b in zip(got, want)):
            violations.append(f"equals_softmax_of_log_p_over_t: expected {want}, got {got}")

    with checked(violations, "argmax_kept_and_direction"):
        flat, sharp = calibrate_probs(probs, 2.0), calibrate_probs(probs, 0.5)
        if flat.index(max(flat)) != 0 or sharp.index(max(sharp)) != 0:
            violations.append(f"argmax_kept_and_direction: the argmax must not change, got {flat}, {sharp}")
        if not (flat[0] < probs[0] < sharp[0]):
            violations.append(f"argmax_kept_and_direction: T > 1 must lower and T < 1 raise the top probability, got {flat[0]}, {sharp[0]}")
        if flat[3] != 0.0:
            violations.append(f"argmax_kept_and_direction: a zero must stay zero, got {flat[3]}")

    if violations:
        raise AssertionError(
            f"Validation def calibrate_probs failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def _scored_response(backend: str | None = None) -> PredictResponse:
    probs = [0.6, 0.3, 0.1]
    head = HeadPrediction(
        label="a", class_id=0, confidence=probs[0], probs=probs,
        candidates=[LabelCandidate(label=n, prob=p) for n, p in zip("abc", probs)],
    )
    return PredictResponse(
        corpus="multi_lang", arch="shared", model_family="xlmr", backend=backend,
        predictions={"queue": head, "type": head}, detected_language="en",
    )


def test_calibrated_response(monkeypatch):
    violations: list[str] = []
    table = {"multi_lang/xlmr": {"queue": 1.5}, "*": {"queue": 0.8, "type": 2.0}}
    monkeypatch.setattr(cfg.agent, "calibration_temperatures", table)

    with checked(violations, "specific_entry_before_wildcard"):
        got = (head_temperature("multi_lang", "xlmr", "queue"), head_temperature("multi_lang", "xlmr", "type"),
               head_temperature("multi_lang", "mbert", "l1"))
        want = (table["multi_lang/xlmr"]["queue"], table["*"]["type"], 1.0)
        if got != want:
            violations.append(f"specific_entry_before_wildcard: expected {want}, got {got}")

    with checked(violations, "confidence_probs_candidates_scaled_together"):
        head = calibrated_response(_scored_response("xlmr")).predictions["queue"]
        want = calibrate_probs(_scored_response().predictions["queue"].probs, table["multi_lang/xlmr"]["queue"])
        if any(abs(a - b) > 1e-12 for a, b in zip(head.probs, want)):
            violations.append(f"confidence_probs_candidates_scaled_together: probs {head.probs} != {want}")
        if abs(head.confidence - max(want)) > 1e-12:
            violations.append(f"confidence_probs_candidates_scaled_together: confidence {head.confidence} != {max(want)}")
        if any(abs(c.prob - p) > 1e-12 for c, p in zip(head.candidates, want)):
            violations.append(f"confidence_probs_candidates_scaled_together: candidates {head.candidates} != {want}")

    with checked(violations, "model_family_without_backend"):
        head = calibrated_response(_scored_response(None)).predictions["queue"]
        want = calibrate_probs(_scored_response().predictions["queue"].probs, table["multi_lang/xlmr"]["queue"])
        if abs(head.confidence - max(want)) > 1e-12:
            violations.append("model_family_without_backend: a single-model service is looked up by its model family")

    with checked(violations, "no_temperature_leaves_the_head"):
        monkeypatch.setattr(cfg.agent, "calibration_temperatures", {})
        response = _scored_response("xlmr")
        if calibrated_response(response) != response:
            violations.append("no_temperature_leaves_the_head: a head without a temperature must keep its probabilities")

    if violations:
        raise AssertionError(
            f"Validation def calibrated_response failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_cost_rule_gate(monkeypatch):
    violations: list[str] = []
    cost, factor = 0.4, 0.5
    monkeypatch.setattr(cfg.agent, "question_cost", cost)
    monkeypatch.setattr(cfg.agent, "question_cost_factors", {"queue": factor})

    with checked(violations, "one_minus_c_times_factor"):
        got = (confidence_threshold("type"), confidence_threshold("queue"))
        want = (1 - cost, 1 - cost * factor)
        if any(abs(a - b) > 1e-12 for a, b in zip(got, want)):
            violations.append(f"one_minus_c_times_factor: expected {want}, got {got}")
    with checked(violations, "read_per_call"):
        # agent_kpi's --thresholds sweep changes cfg.agent between runs.
        monkeypatch.setattr(cfg.agent, "question_cost", cost / 2)
        if abs(confidence_threshold("type") - (1 - cost / 2)) > 1e-12:
            violations.append(f"read_per_call: a changed question_cost must apply on the next call, got {confidence_threshold('type')}")
        monkeypatch.setattr(cfg.agent, "question_cost", cost)
    with checked(violations, "floored_at_zero"):
        monkeypatch.setattr(cfg.agent, "question_cost_factors", {"type": 2 / cost})
        if confidence_threshold("type") != 0.0:
            violations.append(f"floored_at_zero: a factor above 1 / c must give 0, got {confidence_threshold('type')}")

    if violations:
        raise AssertionError(
            f"Validation def cost rule gate failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def _predict_response(**head_kwargs: dict) -> PredictResponse:
    predictions = {
        head: HeadPrediction(label=f"label_{head}", class_id=0, **kwargs)
        for head, kwargs in head_kwargs.items()
    }
    return PredictResponse(
        corpus="multi_lang", arch="shared", model_family="test", predictions=predictions,
        detected_language="en",
    )


async def test_classification_node_gates_on_the_top_probability_alone(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(cfg.agent, "question_cost", 0.5)
    monkeypatch.setattr(cfg.agent, "question_cost_factors", {})
    monkeypatch.setattr(cfg.agent, "calibration_temperatures", {})
    gate = confidence_threshold("type")

    with checked(violations, "flat_distribution_above_the_gate_is_accepted"):
        # A top probability above the gate with a near-tied runner-up: the cost rule reads the
        # top probability alone, so the shape of the rest of the vector does not open the head.
        top = gate + 0.05
        response = _predict_response(
            type={"confidence": top, "probs": [top, 1 - top]},
            queue={"confidence": gate - 0.05, "probs": [gate - 0.05, 1 - (gate - 0.05)]},
        )
        monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(lambda payload: response))
        result = await classification_node({"problem_description": "vpn broken", "session_id": "s1"})
        if "type" in result["low_confidence_heads"]:
            violations.append(f"flat_distribution_above_the_gate_is_accepted: 'type' must not be open, got {result['low_confidence_heads']}")
        if "queue" not in result["low_confidence_heads"]:
            violations.append(f"flat_distribution_above_the_gate_is_accepted: 'queue' below the gate must be open, got {result['low_confidence_heads']}")

    with checked(violations, "probs_none_gated_on_confidence"):
        response = _predict_response(
            type={"confidence": 0.95, "probs": None},
            queue={"confidence": 0.3, "probs": None},
        )
        monkeypatch.setattr(nodes, "predict_ticket", _FakeTool(lambda payload: response))
        result = await classification_node({"problem_description": "vpn broken", "session_id": "s2"})
        if "type" in result["low_confidence_heads"]:
            violations.append(f"probs_none_gated_on_confidence: high-confidence 'type' with no probs must not be open, got {result['low_confidence_heads']}")
        if "queue" not in result["low_confidence_heads"]:
            violations.append(f"probs_none_gated_on_confidence: low-confidence 'queue' must be open, got {result['low_confidence_heads']}")

    if violations:
        raise AssertionError(
            f"Validation def classification_node (cost rule) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
