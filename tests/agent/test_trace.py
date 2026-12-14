"""agent/trace.py: the node path read from checkpoint history, and each head's status in the
closed-question workflow, as the demo trace panel shows them."""

from agent.state import confidence_threshold
from agent.trace import build_trace, head_status, node_path, trace_head
from src.config.app import cfg
from src.schema.app import HeadPrediction, LabelCandidate
from tests.conftest import checked


def test_node_path_keeps_run_nodes_in_order_and_names_the_pause():
    violations: list[str] = []
    history = [("__start__",), ("clarification",), ("classification",), ("enrichment",), ("self_help_review",)]
    cases = [
        ("paused_graph", history, (["clarification", "classification", "enrichment"], "self_help_review")),
        ("finished_turn", [("__start__",), ("clarification",), ()], (["clarification"], None)),
        ("no_history", [], ([], None)),
    ]
    for label, steps, want in cases:
        with checked(violations, label):
            got = node_path(steps)
            if got != want:
                violations.append(f"{label}: expected {want}, got {got}")

    if violations:
        raise AssertionError(f"Validation def node_path failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_head_status_follows_the_question_workflow():
    violations: list[str] = []
    values = {
        "confirmed_labels": {"type": "Incident"},
        "unconfirmed_heads": ["priority"],
        "pending_heads": ["queue"],
        "low_confidence_heads": ["queue", "priority", "l1"],
    }
    cases = [("type", "confirmed"), ("priority", "unconfirmed"), ("queue", "asked"), ("l1", "open"), ("l2", "accepted")]
    for head, want in cases:
        with checked(violations, f"{head}_{want}"):
            got = head_status(head, values)
            if got != want:
                violations.append(f"{head}_{want}: expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(f"Validation def head_status failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_trace_head_outside_a_conversation_applies_the_gate():
    violations: list[str] = []
    gate = confidence_threshold("type")
    below = HeadPrediction(label="a", class_id=0, confidence=gate - 0.05, probs=[gate - 0.05, 1 - (gate - 0.05)])
    sharp = HeadPrediction(
        label="a", class_id=0, confidence=0.97, probs=[0.97, 0.02, 0.01],
        candidates=[LabelCandidate(label=n, prob=p) for n, p in (("a", 0.97), ("b", 0.02), ("c", 0.01), ("d", 0.0))],
    )
    cases = [("below_the_gate_open", below, "open"), ("above_the_gate_accepted", sharp, "accepted")]
    for label, prediction, want in cases:
        with checked(violations, label):
            got = trace_head("type", prediction).status
            if got != want:
                violations.append(f"{label}: expected status {want!r}, got {got!r}")
    with checked(violations, "candidates_capped_at_three"):
        got = [c.label for c in trace_head("type", sharp).candidates]
        if got != ["a", "b", "c"]:
            violations.append(f"candidates_capped_at_three: expected the top three, got {got}")
    with checked(violations, "threshold_is_the_cost_rule_gate"):
        if trace_head("type", sharp).threshold != gate:
            violations.append(f"threshold_is_the_cost_rule_gate: expected the cost-rule gate {gate}")

    if violations:
        raise AssertionError(f"Validation def trace_head failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_trace_head_with_threshold_zero_is_accepted(monkeypatch):
    # A factor of 1 / question_cost or more gives threshold 0: the target is never asked.
    monkeypatch.setattr(cfg.agent, "question_cost_factors", {"type": 1 / cfg.agent.question_cost})
    low = HeadPrediction(label="a", class_id=0, confidence=0.1, probs=[0.1, 0.05])
    got = trace_head("type", low).status
    assert got == "accepted", f"a target at threshold 0 must be accepted whatever its confidence, got {got!r}"


def test_build_trace_names_no_entropy_or_margin_limit():
    # Chow's cost rule is the only gate: the trace carries the per-head cost-rule threshold and nothing else.
    trace = build_trace("s1", {}, [["classify"], []])
    extra = {"entropy_threshold", "margin_threshold"} & set(trace.model_dump())
    assert not extra, f"the trace must not carry entropy or margin limits, got {sorted(extra)}"
