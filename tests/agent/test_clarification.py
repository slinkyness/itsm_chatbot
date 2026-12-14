"""tests/agent/test_clarification.py
───────────────────────────────────
Pure-function tests for the Tier-1 templated clarifying-question mechanism
(agent/prompts.py::CLARIFICATION_TEMPLATES/next_clarifying_question) and its
wiring into clarification_node's `agent_message` field. Plus coverage for the Tier-2
LLM-backed clarification strategy:
success path and fallback-on-failure.

No I/O boundary for the Tier-1 tests (pure string/dict selection),
tests/agent/conftest.py's _no_real_llm_calls_by_default autouse fixture pins
CLARIFICATION_STRATEGY/DISTILLATION_STRATEGY/cfg.llm.provider back to their
deterministic, zero-network defaults for every test in this suite; the
Tier-2 tests below explicitly re-monkeypatch within their own body to
exercise the LLM path.

Also covers: delta summarising (raw append vs LLM).
"""

from datetime import datetime, timezone
from typing import get_args

import pytest

import agent.nodes as nodes
import agent.settings as settings
from agent.description import (
    _llm_summarize_delta,
    _raw_append_delta,
    distill_short_description,
    extract_and_summarize,
)
from agent.nodes import clarification_node
from agent.prompts import CLARIFICATION_TEMPLATES, GENERIC_CLARIFICATION
from agent.questions import _llm_clarifying_question, next_clarifying_question
from agent.settings import MIN_DESCRIPTION_CHARS, ClarificationStrategy
from lib.llm_client import FakeLLMClient
from src.schema.app import ConversationTurn, CreateIncidentRequest
from tests.agent._shared import FailIfCalledLLM, RaisingLLMClient
from tests.conftest import checked


# ── questions and templates ───────────────────────────────────────────────────────────────────


def _turn(message: str) -> ConversationTurn:
    return ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message
    )


def test_next_clarifying_question_missing_mandatory_field_first():
    state = {"incident_request": None, "low_confidence_heads": ["priority"]}
    question = next_clarifying_question(state)
    assert question == CLARIFICATION_TEMPLATES["short_description"], (
        "a missing mandatory field (short_description) must take priority over "
        "a low-confidence classification head — nothing to classify yet if the "
        "description itself is empty"
    )


def test_next_clarifying_question_low_confidence_head_sorted():
    incident = CreateIncidentRequest(
        partner_id="SystemX",
        channel="vendor",
        description="a real description of the issue",
        short_description="a real description of the issue",
    )
    state = {"incident_request": incident, "low_confidence_heads": ["queue", "l1"]}
    question = next_clarifying_question(state)
    assert question == CLARIFICATION_TEMPLATES["l1"], (
        "low_confidence_heads must be checked in sorted order for a deterministic "
        "choice — 'l1' sorts before 'queue' alphabetically"
    )


def test_next_clarifying_question_unknown_head_falls_back_generic():
    incident = CreateIncidentRequest(
        partner_id="SystemX",
        channel="vendor",
        description="a real description of the issue",
        short_description="a real description of the issue",
    )
    state = {"incident_request": incident, "low_confidence_heads": ["unknown_head"]}
    assert next_clarifying_question(state) == GENERIC_CLARIFICATION, (
        "a low-confidence head with no matching template must fall back to the "
        "generic clarification, not raise a KeyError"
    )


def test_next_clarifying_question_all_resolved_returns_generic():
    incident = CreateIncidentRequest(
        partner_id="SystemX",
        channel="vendor",
        description="a real description of the issue",
        short_description="a real description of the issue",
    )
    state = {"incident_request": incident, "low_confidence_heads": []}
    assert next_clarifying_question(state) == GENERIC_CLARIFICATION, (
        "with no missing fields and no low-confidence heads, the selector must "
        "still return a safe generic string rather than crash (defensive case — "
        "shouldn't normally be called when nothing's wrong)"
    )


async def test_clarification_node_sets_agent_message_when_incomplete():
    violations: list[str] = []
    state = {
        "chat_log": [_turn("vpn")],
        "problem_description": "",
        "turn_count": 0,
    }
    result = await clarification_node(state)
    with checked(violations, "message_shorter_than_min_description"):
        if not (result["fields_complete"] is False):
            violations.append("message_shorter_than_min_description: a message shorter than MIN_DESCRIPTION_CHARS must not satisfy "
                "fields_complete")
    with checked(violations, "incident_request_still_none_mandatory"):
        if not (result["agent_message"] == CLARIFICATION_TEMPLATES["short_description"]):
            violations.append("incident_request_still_none_mandatory: incident_request is still None (mandatory field missing), so the "
                "short_description template must be surfaced")

    if violations:
        raise AssertionError(
            f"Validation def clarification_node_sets_agent_message_when_incomplete failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_clarification_node_suppresses_agent_message_when_complete_and_confident():
    violations: list[str] = []
    long_message = "My VPN client fails to connect after the latest Windows update."
    with checked(violations, "test_message_exceed_threshold"):
        if not (len(long_message) >= MIN_DESCRIPTION_CHARS):
            violations.append("test_message_exceed_threshold: test message must exceed the threshold")
    state = {
        "chat_log": [_turn(long_message)],
        "problem_description": "",
        "turn_count": 0,
    }
    result = await clarification_node(state)
    with checked(violations, "long_enough_description_satisfy_fields"):
        if not (result["fields_complete"] is True):
            violations.append("long_enough_description_satisfy_fields: a long-enough description must satisfy fields_complete")
    with checked(violations, "before_classification_has_ever_run_no"):
        if not (result["agent_message"] is None):
            violations.append("before_classification_has_ever_run_no: before classification has ever run (no low_confidence_heads key yet), a "
                "complete description must suppress agent_message rather than surface a "
                "stale/irrelevant question")

    if violations:
        raise AssertionError(
            f"Validation def clarification_node_suppresses_agent_message_when_complete_and_confident failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_clarification_node_leaves_target_questions_to_classification():
    violations: list[str] = []
    long_message = "My VPN client fails to connect after the latest Windows update."
    state = {
        "chat_log": [_turn(long_message)],
        "problem_description": "",
        "turn_count": 1,
        "low_confidence_heads": ["type"],
    }
    result = await clarification_node(state)
    with checked(violations, "description_long_enough_this_turn"):
        if not (result["fields_complete"] is True):
            violations.append("description_long_enough_this_turn: description is long enough this turn")
    with checked(violations, "target_classifier_unsure_asked_about_by"):
        if not (result["agent_message"] is None):
            violations.append("target_classifier_unsure_asked_about_by: a target the classifier is unsure of is asked about by classification_node, which "
                "knows this turn's result and asks about every open target at once — "
                "clarification_node only asks for a missing description")

    if violations:
        raise AssertionError(
            f"Validation def clarification_node_leaves_target_questions_to_classification failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_fields_complete_boundary_exactly_min_length():
    # 7 words, exactly MIN_DESCRIPTION_CHARS (20) characters -- satisfies
    # both the character AND word-count thresholds, isolating the character
    # boundary this test is about from the word-count gate covered separately
    # below (test_fields_complete_rejects_single_long_word_filler).
    violations: list[str] = []
    message = "ab ab ab ab ab ab ab"
    with checked(violations, "fixture_sit_exactly_on_character"):
        if not (len(message) == MIN_DESCRIPTION_CHARS):
            violations.append(f"fixture_sit_exactly_on_character: the fixture must sit exactly on the character threshold, got {len(message)} chars")
    state = {"chat_log": [_turn(message)], "problem_description": "", "turn_count": 0}
    result = await clarification_node(state)
    with checked(violations, "description_exactly_min_description"):
        if not (result["fields_complete"] is True):
            violations.append("description_exactly_min_description: a description of exactly MIN_DESCRIPTION_CHARS characters (with enough "
                "words) must satisfy the threshold (>=, not >)")

    if violations:
        raise AssertionError(
            f"Validation def fields_complete_boundary_exactly_min_length failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_fields_complete_boundary_one_under_min_length():
    message = "x" * (MIN_DESCRIPTION_CHARS - 1)
    state = {"chat_log": [_turn(message)], "problem_description": "", "turn_count": 0}
    result = await clarification_node(state)
    assert result["fields_complete"] is False, (
        "a description one character short of MIN_DESCRIPTION_CHARS must not "
        "satisfy the threshold"
    )


async def test_fields_complete_rejects_single_long_word_filler():
    """A long single 'word' (repeated-character filler, a pasted token) used
    to satisfy fields_complete on character count alone with nothing a human
    would call a description behind it -- agent-graph audit finding. The
    word-count gate (_MIN_DESCRIPTION_WORDS) must reject it even though it
    clears MIN_DESCRIPTION_CHARS."""
    message = "a" * (MIN_DESCRIPTION_CHARS + 10)
    state = {"chat_log": [_turn(message)], "problem_description": "", "turn_count": 0}
    result = await clarification_node(state)
    assert result["fields_complete"] is False, (
        "a single long word must not satisfy fields_complete off character count alone"
    )


def test_next_clarifying_question_control_characters_in_description():
    incident = CreateIncidentRequest(
        partner_id="SystemX",
        channel="vendor",
        description="normal description here",
        short_description="normal description here",
    )
    state = {
        "incident_request": incident,
        "low_confidence_heads": ["priority"],
        "problem_description": "control\x00chars\x01here",
    }
    question = next_clarifying_question(state)
    assert question == CLARIFICATION_TEMPLATES["priority"], (
        "the selector never inspects problem_description's content directly, so "
        "control characters elsewhere in state must not affect template "
        "selection or crash the lookup"
    )


def test_clarification_strategy_names_both_strategies():
    assert set(get_args(ClarificationStrategy)) == {"templated", "llm_question"}, (
        "agent/questions.py::clarifying_question dispatches on exactly these two "
        "ClarificationStrategy values; a new one needs its own branch there"
    )


# ── Tier 2: llm_question strategy ───────────────────────────────────────────


async def test_llm_generate_clarifying_question_rephrases_the_templated_target(monkeypatch):
    violations: list[str] = []
    fake = FakeLLMClient("Is the VPN issue blocking you right now?")
    monkeypatch.setattr(settings, "llm_client", fake)

    state = {"incident_request": None, "low_confidence_heads": [], "problem_description": "vpn is down"}
    question = await _llm_clarifying_question(state)

    with checked(violations, "llm_rephrasing_returned_as_question"):
        if not (question == "Is the VPN issue blocking you right now?"):
            violations.append(f"llm_rephrasing_returned_as_question: the LLM's rephrasing must be returned as the question, got {question!r}")
    with checked(violations, "exactly_one_llm_call"):
        if not (len(fake.calls) == 1):
            violations.append(f"exactly_one_llm_call: exactly one LLM call is expected, got {len(fake.calls)}")
    # the templated target (short_description, since incident_request is None)
    # must be handed to the LLM as the thing to rephrase, not lost.
    with checked(violations, "templated_target_handed_llm_rephrase"):
        if not (CLARIFICATION_TEMPLATES["short_description"] in fake.calls[0]["user"]):
            violations.append(f"templated_target_handed_llm_rephrase: the templated target must be handed to the LLM to rephrase, got {fake.calls[0]['user']!r}")

    if violations:
        raise AssertionError(
            f"Validation def llm_generate_clarifying_question_rephrases_the_templated_target failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_llm_generate_clarifying_question_truncates_long_response(monkeypatch):
    fake = FakeLLMClient("x" * 300)
    monkeypatch.setattr(settings, "llm_client", fake)

    question = await _llm_clarifying_question({"incident_request": None, "low_confidence_heads": []})
    assert len(question) == 200, "a response over 200 chars must be truncated, not rejected outright"


async def test_llm_generate_clarifying_question_falls_back_on_failure(monkeypatch):
    monkeypatch.setattr(settings, "llm_client", RaisingLLMClient(TimeoutError("provider unreachable")))

    state = {"incident_request": None, "low_confidence_heads": []}
    question = await _llm_clarifying_question(state)

    assert question == CLARIFICATION_TEMPLATES["short_description"], (
        "an LLM failure must fall back to the deterministic template, not raise "
        "or return an empty question"
    )


async def test_llm_generate_clarifying_question_falls_back_on_empty_response(monkeypatch):
    fake = FakeLLMClient("")
    monkeypatch.setattr(settings, "llm_client", fake)

    state = {"incident_request": None, "low_confidence_heads": []}
    question = await _llm_clarifying_question(state)

    assert question == CLARIFICATION_TEMPLATES["short_description"], (
        f"an empty LLM response must fall back to the template, got {question!r}"
    )


async def test_clarification_node_uses_llm_strategy_when_configured(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(settings, "CLARIFICATION_STRATEGY", "llm_question")
    fake = FakeLLMClient("Could you tell me more about the VPN problem?")
    monkeypatch.setattr(settings, "llm_client", fake)

    state = {"chat_log": [_turn("vpn")], "problem_description": "", "turn_count": 0}
    result = await clarification_node(state)

    with checked(violations, "with_llm_question_strategy_llm_question"):
        if not (result["agent_message"] == "Could you tell me more about the VPN problem?"):
            violations.append(f"with_llm_question_strategy_llm_question: with the llm_question strategy the LLM's question must be asked, got {result['agent_message']!r}")
    with checked(violations, "exactly_one_llm_call"):
        if not (len(fake.calls) == 1):
            violations.append(f"exactly_one_llm_call: exactly one LLM call is expected, got {len(fake.calls)}")

    if violations:
        raise AssertionError(
            f"Validation def clarification_node_uses_llm_strategy_when_configured failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── short_description distillation (item 2) ─────────────────────────────────


async def test_distill_short_description_uses_llm_when_configured(monkeypatch):
    monkeypatch.setattr(nodes.cfg.llm, "provider", "local")
    fake = FakeLLMClient("VPN client crashes on connect")
    monkeypatch.setattr(settings, "llm_client", fake)

    title = await distill_short_description("my vpn client keeps crashing when I try to connect")

    assert title == "VPN client crashes on connect", (
        f"with a provider configured the LLM's title must be used, got {title!r}"
    )


async def test_distill_short_description_falls_back_to_truncation_on_failure(monkeypatch):
    monkeypatch.setattr(nodes.cfg.llm, "provider", "local")

    monkeypatch.setattr(settings, "llm_client", RaisingLLMClient(TimeoutError("provider unreachable")))

    description = "x" * 200
    title = await distill_short_description(description)

    assert title == description[:160], (
        f"without a usable LLM the title must fall back to the first 160 characters, got {title!r}"
    )


async def test_distill_short_description_skips_llm_when_no_provider_configured(monkeypatch):
    monkeypatch.setattr(nodes.cfg.llm, "provider", "")

    monkeypatch.setattr(settings, "llm_client", FailIfCalledLLM())

    description = "x" * 200
    title = await distill_short_description(description)

    assert title == description[:160], (
        f"without a usable LLM the title must fall back to the first 160 characters, got {title!r}"
    )


# ── delta summarising (raw append vs LLM) ─────────────────────────────────────────────────────
#
# tests/agent/test_clarification.py
# ───────────────────────────────────
# Coverage for the "llm_summarize" DistillationStrategy
# (agent/description.py::_llm_summarize_delta) - success path (delta extraction
# using the existing summary as context, not a full-summary replacement) and
# fallback-on-failure.


async def test_llm_summarize_delta_returns_extracted_delta(monkeypatch):
    violations: list[str] = []
    # Only the customer's own words: the guard (agent/answers.py::only_stated) lets it through.
    fake = FakeLLMClient("VPN client keeps crashing when I try to connect.")
    monkeypatch.setattr(settings, "llm_client", fake)

    delta = await _llm_summarize_delta("Hi, my vpn client keeps crashing when I try to connect. Thanks!", "")

    with checked(violations, "delta_llm_completion_text_verbatim"):
        if not (delta == "VPN client keeps crashing when I try to connect."):
            violations.append(f"delta_llm_completion_text_verbatim: delta must be the LLM's completion text verbatim, got {delta!r}")
    with checked(violations, "call_llm_exactly_once"):
        if not (len(fake.calls) == 1):
            violations.append(f"call_llm_exactly_once: must call the LLM exactly once, got {len(fake.calls)} call(s)")

    if violations:
        raise AssertionError(
            f"Validation def llm_summarize_delta_returns_extracted_delta failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_llm_summarize_delta_passes_existing_summary_as_context(monkeypatch):
    fake = FakeLLMClient("Also affects the mobile app.")
    monkeypatch.setattr(settings, "llm_client", fake)

    await _llm_summarize_delta("it also happens on my phone", "VPN client crashes on connect.")

    assert "VPN client crashes on connect." in fake.calls[0]["user"], (
        "the existing summary must be passed as context so the LLM doesn't "
        "redundantly restate it in the delta"
    )


@pytest.mark.parametrize(
    ("message", "model_text", "case"),
    [
        ("Je ne sais pas", "I don't know", "a translation of the message"),
        ("my vpn keeps dropping", "VPN drops since the Windows update", "a detail the customer did not state"),
    ],
)
async def test_llm_summarize_delta_with_an_unsaid_word_falls_back_to_the_message(monkeypatch, message, model_text, case):
    monkeypatch.setattr(settings, "llm_client", FakeLLMClient(model_text))

    delta = await _llm_summarize_delta(message, "existing summary")

    assert delta == _raw_append_delta(message, "existing summary"), (
        f"{case}: a condensation with a word the message does not contain must give way to the message itself, "
        f"got {delta!r}"
    )


async def test_llm_summarize_delta_falls_back_on_failure(monkeypatch):
    monkeypatch.setattr(settings, "llm_client", RaisingLLMClient(ConnectionError("provider unreachable")))

    delta = await _llm_summarize_delta("my vpn is broken", "existing summary")

    assert delta == _raw_append_delta("my vpn is broken", "existing summary"), (
        "an LLM failure must fall back to raw_append, not raise or drop the turn's text"
    )


async def test_extract_and_summarize_dispatches_to_configured_strategy(monkeypatch):
    monkeypatch.setattr(settings, "DISTILLATION_STRATEGY", "llm_summarize")
    fake = FakeLLMClient("extracted delta")
    monkeypatch.setattr(settings, "llm_client", fake)

    result = await extract_and_summarize("hello, new message with the extracted delta", "existing")

    assert result == "extracted delta", (
        f"llm_summarize strategy must dispatch to the LLM-summarized delta, got {result!r}"
    )


async def test_extract_and_summarize_raw_append_needs_no_llm_call(monkeypatch):
    monkeypatch.setattr(settings, "DISTILLATION_STRATEGY", "raw_append")

    monkeypatch.setattr(settings, "llm_client", FailIfCalledLLM("raw_append must never call the LLM client"))

    result = await extract_and_summarize("new message", "existing")

    assert result == "new message", (
        f"raw_append strategy must return the new message unmodified, got {result!r}"
    )
