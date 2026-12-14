"""
tests/src/schema/test_system_one.py
──────────────────────────────────────
src/schema/system_one.py: the limits each question type enforces, the wire
shape questions_to_wire produces, and the response/event round trip.
Every limit is read from the module's own constants, so a change to one is
tested against the new value rather than against a number restated here.
"""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from src.schema.system_one import (
    MAX_CHOICE_OPTIONS,
    MAX_QUESTIONS,
    MAX_SCORE_LEVELS,
    MIN_CHOICE_OPTIONS,
    MIN_SCORE_LEVELS,
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulCriteria,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneEvent,
    SystemOneResponse,
    questions_to_wire,
)
from tests.conftest import checked


def _options(n: int) -> dict[str, str]:
    return {f"option_{i}": f"description {i}" for i in range(n)}


def _levels(n: int) -> list[str]:
    return [f"level {i}" for i in range(n)]


def test_choice_question_option_count_limits():
    violations: list[str] = []

    for count in (MIN_CHOICE_OPTIONS, MAX_CHOICE_OPTIONS):
        with checked(violations, f"accepts_{count}_options"):
            question = ChoiceQuestion(instructions="Which one?", criteria=_options(count))
            if len(question.criteria) != count:
                violations.append(
                    f"accepts_{count}_options: every option must be kept, got {len(question.criteria)}"
                )

    for count in (MIN_CHOICE_OPTIONS - 1, MAX_CHOICE_OPTIONS + 1):
        with checked(violations, f"rejects_{count}_options"):
            try:
                ChoiceQuestion(instructions="Which one?", criteria=_options(count))
            except ValidationError:
                pass
            else:
                violations.append(
                    f"rejects_{count}_options: a count outside "
                    f"{MIN_CHOICE_OPTIONS}-{MAX_CHOICE_OPTIONS} must be rejected, got no error"
                )

    if violations:
        raise AssertionError(
            f"Validation def ChoiceQuestion failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_choice_option_may_be_described_by_an_object():
    described = {
        "billing": {"name": "Billing", "examples": ["My invoice shows the wrong amount."]},
        "technical": "Bugs, outages and integrations",
    }

    question = ChoiceQuestion(instructions="Which team?", criteria=described)
    wire = questions_to_wire({"team": question})["team"]["criteria"]

    assert wire == described, (
        "an option described by an object must go on the wire as that object, next to one "
        f"described by a sentence, got {wire!r}"
    )


def test_score_question_level_count_limits():
    violations: list[str] = []

    for count in (MIN_SCORE_LEVELS, MAX_SCORE_LEVELS):
        with checked(violations, f"accepts_{count}_levels"):
            question = ScoreQuestion(instructions="How much?", criteria=_levels(count))
            if question.criteria != _levels(count):
                violations.append(
                    f"accepts_{count}_levels: level order must be preserved, got {question.criteria!r}"
                )

    for count in (MIN_SCORE_LEVELS - 1, MAX_SCORE_LEVELS + 1):
        with checked(violations, f"rejects_{count}_levels"):
            try:
                ScoreQuestion(instructions="How much?", criteria=_levels(count))
            except ValidationError:
                pass
            else:
                violations.append(
                    f"rejects_{count}_levels: a count outside "
                    f"{MIN_SCORE_LEVELS}-{MAX_SCORE_LEVELS} must be rejected, got no error"
                )

    if violations:
        raise AssertionError(
            f"Validation def ScoreQuestion failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_questions_to_wire_sends_only_type_instructions_criteria():
    violations: list[str] = []

    wire = questions_to_wire(
        {
            "plain": NoulQuestion(instructions="Is it urgent?"),
            "contrastive": NoulQuestion(
                instructions="Is it urgent?", criteria=NoulCriteria(true="yes", false="no")
            ),
            "team": ChoiceQuestion(instructions="Which team?", criteria=_options(3)),
            "anger": ScoreQuestion(instructions="How angry?", criteria=_levels(3)),
        }
    )

    with checked(violations, "noul_without_criteria"):
        if wire["plain"] != {"type": "noul", "instructions": "Is it urgent?"}:
            violations.append(
                "noul_without_criteria: an absent criteria must be omitted, not sent as null, "
                f"got {wire['plain']!r}"
            )

    with checked(violations, "noul_with_criteria"):
        if wire["contrastive"].get("criteria") != {"true": "yes", "false": "no"}:
            violations.append(
                "noul_with_criteria: criteria must be sent under the literal keys true/false, "
                f"got {wire['contrastive'].get('criteria')!r}"
            )

    with checked(violations, "no_extra_properties"):
        for key, question in wire.items():
            extra = set(question) - {"type", "instructions", "criteria"}
            if extra:
                violations.append(
                    f"no_extra_properties: question {key!r} must carry only "
                    f"type/instructions/criteria, got extra {sorted(extra)!r}"
                )

    with checked(violations, "types_preserved"):
        types = {key: question["type"] for key, question in wire.items()}
        expected = {"plain": "noul", "contrastive": "noul", "team": "choice", "anger": "score"}
        if types != expected:
            violations.append(f"types_preserved: each question keeps its own type, got {types!r}")

    if violations:
        raise AssertionError(
            f"Validation def questions_to_wire failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_questions_to_wire_question_count_limits():
    violations: list[str] = []

    def _questions(n: int) -> dict:
        return {f"q{i}": NoulQuestion(instructions="Is it?") for i in range(n)}

    with checked(violations, "accepts_maximum"):
        if len(questions_to_wire(_questions(MAX_QUESTIONS))) != MAX_QUESTIONS:
            violations.append("accepts_maximum: MAX_QUESTIONS questions must all be sent")

    for count in (0, MAX_QUESTIONS + 1):
        with checked(violations, f"rejects_{count}_questions"):
            try:
                questions_to_wire(_questions(count))
            except ValueError:
                pass
            else:
                violations.append(
                    f"rejects_{count}_questions: a request outside 1-{MAX_QUESTIONS} questions "
                    "must be rejected before it is sent, got no error"
                )

    if violations:
        raise AssertionError(
            f"Validation def questions_to_wire failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_response_parses_each_answer_type_by_its_type_field():
    violations: list[str] = []

    response = SystemOneResponse.model_validate(
        {
            "model": "nimble",
            "answers": {
                "team": {
                    "type": "choice",
                    "choice": "billing",
                    "probabilities": {"billing": 0.985, "technical": 0.012, "other": 0.003},
                    "confidence": 0.922,
                },
                "refund": {"type": "noul", "noul": 0.997},
                # Probabilities as strings, as one provider's published example shows them.
                "urgency": {
                    "type": "score",
                    "score": 0.815,
                    "legend": {"0": "Routine", "1": "Soon", "2": "Urgent"},
                    "probabilities": {"0": 0.378, "1": "0.429", "2": "0.193"},
                    "confidence": 0.046,
                },
            },
            "usage": {"input_tokens": 841, "output_tokens": 4},
        }
    )

    with checked(violations, "choice"):
        team = response.answers["team"]
        if not isinstance(team, ChoiceAnswer) or team.choice != "billing":
            violations.append(
                f"choice: must parse as a ChoiceAnswer carrying its choice, got {team!r}"
            )

    with checked(violations, "noul"):
        refund = response.answers["refund"]
        if not isinstance(refund, NoulAnswer) or refund.noul != 0.997:
            violations.append(
                f"noul: must parse as a NoulAnswer carrying its probability, got {refund!r}"
            )

    with checked(violations, "score_string_probabilities"):
        urgency = response.answers["urgency"]
        if not isinstance(urgency, ScoreAnswer) or urgency.probabilities.get("1") != 0.429:
            violations.append(
                "score_string_probabilities: a numeric string probability must be read as a "
                f"float, got {urgency!r}"
            )

    with checked(violations, "usage"):
        if response.usage is None or response.usage.input_tokens != 841:
            violations.append(f"usage: token counts must be carried over, got {response.usage!r}")

    if violations:
        raise AssertionError(
            f"Validation def SystemOneResponse failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_response_rejects_unknown_answer_type():
    with pytest.raises(ValidationError):
        SystemOneResponse.model_validate(
            {"model": "m", "answers": {"q": {"type": "essay", "text": "free text"}}}
        )


def test_event_round_trips_through_json():
    event = SystemOneEvent(
        timestamp=datetime(2026, 10, 7, tzinfo=timezone.utc),
        node="clarification",
        battery="intake",
        battery_version="v",
        provider="ollama",
        model_requested="tev1",
        duration_ms=12.5,
        session_id="sess-1",
        turn_count=2,
        model_resolved="tev1",
        answers={"refund": {"type": "noul", "noul": 0.9}},
        rule_outcome={"fields_complete": True},
    )

    restored = SystemOneEvent.model_validate_json(event.model_dump_json())

    assert (
        restored == event
    ), "a SystemOneEvent must survive the JSONL round trip agent/system_one_log.py relies on"
