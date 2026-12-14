"""
src/schema/system_one.py
──────────────────────
Wire and log contracts for the System One API: a request carries a `state`
plus a map of typed questions, and the model returns one typed, probabilistic
answer per question instead of generated text. Spoken natively by TypeSafe's
Jev (POST /v1/systemone) and by Ollama >= 0.35's local endpoint of the same
path for open-weight models (tev1, nimble); Cloudflare Workers AI wraps the
same body in its own request envelope. See lib/system_one_client.py for the
two wire adapters; each limit below names the provider documentation it comes from.

Three question types:

  noul    yes/no        -> probability that the statement is true
  choice  one of N      -> chosen option, probability per option, confidence
  score   ordered rubric -> probability-weighted level, probability per level

Kept as its own schema module, matching the one-schema-module-per-domain
convention (src/schema/kg.py, src/schema/feedback.py, src/schema/timing.py).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Mapping, Optional, Union

from pydantic import BaseModel, Field, field_validator

# Limits. Where the served models differ, the request-level limits take the
# tightest value, so a request that validates here is accepted by every
# provider lib/system_one_client.py can reach.
MAX_QUESTIONS = 64  # Ollama's /v1/systemone: 1-64 questions per request
MIN_CHOICE_OPTIONS = 2
MAX_CHOICE_OPTIONS = 255  # API maximum (TypeSafe; Ollama's endpoint docs)
# The widest choice the smallest served model was trained on (tev1: 2-24
# options, per its README; Ollama's model pages accept up to 26). Not enforced
# by ChoiceQuestion - Jev accepts up to MAX_CHOICE_OPTIONS - but every battery
# in agent/system_one.py stays within it so it runs on every model.
PORTABLE_CHOICE_OPTIONS = 24
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 10  # TypeSafe: 2-10 levels (Ollama accepts up to 26)

# The provider under which a generative LLM answers the same typed questions
# through lib/system_one_llm_adapter.py instead of a typed decision model
# (thesis Appendix D, the generative arm).
LLM_ADAPTER_PROVIDER = "llm_adapter"


# ── Questions ─────────────────────────────────────────────────────────────────


class NoulCriteria(BaseModel):
    """What "yes" and "no" mean for one NoulQuestion: optional, but a
    contrastive pair narrows a question the model would otherwise read
    literally."""

    true: str
    false: str


class NoulQuestion(BaseModel):
    """A yes/no question: `instructions` is the statement to judge against the request's
    state; the answer is a NoulAnswer (probability that it is true)."""

    type: Literal["noul"] = "noul"
    instructions: str = Field(..., min_length=1)
    criteria: Optional[NoulCriteria] = None


# What one option of a ChoiceQuestion means: a sentence, or an object of named
# fields when the option needs several kinds of guidance (the vendor's own
# examples use `what`, `not_for`, `examples`; the names are the caller's, and
# should be the same on every option of a question).
OptionDescription = Union[str, dict[str, Any]]


class ChoiceQuestion(BaseModel):
    """Pick one of N options: `criteria` maps each option key (the value the answer's
    `choice` will hold) to its description; 2-255 options (MIN/MAX_CHOICE_OPTIONS)."""

    type: Literal["choice"] = "choice"
    instructions: str = Field(..., min_length=1)
    criteria: dict[str, OptionDescription] = Field(
        ..., description="option key -> what the option means"
    )

    @field_validator("criteria")
    @classmethod
    def _option_count_within_limits(
        cls, value: dict[str, OptionDescription]
    ) -> dict[str, OptionDescription]:
        if not MIN_CHOICE_OPTIONS <= len(value) <= MAX_CHOICE_OPTIONS:
            raise ValueError(
                f"a choice question takes {MIN_CHOICE_OPTIONS}-{MAX_CHOICE_OPTIONS} options, "
                f"got {len(value)}"
            )
        return value


class ScoreQuestion(BaseModel):
    """Rate on an ordered rubric: `criteria` lists 2-10 level descriptions, lowest first;
    the answer's `score` is the probability-weighted level index."""

    type: Literal["score"] = "score"
    instructions: str = Field(..., min_length=1)
    criteria: list[str] = Field(..., description="level descriptions, lowest level first")

    @field_validator("criteria")
    @classmethod
    def _level_count_within_limits(cls, value: list[str]) -> list[str]:
        if not MIN_SCORE_LEVELS <= len(value) <= MAX_SCORE_LEVELS:
            raise ValueError(
                f"a score question takes {MIN_SCORE_LEVELS}-{MAX_SCORE_LEVELS} levels, "
                f"got {len(value)}"
            )
        return value


Question = Annotated[
    Union[NoulQuestion, ChoiceQuestion, ScoreQuestion], Field(discriminator="type")
]


def questions_to_wire(questions: Mapping[str, Question]) -> dict[str, dict[str, Any]]:
    """The `questions` object of a request body: each question as exactly
    {type, instructions, criteria} (criteria omitted for a NoulQuestion that
    has none). Nothing else may be sent: Cloudflare's input schema rejects
    any other property on a question."""
    if not 1 <= len(questions) <= MAX_QUESTIONS:
        raise ValueError(f"a request takes 1-{MAX_QUESTIONS} questions, got {len(questions)}")
    return {key: question.model_dump(exclude_none=True) for key, question in questions.items()}


# ── Answers ───────────────────────────────────────────────────────────────────


class NoulAnswer(BaseModel):
    """Answer to a NoulQuestion."""

    type: Literal["noul"]
    noul: float = Field(..., description="Probability that the statement is true, 0-1.")


class ChoiceAnswer(BaseModel):
    """Answer to a ChoiceQuestion: `choice` is the winning option key, `probabilities` maps
    option key -> probability (empty when the provider sent none), `confidence` the
    provider's own confidence in [0, 1] when given."""

    type: Literal["choice"]
    choice: str
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: Optional[float] = None


class ScoreAnswer(BaseModel):
    """Answer to a ScoreQuestion: `probabilities` maps level key -> probability and
    `legend` level key -> level description, both as the provider returns them."""

    type: Literal["score"]
    score: float = Field(..., description="Probability-weighted level index.")
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: Optional[float] = None
    legend: Optional[dict[str, str]] = None


Answer = Annotated[Union[NoulAnswer, ChoiceAnswer, ScoreAnswer], Field(discriminator="type")]


class SystemOneUsage(BaseModel):
    """Token counts the provider billed for one request. A response without usage carries
    `usage=None`; the zero defaults apply only when usage is present without counts."""

    input_tokens: int = 0
    output_tokens: int = 0


class SystemOneResponse(BaseModel):
    """The payload every provider returns once any envelope is removed.
    `model` is the served version (e.g. "jev-1.13.0" for a request that named
    an alias): recorded on every SystemOneEvent, since an alias cannot be
    pinned on every route."""

    model: str
    answers: dict[str, Answer]
    usage: Optional[SystemOneUsage] = None


# ── Log ───────────────────────────────────────────────────────────────────────


class SystemOneEvent(BaseModel):
    """One JSONL row per agent/system_one.py::system_one_evaluate call in
    observation mode: the model's answers next to what the node's existing
    rule decided on the same input (`rule_outcome`), so the two can be
    compared offline. `error` is set, and `answers` left empty, when the
    call failed."""

    timestamp: datetime
    node: str
    battery: str
    battery_version: str
    provider: str
    model_requested: str
    duration_ms: float
    session_id: Optional[str] = None
    turn_count: Optional[int] = None
    model_resolved: Optional[str] = None
    answers: dict[str, Answer] = Field(default_factory=dict)
    usage: Optional[SystemOneUsage] = None
    rule_outcome: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
