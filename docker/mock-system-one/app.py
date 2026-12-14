"""
mock-system-one/app.py
───────────────────────
Stateless mock of the System One API, in the two request shapes
lib/system_one_client.py speaks:

POST /v1/systemone                              (TypeSafe's own API; Ollama >= 0.35)
  Request:  { "model": "...", "state": <string | object | array>,
              "questions": { "<id>": { "type": "noul" | "choice" | "score",
                                       "instructions": "...", "criteria": ... } } }
  Response: { "model": "...", "answers": { "<id>": { ... } },
              "usage": { "input_tokens": n, "output_tokens": n } }

POST /client/v4/accounts/{account_id}/ai/run    (Cloudflare Workers AI)
  Request:  { "model": "...", "input": { "state": ..., "questions": ... } }
  Response: { "result": <the response above>, "success": true,
              "errors": [], "messages": [] }

Strict on purpose: a request with an unknown field, an unknown question type,
or a count outside the documented limits is rejected with 422, the status the
real API uses for a body that fails validation. A request the mock accepts is
therefore one the real providers accept too.

Answers are deterministic and carry no intelligence: each probability is
derived from how many words of an option's description also occur in the
state. That is enough for the same request to return the same answer on every
run, and for an option that shares words with the state to outrank one that
does not: nothing more should be read into the numbers.

No database: unlike the other mocks here, nothing is stored between requests.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal, Optional, Union

from fastapi import FastAPI
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

app = FastAPI(title="Mock System One", version="1.0.0")

# Mirrors src/schema/system_one.py's limits. Duplicated, not imported: every
# mock under docker/ is a separate deployable with its own requirements.txt,
# not a package the gateway's code is importable from. Keep the two in step.
MAX_QUESTIONS = 64
MIN_CHOICE_OPTIONS = 2
MAX_CHOICE_OPTIONS = 255
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 10

# An alias is answered under a fixed version name, the way the real providers
# report the version that served a request. Any other model name is echoed.
_RESOLVED_MODEL = {"typesafe/jev": "jev-mock-1.0.0", "jev-latest": "jev-mock-1.0.0"}

# Keeps every option's weight above zero, so an option sharing no word with
# the state still receives a small, non-zero probability.
_WEIGHT_FLOOR = 0.05
_NOUL_FLOOR, _NOUL_CEILING = 0.02, 0.98

_WORD = re.compile(r"[a-z0-9]+")


# ── Request models ────────────────────────────────────────────────────────────


class _Strict(BaseModel):
    """Base of the request models: an unknown field is rejected (extra="forbid"), so the mock
    answers
    422 where the real API does."""
    model_config = ConfigDict(extra="forbid")


class NoulCriteria(_Strict):
    """What "true" and "false" mean for one noul question (src/schema/system_one.py::NoulCriteria).
    """
    true: str
    false: str


class NoulQuestion(_Strict):
    """A yes/no ("noul") question: non-empty instructions and optional criteria."""
    type: Literal["noul"]
    instructions: str = Field(..., min_length=1)
    criteria: Optional[NoulCriteria] = None


class ChoiceQuestion(_Strict):
    """A one-of-N question: `criteria` maps each option key to its description (a sentence, or an
    object of named fields), MIN_CHOICE_OPTIONS to MAX_CHOICE_OPTIONS options."""
    type: Literal["choice"]
    instructions: str = Field(..., min_length=1)
    # A sentence per option, or an object of named fields (what / not_for /
    # examples, or any others) - src/schema/system_one.py's OptionDescription.
    criteria: dict[str, Union[str, dict[str, Any]]]

    @field_validator("criteria")
    @classmethod
    def _option_count(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not MIN_CHOICE_OPTIONS <= len(value) <= MAX_CHOICE_OPTIONS:
            raise ValueError(f"choice takes {MIN_CHOICE_OPTIONS}-{MAX_CHOICE_OPTIONS} options")
        return value


class ScoreQuestion(_Strict):
    """An ordered-rubric question: `criteria` holds one description per level (level i is
    criteria[i]), MIN_SCORE_LEVELS to MAX_SCORE_LEVELS levels."""
    type: Literal["score"]
    instructions: str = Field(..., min_length=1)
    criteria: list[str]

    @field_validator("criteria")
    @classmethod
    def _level_count(cls, value: list[str]) -> list[str]:
        if not MIN_SCORE_LEVELS <= len(value) <= MAX_SCORE_LEVELS:
            raise ValueError(f"score takes {MIN_SCORE_LEVELS}-{MAX_SCORE_LEVELS} levels")
        return value


Question = Annotated[
    Union[NoulQuestion, ChoiceQuestion, ScoreQuestion], Field(discriminator="type")
]


def _question_count(value: dict[str, Any]) -> dict[str, Any]:
    if not 1 <= len(value) <= MAX_QUESTIONS:
        raise ValueError(f"a request takes 1-{MAX_QUESTIONS} questions")
    return value


Questions = Annotated[dict[str, Question], AfterValidator(_question_count)]


class SystemOneRequest(_Strict):
    """Body of POST /v1/systemone: a non-empty `model`, the `state` (any JSON value) and 1 to
    MAX_QUESTIONS questions keyed by question id."""
    model: str = Field(..., min_length=1)
    state: Any
    questions: Questions


class CloudflareInput(_Strict):
    """The `input` object of a Cloudflare request: state and questions as in SystemOneRequest."""
    state: Any
    questions: Questions


class CloudflareRequest(_Strict):
    """Body of POST /client/v4/accounts/{account_id}/ai/run: a non-empty `model` and the `input`."""
    model: str = Field(..., min_length=1)
    input: CloudflareInput


# ── Deterministic answers ─────────────────────────────────────────────────────


def _words(value: Any) -> set[str]:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return set(_WORD.findall(text.lower()))


def _overlap(state_words: set[str], text: str) -> float:
    """Share of `text`'s distinct words that also occur in the state, 0-1."""
    words = _words(text)
    return len(words & state_words) / len(words) if words else 0.0


def _normalise(weights: list[float]) -> list[float]:
    total = sum(weights)
    return [weight / total for weight in weights]


def _answer_noul(question: NoulQuestion, state_words: set[str]) -> dict:
    if question.criteria is not None:
        lean = _overlap(state_words, question.criteria.true) - _overlap(
            state_words, question.criteria.false
        )
        probability = 0.5 + 0.5 * lean
    else:
        probability = _overlap(state_words, question.instructions)
    return {"type": "noul", "noul": round(min(_NOUL_CEILING, max(_NOUL_FLOOR, probability)), 4)}


def _description_text(description: Any) -> str:
    """An option's description as text: itself, or its JSON when it is an object."""
    if isinstance(description, str):
        return description
    return json.dumps(description, ensure_ascii=False)


def _answer_choice(question: ChoiceQuestion, state_words: set[str]) -> dict:
    options = list(question.criteria)
    probabilities = _normalise(
        [
            _WEIGHT_FLOOR
            + _overlap(state_words, f"{option} {_description_text(question.criteria[option])}")
            for option in options
        ]
    )
    top = max(range(len(options)), key=lambda index: probabilities[index])
    even_share = 1 / len(options)
    return {
        "type": "choice",
        "choice": options[top],
        "probabilities": {
            option: round(probability, 4) for option, probability in zip(options, probabilities)
        },
        # Top probability relative to an even split, as the API documents it.
        "confidence": round((probabilities[top] - even_share) / (1 - even_share), 4),
    }


def _answer_score(question: ScoreQuestion, state_words: set[str]) -> dict:
    levels = len(question.criteria)
    probabilities = _normalise(
        [_WEIGHT_FLOOR + _overlap(state_words, description) for description in question.criteria]
    )
    top = max(range(levels), key=lambda index: probabilities[index])
    spread = sum(probability * abs(index - top) for index, probability in enumerate(probabilities))
    even_spread = sum(abs(index - (levels - 1) / 2) for index in range(levels)) / levels
    return {
        "type": "score",
        "score": round(
            sum(index * probability for index, probability in enumerate(probabilities)), 4
        ),
        "legend": {str(index): description for index, description in enumerate(question.criteria)},
        "probabilities": {
            str(index): round(probability, 4) for index, probability in enumerate(probabilities)
        },
        # Probability-weighted distance from the top level, relative to the
        # distance an even spread has from the middle, as the API documents it.
        "confidence": round(max(0.0, 1 - spread / even_spread), 4),
    }


def _evaluate(model: str, state: Any, questions: dict[str, Any]) -> dict:
    state_words = _words(state)
    answers: dict[str, dict] = {}
    for key, question in questions.items():
        if isinstance(question, NoulQuestion):
            answers[key] = _answer_noul(question, state_words)
        elif isinstance(question, ChoiceQuestion):
            answers[key] = _answer_choice(question, state_words)
        else:
            answers[key] = _answer_score(question, state_words)
    request_text = json.dumps(
        {"state": state, "questions": {k: q.model_dump() for k, q in questions.items()}},
        ensure_ascii=False,
    )
    return {
        "model": _RESOLVED_MODEL.get(model, model),
        "answers": answers,
        "usage": {"input_tokens": len(request_text.split()), "output_tokens": len(answers)},
    }


# ── Routes ────────────────────────────────────────────────────────────────────


@app.post("/v1/systemone")
async def system_one(request: SystemOneRequest) -> dict:
    """TypeSafe's own route: the deterministic answers for `request` (_evaluate). A body outside the
    request models' limits is rejected with 422 before this runs."""
    return _evaluate(request.model, request.state, request.questions)


@app.post("/client/v4/accounts/{account_id}/ai/run")
async def cloudflare_run(account_id: str, request: CloudflareRequest) -> dict:
    """Cloudflare Workers AI route: the same answers as POST /v1/systemone for `request.input`,
    wrapped in Cloudflare's {"result", "success", "errors", "messages"} envelope. `account_id` is
    not checked."""
    return {
        "result": _evaluate(request.model, request.input.state, request.input.questions),
        "success": True,
        "errors": [],
        "messages": [],
    }


@app.get("/health")
async def health() -> dict:
    """Liveness probe: {"status": "ok"}."""
    return {"status": "ok"}
