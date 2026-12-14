"""
tests/docker/test_mock_system_one.py
───────────────────────────────────────
docker/mock-system-one/app.py, exercised in-process over ASGI: no socket,
and no Mongo (this mock stores nothing, unlike its siblings in this
directory, so none of these tests needs the docker-compose mongo service).

Covers both request shapes the mock serves, its strictness (a body the real
providers would reject must be rejected here), the determinism its docstring
promises, and a round trip through the real lib/system_one_client.py for
each provider: the check that client and mock agree on the wire format.
"""

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

import src.schema.system_one as schema
from lib.system_one_client import SystemOneClient
from src.schema.app_config import SystemOneConfig
from src.schema.system_one import ChoiceAnswer, ChoiceQuestion, NoulQuestion, ScoreQuestion
from tests.conftest import checked
from tests.docker.conftest import SyncASGIClient

_MOCK_APP_PATH = Path(__file__).resolve().parents[2] / "docker" / "mock-system-one" / "app.py"
_MODULE_NAME = "_mock_system_one_app_under_test"

_STATE = {"ticket": "I was charged twice. Please refund the extra payment."}
_QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {
            "billing": "payment charged refund invoice",
            "technical": "bugs outages integrations",
            "other": "none of the above",
        },
    },
    "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this ticket?",
        "criteria": ["Routine", "Soon", "Urgent"],
    },
}


@pytest.fixture(scope="module")
def mock_module():
    """docker/mock-system-one is hyphenated and so not importable as a
    package: loaded under a synthetic module name, the same pattern
    tests/docker/conftest.py::reload_mock_app_module uses."""
    sys.modules.pop(_MODULE_NAME, None)
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _MOCK_APP_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(_MODULE_NAME, None)


@pytest.fixture
def http(mock_module) -> SyncASGIClient:
    return SyncASGIClient(mock_module.app)


def _body(**overrides) -> dict:
    body = {"model": "tev1", "state": _STATE, "questions": _QUESTIONS}
    body.update(overrides)
    return body


def test_limits_match_the_schema_module(mock_module):
    violations: list[str] = []

    for name in (
        "MAX_QUESTIONS",
        "MIN_CHOICE_OPTIONS",
        "MAX_CHOICE_OPTIONS",
        "MIN_SCORE_LEVELS",
        "MAX_SCORE_LEVELS",
    ):
        with checked(violations, name):
            if getattr(mock_module, name) != getattr(schema, name):
                violations.append(
                    f"{name}: the mock's limit must equal src/schema/system_one.py's, "
                    f"got {getattr(mock_module, name)!r} against {getattr(schema, name)!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def mock-system-one limits failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_native_route_answers_every_question_by_type(http):
    violations: list[str] = []

    response = http.post("/v1/systemone", json=_body())
    body = response.json()

    with checked(violations, "status"):
        if response.status_code != 200:
            violations.append(
                f"status: a valid request must return 200, got {response.status_code}"
            )

    with checked(violations, "payload_shape"):
        if set(body) != {"model", "answers", "usage"}:
            violations.append(
                f"payload_shape: must be exactly model/answers/usage, got {sorted(body)!r}"
            )
        if set(body["answers"]) != set(_QUESTIONS):
            violations.append(
                f"payload_shape: one answer per question id, got {sorted(body['answers'])!r}"
            )

    with checked(violations, "choice"):
        team = body["answers"]["team"]
        if team["choice"] != "billing":
            violations.append(
                "choice: the option sharing words with the state must rank first, "
                f"got {team['choice']!r}"
            )
        if abs(sum(team["probabilities"].values()) - 1.0) > 0.01:
            violations.append(
                f"choice: probabilities must sum to 1, got {sum(team['probabilities'].values())}"
            )
        if not 0.0 <= team["confidence"] <= 1.0:
            violations.append(f"choice: confidence must lie in 0-1, got {team['confidence']}")

    with checked(violations, "noul"):
        refund = body["answers"]["refund"]
        if refund["type"] != "noul" or not 0.0 <= refund["noul"] <= 1.0:
            violations.append(f"noul: must be a probability in 0-1, got {refund!r}")

    with checked(violations, "score"):
        urgency = body["answers"]["urgency"]
        levels = len(_QUESTIONS["urgency"]["criteria"])
        if set(urgency["probabilities"]) != {str(i) for i in range(levels)}:
            violations.append(
                f"score: one probability per level index, got {sorted(urgency['probabilities'])!r}"
            )
        if not 0.0 <= urgency["score"] <= levels - 1:
            violations.append(
                f"score: must lie within the level indices 0-{levels - 1}, got {urgency['score']}"
            )
        if urgency["legend"] != {
            str(i): d for i, d in enumerate(_QUESTIONS["urgency"]["criteria"])
        }:
            violations.append(
                f"score: legend must map index to description, got {urgency['legend']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def POST /v1/systemone failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_cloudflare_route_wraps_the_same_payload(http):
    violations: list[str] = []

    native = http.post("/v1/systemone", json=_body(model="typesafe/jev")).json()
    response = http.post(
        "/client/v4/accounts/acct-1/ai/run",
        json={"model": "typesafe/jev", "input": {"state": _STATE, "questions": _QUESTIONS}},
    )
    body = response.json()

    with checked(violations, "envelope"):
        if response.status_code != 200 or body.get("success") is not True:
            violations.append(
                f"envelope: a valid request must return 200 with success=true, got "
                f"{response.status_code} {body.get('success')!r}"
            )

    with checked(violations, "same_payload"):
        if body.get("result") != native:
            violations.append(
                "same_payload: the envelope must carry exactly what the native route "
                f"returns for the same input, got {body.get('result')!r}"
            )

    with checked(violations, "alias_resolved"):
        if native["model"] == "typesafe/jev":
            violations.append(
                "alias_resolved: an alias must be answered under a version name, "
                f"got {native['model']!r}"
            )

    if violations:
        raise AssertionError(
            "Validation def POST /client/v4/accounts/{account_id}/ai/run failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_same_request_returns_the_same_answers(http):
    first = http.post("/v1/systemone", json=_body()).json()
    second = http.post("/v1/systemone", json=_body()).json()

    assert first == second, "the mock must be deterministic: same request, same response"


def test_options_described_by_objects_are_answered(http):
    """An option's description may be an object of named fields
    (src/schema/system_one.py's OptionDescription); the words of its values
    weigh as a sentence's would."""
    violations: list[str] = []
    questions = {
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this ticket?",
            "criteria": {
                "technical": {"name": "Technical", "examples": ["the app shows an outage"]},
                "billing": {"name": "Billing", "examples": ["charged twice, refund the payment"]},
            },
        }
    }

    response = http.post("/v1/systemone", json=_body(questions=questions))

    with checked(violations, "question_whose_options_objects_accepted"):
        if not (response.status_code == 200):
            violations.append(f"question_whose_options_objects_accepted: a question whose options are objects must be accepted, got {response.status_code}: "
                f"{response.text}")
    answer = response.json()["answers"]["team"]
    with checked(violations, "option_whose_examples_share_words_with"):
        if not (answer["choice"] == "billing"):
            violations.append("option_whose_examples_share_words_with: the option whose examples share words with the state must be chosen, "
                f"got {answer!r}")

    if violations:
        raise AssertionError(
            f"Validation def options_described_by_objects_are_answered failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_invalid_requests_are_rejected_with_422(http, mock_module):
    violations: list[str] = []

    def _noul() -> dict:
        return {"type": "noul", "instructions": "Is it?"}

    cases = {
        "unknown_question_property": _body(questions={"q": {**_noul(), "weight": 2}}),
        "unknown_question_type": _body(
            questions={"q": {"type": "essay", "instructions": "Write."}}
        ),
        "unknown_top_level_field": _body(temperature=0.2),
        "no_questions": _body(questions={}),
        "too_many_questions": _body(
            questions={f"q{i}": _noul() for i in range(mock_module.MAX_QUESTIONS + 1)}
        ),
        "choice_with_one_option": _body(
            questions={"q": {"type": "choice", "instructions": "Which?", "criteria": {"only": "x"}}}
        ),
        "score_with_too_many_levels": _body(
            questions={
                "q": {
                    "type": "score",
                    "instructions": "How much?",
                    "criteria": [f"level {i}" for i in range(mock_module.MAX_SCORE_LEVELS + 1)],
                }
            }
        ),
        "missing_model": {"state": _STATE, "questions": _QUESTIONS},
    }
    for label, body in cases.items():
        with checked(violations, label):
            status = http.post("/v1/systemone", json=body).status_code
            if status != 422:
                violations.append(
                    f"{label}: a request the real providers reject must be rejected here, "
                    f"got status {status}"
                )

    with checked(violations, "cloudflare_unknown_question_property"):
        status = http.post(
            "/client/v4/accounts/acct-1/ai/run",
            json={
                "model": "typesafe/jev",
                "input": {"state": _STATE, "questions": {"q": {**_noul(), "weight": 2}}},
            },
        ).status_code
        if status != 422:
            violations.append(
                "cloudflare_unknown_question_property: the wrapped route must be as strict "
                f"as the native one, got status {status}"
            )

    if violations:
        raise AssertionError(
            f"Validation def mock-system-one validation failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _client_cfg(provider: str, base_url: str) -> SystemOneConfig:
    return SystemOneConfig(
        mode="observe",
        provider=provider,
        base_url=base_url,
        account_id="acct-1",
        api_key="",
        model="typesafe/jev" if provider == "cloudflare" else "tev1",
        timeout=5.0,
        circuit_breaker_max_failures=5,
        circuit_breaker_cooldown_seconds=30.0,
        log_path="",
    )


async def test_real_client_round_trips_through_the_mock_on_both_routes(mock_module):
    violations: list[str] = []
    questions = {
        "team": ChoiceQuestion(
            instructions=_QUESTIONS["team"]["instructions"], criteria=_QUESTIONS["team"]["criteria"]
        ),
        "refund": NoulQuestion(instructions=_QUESTIONS["refund"]["instructions"]),
        "urgency": ScoreQuestion(
            instructions=_QUESTIONS["urgency"]["instructions"],
            criteria=_QUESTIONS["urgency"]["criteria"],
        ),
    }
    routes = {
        "ollama": "http://testserver",
        "typesafe": "http://testserver",
        "cloudflare": "http://testserver/client/v4",
    }

    for provider, base_url in routes.items():
        with checked(violations, provider):
            client = SystemOneClient(
                _client_cfg(provider, base_url),
                transport=httpx.ASGITransport(app=mock_module.app),
            )
            try:
                response = await client.evaluate(state=_STATE, questions=questions)
            finally:
                await client.aclose()
            if set(response.answers) != set(questions):
                violations.append(
                    f"{provider}: every question the client sent must come back answered, "
                    f"got {sorted(response.answers)!r}"
                )
            team = response.answers["team"]
            if not isinstance(team, ChoiceAnswer) or team.choice != "billing":
                violations.append(
                    f"{provider}: the client must read the same answer the route returns, "
                    f"got {team!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClient against mock-system-one failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )
