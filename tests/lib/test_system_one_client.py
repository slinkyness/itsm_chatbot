"""
tests/lib/test_system_one_client.py
──────────────────────────────────────
Stub-transport tests for lib/system_one_client.py::SystemOneClient's two wire
adapters: the native /v1/systemone shape (TypeSafe, Ollama) and Cloudflare
Workers AI's wrapped one, plus response-envelope handling, the retry and
circuit-breaker wiring, the per-request call counter, and
FakeSystemOneClient. No test here opens a real socket.
"""

import json

import httpx

from lib.resilience import CircuitBreakerOpen
from lib.system_one_client import (
    FakeSystemOneClient,
    SystemOneCallStats,
    SystemOneClient,
    SystemOneResponseError,
    _unwrap,
    current_system_one_calls,
)
from src.schema.app_config import SystemOneConfig
from src.schema.system_one import (
    LLM_ADAPTER_PROVIDER,
    MAX_QUESTIONS,
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
)
from tests.conftest import checked

_PAYLOAD = {
    "model": "served-model-1.0",
    "answers": {"urgent": {"type": "noul", "noul": 0.8}},
    "usage": {"input_tokens": 10, "output_tokens": 1},
}
_QUESTIONS = {"urgent": NoulQuestion(instructions="Is `ticket` urgent?")}
_STATE = {"ticket": "the server is down"}


def _cfg(provider: str, **overrides) -> SystemOneConfig:
    base = dict(
        mode="observe",
        provider=provider,
        base_url="http://system-one.test",
        account_id="acct-1",
        api_key="secret",
        model="requested-model",
        timeout=5.0,
        circuit_breaker_max_failures=5,
        circuit_breaker_cooldown_seconds=30.0,
        log_path="",
    )
    base.update(overrides)
    return SystemOneConfig(**base)


def _client(provider: str, handler, **overrides) -> SystemOneClient:
    return SystemOneClient(_cfg(provider, **overrides), transport=httpx.MockTransport(handler))


async def test_native_adapter_request_and_response():
    violations: list[str] = []
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["json"] = json.loads(request.content)
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json=_PAYLOAD)

    for provider in ("ollama", "typesafe"):
        client = _client(provider, handler)
        try:
            with checked(violations, f"{provider}_request"):
                response = await client.evaluate(state=_STATE, questions=_QUESTIONS)
                if captured["path"] != "/v1/systemone":
                    violations.append(
                        f"{provider}_request: must POST to /v1/systemone, got {captured['path']!r}"
                    )
                expected_body = {
                    "model": "requested-model",
                    "state": _STATE,
                    "questions": {
                        "urgent": {"type": "noul", "instructions": "Is `ticket` urgent?"}
                    },
                }
                if captured["json"] != expected_body:
                    violations.append(
                        f"{provider}_request: body must be model/state/questions at the top "
                        f"level, got {captured['json']!r}"
                    )
                if captured["authorization"] != "Bearer secret":
                    violations.append(
                        f"{provider}_request: api_key must be sent as a bearer token, "
                        f"got {captured['authorization']!r}"
                    )
                if response.model != _PAYLOAD["model"]:
                    violations.append(
                        f"{provider}_request: the served model name must be returned, "
                        f"got {response.model!r}"
                    )
                answer = response.answers["urgent"]
                if not isinstance(answer, NoulAnswer) or answer.noul != 0.8:
                    violations.append(
                        f"{provider}_request: the answer must be parsed by type, got {answer!r}"
                    )
        finally:
            await client.aclose()

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClient.evaluate failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_cloudflare_adapter_wraps_the_request_and_unwraps_the_response():
    violations: list[str] = []
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["json"] = json.loads(request.content)
        return httpx.Response(
            200, json={"result": _PAYLOAD, "success": True, "errors": [], "messages": []}
        )

    client = _client("cloudflare", handler, base_url="http://system-one.test/client/v4")
    try:
        response = await client.evaluate(state=_STATE, questions=_QUESTIONS)
    finally:
        await client.aclose()

    with checked(violations, "path"):
        if captured["path"] != "/client/v4/accounts/acct-1/ai/run":
            violations.append(
                "path: must POST to {base_url}/accounts/{account_id}/ai/run, "
                f"got {captured['path']!r}"
            )

    with checked(violations, "body"):
        body = captured["json"]
        if set(body) != {"model", "input"} or body["model"] != "requested-model":
            violations.append(f"body: must be exactly model + input, got {body!r}")
        elif body["input"] != {
            "state": _STATE,
            "questions": {"urgent": {"type": "noul", "instructions": "Is `ticket` urgent?"}},
        }:
            violations.append(
                f"body: state and questions must sit under input, got {body['input']!r}"
            )

    with checked(violations, "response"):
        if response.model != _PAYLOAD["model"] or "urgent" not in response.answers:
            violations.append(
                f"response: the payload must be read out of the envelope, got {response!r}"
            )

    if violations:
        raise AssertionError(
            "Validation def SystemOneClient._send_cloudflare failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


async def test_evaluate_body_returns_the_body_as_it_arrived():
    wrapped = {"result": _PAYLOAD, "success": True, "errors": [], "messages": []}
    client = _client(
        "cloudflare",
        lambda request: httpx.Response(200, json=wrapped),
        base_url="http://system-one.test/client/v4",
    )
    try:
        body = await client.evaluate_body(state=_STATE, questions=_QUESTIONS)
    finally:
        await client.aclose()

    assert body == wrapped, (
        "the body must come back with its envelope, so a caller can report the shape a route "
        f"answers in, got {body!r}"
    )


async def test_llm_adapter_provider_asks_the_chat_endpoint():
    violations: list[str] = []
    captured: dict = {}

    def reply(content: str):
        def handler(request: httpx.Request) -> httpx.Response:
            captured["path"] = request.url.path
            captured["json"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "model": "served-llm",
                    "message": {"role": "assistant", "content": content},
                    "done_reason": "stop",
                    "prompt_eval_count": 10,
                    "eval_count": 2,
                },
            )

        return handler

    with checked(violations, "answer_parsed"):
        client = _client(
            LLM_ADAPTER_PROVIDER, reply(json.dumps({"answers": {"urgent": 0.8}}))
        )
        try:
            response = await client.evaluate(state=_STATE, questions=_QUESTIONS)
        finally:
            await client.aclose()
        if captured["path"] != "/api/chat":
            violations.append(f"answer_parsed: must POST to /api/chat, got {captured['path']!r}")
        if captured["json"]["model"] != "requested-model":
            violations.append(f"answer_parsed: the configured model must be asked, got {captured['json']!r}")
        answer = response.answers["urgent"]
        if not isinstance(answer, NoulAnswer) or answer.noul != 0.8:
            violations.append(f"answer_parsed: the reply must map onto a typed answer, got {answer!r}")

    with checked(violations, "unusable_reply_is_a_response_error"):
        client = _client(LLM_ADAPTER_PROVIDER, reply("no idea"))
        try:
            await client.evaluate(state=_STATE, questions=_QUESTIONS)
        except SystemOneResponseError:
            pass
        else:
            violations.append(
                "unusable_reply_is_a_response_error: a reply that never fits the schema must "
                "raise SystemOneResponseError, got an answer"
            )
        finally:
            await client.aclose()

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClient (llm_adapter) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unwrap_finds_the_payload_at_every_documented_depth():
    violations: list[str] = []

    cases = {
        "bare": _PAYLOAD,
        "envelope": {"result": _PAYLOAD, "success": True},
        "nested_envelope": {"result": {"result": _PAYLOAD}, "success": True},
    }
    for label, body in cases.items():
        with checked(violations, label):
            found = _unwrap(body)
            if found != _PAYLOAD:
                violations.append(f"{label}: must return the payload itself, got {found!r}")

    with checked(violations, "reported_failure"):
        try:
            _unwrap({"result": None, "success": False, "errors": [{"message": "model busy"}]})
        except SystemOneResponseError as exc:
            if "model busy" not in str(exc):
                violations.append(
                    f"reported_failure: the provider's own error must be quoted, got {exc!s}"
                )
        else:
            violations.append("reported_failure: success=false must raise, got no error")

    for label, body in {"no_answers": {"model": "m"}, "not_an_object": ["unexpected"]}.items():
        with checked(violations, label):
            try:
                _unwrap(body)
            except SystemOneResponseError:
                pass
            else:
                violations.append(f"{label}: a body with no payload must raise, got no error")

    if violations:
        raise AssertionError(
            f"Validation def _unwrap failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_no_api_key_omits_authorization_header():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json=_PAYLOAD)

    client = _client("ollama", handler, api_key="")
    try:
        await client.evaluate(state=_STATE, questions=_QUESTIONS)
    finally:
        await client.aclose()

    assert (
        captured["authorization"] is None
    ), "a local server needs no key: an empty api_key must mean no Authorization header"


async def test_question_limit_is_checked_before_any_request_is_sent():
    violations: list[str] = []
    hits = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        return httpx.Response(200, json=_PAYLOAD)

    too_many = {f"q{i}": NoulQuestion(instructions="Is it?") for i in range(MAX_QUESTIONS + 1)}
    client = _client("ollama", handler)
    try:
        with checked(violations, "raises_valueerror"):
            try:
                await client.evaluate(state=_STATE, questions=too_many)
            except ValueError as raised:
                pass
            else:
                violations.append("raises_valueerror: must raise ValueError, returned normally")
    finally:
        await client.aclose()

    with checked(violations, "nothing_sent"):
        if hits["n"] != 0:
            violations.append(
                "nothing_sent: a request over the question limit must be refused locally, not "
                f"sent, got {hits['n']!r} request(s)"
            )

    if violations:
        raise AssertionError(
            f"Validation def question_limit_is_checked_before_any_request_is_sent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_client_error_status_raises_without_retry():
    violations: list[str] = []
    hits = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        return httpx.Response(422, json={"detail": "invalid request"})

    client = _client("ollama", handler)
    try:
        with checked(violations, "raises_httpstatuserror"):
            try:
                await client.evaluate(state=_STATE, questions=_QUESTIONS)
            except httpx.HTTPStatusError as raised:
                pass
            else:
                violations.append("raises_httpstatuserror: must raise httpx.HTTPStatusError, returned normally")
    finally:
        await client.aclose()

    with checked(violations, "no_retry"):
        if hits["n"] != 1:
            violations.append(
                "no_retry: a 4xx cannot be fixed by retrying, exactly one attempt expected, "
                f"got {hits['n']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def client_error_status_raises_without_retry failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_error_status_quotes_the_provider_and_never_the_request():
    violations: list[str] = []
    submitted = "ZXQ-TEXT the customer's own words"
    bodies = {
        "ollama": (
            {"error": "rendered prompt exceeds the loaded context"},
            "rendered prompt exceeds the loaded context",
        ),
        "cloudflare": (
            {"success": False, "errors": [{"code": 5007, "message": "No such model"}]},
            "No such model",
        ),
        "nested_error": (
            {"error": {"message": "Invalid API key", "type": "auth"}},
            "Invalid API key",
        ),
        "validation": (
            {
                "detail": [
                    {
                        "loc": ["body", "questions", "team", "criteria"],
                        "msg": "Field required",
                        "input": {"ticket": submitted},
                    }
                ]
            },
            "body.questions.team.criteria: Field required",
        ),
    }
    for label, (body, expected) in bodies.items():
        with checked(violations, label):
            client = _client("ollama", lambda request, body=body: httpx.Response(422, json=body))
            raised = None
            try:
                await client.evaluate(state={"ticket": submitted}, questions=_QUESTIONS)
            except httpx.HTTPStatusError as exc:
                raised = exc
            finally:
                await client.aclose()
            if raised is None:
                violations.append(f"{label}: a 422 must raise httpx.HTTPStatusError, returned normally")
                continue
            message = str(raised)
            if expected not in message or "422" not in message:
                violations.append(
                    f"{label}: the status and the provider's own explanation must both be in "
                    f"the error, got {message!r}"
                )
            if submitted in message:
                violations.append(
                    f"{label}: text sent for evaluation must not come back through an error "
                    f"message, got {message!r}"
                )
            if "\n" in message:
                violations.append(f"{label}: the error must fit one log line, got {message!r}")

    with checked(violations, "body_that_is_not_json"):
        client = _client("ollama", lambda request: httpx.Response(400, text="<html>bad</html>"))
        raised = None
        try:
            await client.evaluate(state=_STATE, questions=_QUESTIONS)
        except httpx.HTTPStatusError as exc:
            raised = exc
        finally:
            await client.aclose()
        if raised is None:
            violations.append("body_that_is_not_json: a 400 must raise httpx.HTTPStatusError, returned normally")
        elif "<html>" in str(raised) or raised.response.status_code != 400:
            violations.append(
                "body_that_is_not_json: without a message to quote, the plain status error "
                f"must be raised, got {str(raised)!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _raise_for_status failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_transient_connect_error_is_retried_then_succeeds():
    violations: list[str] = []
    hits = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        if hits["n"] == 1:
            raise httpx.ConnectError("connection refused (test)")
        return httpx.Response(200, json=_PAYLOAD)

    client = _client("ollama", handler)
    try:
        response = await client.evaluate(state=_STATE, questions=_QUESTIONS)
    finally:
        await client.aclose()

    with checked(violations, "retried_attempt_response_returned"):
        if not (response.model == _PAYLOAD["model"]):
            violations.append("retried_attempt_response_returned: the retried attempt's response must be returned")
    with checked(violations, "expected_exactly_one_retry_two_attempts"):
        if not (hits["n"] == 2):
            violations.append("expected_exactly_one_retry_two_attempts: expected exactly one retry (two attempts in total)")
    with checked(violations, "eventual_success_leave_breaker_closed"):
        if not (client._breaker.state == "closed"):
            violations.append("eventual_success_leave_breaker_closed: an eventual success must leave the breaker closed")

    if violations:
        raise AssertionError(
            f"Validation def transient_connect_error_is_retried_then_succeeds failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_single_attempt_client_does_not_retry():
    violations: list[str] = []

    for provider in ("ollama", "cloudflare"):
        with checked(violations, provider):
            hits = {"n": 0}

            def handler(request: httpx.Request, hits=hits) -> httpx.Response:
                hits["n"] += 1
                raise httpx.ConnectError("connection refused (test)")

            client = SystemOneClient(
                _cfg(provider), retry=False, transport=httpx.MockTransport(handler)
            )
            try:
                try:
                    await client.evaluate(state=_STATE, questions=_QUESTIONS)
                except httpx.ConnectError as raised:
                    pass
                else:
                    violations.append("raises_connecterror: must raise httpx.ConnectError, returned normally")
            finally:
                await client.aclose()
            if hits["n"] != 1:
                violations.append(
                    f"{provider}: a client built for use inside a turn must make one attempt, so "
                    f"that a call takes at most its timeout, got {hits['n']}"
                )

            if client.retry is not False:
                violations.append(f"{provider}: the client must say that it does not retry")

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClient.evaluate failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_circuit_breaker_opens_and_stops_calling_the_provider():
    violations: list[str] = []
    hits = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        raise httpx.ConnectError("connection refused (test)")

    client = _client("ollama", handler, circuit_breaker_max_failures=1)
    try:
        with checked(violations, "raises_connecterror"):
            try:
                await client.evaluate(state=_STATE, questions=_QUESTIONS)
            except httpx.ConnectError as raised:
                pass
            else:
                violations.append("raises_connecterror: must raise httpx.ConnectError, returned normally")
        hits_after_first_failure = hits["n"]
        with checked(violations, "one_failed_evaluate_open_breaker"):
            if not (client._breaker.state == "open"):
                violations.append("one_failed_evaluate_open_breaker: one failed evaluate() must open the breaker")

        with checked(violations, "raises_circuitbreakeropen"):
            try:
                await client.evaluate(state=_STATE, questions=_QUESTIONS)
            except CircuitBreakerOpen as raised:
                pass
            else:
                violations.append("raises_circuitbreakeropen: must raise CircuitBreakerOpen, returned normally")
        with checked(violations, "open_breaker_not_reach_provider_again"):
            if not (hits["n"] == hits_after_first_failure):
                violations.append("open_breaker_not_reach_provider_again: an open breaker must not reach the provider again")
    finally:
        await client.aclose()

    if violations:
        raise AssertionError(
            f"Validation def circuit_breaker_opens_and_stops_calling_the_provider failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_call_stats_count_calls_and_failures():
    violations: list[str] = []
    outcomes = iter([httpx.Response(200, json=_PAYLOAD), httpx.Response(422, json={})])

    def handler(request: httpx.Request) -> httpx.Response:
        return next(outcomes)

    stats = SystemOneCallStats()
    token = current_system_one_calls.set(stats)
    client = _client("ollama", handler)
    try:
        await client.evaluate(state=_STATE, questions=_QUESTIONS)
        with checked(violations, "raises_httpstatuserror"):
            try:
                await client.evaluate(state=_STATE, questions=_QUESTIONS)
            except httpx.HTTPStatusError as raised:
                pass
            else:
                violations.append("raises_httpstatuserror: must raise httpx.HTTPStatusError, returned normally")
    finally:
        current_system_one_calls.reset(token)
        await client.aclose()

    with checked(violations, "calls"):
        if stats.calls != 2:
            violations.append(f"calls: every evaluate() must be counted, got {stats.calls}")

    with checked(violations, "failures"):
        if stats.failures != 1:
            violations.append(
                f"failures: only the evaluate() that raised must be counted, got {stats.failures}"
            )

    with checked(violations, "not_counted_outside_a_context"):
        if current_system_one_calls.get() is not None:
            violations.append(
                "not_counted_outside_a_context: the counter must be unset once reset, "
                f"got {current_system_one_calls.get()!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def current_system_one_calls failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_fake_client_answers_every_question_by_type():
    violations: list[str] = []
    questions = {
        "urgent": NoulQuestion(instructions="Is it urgent?"),
        "team": ChoiceQuestion(
            instructions="Which team?", criteria={"billing": "payments", "technical": "bugs"}
        ),
        "anger": ScoreQuestion(instructions="How angry?", criteria=["calm", "annoyed", "angry"]),
    }
    fake = FakeSystemOneClient({"urgent": {"type": "noul", "noul": 0.9}})

    response = await fake.evaluate(state=_STATE, questions=questions)

    with checked(violations, "canned_answer"):
        urgent = response.answers["urgent"]
        if not isinstance(urgent, NoulAnswer) or urgent.noul != 0.9:
            violations.append(f"canned_answer: the canned answer must be returned, got {urgent!r}")

    with checked(violations, "neutral_choice"):
        team = response.answers["team"]
        if not isinstance(team, ChoiceAnswer) or set(team.probabilities) != set(
            questions["team"].criteria
        ):
            violations.append(
                f"neutral_choice: an unscripted choice must cover every option, got {team!r}"
            )

    with checked(violations, "neutral_score"):
        anger = response.answers["anger"]
        if not isinstance(anger, ScoreAnswer) or len(anger.probabilities) != len(
            questions["anger"].criteria
        ):
            violations.append(
                f"neutral_score: an unscripted score must cover every level, got {anger!r}"
            )

    with checked(violations, "call_recorded"):
        if len(fake.calls) != 1 or fake.calls[0]["state"] != _STATE:
            violations.append(
                f"call_recorded: the call's state must be recorded for inspection, got {fake.calls!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def FakeSystemOneClient.evaluate failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_fake_client_raises_the_configured_error():
    violations: list[str] = []
    fake = FakeSystemOneClient(error=httpx.ConnectError("unreachable (test)"))

    with checked(violations, "raises_connecterror"):
        try:
            await fake.evaluate(state=_STATE, questions=_QUESTIONS)
        except httpx.ConnectError as raised:
            pass
        else:
            violations.append("raises_connecterror: must raise httpx.ConnectError, returned normally")

    with checked(violations, "failed_call_recorded"):
        if len(fake.calls) != 1:
            violations.append(
                f"failed_call_recorded: a failing call must still be recorded, got {fake.calls!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def fake_client_raises_the_configured_error failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
