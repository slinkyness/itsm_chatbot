"""
tests/src/evaluation/test_agent_system_one_requests.py
────────────────────────────────────────────────────────
src/evaluation/agent_system_one_requests.py: the response cache, the
retry-then-record behaviour, the provider settings, and --check.

Everything runs on hand-built rows and a keyword-driven evaluator: no corpus
file is read, no provider is called, and nothing is written outside tmp_path.
"""

import argparse
import dataclasses
import json

import httpx

import src.evaluation.agent_system_one_requests as so_requests
from lib.resilience import CircuitBreakerOpen
from lib.system_one_client import (
    FakeSystemOneClient,
    SystemOneClient,
    SystemOneResponseError,
)
from lib.system_one_llm_adapter import ADAPTER_TEMPLATE_VERSION
from src.evaluation.agent_system_one_requests import (
    CachedEvaluator,
    cache_model_identity,
    check,
    classify_rows,
    provider_config,
)
from src.evaluation.agent_system_one_scoring import score
from src.model.system_one_classifier import SystemOneClassifier
from src.schema.app_config import SystemOneConfig
from src.schema.system_one import LLM_ADAPTER_PROVIDER, NoulQuestion
from tests.conftest import checked
from tests.src.evaluation.test_agent_system_one_scoring import (
    _VOCAB,
    _classifier,
    _KeywordEvaluator,
    _rows,
)
def _status_error(status: int, headers: dict | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://system-one.test/v1/systemone")
    response = httpx.Response(status, headers=headers, request=request)
    return httpx.HTTPStatusError(f"status {status} (test)", request=request, response=response)


async def test_cached_evaluator_requests_once_and_survives_a_restart(tmp_path):
    violations: list[str] = []
    path = tmp_path / "cache" / "responses.jsonl"
    question = {"urgent": NoulQuestion(instructions="Is `ticket` urgent?")}
    inner = FakeSystemOneClient({"urgent": {"type": "noul", "noul": 0.9}})
    cache = CachedEvaluator(inner, path, provider="ollama", model="tev1")

    with checked(violations, "second_request_from_cache"):
        first = await cache.evaluate(state={"ticket": "a"}, questions=question)
        second = await cache.evaluate(state={"ticket": "a"}, questions=question)
        if len(inner.calls) != 1 or (cache.misses, cache.hits) != (1, 1):
            violations.append(
                "second_request_from_cache: a repeated request must not reach the provider, "
                f"got {len(inner.calls)} call(s), misses={cache.misses}, hits={cache.hits}"
            )
        if first != second:
            violations.append(
                "second_request_from_cache: the cached answer must equal the original"
            )
        if len(cache.latencies_ms) != 1:
            violations.append(
                "second_request_from_cache: only requests actually made have a latency, "
                f"got {len(cache.latencies_ms)}"
            )

    with checked(violations, "different_state"):
        await cache.evaluate(state={"ticket": "b"}, questions=question)
        if len(inner.calls) != 2:
            violations.append("different_state: another ticket is another request")

    with checked(violations, "survives_restart"):
        restarted_inner = FakeSystemOneClient()
        restarted = CachedEvaluator(restarted_inner, path, provider="ollama", model="tev1")
        again = await restarted.evaluate(state={"ticket": "a"}, questions=question)
        if restarted_inner.calls or again != first:
            violations.append(
                "survives_restart: a new process must answer a cached request from the file, "
                f"got {len(restarted_inner.calls)} call(s)"
            )

    with checked(violations, "keyed_by_model"):
        other_inner = FakeSystemOneClient()
        other_model = CachedEvaluator(other_inner, path, provider="ollama", model="nimble")
        await other_model.evaluate(state={"ticket": "a"}, questions=question)
        if len(other_inner.calls) != 1:
            violations.append("keyed_by_model: another model's answer must never be reused")

    with checked(violations, "keyed_by_option_order"):
        base = _classifier(FakeSystemOneClient()).question("queue")
        shifted = SystemOneClassifier(
            "multi_lang", FakeSystemOneClient(), _VOCAB, option_shift=1
        ).question("queue")
        if cache.key({"ticket": "a"}, {"queue": base}) == cache.key(
            {"ticket": "a"}, {"queue": shifted}
        ):
            violations.append(
                "keyed_by_option_order: the same options in another order are another request"
            )

    if violations:
        raise AssertionError(
            f"Validation def CachedEvaluator failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_classify_rows_retries_then_records_the_failure():
    violations: list[str] = []
    rows = _rows()

    with checked(violations, "recovers_within_attempts"):
        evaluator = _KeywordEvaluator(fail_first=2)
        results, errors, stopped = await classify_rows(
            _classifier(evaluator), rows.texts[:1], concurrency=1, max_attempts=3, retry_wait=0
        )
        if results[0] is None or errors[0] is not None or stopped is not None:
            violations.append(
                "recovers_within_attempts: a row that succeeds on a later attempt must be "
                f"answered and carry no error, got error {errors[0]!r}, stopped {stopped!r}"
            )

    with checked(violations, "gives_up_and_records"):
        evaluator = _KeywordEvaluator(fail_first=10)
        results, errors, _ = await classify_rows(
            _classifier(evaluator), rows.texts[:2], concurrency=1, max_attempts=2, retry_wait=0
        )
        if any(result is not None for result in results):
            violations.append("gives_up_and_records: a row that always fails has no result")
        if not all(error and "ConnectError" in error for error in errors):
            violations.append(f"gives_up_and_records: each failure must be named, got {errors!r}")
        if evaluator.requests != 4:
            violations.append(
                f"gives_up_and_records: two rows at two attempts each is four requests, "
                f"got {evaluator.requests}"
            )

    with checked(violations, "failed_rows_are_counted_not_scored"):
        evaluator = _KeywordEvaluator(fail_first=1)
        classifier = _classifier(evaluator)
        results, _, _ = await classify_rows(
            classifier, rows.texts, concurrency=1, max_attempts=1, retry_wait=0
        )
        summary, predictions = score(rows, results, classifier)
        if (summary["n_answered"], summary["n_failed"]) != (4, 1):
            violations.append(
                f"failed_rows_are_counted_not_scored: one failed row expected, got "
                f"{(summary['n_answered'], summary['n_failed'])!r}"
            )
        if len(predictions["queue"]["y_pred"]) != 4:
            violations.append("failed_rows_are_counted_not_scored: a failed row has no prediction")

    if violations:
        raise AssertionError(
            f"Validation def classify_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_failures_are_sorted_by_what_can_be_done_about_them():
    violations: list[str] = []

    kinds = {
        "wrong_key": (_status_error(401), "stop"),
        "no_balance": (_status_error(402), "stop"),
        "no_permission": (_status_error(403), "stop"),
        "unknown_model_or_url": (_status_error(404), "stop"),
        "text_longer_than_the_context": (_status_error(400), "skip"),
        "body_too_large": (_status_error(413), "skip"),
        "rejected_question": (_status_error(422), "skip"),
        "request_timeout": (_status_error(408), "wait"),
        "rate_limit": (_status_error(429), "wait"),
        "server_error": (_status_error(500), "wait"),
        "overloaded": (_status_error(529), "wait"),
        "unreachable": (httpx.ConnectError("refused (test)"), "wait"),
        "read_timeout": (httpx.ReadTimeout("timed out (test)"), "wait"),
        "breaker_open": (CircuitBreakerOpen("cooling down (test)"), "wait"),
        "answer_does_not_fit": (SystemOneResponseError("no answer (test)"), "skip"),
    }
    for label, (error, expected) in kinds.items():
        with checked(violations, label):
            kind = so_requests._failure_kind(error)
            if kind != expected:
                violations.append(f"{label}: must be treated as {expected!r}, got {kind!r}")

    with checked(violations, "doubles_up_to_the_cap"):
        waits = [so_requests._retry_wait(_status_error(500), attempt, 1.0) for attempt in range(4)]
        if waits != [1.0, 2.0, 4.0, 8.0]:
            violations.append(f"doubles_up_to_the_cap: the wait must double, got {waits!r}")
        capped = so_requests._retry_wait(_status_error(500), 30, 1.0)
        if capped != so_requests._MAX_RETRY_WAIT_S:
            violations.append(f"doubles_up_to_the_cap: the wait must be capped, got {capped!r}")

    with checked(violations, "retry_after_is_obeyed"):
        asked = so_requests._MAX_RETRY_WAIT_S + 5
        wait = so_requests._retry_wait(_status_error(429, {"Retry-After": str(asked)}), 0, 1.0)
        if wait != asked:
            violations.append(
                f"retry_after_is_obeyed: a longer wait the provider asks for must be kept, "
                f"got {wait!r} for {asked!r}"
            )
        shorter = so_requests._retry_wait(_status_error(429, {"Retry-After": "0"}), 2, 1.0)
        if shorter != 4.0:
            violations.append(
                f"retry_after_is_obeyed: the backoff is the floor of the wait, got {shorter!r}"
            )
        endless = so_requests._retry_wait(_status_error(429, {"Retry-After": "86400"}), 0, 1.0)
        if endless != so_requests._MAX_RETRY_AFTER_S:
            violations.append(
                f"retry_after_is_obeyed: an unreasonable wait must be bounded, got {endless!r}"
            )
        dated = so_requests._retry_wait(
            _status_error(429, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}), 0, 1.0
        )
        if dated != 1.0:
            violations.append(
                f"retry_after_is_obeyed: a header that is not a number of seconds must fall "
                f"back to the backoff, got {dated!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _failure_kind/_retry_wait failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_classify_rows_waits_skips_or_stops(monkeypatch):
    violations: list[str] = []
    rows = _rows()

    with checked(violations, "rate_limit_is_waited_out"):
        evaluator = _KeywordEvaluator(fail_first=2, error=_status_error(429))
        results, errors, stopped = await classify_rows(
            _classifier(evaluator), rows.texts[:1], concurrency=1, max_attempts=3, retry_wait=0
        )
        if results[0] is None or evaluator.requests != 3 or stopped is not None:
            violations.append(
                "rate_limit_is_waited_out: a rate-limited row must be requested again until "
                f"it is answered, got {evaluator.requests} request(s), error {errors[0]!r}"
            )

    with checked(violations, "refused_row_is_not_repeated"):
        evaluator = _KeywordEvaluator(fail_first=1, error=_status_error(422))
        results, errors, stopped = await classify_rows(
            _classifier(evaluator), rows.texts[:1], concurrency=1, max_attempts=3, retry_wait=0
        )
        if results[0] is not None or evaluator.requests != 1:
            violations.append(
                "refused_row_is_not_repeated: a request the provider refuses as it is must "
                f"fail its row after one attempt, got {evaluator.requests} request(s)"
            )
        if not errors[0] or "422" not in errors[0]:
            violations.append(
                f"refused_row_is_not_repeated: the refusal must be recorded, got {errors[0]!r}"
            )

    with checked(violations, "refusal_of_every_row_stops_the_run"):
        evaluator = _KeywordEvaluator(fail_first=len(rows.texts), error=_status_error(401))
        results, errors, stopped = await classify_rows(
            _classifier(evaluator), rows.texts, concurrency=1, max_attempts=3, retry_wait=0
        )
        if evaluator.requests != 1:
            violations.append(
                "refusal_of_every_row_stops_the_run: a wrong key fails every row alike, so "
                f"only the first may be requested, got {evaluator.requests} request(s)"
            )
        if not stopped or "401" not in stopped:
            violations.append(
                f"refusal_of_every_row_stops_the_run: the reason must be returned, got {stopped!r}"
            )
        if not all(error and error.startswith("not requested") for error in errors[1:]):
            violations.append(
                "refusal_of_every_row_stops_the_run: the remaining rows must be recorded as "
                f"not requested, got {errors[1:]!r}"
            )

    with checked(violations, "nothing_answered_stops_the_run"):
        limit = 3
        monkeypatch.setattr(so_requests, "_STOP_AFTER_FAILURES", limit)
        evaluator = _KeywordEvaluator(fail_first=len(rows.texts), error=_status_error(422))
        results, errors, stopped = await classify_rows(
            _classifier(evaluator), rows.texts, concurrency=1, max_attempts=3, retry_wait=0
        )
        if evaluator.requests != limit or not stopped:
            violations.append(
                f"nothing_answered_stops_the_run: after {limit} failed rows and no answer the "
                f"run must stop, got {evaluator.requests} request(s), stopped {stopped!r}"
            )

    with checked(violations, "failures_after_an_answer_do_not_stop_it"):
        monkeypatch.setattr(so_requests, "_STOP_AFTER_FAILURES", 2)

        class _AnswersOnlyTheFirst(_KeywordEvaluator):
            async def evaluate(self, *, state, questions):
                if self.requests >= 1:
                    self.requests += 1
                    raise _status_error(422)
                return await super().evaluate(state=state, questions=questions)

        evaluator = _AnswersOnlyTheFirst()
        results, errors, stopped = await classify_rows(
            _classifier(evaluator), rows.texts, concurrency=1, max_attempts=3, retry_wait=0
        )
        if stopped is not None or evaluator.requests != len(rows.texts):
            violations.append(
                "failures_after_an_answer_do_not_stop_it: once a row has been answered the "
                f"provider works, so every row must be requested, got {evaluator.requests} "
                f"request(s), stopped {stopped!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def classify_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _args(**overrides) -> argparse.Namespace:
    base = dict(provider=None, base_url=None, account_id=None, model=None, timeout=None)
    base.update(overrides)
    return argparse.Namespace(**base)


def test_provider_config_applies_overrides(monkeypatch):
    violations: list[str] = []
    monkeypatch.delenv("SYSTEM_ONE_API_KEY", raising=False)
    for field, value in {
        "provider": "ollama",
        "base_url": "http://localhost:11434",
        "model": "tev1",
        "api_key": "from-file",
        "timeout": 5.0,
    }.items():
        monkeypatch.setattr(so_requests.cfg.system_one, field, value)

    with checked(violations, "file_only"):
        config = provider_config(_args())
        if (config.provider, config.model, config.api_key) != ("ollama", "tev1", "from-file"):
            violations.append(f"file_only: the file's block must be used as is, got {config!r}")
        if config.timeout != so_requests.DEFAULT_TIMEOUT_S:
            violations.append(
                "file_only: the file's timeout is sized for a user's turn and must not be "
                f"used for a batch run, got {config.timeout!r}"
            )

    with checked(violations, "command_line_wins"):
        config = provider_config(
            _args(
                provider="cloudflare",
                base_url="https://api.cloudflare.test/client/v4/",
                account_id="acct-1",
                model="typesafe/jev",
                timeout=20.0,
            )
        )
        expected = {
            "provider": "cloudflare",
            "base_url": "https://api.cloudflare.test/client/v4",
            "account_id": "acct-1",
            "model": "typesafe/jev",
            "timeout": 20.0,
        }
        for field, value in expected.items():
            if getattr(config, field) != value:
                violations.append(
                    f"command_line_wins: {field} must be {value!r}, got {getattr(config, field)!r}"
                )
        if so_requests.cfg.system_one.provider != "ollama":
            violations.append("command_line_wins: the loaded configuration must not be modified")

    with checked(violations, "key_from_environment"):
        monkeypatch.setenv("SYSTEM_ONE_API_KEY", "from-env")
        if provider_config(_args()).api_key != "from-env":
            violations.append("key_from_environment: the environment variable must take precedence")

    with checked(violations, "nothing_configured"):
        monkeypatch.setattr(so_requests.cfg.system_one, "provider", "")
        try:
            provider_config(_args())
        except SystemExit:
            pass
        else:
            violations.append("nothing_configured: no provider must stop the run with a message")

    if violations:
        raise AssertionError(
            f"Validation def provider_config failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _provider(wrapped: bool, objects_accepted: bool, status: int = 200):
    """A Cloudflare-shaped route for --check: answers every question asked,
    inside the {result, success} envelope when `wrapped`, and refuses a
    question whose options are objects unless `objects_accepted`."""

    def handler(request: httpx.Request) -> httpx.Response:
        if status != 200:
            return httpx.Response(status, json={"errors": [{"message": "Authentication error"}]})
        questions = json.loads(request.content)["input"]["questions"]
        answers = {}
        for key, question in questions.items():
            if question["type"] == "noul":
                answers[key] = {"type": "noul", "noul": 0.9}
                continue
            options = question["criteria"]
            if not objects_accepted and any(isinstance(v, dict) for v in options.values()):
                return httpx.Response(
                    400, json={"errors": [{"message": "criteria must be strings"}]}
                )
            first = next(iter(options))
            answers[key] = {"type": "choice", "choice": first, "probabilities": {first: 1.0}}
        payload = {
            "model": "jev-1.13.0",
            "answers": answers,
            "usage": {"input_tokens": 40, "output_tokens": len(answers)},
        }
        body = {"result": payload, "success": True} if wrapped else payload
        return httpx.Response(200, json=body)

    return handler


async def test_check_reports_what_the_route_answers(monkeypatch, capsys):
    violations: list[str] = []
    config = SystemOneConfig(
        mode="off",
        provider="cloudflare",
        base_url="http://system-one.test/client/v4",
        account_id="acct-1",
        api_key="test-key",
        model="typesafe/jev",
        timeout=5.0,
        circuit_breaker_max_failures=5,
        circuit_breaker_cooldown_seconds=30.0,
        log_path="",
    )
    cases = {
        "wrapped_and_objects_refused": (
            _provider(wrapped=True, objects_accepted=False),
            0,
            ["inside result", "jev-1.13.0", "40 input tokens", "refused", "--description-format"],
        ),
        "bare_and_objects_accepted": (
            _provider(wrapped=False, objects_accepted=True),
            0,
            ["at the top level", "objects: accepted"],
        ),
        "wrong_key": (
            _provider(wrapped=False, objects_accepted=True, status=401),
            1,
            ["Request failed", "401"],
        ),
    }
    for name, (handler, expected_status, expected_text) in cases.items():
        with checked(violations, name):
            monkeypatch.setattr(
                so_requests,
                "SystemOneClient",
                lambda cfg, retry=True, _handler=handler: SystemOneClient(
                    cfg, retry=retry, transport=httpx.MockTransport(_handler)
                ),
            )
            status = await check(config)
            printed = capsys.readouterr().out
            if status != expected_status:
                violations.append(f"{name}: exit status must be {expected_status}, got {status}")
            missing = [text for text in expected_text if text not in printed]
            if missing:
                violations.append(f"{name}: the report must say {missing!r}, got:\n{printed}")
            if "test-key" in printed:
                violations.append(f"{name}: the API key must never be printed")

    if violations:
        raise AssertionError(
            f"Validation def check failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_cache_model_identity_names_the_adapter_version():
    violations: list[str] = []
    config = SystemOneConfig(
        mode="observe",
        provider="ollama",
        base_url="http://localhost:11434",
        account_id="",
        api_key="",
        model="llama3.2:3b",
        timeout=5.0,
        circuit_breaker_max_failures=5,
        circuit_breaker_cooldown_seconds=30.0,
        log_path="",
    )
    with checked(violations, "typed_model_keyed_by_model"):
        if cache_model_identity(config) != config.model:
            violations.append(
                f"typed_model_keyed_by_model: a typed model's cache key is its model name, got {cache_model_identity(config)!r}"
            )
    with checked(violations, "adapter_keyed_by_template_version"):
        adapter = dataclasses.replace(config, provider=LLM_ADAPTER_PROVIDER)
        identity = cache_model_identity(adapter)
        if ADAPTER_TEMPLATE_VERSION not in identity or identity == cache_model_identity(config):
            violations.append(
                "adapter_keyed_by_template_version: the adapter's responses must be keyed by its "
                f"template version, got {identity!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def cache_model_identity failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_provider_config_stops_a_cloudflare_run_without_credentials(monkeypatch):
    violations: list[str] = []
    monkeypatch.delenv("SYSTEM_ONE_API_KEY", raising=False)
    for field, value in {
        "provider": "cloudflare",
        "base_url": "https://api.cloudflare.test/client/v4",
        "model": "typesafe/jev",
        "account_id": "",
        "api_key": "from-file",
    }.items():
        monkeypatch.setattr(so_requests.cfg.system_one, field, value)

    with checked(violations, "no_account_id"):
        try:
            provider_config(_args())
        except SystemExit:
            pass
        else:
            violations.append("no_account_id: must stop with a message before any request")

    with checked(violations, "account_id_given"):
        if provider_config(_args(account_id="acct-1")).account_id != "acct-1":
            violations.append("account_id_given: the command line's account id must be used")

    with checked(violations, "no_key"):
        monkeypatch.setattr(so_requests.cfg.system_one, "api_key", "")
        try:
            provider_config(_args(account_id="acct-1"))
        except SystemExit:
            pass
        else:
            violations.append("no_key: must stop with a message before any request")

    if violations:
        raise AssertionError(
            f"Validation def provider_config failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
