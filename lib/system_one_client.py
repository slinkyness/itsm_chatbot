"""
lib/system_one_client.py
─────────────────────────
SystemOneClient encapsulates every call made to the configured System One
provider: typed, probabilistic answers to a map of questions about a
`state` (src/schema/system_one.py), as opposed to lib/llm_client.py's
generated text.

Three wire adapters cover every configured provider (SystemOneConfig.provider):

  "ollama" | "typesafe" -> POST {base_url}/v1/systemone
                           {"model", "state", "questions"}
  "cloudflare"          -> POST {base_url}/accounts/{account_id}/ai/run
                           {"model", "input": {"state", "questions"}}
  "llm_adapter"         -> POST {base_url}/api/chat (Ollama): a generative
                           LLM asked the same questions, its reply mapped onto
                           the same answers by lib/system_one_llm_adapter.py

All three return the same payload, {"model", "answers", "usage"}. Cloudflare's
REST API may additionally wrap it in its own {"result": ..., "success": ...}
envelope: published descriptions of that route disagree on whether it does,
so _unwrap accepts the payload at any of the nesting depths they describe
instead of assuming one.

evaluate() is the only method callers need. It raises on any failure
(httpx.HTTPStatusError, httpx.TransportError, SystemOneResponseError,
CircuitBreakerOpen); agent/system_one.py::system_one_evaluate is the caller
responsible for never letting one of those reach a graph node.

Retries are lib/resilience.py's: one retry on a connection failure, a timeout
or a 5xx (which covers the 529 TypeSafe answers when overloaded), unless the
client was built with retry=False. A 429 is never retried here: a user's
turn must not be held open for a rate limit, but by the one caller that can
afford to wait, src/evaluation/agent_system_one_requests.py::classify_rows.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import httpx

from lib.resilience import CircuitBreaker, with_retry
from lib.system_one_llm_adapter import AdapterAnswerError, ask
from src.schema.app_config import SystemOneConfig
from src.schema.system_one import (
    LLM_ADAPTER_PROVIDER,
    ChoiceQuestion,
    NoulQuestion,
    Question,
    SystemOneResponse,
    questions_to_wire,
)

# How deep _unwrap looks for the payload: the body itself, body["result"],
# body["result"]["result"].
_MAX_ENVELOPE_DEPTH = 3
# How much of a provider's error explanation is quoted in the raised error.
_ERROR_DETAIL_CHARS = 300


class SystemOneResponseError(ValueError):
    """The provider answered 2xx, but the body carries no System One payload
    (or reports its own failure inside an envelope)."""


@dataclass
class SystemOneCallStats:
    """System One calls made, and how many raised: same shape and purpose as
    lib/llm_client.py::LLMCallStats."""

    calls: int = 0
    failures: int = 0


# Per-request/per-scenario call stats - read by agent/chat.py's turn-level
# TimingEvent and src/evaluation/agent_kpi.py. A ContextVar for the same
# reason lib/llm_client.py::current_llm_calls is one: concurrent requests must
# not share a counter. None (the default) means "not being counted".
current_system_one_calls: ContextVar[Optional[SystemOneCallStats]] = ContextVar(
    "current_system_one_calls", default=None
)


def _unwrap(body: Any) -> dict:
    """The System One payload inside a response body, whichever envelope it
    arrived in. A `success: false` envelope is reported with the provider's
    own errors rather than as a missing payload."""
    candidate = body
    for _ in range(_MAX_ENVELOPE_DEPTH):
        if not isinstance(candidate, dict):
            break
        if candidate.get("success") is False:
            raise SystemOneResponseError(f"provider reported failure: {candidate.get('errors')!r}")
        if "answers" in candidate:
            return candidate
        candidate = candidate.get("result")
    raise SystemOneResponseError("response body carries no 'answers' object")


def _error_detail(response: httpx.Response) -> str:
    """What the provider itself says about an error status, read from the
    message fields of its JSON body: Ollama's {"error": ...}, Cloudflare's
    {"errors": [{"message": ...}]}, a validation error's location and message.
    Only those fields: a validation error may echo the rejected request, and
    the text under evaluation must not reach a log through an error message."""
    try:
        body = response.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""

    parts: list[str] = []
    for key in ("error", "message", "errors", "detail"):
        value = body.get(key)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                message = item.get("message") or item.get("msg")
                location = item.get("loc")
                if isinstance(message, str):
                    where = ".".join(str(p) for p in location) if isinstance(location, list) else ""
                    parts.append(f"{where}: {message}" if where else message)
    return "; ".join(parts)[:_ERROR_DETAIL_CHARS]


def _raise_for_status(response: httpx.Response) -> None:
    """response.raise_for_status() with the provider's own explanation
    appended: a 422 names the field it rejects, and Ollama's 400 says whether
    the model or the context window is the problem, neither of which httpx's
    message carries. One line, so it reads as one log entry. Same exception
    type, request and response, so lib/resilience.py's retry rule reads it
    exactly as before."""
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        message = str(exc).splitlines()[0]
        detail = _error_detail(response)
        if detail:
            message = f"{message} — {detail}"
        raise httpx.HTTPStatusError(message, request=exc.request, response=exc.response) from exc


class SystemOneClient:
    """Async System One client (cfg: SystemOneConfig): evaluate() sends one typed-question
    request through the provider's wire adapter (native /v1/systemone, Cloudflare's envelope,
    or the LLM adapter) and returns the validated SystemOneResponse. Close with aclose()."""

    def __init__(
        self,
        cfg: SystemOneConfig,
        *,
        retry: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """`retry=False` makes every evaluate() a single attempt, so that it
        takes at most cfg.timeout: what agent/system_one.py needs, where the
        call is awaited inside a user's turn and a lost observation costs
        nothing. The classifier's callers keep the retry."""
        self.retry = retry
        self._provider = cfg.provider
        self._model = cfg.model
        self._account_id = cfg.account_id
        send = {
            "cloudflare": self._send_cloudflare,
            LLM_ADAPTER_PROVIDER: self._send_llm_adapter,
        }.get(cfg.provider, self._send_native)
        self._send = with_retry(send) if retry else send

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        self._http = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers=headers,
            timeout=cfg.timeout,
            transport=transport,
        )
        self._breaker = CircuitBreaker(
            max_failures=cfg.circuit_breaker_max_failures,
            cooldown_seconds=cfg.circuit_breaker_cooldown_seconds,
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def aclose(self) -> None:
        """Close the pooled httpx.AsyncClient; the client cannot be used afterwards."""
        await self._http.aclose()

    # ── Methods ───────────────────────────────────────────────────────────────

    async def evaluate(self, *, state: Any, questions: Mapping[str, Question]) -> SystemOneResponse:
        """One request: every question answered against the same `state`, in
        isolation from the others. `state` is a string or any JSON-serialisable
        structure. Raises ValueError before any network call if `questions`
        breaks a request-level limit (src/schema/system_one.py)."""
        wire_questions = questions_to_wire(questions)
        stats = current_system_one_calls.get()
        if stats is not None:
            stats.calls += 1
        try:
            return await self._breaker.call(lambda: self._send(state, wire_questions))
        except Exception:
            if stats is not None:
                stats.failures += 1
            raise

    async def evaluate_body(self, *, state: Any, questions: Mapping[str, Question]) -> Any:
        """One request, a single attempt, returning the provider's response
        body as it arrived: before any envelope is removed and without
        validating it. For src/evaluation/agent_system_one.py's --check,
        which reports the shape a route really answers in; evaluate() is what
        every other caller wants. Not counted, and not behind the breaker."""
        wire_questions = questions_to_wire(questions)
        post = {
            "cloudflare": self._post_cloudflare,
            LLM_ADAPTER_PROVIDER: self._post_llm_adapter,
        }.get(self._provider, self._post_native)
        return await post(state, wire_questions)

    async def _post_native(self, state: Any, questions: dict) -> Any:
        response = await self._http.post(
            "/v1/systemone",
            json={"model": self._model, "state": state, "questions": questions},
        )
        _raise_for_status(response)
        return response.json()

    async def _post_cloudflare(self, state: Any, questions: dict) -> Any:
        response = await self._http.post(
            f"/accounts/{self._account_id}/ai/run",
            json={"model": self._model, "input": {"state": state, "questions": questions}},
        )
        _raise_for_status(response)
        return response.json()

    async def _post_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        response = await self._http.post("/api/chat", json=body)
        _raise_for_status(response)
        return response.json()

    async def _post_llm_adapter(self, state: Any, questions: dict) -> dict[str, Any]:
        """The System One payload the generative LLM's reply maps onto. The
        adapter's own failures are raised as SystemOneResponseError, like any
        other answer that carries no usable payload."""
        try:
            return await ask(self._post_chat, self._model, state, questions)
        except AdapterAnswerError as exc:
            raise SystemOneResponseError(str(exc)) from exc

    async def _send_llm_adapter(self, state: Any, questions: dict) -> SystemOneResponse:
        return SystemOneResponse.model_validate(await self._post_llm_adapter(state, questions))

    async def _send_native(self, state: Any, questions: dict) -> SystemOneResponse:
        return SystemOneResponse.model_validate(_unwrap(await self._post_native(state, questions)))

    async def _send_cloudflare(self, state: Any, questions: dict) -> SystemOneResponse:
        return SystemOneResponse.model_validate(
            _unwrap(await self._post_cloudflare(state, questions))
        )


def _neutral_answer(question: Question) -> dict:
    """An answer carrying no information either way, for a question
    FakeSystemOneClient was given no canned answer for."""
    if isinstance(question, NoulQuestion):
        return {"type": "noul", "noul": 0.5}
    if isinstance(question, ChoiceQuestion):
        options = list(question.criteria)
        share = 1.0 / len(options)
        return {
            "type": "choice",
            "choice": options[0],
            "probabilities": {option: share for option in options},
            "confidence": 0.0,
        }
    levels = len(question.criteria)
    share = 1.0 / levels
    return {
        "type": "score",
        "score": (levels - 1) / 2,
        "probabilities": {str(level): share for level in range(levels)},
        "confidence": 0.0,
    }


class FakeSystemOneClient:
    """Test/benchmark double with the same evaluate() signature, answering
    instantly with no network call: the System One counterpart of
    lib/llm_client.py::FakeLLMClient. `answers` holds canned answers keyed by
    question id; any other question asked gets a neutral answer of its own
    type. `error`, when set, is raised instead."""

    def __init__(
        self,
        answers: Mapping[str, dict] | None = None,
        *,
        model: str = "fake-system-one",
        error: Exception | None = None,
    ) -> None:
        self._answers = dict(answers or {})
        self._model = model
        self._error = error
        self.calls: list[dict] = []

    async def evaluate(self, *, state: Any, questions: Mapping[str, Question]) -> SystemOneResponse:
        """Record the call in self.calls; raise `error` when one was given, else answer every
        question:
        its canned answer by question id, or a neutral answer of the question's own type
        (_neutral_answer). The response names the `model` given at construction."""
        self.calls.append({"state": state, "questions": dict(questions)})
        if self._error is not None:
            raise self._error
        return SystemOneResponse.model_validate(
            {
                "model": self._model,
                "answers": {
                    key: self._answers.get(key, _neutral_answer(question))
                    for key, question in questions.items()
                },
            }
        )

    async def aclose(self) -> None:
        """No-op: there is no connection to close."""
        pass
