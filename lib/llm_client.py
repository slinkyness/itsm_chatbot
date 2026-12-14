"""
lib/llm_client.py
──────────────────
LLMClient encapsulates every call made to the configured LLM provider, for
chat-flow summarization (agent/description.py::_llm_summarize_delta) and
clarifying-question generation (_llm_generate_clarifying_question).

Deliberately provider-agnostic: the project's stated goal is a local
self-hosted model to avoid per-token API cost, but the same interface must
switch to Anthropic/OpenAI/Gemini/Copilot via config alone, since API access
to all four is available too (see config.yaml.example's llm: block).
Two wire adapters cover every configured provider (LLMConfig.provider):

  "anthropic"                               -> Messages API (POST /v1/messages)
  "local" | "openai" | "gemini" | "copilot" -> OpenAI-compatible chat/completions
                                                (POST {base_url}/chat/completions)

complete() is the only method callers need: a single system+user prompt in,
plain text out. No streaming, no tool-calling: both LLM call sites in this
codebase (summarization, clarifying-question generation) are single-shot,
short-output completions.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional

import httpx

from lib.resilience import CircuitBreaker, with_retry
from src.schema.app_config import LLMConfig


@dataclass
class LLMCallStats:
    """Real LLM calls made, and how many raised (agent/nodes.py's callers catch
    the raise and fall back to the deterministic strategy, so this is the only
    place a fallback is visible)."""

    calls: int = 0
    failures: int = 0


# Per-request/per-scenario LLM call stats - read by agent/chat.py's turn-level
# TimingEvent (end-to-end HTTP latency) and src/evaluation/agent_kpi.py (the
# agent KPI evaluation harness). A ContextVar so concurrent requests don't
# share one counter - same rationale as agent/timing.py::current_node_path.
# None (the default) means "not being counted"; FakeLLMClient (below) never
# touches this, so test/benchmark runs are unaffected.
current_llm_calls: ContextVar[Optional[LLMCallStats]] = ContextVar(
    "current_llm_calls", default=None
)


class LLMClient:
    """Async LLM client for one configured provider (cfg: LLMConfig): x-api-key for
    "anthropic", Bearer api_key otherwise; a connection error, timeout or 5xx is retried
    once, and every call is guarded by a circuit breaker. Close with aclose()."""

    def __init__(
        self, cfg: LLMConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._provider = cfg.provider
        self._model = cfg.model
        self._reasoning_effort = cfg.reasoning_effort

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if cfg.provider == "anthropic":
            headers["x-api-key"] = cfg.api_key
            headers["anthropic-version"] = "2023-06-01"
        elif cfg.api_key:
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
        """Close the underlying HTTP connection pool."""
        await self._http.aclose()

    # ── Methods ───────────────────────────────────────────────────────────────

    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 300,
        temperature: float = 0.0,
    ) -> str:
        """Single-shot completion: one system prompt, one user prompt, plain
        text back. Raises httpx.HTTPStatusError on a non-2xx response and
        httpx.TransportError (e.g. ConnectError, TimeoutException) if the
        provider is unreachable: callers (agent/nodes.py) are responsible
        for falling back to the deterministic strategy on either, not this
        client. Also raises resilience.CircuitBreakerOpen while the breaker is open.
        `max_tokens` caps the reply length; `temperature` 0.0 keeps it deterministic.
        Counted in current_llm_calls when a counter is active."""
        stats = current_llm_calls.get()
        if stats is not None:
            stats.calls += 1
        try:
            if self._provider == "anthropic":
                return await self._breaker.call(
                    lambda: self._complete_anthropic(system, user, max_tokens, temperature)
                )
            return await self._breaker.call(
                lambda: self._complete_openai_compatible(system, user, max_tokens, temperature)
            )
        except Exception:
            if stats is not None:
                stats.failures += 1
            raise

    @with_retry
    async def _complete_anthropic(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> str:
        response = await self._http.post(
            "/v1/messages",
            json={
                "model": self._model,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        response.raise_for_status()
        body = response.json()
        return "".join(block["text"] for block in body["content"] if block.get("type") == "text")

    @with_retry
    async def _complete_openai_compatible(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        response = await self._http.post("/chat/completions", json=payload)
        response.raise_for_status()
        body = response.json()
        return body["choices"][0]["message"]["content"]


class FakeLLMClient:
    """Test/benchmark double with the same complete() signature, returning
    canned text instantly with no network call. Used by
    tests/agent/bench_graph_latency.py (no test or benchmark may call a real
    LLM provider) and by any unit test that needs a real LLMClient-shaped object rather
    than monkeypatching agent.settings.llm_client.complete directly."""

    def __init__(self, response: str = "Fake LLM response.") -> None:
        self._response = response
        self.calls: list[dict] = []

    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 300,
        temperature: float = 0.0,
    ) -> str:
        """Record the call (`system` and `user`) in self.calls and return the canned response;
        max_tokens and temperature are accepted for signature compatibility and ignored."""
        self.calls.append({"system": system, "user": user})
        return self._response

    async def aclose(self) -> None:
        """No-op: there is no connection to close."""
        pass
