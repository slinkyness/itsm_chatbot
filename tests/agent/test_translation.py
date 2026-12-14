"""
tests/agent/test_translation.py
──────────────────────────────────
Unit tests for agent/translation.py -- outgoing-reply translation (never the
user's own message, see that module's docstring for why). Fail-complete
style throughout (tests/conftest.py::checked), per tests/README_TESTS.md.
"""

import agent.settings as settings
import agent.translation as translation
from src.config.app import cfg
from tests.agent._shared import RaisingLLMClient
from tests.conftest import checked


class _FakeLLMClient:
    def __init__(self, response: str = "translated text"):
        self._response = response
        self.calls: list[dict] = []

    async def complete(self, *, system: str, user: str, max_tokens: int = 300, temperature: float = 0.0) -> str:
        self.calls.append({"system": system, "user": user})
        return self._response


async def test_translate_agent_message_no_op_cases(monkeypatch):
    monkeypatch.setattr(cfg.llm, "provider", "local")
    fake = _FakeLLMClient()
    violations: list[str] = []

    with checked(violations, "empty_text"):
        result = await translation.translate_agent_message("", "es", llm_client=fake)
        if result != "":
            violations.append(f"empty_text: expected '', got {result!r}")

    with checked(violations, "no_target_language"):
        result = await translation.translate_agent_message("hello", None, llm_client=fake)
        if result != "hello":
            violations.append(f"no_target_language: expected unchanged text, got {result!r}")

    with checked(violations, "target_is_english"):
        result = await translation.translate_agent_message("hello", "en", llm_client=fake)
        if result != "hello":
            violations.append(f"target_is_english: expected unchanged text, got {result!r}")

    with checked(violations, "no_llm_provider_configured"):
        monkeypatch.setattr(cfg.llm, "provider", "")
        result = await translation.translate_agent_message("hello", "es", llm_client=fake)
        if result != "hello":
            violations.append(f"no_llm_provider_configured: expected unchanged text, got {result!r}")
        monkeypatch.setattr(cfg.llm, "provider", "local")

    if fake.calls:
        violations.append(f"no-op cases must never call the LLM client, but got {len(fake.calls)} call(s)")

    if violations:
        raise AssertionError(
            f"Validation def translate_agent_message failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_translate_agent_message_translates_when_configured(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(cfg.llm, "provider", "local")
    fake = _FakeLLMClient("Hola, ¿en qué puedo ayudarte?")

    result = await translation.translate_agent_message(
        "Hi, how can I help you?", "es", llm_client=fake
    )

    with checked(violations, "return_llm_translated_text"):
        if not (result == "Hola, ¿en qué puedo ayudarte?"):
            violations.append("return_llm_translated_text: must return the LLM's translated text")
    with checked(violations, "exactly_one_llm_call_made"):
        if not (len(fake.calls) == 1):
            violations.append("exactly_one_llm_call_made: exactly one LLM call must be made")
    with checked(violations, "target_language_passed_llm"):
        if not ("es" in fake.calls[0]["user"]):
            violations.append("target_language_passed_llm: the target language must be passed to the LLM")

    if violations:
        raise AssertionError(
            f"Validation def translate_agent_message_translates_when_configured failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_translate_agent_message_falls_back_on_failure(monkeypatch):
    monkeypatch.setattr(cfg.llm, "provider", "local")

    result = await translation.translate_agent_message(
        "Hi, how can I help you?", "es", llm_client=RaisingLLMClient(RuntimeError("provider unreachable (test)"))
    )

    assert result == "Hi, how can I help you?", (
        "an LLM failure must fall back to the original English text, not crash or return empty"
    )


async def test_with_translation_wraps_and_skips_appropriately(monkeypatch):
    monkeypatch.setattr(cfg.llm, "provider", "local")
    fake = _FakeLLMClient("mensaje traducido")
    monkeypatch.setattr(settings, "llm_client", fake)
    violations: list[str] = []

    def _sync_node(state):
        return {"agent_message": "hello there", "other_field": 1}

    async def _async_node(state):
        return {"agent_message": "hello there"}

    def _node_without_agent_message(state):
        return {"dispatched": True}

    with checked(violations, "translates_sync_node_with_agent_message"):
        wrapped = translation.with_translation(_sync_node)
        result = await wrapped({"detected_language": "es"})
        if result["agent_message"] != "mensaje traducido":
            violations.append(f"translates_sync_node_with_agent_message: expected translation, got {result['agent_message']!r}")
        if result["other_field"] != 1:
            violations.append("translates_sync_node_with_agent_message: non-agent_message fields must survive untouched")

    with checked(violations, "translates_async_node_with_agent_message"):
        wrapped = translation.with_translation(_async_node)
        result = await wrapped({"detected_language": "es"})
        if result["agent_message"] != "mensaje traducido":
            violations.append(f"translates_async_node_with_agent_message: expected translation, got {result['agent_message']!r}")

    with checked(violations, "skips_when_language_is_english"):
        wrapped = translation.with_translation(_sync_node)
        result = await wrapped({"detected_language": "en"})
        if result["agent_message"] != "hello there":
            violations.append(f"skips_when_language_is_english: expected untranslated text, got {result['agent_message']!r}")

    with checked(violations, "skips_when_no_agent_message"):
        wrapped = translation.with_translation(_node_without_agent_message)
        result = await wrapped({"detected_language": "es"})
        if result.get("agent_message") is not None:
            violations.append("skips_when_no_agent_message: must not add an agent_message key that wasn't there")
        if result.get("dispatched") is not True:
            violations.append("skips_when_no_agent_message: the node's own fields must survive untouched")

    if violations:
        raise AssertionError(
            f"Validation def with_translation failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
