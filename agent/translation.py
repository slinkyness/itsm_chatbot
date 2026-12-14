"""
agent/translation.py
──────────────────────
Translates OUTGOING agent replies into the user's own language, never the
reverse. User messages are never translated before classification/
summarization: agent/tools.py::predict_ticket's own docstring is explicit
that the classifier is multilingual-trained, so translating the user's text
to English first would only add an LLM call and a failure mode for no gain.

Mirrors the LLM-with-deterministic-fallback shape of agent/description.py and
agent/questions.py: any failure
(unreachable provider, timeout, malformed response) falls back to the
original, untranslated text: an English reply is a better failure mode than
a crashed turn or a blank message.

Wiring: with_translation(fn) wraps a node the same way agent/timing.py's
time_node does (module docstring there explains why sync/async both need
support), composed in agent/graph.py alongside time_node, e.g.
time_node("classification", with_translation(classification_node)) -- applied
only to the nodes that actually set agent_message (clarification,
classification, self_help_present, escalation). draft_node calls
translate_agent_message itself, on every part of its message but the ticket
text, which is shown as it will be filed. Unlike time_node, with_translation's own wrapper
is always async (translation needs to await an LLM call even when the
wrapped node itself is sync, e.g. self_help_present_node) -- this is safe:
agent/graph.py's own docstring notes LangGraph runs sync and async nodes
identically via ainvoke().
"""

from __future__ import annotations

import asyncio
import logging
from typing import Callable

from agent import prompts, settings
from agent.state import AgentState
from lib.llm_client import LLMClient
from src.config.app import cfg

_logger = logging.getLogger("agent")

async def translate_agent_message(
    text: str, target_language: str | None, *, llm_client: LLMClient | None = None
) -> str:
    """No-op (returns text unchanged) when there's nothing to translate:
    empty text, no detected/target language, English, or no LLM provider
    configured. Falls back to the original text on any translation failure."""
    if not text or not target_language or target_language == settings.DEFAULT_LANGUAGE or not cfg.llm.provider:
        return text
    client = llm_client or settings.llm_client
    try:
        translated = (
            await client.complete(
                system=prompts.TRANSLATE_SYSTEM,
                user=prompts.TRANSLATE_USER.format(language=target_language, text=text),
                max_tokens=settings.TRANSLATION_MAX_TOKENS,
            )
        ).strip()
        return translated or text
    except Exception as exc:  # noqa: BLE001 -- any failure must fall back, never crash the turn
        _logger.warning("Translation to %r failed (%s) — falling back to original text", target_language, exc)
        return text


def with_translation(fn: Callable) -> Callable:
    """Wraps a node callable so its returned agent_message (if any) is
    translated per state["detected_language"] before the caller sees it.
    Always returns an async wrapper regardless of fn's own sync/async-ness
    -- see module docstring."""

    async def _wrapper(state: AgentState) -> dict:
        result = fn(state)
        if asyncio.iscoroutine(result):
            result = await result
        agent_message = result.get("agent_message")
        if agent_message:
            # The node's own result first: clarification_node sets the language
            # in the same step that may produce the first reply.
            translated = await translate_agent_message(
                agent_message, result.get("detected_language") or state.get("detected_language")
            )
            if translated != agent_message:
                result = {**result, "agent_message": translated}
        return result

    return _wrapper
