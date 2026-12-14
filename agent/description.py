"""
agent/description.py
─────────────────────
Builds the text the classifier reads (problem_description) from the conversation.

The classifier is trained single-turn (agent/tools.py::predict_ticket takes one text;
conversation history is deliberately excluded). Each turn therefore APPENDS a short delta to
problem_description, rather than re-summarising the whole chat_log every turn (twice the LLM
calls for the same result) or concatenating raw turns (no compression). classification_node
reads only problem_description, never chat_log.

Two distillation strategies (settings.DISTILLATION_STRATEGY) produce the delta:

  "raw_append"     the turn's own text, verbatim: no LLM cost, no hallucination risk, the
                   weakest compression.
  "llm_summarize"  one LLM call, given the existing description as CONTEXT (so it does not
                   restate it) and the new turn, returns only what the turn adds, in the
                   customer's own words. Extractive, not free abstractive compression; a
                   delta with a word the message does not contain falls back to raw_append.

Both share one merge (merge_description). A description longer than the classifier's token
window is shortened from its oldest part (fit_description), so a customer's later answers
are always read.
"""

from __future__ import annotations

import logging

from agent import prompts, settings
from agent.answers import only_stated
from agent.state import AgentState
from agent.tools import detect_language
from src.config.app import cfg
from src.schema.app import ConversationTurn, PredictResponse

_logger = logging.getLogger("agent")


def last_user_message(chat_log: list[ConversationTurn]) -> str:
    """The latest user turn's text. Logs (and returns "") when chat_log has none: agent/chat.py
    always appends one, but chat_log can also be set through graph.aupdate_state."""
    for turn in reversed(chat_log):
        if turn.speaker == "user":
            return turn.message
    _logger.warning("last_user_message: chat_log has no speaker='user' turn -- %r", chat_log)
    return ""


def conversation_language(state: AgentState, user_message: str) -> tuple[str | None, bool]:
    """(language, locked). The language is taken from the first message long enough to detect
    reliably (settings.MIN_LANGUAGE_CHARS) and kept from then on, so a short later reply cannot
    change the language the assistant answers in. Until then each message is detected on its own."""
    known = state.get("detected_language")
    if state.get("language_locked"):
        return known, True
    text = user_message.strip()
    if not text:
        return known, False
    return detect_language.invoke({"text": text}), len(text) >= settings.MIN_LANGUAGE_CHARS


# ── Turn distillation ─────────────────────────────────────────────────────────


def _raw_append_delta(user_message: str, existing_summary: str) -> str:
    """ "raw_append": the turn's own text, verbatim (existing_summary is not needed)."""
    return user_message.strip()


def _unquoted(text: str) -> str:
    """A model answer without surrounding whitespace and the quotation marks a model adds anyway."""
    return text.strip().strip('"').strip()


async def _llm_summarize_delta(user_message: str, existing_summary: str) -> str:
    """ "llm_summarize": incremental delta extraction. existing_summary is passed as context
    only, never replaced: the result is still a delta that merge_description APPENDS (a full
    rolling replacement would double-count on every append). Falls back to raw_append on any
    failure, and when the model's text has a word the message does not (a translation, an
    inference, an English "I don't know"): the classifier then reads the customer's own words."""
    try:
        result = await settings.llm_client.complete(
            system=prompts.SUMMARIZE_DELTA_SYSTEM,
            user=prompts.SUMMARIZE_DELTA_USER.format(
                captured=existing_summary or prompts.NOTHING_CAPTURED_YET, message=user_message
            ),
            max_tokens=settings.DELTA_MAX_TOKENS,
        )
        delta = _unquoted(result)
        return delta if only_stated(delta, user_message) else _raw_append_delta(user_message, existing_summary)
    except Exception as exc:  # noqa: BLE001 -- any failure must fall back, never crash the turn
        _logger.warning("llm_summarize strategy failed (%s) — falling back to raw_append", exc)
        return _raw_append_delta(user_message, existing_summary)


async def extract_and_summarize(user_message: str, existing_description: str) -> str:
    """The delta of one turn under settings.DISTILLATION_STRATEGY (read at call time)."""
    if settings.DISTILLATION_STRATEGY == "llm_summarize":
        return await _llm_summarize_delta(user_message, existing_description)
    return _raw_append_delta(user_message, existing_description)


def merge_description(existing: str, delta_summary: str) -> str:
    """`existing` with `delta_summary` appended, cut to settings.MAX_DESCRIPTION_CHARS."""
    if not delta_summary:
        return existing
    merged = f"{existing}{settings.DESCRIPTION_JOINER}{delta_summary}" if existing else delta_summary
    return merged[: settings.MAX_DESCRIPTION_CHARS]


# ── Ticket title ──────────────────────────────────────────────────────────────


def truncated_title(description: str) -> str:
    """The description cut to settings.TITLE_MAX_CHARS: the title when no model writes one."""
    return description[: settings.TITLE_MAX_CHARS]


async def distill_short_description(description: str) -> str:
    """A ticket title written by the LLM from the description, instead of a blind cut that can
    end mid-sentence. Falls back to the cut when no provider is configured, or on any failure."""
    if not cfg.llm.provider:
        return truncated_title(description)
    try:
        title = (
            await settings.llm_client.complete(
                system=prompts.SHORT_DESCRIPTION_SYSTEM,
                user=description,
                max_tokens=settings.TITLE_MAX_TOKENS,
            )
        ).strip()
        return truncated_title(title) if title else truncated_title(description)
    except Exception as exc:  # noqa: BLE001 -- any failure must fall back, never crash the turn
        _logger.warning("LLM short_description distillation failed (%s) — falling back to truncation", exc)
        return truncated_title(description)


# ── Classifier window ─────────────────────────────────────────────────────────


def exceeds_window(response: PredictResponse) -> bool:
    """True when /predict reports more input tokens than the model's window: the end of the
    description (where a customer's later messages are) was not read."""
    return bool(
        response.input_tokens
        and response.max_input_tokens
        and response.input_tokens > response.max_input_tokens
    )


async def fit_description(state: AgentState, response: PredictResponse) -> str:
    """The description brought inside the classifier's token window by shortening its oldest
    part (the first message, i.e. the ticket text) and keeping everything the customer added
    afterwards word for word. Under "llm_summarize" the language model shortens it
    (prompts.FIT_SYSTEM); otherwise, or if that fails, it is cut at the estimated length. The
    length is estimated from the token count /predict just reported, since this process has no
    tokenizer of its own."""
    description = state["problem_description"]
    parts = [part for part in (state.get("turn_summaries") or []) if part]
    if not parts:
        return description
    first, later = parts[0], parts[1:]
    chars_per_token = len(description) / max(response.input_tokens or 1, 1)
    budget = int((response.max_input_tokens or 0) * chars_per_token * settings.FIT_MARGIN)
    room = budget - sum(len(part) + len(settings.DESCRIPTION_JOINER) for part in later)
    if room <= 0 or room >= len(first):
        return description

    shortened = first[:room]
    if settings.DISTILLATION_STRATEGY == "llm_summarize":
        try:
            candidate = _unquoted(
                await settings.llm_client.complete(
                    system=prompts.FIT_SYSTEM,
                    user=prompts.FIT_USER.format(room=room, text=first),
                    max_tokens=settings.FIT_MAX_TOKENS,
                )
            )
            if candidate:
                shortened = candidate[:room]
        except Exception as exc:  # noqa: BLE001 -- any failure must fall back, never crash the turn
            _logger.warning("LLM could not shorten the description (%s) — cutting it instead", exc)
    fitted = shortened
    for part in later:
        fitted = merge_description(fitted, part)
    return fitted
