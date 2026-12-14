"""
tests/agent/test_draft.py
────────────────────────────
Coverage for draft_node's review message: the ticket text dispatch_node files,
word for word, under a fixed preamble, with the knowledge-base snippets
underneath; no model writes any of it, and translation reaches the preamble
and the snippet lines but never the ticket text.
"""

from datetime import datetime, timezone

import agent.prompts as prompts
import agent.settings as settings
import agent.ticket_nodes as ticket_nodes
from agent.ticket_nodes import draft_node
from lib.llm_client import FakeLLMClient
from src.schema.app import ConversationTurn, CreateIncidentRequest, HeadPrediction
from tests.agent._shared import CONFIDENT_SCORE, FailIfCalledLLM
from tests.conftest import checked

_DESCRIPTION = "my vpn keeps dropping every few minutes since the update this morning"
_TITLE = "VPN connection drops repeatedly"
_SNIPPETS = ["Restart the VPN client.", "Check your network."]


def _turn(speaker: str, message: str) -> ConversationTurn:
    return ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(), speaker=speaker, message=message
    )


def _state(**overrides) -> dict:
    base = {
        "chat_log": [_turn("user", _DESCRIPTION)],
        "problem_description": _DESCRIPTION,
        "incident_request": CreateIncidentRequest(
            partner_id="p", description=_DESCRIPTION, short_description=_TITLE
        ),
        "predictions": {"type": HeadPrediction(label="network", class_id=1, confidence=CONFIDENT_SCORE)},
        "resolution_snippets": list(_SNIPPETS),
    }
    base.update(overrides)
    return base


async def test_review_shows_the_ticket_text_that_is_filed(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(ticket_nodes.cfg.llm, "provider", "local")
    monkeypatch.setattr(
        settings, "llm_client", FailIfCalledLLM("the review message is not model-written nor translated from English")
    )

    state = _state(detected_language="en")
    result = await draft_node(state)
    draft = result["draft_solution"]
    filed = ticket_nodes._ticket_request(state)

    with checked(violations, "preamble_first"):
        if not draft.startswith(prompts.REVIEW_PREAMBLE):
            violations.append(f"preamble_first: the message must open with the fixed preamble, got {draft!r}")
    with checked(violations, "title_and_description_verbatim"):
        for part in (filed.short_description, filed.description):
            if part not in draft:
                violations.append(f"title_and_description_verbatim: {part!r} must appear word for word, got {draft!r}")
    with checked(violations, "snippets_as_bullets"):
        for snippet in _SNIPPETS:
            if f"- {snippet}" not in draft:
                violations.append(f"snippets_as_bullets: {snippet!r} must be listed as a bullet, got {draft!r}")
    with checked(violations, "ticket_before_snippets"):
        if draft.find(filed.description) > draft.find(_SNIPPETS[0]):
            violations.append("ticket_before_snippets: the ticket text must come before the snippets")
    with checked(violations, "agent_message_mirrors_draft"):
        if result["agent_message"] != draft:
            violations.append("agent_message_mirrors_draft: agent_message must carry the same review message")

    if violations:
        raise AssertionError(
            f"Validation def draft_node review message failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_the_ticket_text_is_never_translated(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(ticket_nodes.cfg.llm, "provider", "local")
    translated = "TRANSLATED"
    fake = FakeLLMClient(translated)
    monkeypatch.setattr(settings, "llm_client", fake)

    result = await draft_node(_state(detected_language="de"))
    draft = result["draft_solution"]

    with checked(violations, "preamble_and_snippets_translated"):
        if len(fake.calls) != 2 or draft.count(translated) != 2:
            violations.append(
                "preamble_and_snippets_translated: the preamble and the snippet lines must each be "
                f"translated once, got {len(fake.calls)} call(s) and {draft!r}"
            )
    with checked(violations, "ticket_text_not_sent"):
        sent = [call["user"] for call in fake.calls if _DESCRIPTION in call["user"] or _TITLE in call["user"]]
        if sent:
            violations.append(f"ticket_text_not_sent: the ticket text must not reach translation, got {sent!r}")
    with checked(violations, "ticket_text_shown_verbatim"):
        if _DESCRIPTION not in draft or _TITLE not in draft:
            violations.append(f"ticket_text_shown_verbatim: the ticket text must be shown as filed, got {draft!r}")

    if violations:
        raise AssertionError(
            f"Validation def draft_node translation failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_a_title_cut_from_the_description_is_not_repeated(monkeypatch):
    monkeypatch.setattr(ticket_nodes.cfg.llm, "provider", "")
    # No incident_request: dispatch_node's fallback, whose title is the description's start.
    state = _state(incident_request=None, resolution_snippets=[])
    result = await draft_node(state)

    assert result["draft_solution"].count(_DESCRIPTION[:40]) == 1, (
        "a title that only repeats the start of the description must not be shown twice, "
        f"got {result['draft_solution']!r}"
    )
