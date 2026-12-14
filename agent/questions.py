"""
agent/questions.py
───────────────────
The questions the agent asks.

Open questions (clarification_node, while the description is incomplete) come in two tiers,
chosen by settings.CLARIFICATION_STRATEGY: "templated" picks a fixed question per missing
field or unsure head (prompts.CLARIFICATION_TEMPLATES); "llm_question" rewords the SAME
target through the LLM for context-aware wording, falling back to the template on any failure
(a chat-bot with no fallback question is a worse failure mode than a generic one).

Closed questions (classification_node, for targets the classifier is unsure of) offer the
classifier's most probable labels as options, all targets in one message; the routing pair is
asked through the product and component questions of agent/routing.py's routing dialogue.
agent/answers.py reads the reply.
"""

from __future__ import annotations

import logging

from agent import prompts, settings
from agent.routing import routing_options, routing_pair_label
from agent.state import AgentState
from src.config.app import cfg
from src.schema.app import PredictResponse
from src.schema.chat import COMPONENT_TARGET, DIFFERENT_PRODUCT, NONE_OF_THESE, PRODUCT_TARGET, ROUTING_TARGET

_logger = logging.getLogger("agent")


# ── Open questions ────────────────────────────────────────────────────────────


def next_clarifying_question(state: AgentState) -> str:
    """ONE unresolved item per turn, not every gap at once. Missing mandatory fields come
    before low-confidence heads (nothing to classify while the description is empty);
    low-confidence heads are checked in sorted order so the choice is deterministic."""
    incident = state.get("incident_request")
    for field in settings.MANDATORY_FIELDS:
        if not (incident and getattr(incident, field, None)):
            return prompts.CLARIFICATION_TEMPLATES.get(field, prompts.GENERIC_CLARIFICATION)
    for head in sorted(state.get("low_confidence_heads", []) or []):
        if head in prompts.CLARIFICATION_TEMPLATES:
            return prompts.CLARIFICATION_TEMPLATES[head]
    return prompts.GENERIC_CLARIFICATION


async def _llm_clarifying_question(state: AgentState) -> str:
    """ "llm_question": next_clarifying_question's target reworded by the LLM. Which target to
    ask about is still decided by the template routing; the plain template is returned on any
    failure (unreachable provider, timeout, malformed response)."""
    target = next_clarifying_question(state)
    try:
        result = await settings.llm_client.complete(
            system=prompts.CLARIFYING_QUESTION_SYSTEM,
            user=prompts.CLARIFYING_QUESTION_USER.format(
                context=state.get("problem_description") or prompts.NOTHING_SAID_YET, target=target
            ),
            max_tokens=settings.QUESTION_MAX_TOKENS,
        )
        question = result.strip()
        return question[: settings.QUESTION_MAX_CHARS] if question else target
    except Exception as exc:  # noqa: BLE001 -- any failure must fall back, never crash the turn
        _logger.warning("llm_question strategy failed (%s) — falling back to templated", exc)
        return target


async def clarifying_question(state: AgentState) -> str:
    """The open question under settings.CLARIFICATION_STRATEGY (read at call time)."""
    if settings.CLARIFICATION_STRATEGY == "llm_question":
        return await _llm_clarifying_question(state)
    return next_clarifying_question(state)


# ── Closed questions ──────────────────────────────────────────────────────────


def _component_question(routing: dict) -> tuple[list[str], list[str], str]:
    """(option values, options shown, question) of COMPONENT_TARGET: the most likely valid
    components under the settled product, as "<product> > <component>" values shown by
    component name, plus DIFFERENT_PRODUCT when the product was the classifier's (not the
    customer's) choice."""
    product = routing.get("question_product") or ""
    under = [pair for pair in routing.get("valid_pairs") or [] if pair["l1"] == product]
    under = under[: cfg.agent.question_options]
    offered = [routing_pair_label(product, pair["l2"]) for pair in under]
    shown = [pair["l2"] for pair in under]
    if not routing.get("product_by_customer"):
        offered.append(DIFFERENT_PRODUCT)
        shown.append(DIFFERENT_PRODUCT)
    return offered, shown, prompts.COMPONENT_QUESTION.format(product=product)


def _product_question(routing: dict) -> tuple[list[str], list[str], str]:
    """(option values, options shown, question) of PRODUCT_TARGET: the most likely products that
    have valid pairs (best pair first, excluded products left out), each shown with its
    likeliest components, plus NONE_OF_THESE."""
    excluded = set(routing.get("excluded") or [])
    products: list[str] = []
    hints: dict[str, list[str]] = {}
    for pair in routing.get("valid_pairs") or []:
        if pair["l1"] in excluded:
            continue
        if pair["l1"] not in products:
            products.append(pair["l1"])
        hints.setdefault(pair["l1"], [])
        if len(hints[pair["l1"]]) < settings.PRODUCT_HINTS:
            hints[pair["l1"]].append(pair["l2"])
    products = products[: cfg.agent.question_options]
    shown = [prompts.PRODUCT_WITH_HINTS.format(product=p, components=", ".join(hints[p])) for p in products]
    return [*products, NONE_OF_THESE], [*shown, NONE_OF_THESE], prompts.PRODUCT_QUESTION


def closed_questions(
    heads: list[str], response: PredictResponse, routing: dict | None = None
) -> tuple[str, dict[str, list[str]], dict[str, str]]:
    """One message asking about every head in `heads`, each with the classifier's most probable
    labels as options (cfg.agent.question_options of them). Returns (message, head -> options
    offered, head -> question text); agent/answers.py reads the reply against the last two. A
    head whose prediction carries no label candidates (a pipeline without probabilities, the
    mock) is asked as an open question, with no options. The routing targets offer pairs,
    products or components of `routing` instead."""
    lines: list[str] = []
    options: dict[str, list[str]] = {}
    texts: dict[str, str] = {}
    for number, head in enumerate(heads, start=1):
        shown: list[str] | None = None  # what the customer sees, when it differs from the option values
        question = prompts.CLOSED_QUESTIONS.get(head, prompts.GENERIC_CLARIFICATION)
        if head == ROUTING_TARGET:
            offered = routing_options(routing or {})
        elif head == COMPONENT_TARGET:
            offered, shown, question = _component_question(routing or {})
        elif head == PRODUCT_TARGET:
            offered, shown, question = _product_question(routing or {})
        else:
            candidates = response.predictions[head].candidates or []
            offered = [c.label for c in candidates[: cfg.agent.question_options]]
        if len(offered) >= 2:
            line = prompts.QUESTION_WITH_OPTIONS.format(
                question=question, options=prompts.OPTION_JOINER.join(shown or offered)
            )
        else:
            offered = []
            question = prompts.CLARIFICATION_TEMPLATES.get(head, prompts.GENERIC_CLARIFICATION)
            line = question
        options[head] = offered
        texts[head] = question
        lines.append(f"{number}. {line}" if len(heads) > 1 else line)
    if len(heads) == 1:
        intro = prompts.CLOSED_INTRO_ONE
    else:
        intro = prompts.CLOSED_INTRO_MANY.format(count=len(heads))
    return "\n".join([intro, *lines, prompts.CLOSED_OUTRO]), options, texts
