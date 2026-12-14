"""
agent/nodes.py
───────────────
The conversation nodes of the ITSM orchestration agent, up to the self-help offer:
clarification, classification, enrichment and self-help. The ticket nodes (draft, review,
dispatch, escalation) are in agent/ticket_nodes.py.

Wired together by agent/graph.py::build_graph(); the shared state is agent/state.py::AgentState.
How a turn becomes classifier text is agent/description.py, which questions are asked
agent/questions.py, the (l1, l2) routing check agent/routing.py.

LLM boundary: asking the next question and condensing a turn are LLM-driven judgment calls,
behind a provider-agnostic client (settings.llm_client; provider chosen in config.yaml's llm:
block). Every LLM-backed step catches any failure and falls back to its deterministic sibling
rather than raising.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

from agent import description, prompts, routing, settings
from agent.answers import is_non_answer, read_reply
from agent.feedback_log import log_event
from agent.questions import clarifying_question, closed_questions
from agent.state import AgentState, confidence_threshold
from agent.system_one import INTAKE, KB_RELEVANCE, system_one_evaluate
from agent.tools import predict_ticket, query_external_rag, query_itsm_knowledge_base
from agent.uncertainty import calibrated_response
from src.config.app import cfg
from src.schema.app import CreateIncidentRequest, PredictResponse
from src.schema.kg import KBArticle

_logger = logging.getLogger("agent")

# ---------------------------------------------------------------------------
# 1. Clarification
# ---------------------------------------------------------------------------


def _is_complete(text: str) -> bool:
    """The completeness rule: enough characters AND enough words (settings)."""
    stripped = text.strip()
    return (
        len(stripped) >= settings.MIN_DESCRIPTION_CHARS
        and len(stripped.split()) >= settings.MIN_DESCRIPTION_WORDS
    )


async def clarification_node(state: AgentState) -> dict:
    """Distil the latest user turn into problem_description and build a CreateIncidentRequest
    once the description is complete; otherwise ask for it (agent/questions.py).

    A message that follows closed questions is their answer, not more ticket text:
    agent/answers.py reads which option it chooses per target, and only what it adds about the
    problem itself (`detail`) joins the description. A chosen option or an "I don't know" is
    not text the classifier was trained on."""
    user_message = description.last_user_message(state["chat_log"])
    detected_language, language_locked = description.conversation_language(state, user_message)

    pending = list(state.get("pending_heads") or [])
    confirmed = dict(state.get("confirmed_labels") or {})
    unconfirmed = list(state.get("unconfirmed_heads") or [])
    routing_update: dict | None = None
    routing_excluded = list(state.get("routing_excluded") or [])
    asked_heads = list(state.get("asked_heads") or [])
    if pending:
        offered = state.get("question_options") or {}
        reading = await read_reply(
            user_message,
            {head: list(offered.get(head) or []) for head in pending},
            state.get("question_texts") or {},
            state,
        )
        confirmed.update(reading.labels)
        routing_update = routing.apply_routing_answers(
            state, confirmed, unconfirmed, asked_heads, routing_excluded
        )
        unconfirmed += [h for h in reading.unclear if h not in unconfirmed]
        delta_summary = reading.detail
    elif state.get("problem_description") and is_non_answer(user_message):
        # "I don't know" in answer to an open question adds nothing to the description.
        delta_summary = ""
    else:
        delta_summary = await description.extract_and_summarize(
            user_message, state.get("problem_description", "")
        )
    new_description = description.merge_description(state.get("problem_description", ""), delta_summary)

    fields_complete = _is_complete(new_description)
    incident_request = (
        CreateIncidentRequest(
            partner_id=cfg.tickets.partner_id,
            channel=settings.INCIDENT_CHANNEL,
            short_description=await description.distill_short_description(new_description),
            description=new_description,
            conversation_history=list(state["chat_log"]),
        )
        if fields_complete
        else state.get("incident_request")
    )

    # Only the missing description is asked for here, against THIS turn's result. Questions
    # about a target the classifier is unsure of are classification_node's: it knows this
    # turn's prediction and asks about every such target at once.
    this_turn: AgentState = {
        **state,
        "incident_request": incident_request,
        "fields_complete": fields_complete,
        "low_confidence_heads": [],
    }
    agent_message = None if fields_complete else await clarifying_question(this_turn)

    # Observation only (agent/system_one.py): nothing returned below depends on it.
    await system_one_evaluate(
        INTAKE,
        node="clarification",
        graph_state=state,
        turn_count=state.get("turn_count", 0) + 1,
        rule_outcome={
            "fields_complete": fields_complete,
            "question_asked": agent_message is not None,
            "low_confidence_heads": list(state.get("low_confidence_heads") or []),
        },
        user_message=user_message,
        problem_description=new_description,
        condensed_delta=delta_summary if settings.DISTILLATION_STRATEGY == "llm_summarize" else None,
    )

    result = {
        "problem_description": new_description,
        "turn_summaries": [*state.get("turn_summaries", []), delta_summary],
        "turn_sources": [*state.get("turn_sources", []), "reply" if pending else "message"],
        "fields_complete": fields_complete,
        "incident_request": incident_request,
        # .get(..., 0): a new thread's first invoke seeds only chat_log/session_id, and the
        # TypedDict has no default for this field.
        "turn_count": state.get("turn_count", 0) + 1,
        "agent_message": agent_message,
        "detected_language": detected_language,
        "language_locked": language_locked,
        "awaiting_detail": False,
        "pending_heads": [],
        "confirmed_labels": confirmed,
        "unconfirmed_heads": unconfirmed,
    }
    if routing_update is not None:
        result["routing"] = routing_update
    if routing_excluded != list(state.get("routing_excluded") or []):
        result["routing_excluded"] = routing_excluded
    if asked_heads != list(state.get("asked_heads") or []):
        result["asked_heads"] = asked_heads
    return result


# ---------------------------------------------------------------------------
# 2. Classification
# ---------------------------------------------------------------------------


async def _predict(state: AgentState) -> tuple[str, PredictResponse]:
    """(description, response): the description classified, and shortened and classified once
    more when it exceeds the model's token window (the end, where a customer's later messages
    are, would not be read)."""
    text = state["problem_description"]
    backend = state.get("model_backend")
    response = await predict_ticket.ainvoke({"user_message": text, "backend": backend})
    if description.exceeds_window(response):
        fitted = await description.fit_description(state, response)
        if fitted != text:
            text = fitted
            response = await predict_ticket.ainvoke({"user_message": text, "backend": backend})
    return text, response


def _open_heads(response: PredictResponse, confirmed: dict[str, str]) -> list[str]:
    """Targets the classifier leaves open. A target the customer has settled is not the
    classifier's to decide. Any other is open when its calibrated top-1 confidence is below its
    cost-rule threshold (agent/state.py::confidence_threshold), or missing ("no signal", not
    "certain"). A threshold of 0 means the target is never asked."""
    return [
        head
        for head, pred in response.predictions.items()
        if head not in confirmed and (pred.confidence is None or pred.confidence < confidence_threshold(head))
    ]


async def classification_node(state: AgentState) -> dict:
    """Classify problem_description via predict_ticket, decide which targets are open, check
    the routing pair, and ask about every open target not asked yet, in one message.

    A model-service failure (any httpx.HTTPError: a dropped connection is neither a connect
    error nor a timeout) is logged and routes to escalation through classification_error
    (agent/graph.py::route_after_classification) instead of crashing the turn."""
    try:
        text, response = await _predict(state)
    except httpx.HTTPError as exc:
        await log_event(
            state, "classification_failed", original_predictions={}, reason=str(exc), reason_kind="technical"
        )
        return {
            "predictions": {},
            "low_confidence_heads": [],
            "low_confidence_reason": None,
            "pending_heads": [],
            "classification_error": str(exc),
            "agent_message": prompts.CLASSIFICATION_FAILED,
        }

    response = routing.without_derived_heads(response)
    # The probabilities are temperature-scaled first, so the cost-rule gate below (and the
    # routing pair score) reads calibrated values.
    response = calibrated_response(response)
    confirmed = state.get("confirmed_labels") or {}
    low_confidence_heads = _open_heads(response, confirmed)

    # For a corpus with l1/l2 heads the pair is checked against Squid's routing table and
    # decided as one target instead of two independent heads (agent/routing.py).
    pair = await routing.check_routing(state, response, confirmed)
    if pair is not None and pair["status"] == "open":
        pair = await routing.routing_tie_break(state, text, pair)
    if pair is not None and pair["status"] != "unavailable":
        low_confidence_heads = [h for h in low_confidence_heads if h not in settings.PAIR_HEADS]
        if pair["status"] == "open":
            pair = routing.routing_question(state, pair, response, confirmed)
            low_confidence_heads.append(pair["target"])

    low_confidence_reason = (
        f"Low confidence on: {', '.join(sorted(low_confidence_heads))}" if low_confidence_heads else None
    )

    # A target is asked once: if it is still open after the reply, route_after_classification
    # hands the ticket over for manual submission instead of asking again.
    asked = list(state.get("asked_heads") or [])
    to_ask = [head for head in low_confidence_heads if head not in asked]
    # The options of a closed question are only as good as the text they were predicted from:
    # a thin description is asked to be filled out first, once.
    awaiting_detail = bool(
        to_ask
        and not state.get("asked_for_detail")
        and len(text.split()) < cfg.agent.min_words_before_options
    )
    agent_message: str | None
    if awaiting_detail:
        to_ask = []
        agent_message, options, texts = prompts.MORE_DETAIL_QUESTION, {}, {}
    else:
        agent_message, options, texts = closed_questions(to_ask, response, pair) if to_ask else (None, {}, {})

    result = {
        "corpus": response.corpus,
        "model_arch": response.arch,
        "model_family": response.model_family,
        "predictions": response.predictions,
        "low_confidence_heads": low_confidence_heads,
        "low_confidence_reason": low_confidence_reason,
        "asked_heads": asked + to_ask,
        "asked_for_detail": bool(state.get("asked_for_detail")) or awaiting_detail,
        "awaiting_detail": awaiting_detail,
        "pending_heads": to_ask,
        "question_options": options,
        "question_texts": texts,
        "agent_message": agent_message,
    }
    if pair is not None:
        result["routing"] = pair
    if text != state["problem_description"]:
        result["problem_description"] = text
    return result


# ---------------------------------------------------------------------------
# 3. Enrichment
# ---------------------------------------------------------------------------


def relevant_articles(state: AgentState) -> list[KBArticle]:
    """The retrieved articles scored at or above cfg.agent.self_help_min_relevance: the only
    ones the customer is shown."""
    return [
        article
        for article in state.get("kb_articles") or []
        if article.relevance_score >= cfg.agent.self_help_min_relevance
    ]


def _merge_kb_results(*results: list[dict] | BaseException) -> list[KBArticle]:
    """Every source's articles, skipping (logging, not raising) a source that failed: one
    degraded knowledge source does not block ticket creation."""
    articles: list[KBArticle] = []
    for result in results:
        if isinstance(result, BaseException):
            _logger.warning("Knowledge source failed: %s", result)
            continue
        articles.extend(KBArticle(**a) for a in result)
    return articles


async def enrichment_node(state: AgentState) -> dict:
    """Knowledge lookup for problem_description: the ticketing system's knowledge base and the
    external RAG source, queried concurrently. Returns {"kb_articles": every merged article,
    "resolution_snippets": snippets of the relevant ones}, and records one System One
    observation for each of the first settings.KB_TOP_K articles."""
    query = state["problem_description"]
    kb_result: list[dict] | BaseException
    rag_result: list[dict] | BaseException
    kb_result, rag_result = await asyncio.gather(
        query_itsm_knowledge_base.ainvoke({"query": query, "top_k": settings.KB_TOP_K}),
        query_external_rag.ainvoke({"query": query, "top_k": settings.KB_TOP_K}),
        return_exceptions=True,
    )
    kb_articles = _merge_kb_results(kb_result, rag_result)
    # Every retrieved article stays in kb_articles for the record; only relevant ones are shown.
    resolution_snippets = [
        a.snippet for a in kb_articles if a.relevance_score >= cfg.agent.self_help_min_relevance
    ]

    # Observation only: one request per article, next to route_after_enrichment's own rule.
    self_help_offer_due = bool(kb_articles) and not state.get("self_help_offered")
    await asyncio.gather(
        *(
            system_one_evaluate(
                KB_RELEVANCE,
                node="enrichment",
                graph_state=state,
                rule_outcome={
                    "articles_returned": len(kb_articles),
                    "self_help_offer_due": self_help_offer_due,
                    "article_rank": rank,
                    "article_id": article.article_id,
                    "source": article.source,
                    "relevance_score": article.relevance_score,
                },
                problem_description=query,
                article=article,
            )
            for rank, article in enumerate(kb_articles[: settings.KB_TOP_K])
        )
    )
    return {"kb_articles": kb_articles, "resolution_snippets": resolution_snippets}


# ---------------------------------------------------------------------------
# 4. Self-help offer
# ---------------------------------------------------------------------------


def self_help_present_node(state: AgentState) -> dict:
    """Runs when route_after_enrichment decides self-help is worth offering: lists the relevant
    articles in agent_message, then the graph pauses (interrupt_before=["self_help_review"]) for
    the user's yes/no."""
    lines = [prompts.SELF_HELP_INTRO]
    for article in relevant_articles(state)[: settings.KB_TOP_K]:
        lines.append(
            prompts.SELF_HELP_ARTICLE.format(title=article.title, source=article.source, snippet=article.snippet)
        )
    lines.append(prompts.SELF_HELP_OUTRO)
    return {
        "agent_message": "\n".join(lines),
        "self_help_offered": True,
        "self_help_offered_at_turn": state.get("turn_count", 0),
    }


async def self_help_review_node(state: AgentState) -> dict:
    """The pause marker for the self-help yes/no; logs the outcome once the user has answered
    (self_help_resolved injected by agent/chat.py). LangGraph runs it only after its
    interrupt_before gate, so once per resume."""
    resolved = state.get("self_help_resolved")
    if resolved is None:
        return {}
    await log_event(
        state,
        "self_help_resolved" if resolved else "self_help_declined",
        articles_shown=state.get("kb_articles") or [],
        turn_count_at_offer=state.get("self_help_offered_at_turn"),
    )
    return {}
