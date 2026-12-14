"""
tools.py: LangGraph tools for the ITSM Orchestration Agent.

Five tools:

  detect_language          →  Lightweight lang detection, exposed as a
                              standalone tool so any node can call it
                              independently.

  predict_ticket           →  Calls the classification API with only the
                              user message: conversation history is
                              explicitly excluded.

  query_itsm_knowledge_base →  Searches ServiceNow's own Knowledge Management
                              API (sn_km_api) via lib/knowledge_client.py's
                              KnowledgeClient.search_articles: an
                              ITSM-contract lookup, not an external source
                              (ServiceNow's Knowledge Management REST API).
                              Named query_knowledge_graph until the
                              rename that made agent/nodes.py importable;
                              that fix also retired the sibling
                              query_ticket_kb tool entirely, since
                              TicketsClient.search_kb, the method it called,
                              was deliberately removed when the knowledge-base
                              call sites were reconciled (confirmed by
                              tests/lib/test_tickets_client.py::test_search_kb_removed).

  query_external_rag       →  Searches the genuinely external source (a
                              SharePoint-shaped stub, docker/mock-external-rag/)
                              via lib/external_rag_client.py's ExternalRagClient
                              (the RAG/KB query stub).
                              query_itsm_knowledge_base/query_external_rag are
                              the two independent lookups enrichment_node
                              (agent/nodes.py) fans out concurrently via
                              asyncio.gather, each result tagged with its
                              own `source` (src/schema/kg.py::KBArticle) so a
                              later analysis can tell which integration is
                              actually worth its cost.

  create_incident          →  Creates the ticket via lib/tickets_client.py's
                              TicketsClient: reused, not reimplemented (see
                              its own docstring below for why a fresh
                              instance per call, not the FastAPI-lifespan
                              singleton).

Base URLs come from src.config.app.cfg: the same module-level config
singleton app/main.py and agent/prediction.py already use, so there is only
ever one place config.yaml gets read from (see app/dependencies.py's
docstring: "Agent never import config or instantiate clients themselves",
these plain httpx/lib-client calls are the one deliberate exception, since
LangChain @tool functions aren't FastAPI endpoints and can't use Depends()).
"""

from __future__ import annotations

import logging

import httpx
from langchain_core.tools import tool
from langdetect import LangDetectException, detect_langs

from agent import settings
from agent.incidents import _format_conversation
from lib.external_rag_client import ExternalRagClient
from lib.knowledge_client import KnowledgeClient
from lib.tickets_client import TicketsClient
from src.config.app import cfg
from src.schema.app import CreateIncidentRequest, PredictRequest, PredictResponse
from src.schema.kg import KBArticle

_logger = logging.getLogger("agent")

_timeout = 15.0  # matches lib/model_client.py's ModelClient timeout
# A persistent httpx.AsyncClient, not lib/model_client.py::ModelClient --
# ModelClient's predict()/predict_with_history() send a different wire shape
# ({"text", "context"}) than PredictRequest's documented contract
# (text/language/conversation_history/session_id), and PredictRequest's
# shape must not change. Genuinely async and always awaited
# inside the graph's own running event loop (via classification_node), same
# lifecycle reasoning as _knowledge_client above -- a long-lived client is
# strictly better than a fresh one per call.
_model_http = httpx.AsyncClient(base_url=cfg.model.base_url, timeout=_timeout)


def model_http() -> httpx.AsyncClient:
    """The model service client, read at call time so a test that swaps _model_http for an
    in-process transport is honoured by every caller (agent/chat.py's /chat/backends too)."""
    return _model_http

# query_itsm_knowledge_base/query_external_rag are genuinely async and always
# run inside the graph's event loop (awaited from enrichment_node, itself
# awaited from graph.ainvoke()) - unlike create_incident's fresh-instance-per-
# call pattern below (which exists specifically to work around a
# sync-tool-calling asyncio.run() cross-event-loop hazard), there's no
# lifecycle mismatch to guard against here: a long-lived client per process,
# reused across many enrichment calls, is strictly better (connection
# pooling). Do not "fix" this to match create_incident's pattern - the two
# are deliberately different for different reasons.
_knowledge_client = KnowledgeClient(cfg.knowledge)
_external_rag_client = ExternalRagClient(cfg.external_rag)

# ---------------------------------------------------------------------------
# Tool 1 - Language detection
# ---------------------------------------------------------------------------


@tool
def detect_language(text: str) -> str:
    """
    Detects the ISO-639-1 language code of the given text, restricted to
    settings.SUPPORTED_LANGUAGES: the most probable of langdetect's candidates that is
    supported, and 'en' when none is or detection fails (text too short, no
    letters).

    Exposed as a standalone tool so any node can call it independently
    (e.g. language-aware sub-queue routing, logging, analytics).
    """
    try:
        candidates = detect_langs(text)  # most probable first
    except LangDetectException:
        return settings.DEFAULT_LANGUAGE
    return next(
        (c.lang for c in candidates if c.lang in settings.SUPPORTED_LANGUAGES), settings.DEFAULT_LANGUAGE
    )


@tool
async def predict_ticket(
    user_message: str, session_id: str | None = None, backend: str | None = None
) -> PredictResponse:
    """
    Calls the classification service with only the user's raw message.

    Conversation history is deliberately excluded: the model is trained
    on single-turn user descriptions, so passing the full chat log would
    degrade prediction quality. The caller (agent/nodes.py::classification_node)
    is expected to pass the progressively-distilled state["problem_description"],
    not the raw chat_log (single-turn distillation).

    Language input contract (was TBD, now resolved in the model-serving
    contract): forwarded via PredictRequest.language,
    a dedicated field. No tf/sh/uh model trained so far conditions on it: none
    of the training configs have a language axis today, so this is currently
    inert on the serving side, kept only so a future language-conditioned model
    doesn't need another contract change. Rejected alternatives: a token-prefix
    convention (would require retraining every existing checkpoint) and a
    per-language endpoint (multiplies deployments for no architectural benefit,
    since corpora are already multilingual by design).

    Async (since the LLM client was wired in): the sync
    httpx.post this used to make blocked the event loop for the duration of
    the call, inside a node that otherwise runs async throughout.

    Args:
        user_message:  The latest raw message from the user, unmodified.
        session_id:    Optional session ID forwarded for logging / correlation.
        backend:       The model-service backend the conversation chose (config
                       model.backends); None sends no backend, so the service's
                       default answers.

    Returns:
        The model service's PredictResponse, with detected_language filled in.
    """
    lang = detect_language.invoke({"text": user_message})  # ISO-639-1 code

    payload = PredictRequest(
        text=user_message,
        language=lang,
        conversation_history=None,  # explicitly excluded - see docstring
        session_id=session_id,
        # agent/uncertainty.py's distribution-shape check (classification_node)
        # needs the full probability vector, not just top-1 confidence.
        return_probs=True,
        backend=backend,
    )

    body = payload.model_dump(exclude_none=True)
    try:
        response = await _model_http.post("/predict", json=body)
    except httpx.RemoteProtocolError:
        # The server closed an idle keep-alive connection in the instant this
        # request reused it ("Server disconnected without sending a response").
        # /predict has no side effects, so one retry on a fresh connection is safe.
        response = await _model_http.post("/predict", json=body)
    response.raise_for_status()

    result = PredictResponse.model_validate(response.json())
    result.detected_language = lang  # carry lang forward for nodes to use
    return result


# ---------------------------------------------------------------------------
# Tool 3 - ITSM knowledge-base lookup (renamed and fixed so agent/nodes.py
# imports)
# ---------------------------------------------------------------------------


def _map_sn_km_article(raw: dict) -> KBArticle:
    """Maps a sn_km_api article (id/number/title/rank/score/snippet/link/fields,
    per ServiceNow's Knowledge Management REST API) onto KBArticle."""
    return KBArticle(
        article_id=raw.get("id", ""),
        title=raw.get("title") or "Untitled KB article",
        snippet=raw.get("snippet", ""),
        url=raw.get("link", ""),
        relevance_score=float(raw.get("score", 0.0)),
        source="itsm_kb",
    )


@tool
async def query_itsm_knowledge_base(query: str, top_k: int = 5) -> list[dict]:
    """
    Searches ServiceNow's own Knowledge Management API (sn_km_api) via
    lib/knowledge_client.py's KnowledgeClient.search_articles: reused, not
    reimplemented. This is an ITSM-contract lookup (ServiceNow's Knowledge Management REST API),
    not an external source: do not confuse this with a genuine external RAG
    integration (SharePoint/Confluence/etc.), which is a separate tool
    (query_external_rag) once it exists.

    Uses the long-lived _knowledge_client singleton (not a fresh instance
    per call): this tool is genuinely async and always awaited inside the
    graph's own running event loop (via enrichment_node), so there's no
    lifecycle mismatch to guard against the way create_incident's
    fresh-instance-per-call pattern below does: connection pooling is
    strictly better here.

    Args:
        query:  Natural language description of the problem.
        top_k:  Maximum number of articles to return.

    Returns:
        A list of KBArticle-shaped dicts (article_id/title/snippet/url/
        relevance_score/source), each tagged source="itsm_kb".
    """
    response = await _knowledge_client.search_articles(query, limit=top_k)
    return [_map_sn_km_article(a).model_dump() for a in response["result"]["articles"]]


# ---------------------------------------------------------------------------
# Tool 4 - External RAG lookup (the genuinely external source, distinct
# from the ITSM-contract lookup above)
# ---------------------------------------------------------------------------


def _map_sharepoint_result(row: dict) -> KBArticle:
    """Maps a SharePoint Search REST API-shaped row (Title/Path/
    HitHighlightedSummary/Rank/Score, per docker/mock-external-rag/app.py)
    onto KBArticle: a real translation, not a coincidence: this source's
    wire shape has nothing to do with the ITSM contract's id/title/snippet/
    link/score envelope query_itsm_knowledge_base speaks."""
    return KBArticle(
        article_id=row.get("Path", ""),
        title=row.get("Title") or "Untitled document",
        snippet=row.get("HitHighlightedSummary", ""),
        url=row.get("Path", ""),
        relevance_score=float(row.get("Score", 0.0)),
        source="external_rag",
    )


@tool
async def query_external_rag(query: str, top_k: int = 5) -> list[dict]:
    """
    Searches the genuinely external RAG source (a SharePoint-shaped stub,
    docker/mock-external-rag/) via lib/external_rag_client.py's
    ExternalRagClient: the second of enrichment_node's two independent
    lookups, fanned out concurrently alongside query_itsm_knowledge_base.
    This is NOT an ITSM-contract source: do not fold its results into
    query_itsm_knowledge_base's call site or conflate the two; each result
    carries its own `source` tag precisely so they stay distinguishable
    downstream (self-help logging in the feedback loop).

    Uses the long-lived _external_rag_client singleton, same lifecycle
    reasoning as _knowledge_client above.

    Args:
        query:  Natural language description of the problem.
        top_k:  Maximum number of documents to return.

    Returns:
        A list of KBArticle-shaped dicts (article_id/title/snippet/url/
        relevance_score/source), each tagged source="external_rag".
    """
    response = await _external_rag_client.search(query, top_k=top_k)
    rows = response["PrimaryQueryResult"]["RelevantResults"]["Table"]["Rows"]
    return [_map_sharepoint_result(row).model_dump() for row in rows]


# ---------------------------------------------------------------------------
# Tool 5 - Incident creation
# ---------------------------------------------------------------------------


async def _create_incident_async(request: CreateIncidentRequest) -> dict:
    """One-shot TicketsClient use: build, call, close, NOT the long-lived
    FastAPI-lifespan singleton (app/dependencies.py::get_tickets_client).
    dispatch_node (agent/ticket_nodes.py) is itself async and always runs inside the
    graph's event loop, so this is awaited directly with no asyncio.run()
    wrapper needed. A fresh client per dispatch call is still the right
    tradeoff: ticket creation is not a hot path, so paying for a new
    connection per call is fine, and it keeps this call independent of the
    long-lived query_itsm_knowledge_base/query_external_rag clients' pooled-
    connection lifecycle.

    Creates the incident, then folds conversation_history (if any) into a
    follow-up add_worknote() call; the ticketing system's contract has no work_notes field
    on create, mirroring agent/incidents.py's FastAPI POST / route exactly.

    The two calls' failures are NOT treated the same way. If add_worknote
    fails, the incident already exists in ITSM: letting that exception
    propagate (as it did before this fix) made dispatch_node report
    dispatched=False/itsm_ticket_id=None for a ticket that was, in fact,
    created, which is exactly the shape of bug that causes a duplicate ticket
    on any retry keyed off dispatched=False (agent-graph audit finding). So:
    create_incident failing still raises (no ticket exists, nothing to lose);
    add_worknote failing is caught here and folded into the returned record
    as a `_worknote_failed` flag instead, so the caller keeps the incidentId."""
    client = TicketsClient(cfg.tickets)
    try:
        record = (await client.create_incident(request.to_create_payload()))["data"]
        if request.conversation_history:
            note = _format_conversation(request.conversation_history, "[Bot Conversation]")
            try:
                record = (
                    await client.add_worknote(
                        partner_id=request.partner_id,
                        incident_id=record["incidentId"],
                        worknote=note,
                    )
                )["data"]
            except httpx.HTTPError as exc:
                _logger.warning(
                    "add_worknote failed for incident %s (ticket already created): %s",
                    record.get("incidentId"),
                    exc,
                )
                record = {**record, "_worknote_failed": True, "_worknote_error": str(exc)}
        return record
    finally:
        await client.aclose()


@tool
async def create_incident(request: CreateIncidentRequest) -> dict:
    """
    Creates the ITSM incident ticket via lib/tickets_client.py's
    TicketsClient: reused directly (auth header construction, the real
    ticketing-system /incident endpoint, and the conventions documented on
    TicketsClient.create_incident itself), not reimplemented here.
    _create_incident_async above already builds the wire payload
    (CreateIncidentRequest.to_create_payload()) and folds conversation_history
    into a follow-up add_worknote() call, so this tool is a thin pass-through.

    Args:
        request: The final CreateIncidentRequest (agent/ticket_nodes.py::dispatch_node
                 builds this from state["incident_request"] + the classifier's
                 predictions).

    Returns:
        The created incident record (the ticketing system's `data` field), which includes
        incidentId/number for state["itsm_ticket_id"].
    """
    return await _create_incident_async(request)
