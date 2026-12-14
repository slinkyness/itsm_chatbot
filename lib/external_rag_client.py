"""
lib/external_rag_client.py
────────────────────────────
ExternalRagClient encapsulates every call made to the external RAG source's
SharePoint-shaped mock (docker/mock-external-rag/): the genuinely external
knowledge source the agent's knowledge lookup queries,
kept separate from lib/knowledge_client.py's ITSM-contract sn_km_api client.
Same construction pattern as KnowledgeClient/TicketsClient.

Expected contract, see docker/mock-external-rag/app.py:
  POST /_api/search/query
  Request:  {"querytext": "...", "rowlimit": 5}
  Response: {"PrimaryQueryResult": {"RelevantResults": {"RowCount": N,
             "Table": {"Rows": [{"Title", "Path", "HitHighlightedSummary",
             "Rank", "Score"}, ...]}}}}
"""

from __future__ import annotations

from base64 import b64encode

import httpx

from lib.resilience import CircuitBreaker, with_retry
from src.schema.app_config import ExternalRagConfig


class ExternalRagClient:
    """Async client of the external RAG search (cfg: ExternalRagConfig; Basic auth only when a
    username is set), with retry and a circuit breaker; close with aclose()."""

    def __init__(
        self, cfg: ExternalRagConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if cfg.auth.username:
            encoded = b64encode(f"{cfg.auth.username}:{cfg.auth.password}".encode()).decode()
            headers["Authorization"] = f"Basic {encoded}"

        self._http = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers=headers,
            timeout=15.0,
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

    async def search(self, query: str, *, top_k: int = 5) -> dict:
        """POST /_api/search/query: returns the raw SharePoint-shaped
        envelope; mapping to KBArticle is the caller's job
        (agent/tools.py::_map_sharepoint_result)."""
        return await self._breaker.call(lambda: self._post_search(query, top_k))

    @with_retry
    async def _post_search(self, query: str, top_k: int) -> dict:
        response = await self._http.post(
            "/_api/search/query", json={"querytext": query, "rowlimit": top_k}
        )
        response.raise_for_status()
        return response.json()
