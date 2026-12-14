"""
lib/knowledge_client.py
───────────────────────
KnowledgeClient encapsulates calls to ServiceNow's Knowledge Management API
(sn_km_api), ServiceNow's public Knowledge Management REST API.

Service contract:
  GET /api/sn_km_api/knowledge/articles?query=...&filter=...&fields=...&kb=...&language=...&limit=...&offset=...
  Response: {"result": {"meta": {start, end, count, ...}, "articles": [
    {"id", "number", "title", "rank", "score", "snippet", "link", "fields"}, ...
  ]}}
"""

from __future__ import annotations

from base64 import b64encode

import httpx

from lib.resilience import CircuitBreaker, with_retry
from src.schema.app_config import KnowledgeConfig


class KnowledgeClient:
    """Async client of sn_km_api (cfg: KnowledgeConfig, Basic auth, 15 s timeout), with retry
    and a circuit breaker; close with aclose()."""

    def __init__(
        self, cfg: KnowledgeConfig, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        encoded = b64encode(f"{cfg.auth.username}:{cfg.auth.password}".encode()).decode()
        self._http = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Basic {encoded}",
            },
            timeout=15.0,
            transport=transport,
        )
        self._breaker = CircuitBreaker(
            max_failures=cfg.circuit_breaker_max_failures,
            cooldown_seconds=cfg.circuit_breaker_cooldown_seconds,
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def aclose(self) -> None:
        """Close the pooled httpx.AsyncClient; app/main.py's lifespan calls it at shutdown."""
        await self._http.aclose()

    # ── Methods ───────────────────────────────────────────────────────────────

    async def search_articles(
        self,
        query: str,
        *,
        filter: str | None = None,
        fields: str | None = None,
        kb: str | None = None,
        language: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict:
        """
        GET /api/sn_km_api/knowledge/articles

        Args:
            query:    Natural language search query
            filter:   ServiceNow-style filter expression
            fields:   Comma-separated extra fields to include per article
            kb:       Restrict to a specific knowledge base sys_id
            language: ISO-639-1 language code
            limit:    Page size
            offset:   Pagination offset

        Returns:
            The raw {"result": {"meta": {...}, "articles": [...]}} envelope --
            caller unwraps ["result"].
        """
        params = {
            "query": query,
            "filter": filter,
            "fields": fields,
            "kb": kb,
            "language": language,
            "limit": limit,
            "offset": offset,
        }
        return await self._breaker.call(
            lambda: self._get_articles({k: v for k, v in params.items() if v is not None})
        )

    @with_retry
    async def _get_articles(self, params: dict) -> dict:
        response = await self._http.get("/api/sn_km_api/knowledge/articles", params=params)
        response.raise_for_status()
        return response.json()
