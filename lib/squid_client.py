"""
lib/squid_client.py
────────────────────
SquidClient encapsulates calls to Squid's config-driven CMDB data API
(the Squid API (https://docs.arc46.io/squid/usage/api-call)), used for
support-org routing.

Responsibilities:
  - Owns a long-lived httpx.AsyncClient, Basic auth (all three ITSM contracts name Basic)
  - get_data() is a generic passthrough over every documented query param
  - routing_pairs()/verify_routing() read the support-org routing table
    (cfg.routing_config_name): one row per valid L1/L2 combination, with the
    assignment group it routes to. The field names (l1, l2, assignment_group)
    and the `fieldINa,b` operator follow the mock's ServiceNow-style
    encodedQuery; the real table's shape is still unconfirmed, so this is the one place to change when it is.

Timeout: the contract recommends read timeouts of at least 900 seconds for
large exports -- much longer than TicketsClient/KnowledgeClient's timeouts.
429/202 handling: not implemented, a settled decision (full
behavioral fidelity isn't worth building while this stays a permanent mock).
"""

from __future__ import annotations

from base64 import b64encode
from typing import Sequence

import httpx

from src.schema.app_config import SquidConfig


class SquidClient:
    """Async client of the Squid data API (cfg: SquidConfig, Basic auth, 900 s default
    timeout); close with aclose()."""

    def __init__(
        self,
        cfg: SquidConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 900.0,
    ) -> None:
        self._routing_config_name = cfg.routing_config_name
        encoded = b64encode(f"{cfg.auth.username}:{cfg.auth.password}".encode()).decode()
        self._http = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Basic {encoded}",
            },
            timeout=timeout,
            transport=transport,
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def aclose(self) -> None:
        """Close the pooled httpx.AsyncClient; app/main.py's lifespan calls it at shutdown."""
        await self._http.aclose()

    # ── Internal request helper ───────────────────────────────────────────────

    async def _request(self, method: str, path: str, *, params: dict | None = None) -> dict:
        response = await self._http.request(
            method=method.upper(),
            url=path,
            params={k: v for k, v in (params or {}).items() if v is not None},
        )
        response.raise_for_status()
        return response.json()

    # ── Data ──────────────────────────────────────────────────────────────────

    async def get_data(
        self,
        config_name: str,
        *,
        encoded_query: str | None = None,
        sys_id: str | None = None,
        limit: int | None = None,
        updated_since: str | None = None,
        filter_on_tags: str | None = None,
        filter_on_teams: str | None = None,
        relations: list[str] | None = None,
        show_blank: bool | None = None,
        show_tags: bool | None = None,
        show_config: bool | None = None,
        meta_data: bool | None = None,
        preserve_prefix: bool | None = None,
        lenient: bool | None = None,
    ) -> dict:
        """
        GET /api/x_a46gh_squidx/v1/data/{configName}

        Generic passthrough over every documented query param. Returns the
        raw {"metadata": {...}, "data": [...], "relations": {}, "referenced": {}}
        envelope -- caller unwraps.
        """
        params = {
            "encodedQuery": encoded_query,
            "sys_id": sys_id,
            "limit": limit,
            "updatedSince": updated_since,
            "filterOnTags": filter_on_tags,
            "filterOnTeams": filter_on_teams,
            "relations": ",".join(relations) if relations else None,
            "showBlank": show_blank,
            "showTags": show_tags,
            "showConfig": show_config,
            "metaData": meta_data,
            "preservePrefix": preserve_prefix,
            "lenient": lenient,
        }
        return await self._request(
            "GET", f"/api/x_a46gh_squidx/v1/data/{config_name}", params=params
        )

    async def routing_pairs(self, l1_values: Sequence[str]) -> dict[tuple[str, str], dict]:
        """
        Every valid (l1, l2) combination under the given L1 values, mapped to
        its routing row ({"sys_id", "name", "assignment_group"}, a missing
        field as None) -- one get_data() call for all of them. An L1
        value with no row has no valid combination. Values containing a comma
        cannot be expressed in an IN list and are rejected.
        """
        values = list(dict.fromkeys(v for v in l1_values if v))
        if not values:
            return {}
        if any("," in v or "^" in v for v in values):
            raise ValueError(f"routing values must not contain ',' or '^': {values!r}")
        response = await self.get_data(
            self._routing_config_name, encoded_query=f"l1IN{','.join(values)}"
        )
        return {
            (row["l1"], row["l2"]): {
                "sys_id": row.get("sys_id") or None,
                "name": row.get("name") or None,
                "assignment_group": row.get("assignment_group") or None,
            }
            for row in response.get("data") or []
            if row.get("l1") in values and row.get("l2")
        }

    async def verify_routing(self, l1: str, l2: str) -> dict | None:
        """
        The routing row of the (l1, l2) combination (see routing_pairs), or
        None when the routing table has no such combination.
        """
        return (await self.routing_pairs([l1])).get((l1, l2))
