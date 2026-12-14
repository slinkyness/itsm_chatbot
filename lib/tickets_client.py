"""
lib/tickets_client.py
────────────────────────
TicketsClient encapsulates every call made to the Tickets REST API.

Responsibilities:
  - Owns a long-lived httpx.AsyncClient (connection pooling, shared headers)
  - Builds auth headers from config in __init__: auth.py no longer needed
  - Exposes domain methods grouped by area: incidents, support, knowledge
  - Every method returns the raw parsed JSON from Tickets
  - Raises httpx.HTTPStatusError on non-2xx: agent decide how to surface it

Lifecycle:
  Instantiated once at application startup via FastAPI lifespan.
  Closed cleanly at shutdown via aclose().
  Injected into agent through FastAPI Depends(), see dependencies.py.

Auth:
  Basic only, resolved from all three real contracts (the ticketing system,
  sn_km_api, Squid) naming BasicAuth and none mentioning Bearer.
"""

from __future__ import annotations

from base64 import b64encode

import httpx

from src.schema.app_config import TicketsConfig


class TicketsClient:
    """Async client of the ticketing system's REST API (cfg: TicketsConfig, Basic auth); every
    method returns the parsed JSON and raises httpx.HTTPStatusError on non-2xx."""

    def __init__(self, cfg: TicketsConfig, *, transport: httpx.BaseTransport | None = None) -> None:
        self._base = cfg.base_url
        encoded = b64encode(f"{cfg.auth.username}:{cfg.auth.password}".encode()).decode()
        self._http = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Basic {encoded}",
            },
            timeout=30.0,
            transport=transport,
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def aclose(self) -> None:
        """Close the underlying HTTP client. Called at application shutdown."""
        await self._http.aclose()

    # ── Internal request helper ───────────────────────────────────────────────

    async def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict | None = None,
        params: dict | None = None,
    ) -> dict:
        """
        Executes an HTTP request against the Tickets instance.
        Path is relative to base_url (e.g. "/incident").
        Raises httpx.HTTPStatusError on non-2xx.
        """
        response = await self._http.request(
            method=method.upper(),
            url=path,
            json=payload,
            params={k: v for k, v in (params or {}).items() if v is not None},
        )
        response.raise_for_status()
        return response.json()

    # ── Incidents ─────────────────────────────────────────────────────────────
    # Shaped against the ticketing system's own Incident REST API, not a
    # generic ServiceNow Table API. Every method here
    # is keyed by partnerId + one of (incidentId, partnerIncidentId), per the
    # contract's own either-or prose (its formal OpenAPI schema marks all
    # three "required" on GET /incident, a documented inconsistency - this
    # client follows the more permissive prose reading). Response parsing is
    # the caller's job: read response["data"], not response["result"].

    async def create_incident(self, payload: dict) -> dict:
        """POST /incident. Returns the raw {metadata, message, data} envelope."""
        return await self._request("POST", "/incident", payload=payload)

    async def get_incident(
        self,
        *,
        partner_id: str,
        incident_id: str | None = None,
        partner_incident_id: str | None = None,
    ) -> dict:
        """GET /incident?partnerId=...&incidentId=...&partnerIncidentId=..."""
        return await self._request(
            "GET",
            "/incident",
            params={
                "partnerId": partner_id,
                "incidentId": incident_id,
                "partnerIncidentId": partner_incident_id,
            },
        )

    async def update_incident(
        self,
        *,
        partner_id: str,
        incident_id: str | None = None,
        partner_incident_id: str | None = None,
        fields: dict,
    ) -> dict:
        """PATCH /incident: generic field update (short_description,
        description, location, cmdb_ci, causing_ci; plus category/
        assignment_group as extension fields not in the Incident REST API's
        base set, see docker/mock-tickets/app.py's create/update routes and
        `scripts/feedback_events.py reconcile`, which diffs against them)."""
        return await self._request(
            "PATCH",
            "/incident",
            payload={
                "partnerId": partner_id,
                "incidentId": incident_id,
                "partnerIncidentId": partner_incident_id,
                **fields,
            },
        )

    async def add_worknote(
        self,
        *,
        partner_id: str,
        incident_id: str | None = None,
        partner_incident_id: str | None = None,
        worknote: str,
    ) -> dict:
        """PATCH /incident/addWorknote: worknotes are internal-only."""
        return await self._request(
            "PATCH",
            "/incident/addWorknote",
            payload={
                "partnerId": partner_id,
                "incidentId": incident_id,
                "partnerIncidentId": partner_incident_id,
                "worknote": worknote,
            },
        )

    async def add_comment(
        self,
        *,
        partner_id: str,
        incident_id: str | None = None,
        partner_incident_id: str | None = None,
        comment: str,
    ) -> dict:
        """PATCH /incident/addComment: comments are client-visible."""
        return await self._request(
            "PATCH",
            "/incident/addComment",
            payload={
                "partnerId": partner_id,
                "incidentId": incident_id,
                "partnerIncidentId": partner_incident_id,
                "comment": comment,
            },
        )

    async def add_attachment(
        self,
        *,
        partner_id: str,
        incident_id: str | None = None,
        partner_incident_id: str | None = None,
        attachments: list[dict],
    ) -> dict:
        """PATCH /incident/addAttachment: base64-encoded file payloads."""
        return await self._request(
            "PATCH",
            "/incident/addAttachment",
            payload={
                "partnerId": partner_id,
                "incidentId": incident_id,
                "partnerIncidentId": partner_incident_id,
                "attachments": attachments,
            },
        )

    async def resolve_incident(
        self,
        *,
        partner_id: str,
        incident_id: str | None = None,
        partner_incident_id: str | None = None,
        worknote: str,
    ) -> dict:
        """PATCH /incident/resolve: worknote required by contract."""
        return await self._request(
            "PATCH",
            "/incident/resolve",
            payload={
                "partnerId": partner_id,
                "incidentId": incident_id,
                "partnerIncidentId": partner_incident_id,
                "worknote": worknote,
            },
        )

    async def reopen_incident(
        self,
        *,
        partner_id: str,
        incident_id: str | None = None,
        partner_incident_id: str | None = None,
        worknote: str,
    ) -> dict:
        """PATCH /incident/reopen: worknote required; ticketing-system precondition:
        incident must currently be Resolved."""
        return await self._request(
            "PATCH",
            "/incident/reopen",
            payload={
                "partnerId": partner_id,
                "incidentId": incident_id,
                "partnerIncidentId": partner_incident_id,
                "worknote": worknote,
            },
        )
