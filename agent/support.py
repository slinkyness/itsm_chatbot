"""agent/support.py: thin wrapper over SquidClient's group-list lookup.

Retired the TicketsClient-backed implementation in favor of Squid (a later
decision in the ITSM-integration contract migration, deviating from its
original plan to keep these alongside Squid). get_group_members() was retired outright with
no replacement (per-group member/roster lookup isn't a real use case here),
so only the group-list route survives.
"""

import httpx
from fastapi import APIRouter, Depends, Query

from agent.http_utils import http_error
from app.dependencies import get_squid_client
from lib.squid_client import SquidClient
from src.config.app import cfg
from src.schema.app import APIResponse

router = APIRouter()


@router.get("/groups", response_model=APIResponse, summary="List Assignment Groups (Req 2)")
async def list_groups(
    limit: int = Query(50, ge=1, le=200),
    squid: SquidClient = Depends(get_squid_client),
) -> dict:
    """Returns assignment groups via Squid's group-list configName.

    Query construction is a placeholder pending cfg.squid.group_config_name
    being a real value (an open item of the ITSM-integration contract
    migration)."""
    try:
        response = await squid.get_data(cfg.squid.group_config_name, limit=limit)
        return {"result": response["data"]}
    except httpx.HTTPStatusError as e:
        raise http_error(e)
