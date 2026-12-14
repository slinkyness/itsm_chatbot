"""agent/squid.py: thin wrapper over SquidClient's routing-verification lookup.

Net-new integration surface (support-org routing, from the ITSM-integration
contract migration) -- verifies whether a predicted L1/L2 classification maps to a valid
support-org routing. The correction/escalation logic that would act on a
mismatch (correct the mapping, or flag it to the user and propose an
alternative) is explicitly out of scope here -- future development. This route only unblocks that future work by giving the
agent something to query against; route/dependency wiring is concrete and
buildable now, the query construction is a placeholder pending
cfg.squid.routing_config_name being a real value.

Kept separate from agent/support.py's group-list route -- "list of groups"
and "verify an L1/L2 prediction against a routing table" are different
questions even though both are now Squid-backed.
"""

import httpx
from fastapi import APIRouter, Depends, Query

from agent.http_utils import http_error
from app.dependencies import get_squid_client
from lib.squid_client import SquidClient
from src.config.app import cfg
from src.schema.app import APIResponse

router = APIRouter()


@router.get(
    "/routing-check",
    response_model=APIResponse,
    summary="Verify L1/L2 Support-Org Routing",
)
async def check_routing(
    l1: str = Query(...),
    l2: str | None = Query(None),
    squid: SquidClient = Depends(get_squid_client),
) -> dict:
    """Look up whether the given L1/L2 combination maps to a valid routing
    per Squid's routing-table configName. Does not correct or flag a
    mismatch itself -- that's future development."""
    encoded_query = f"l1={l1}^l2={l2}" if l2 else f"l1={l1}"
    try:
        response = await squid.get_data(cfg.squid.routing_config_name, encoded_query=encoded_query)
        return {"result": response["data"]}
    except httpx.HTTPStatusError as e:
        raise http_error(e)
