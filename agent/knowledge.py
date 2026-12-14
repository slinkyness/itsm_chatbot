"""agent/knowledge.py: POST /knowledge/external on the gateway, a thin pass-through to the
ticketing system's knowledge base (sn_km_api) via lib/knowledge_client.py's KnowledgeClient.
Despite the route name and summary it queries sn_km_api, not the external RAG source
(that one is reached only from agent/tools.py::query_external_rag)."""

import httpx
from fastapi import APIRouter, Depends, HTTPException

from agent.http_utils import http_error
from app.dependencies import get_knowledge_client
from lib.knowledge_client import KnowledgeClient
from src.schema.app import APIResponse, KnowledgeSearchRequest

router = APIRouter()


@router.post(
    "/external",
    response_model=APIResponse,
    summary="Query External RAG Service (Req 5)",
)
async def query_external(
    body: KnowledgeSearchRequest,
    knowledge: KnowledgeClient = Depends(get_knowledge_client),
) -> dict:
    """Query ServiceNow's Knowledge Management API (sn_km_api)."""
    try:
        return {"result": (await knowledge.search_articles(body.query, limit=body.top_k))["result"]}
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    except httpx.ConnectError:
        raise HTTPException(
            503,
            detail="Knowledge service unreachable. Check config.yaml knowledge.base_url.",
        )
