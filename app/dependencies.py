"""app/dependencies.py: FastAPI dependency providers for the four client classes.

Clients are instantiated once at application startup (in main.py lifespan)
and stored on app.state. The Depends() functions below retrieve them from
state and inject them into agent.

This means:
  - One httpx.AsyncClient per service, shared across all requests (connection pooling)
  - Agent never import config or instantiate clients themselves
  - Swapping a client implementation requires changing only this file and main.py

Usage in agent:
    from app.dependencies import get_tickets_client, get_model_client, get_knowledge_client

    @router.post("/")
    async def my_endpoint(
        body: SomeRequest,
        tickets:    TicketsClient  = Depends(get_tickets_client),
        model: ModelClient       = Depends(get_model_client), ):
        result = await tickets.create_incident(body.model_dump())
        ...
"""

from fastapi import Request

from lib.knowledge_client import KnowledgeClient
from lib.model_client import ModelClient
from lib.squid_client import SquidClient
from lib.tickets_client import TicketsClient


def get_tickets_client(request: Request) -> TicketsClient:
    """The app's shared TicketsClient (app.state.tickets_client, set in the lifespan)."""
    return request.app.state.tickets_client


def get_model_client(request: Request) -> ModelClient:
    """The app's shared ModelClient (app.state.model_client)."""
    return request.app.state.model_client


def get_knowledge_client(request: Request) -> KnowledgeClient:
    """The app's shared KnowledgeClient (app.state.knowledge_client)."""
    return request.app.state.knowledge_client


def get_squid_client(request: Request) -> SquidClient:
    """The app's shared SquidClient (app.state.squid_client)."""
    return request.app.state.squid_client
