"""
main.py
───────
FastAPI entry point.

Routers are thin wrappers over Module classes
All configuration lives in config.yaml.

Run:
    # - start the gateway
    uvicorn app.main:app --reload --port 8000
    open http://localhost:8000/docs
    open http://localhost:8000/chat-ui  (browser chat UI, see app/static/index.html)
"""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from agent import chat, incidents, knowledge, prediction, squid, support
from app.auth import require_api_key
from lib.knowledge_client import KnowledgeClient
from lib.model_client import ModelClient
from lib.squid_client import SquidClient
from lib.tickets_client import TicketsClient
from src.config.app import cfg


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Create the four client singletons once at startup (stored on app.state,
    injected via app/dependencies.py's Depends() functions) and close them on
    shutdown."""
    fastapi_app.state.tickets_client = TicketsClient(cfg.tickets)
    fastapi_app.state.model_client = ModelClient(cfg.model)
    fastapi_app.state.knowledge_client = KnowledgeClient(cfg.knowledge)
    fastapi_app.state.squid_client = SquidClient(cfg.squid)
    yield
    await fastapi_app.state.tickets_client.aclose()
    await fastapi_app.state.model_client.aclose()
    await fastapi_app.state.knowledge_client.aclose()
    await fastapi_app.state.squid_client.aclose()


app = FastAPI(
    title="Tickets Integration Gateway",
    description="""
Uniform API backend for the Customer Support Ticketing Workflow.

All targets (Ticket Service, Prediction Model, Knowledge Service) are configured
in **config.yaml** — code changes only required if API-Endpoints don't match between environments.

### Architecture
- `lib/` — plain async functions, one module per domain
- `agent/` — thin FastAPI wrappers, input validation and error mapping only
- `config.yaml` — single source of truth for all endpoint URLs and credentials
    """,
    version="2.0.0",
    lifespan=lifespan,
)

# Narrowed to cfg.gateway.allowed_origins (config.yaml) rather than "*" on all
# three -- every router below creates real ITSM tickets or drives the
# orchestrator, so a wildcard-origin, wildcard-method, wildcard-header policy
# is not a safe default. See app/auth.py for the accompanying API-key gate.
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.gateway.allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

_auth = [Depends(require_api_key)]
app.include_router(
    incidents.router, prefix="/incidents", tags=["Incidents (Req 1 · 4 · 6)"], dependencies=_auth
)
app.include_router(
    support.router, prefix="/support", tags=["Support Structures (Req 2)"], dependencies=_auth
)
app.include_router(
    prediction.router, prefix="/prediction", tags=["AI Prediction (Req 3)"], dependencies=_auth
)
app.include_router(
    knowledge.router, prefix="/knowledge", tags=["Knowledge (Req 5)"], dependencies=_auth
)
app.include_router(
    squid.router, prefix="/squid", tags=["Support-Org Routing"], dependencies=_auth
)
app.include_router(
    chat.router, prefix="/chat", tags=["Chat (Orchestrator front door)"], dependencies=_auth
)
app.mount("/chat-ui", StaticFiles(directory="app/static", html=True), name="chat-ui")


@app.get("/", include_in_schema=False)
async def root() -> dict:
    """Report the configured downstream service URLs, for a quick manual check."""
    return {
        "service": "Tickets Integration Gateway",
        "tickets": cfg.tickets.base_url,
        "model": cfg.model.base_url,
        "knowledge": cfg.knowledge.base_url,
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health() -> dict:
    """Report gateway health and the configured downstream service URLs/auth type."""
    return {
        "status": "ok",
        "tickets": cfg.tickets.base_url,
        "model": cfg.model.base_url,
        "knowledge": cfg.knowledge.base_url,
        "auth_type": cfg.tickets.auth.type,
    }
