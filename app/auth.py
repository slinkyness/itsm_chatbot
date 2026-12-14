"""
app/auth.py
─────────────
Minimal API-key gate for app/main.py's FastAPI gateway. Every router mounted
there creates real ITSM tickets or drives the orchestrator (agent/): an
unauthenticated, wildcard-CORS gateway exposes both to any caller from any
origin, not just a theoretical gap.

cfg.gateway.api_key == "" disables the check (today's default, and every
existing local config.yaml/config.yaml.example): logged loudly at import
time so it is never a silent gap. Set gateway.api_key in config.yaml for any
deployment reachable outside a trusted local network.
"""

import logging

from fastapi import Header, HTTPException

from src.config.app import cfg

_logger = logging.getLogger("agent")

if not cfg.gateway.api_key:
    _logger.warning(
        "cfg.gateway.api_key is not set -- the gateway is running with NO authentication. "
        "Set gateway.api_key in config.yaml before exposing this outside a trusted local network."
    )


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency: rejects with 401 unless the caller's X-API-Key
    header matches cfg.gateway.api_key. No-op when api_key is unset (see
    module docstring) -- add `dependencies=[Depends(require_api_key)]` to
    each router include in app/main.py to enforce it."""
    if not cfg.gateway.api_key:
        return
    if x_api_key != cfg.gateway.api_key:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")
