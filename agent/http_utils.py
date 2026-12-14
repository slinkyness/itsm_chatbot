"""agent/http_utils.py: shared HTTP error mapping for the agent routers.

Extracted from the byte-identical `_http_error` that previously lived in
agent/incidents.py, agent/knowledge.py and agent/support.py. Lives under
agent/ rather than app/dependencies.py deliberately: the dependency edge
between the two packages runs app/ -> agent/ (routers are mounted by
app/main.py), and a four-line helper is not a reason to reverse it.
"""

from __future__ import annotations

import httpx
from fastapi import HTTPException


def http_error(e: httpx.HTTPStatusError) -> HTTPException:
    """Map an httpx status error onto the equivalent FastAPI HTTPException."""
    return HTTPException(status_code=e.response.status_code, detail=str(e))
