"""tests/integration/test_bruno_contracts.py
────────────────────────────────────────────
Pytest wrapper around the Bruno collection at tests/bruno/itsm-gateway/.

test_bruno_collection_covers_every_gateway_route always runs: it only imports
app.main and reads the .bru files, so it needs neither `bru` nor a live stack.

test_bruno_run_against_live_mocks_and_gateway is opt-in:
    BRUNO=1 pytest tests/integration/test_bruno_contracts.py -m integration

and requires, in addition to BRUNO=1:
    - the `bru` CLI on PATH (npm i -g @usebruno/cli, Node >= 20)
    - docker compose (docker/docker-compose.yml) mocks running
    - the gateway itself running at http://localhost:8000
      (uvicorn app.main:app --port 8000)

scripts/run_bruno.sh brings all three up, runs `bru run`, and tears the
mocks back down -- the live test assumes that's already been done (or that an
equivalent stack is already live) rather than orchestrating docker/uvicorn
itself.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from utils.paths import ROOT_DIR as _REPO_ROOT

_COLLECTION = _REPO_ROOT / "tests" / "bruno" / "itsm-gateway"

# app/main.py's root ("/") is include_in_schema=False, so it never appears in app.openapi()'s
# paths; health/root.bru covers it, and it is listed here so the diff knows about it.
_EXTRA_ROUTES = {("GET", "/")}
_HTTP_METHODS = {"GET", "POST", "PATCH", "PUT", "DELETE"}

_URL_BLOCK_RE = re.compile(r"^\s*(get|post|patch|put|delete)\s*\{", re.IGNORECASE)
_URL_LINE_RE = re.compile(r"^\s*url:\s*(\S+)")
_TEMPLATE_SEGMENT_RE = re.compile(r"\{\{[^}]+\}\}|\{[^}]+\}")

_BRUNO_ENABLED = os.environ.get("BRUNO") == "1"
_BRU_ON_PATH = shutil.which("bru") is not None

skip_reason = None
if not _BRUNO_ENABLED:
    skip_reason = "set BRUNO=1 to run the Bruno-backed integration test (see module docstring)"
elif not _BRU_ON_PATH:
    skip_reason = "the 'bru' CLI is not on PATH -- npm i -g @usebruno/cli (Node >= 20)"


def _normalize_path(url: str) -> str:
    """Strip the {{base_url}}-style prefix and collapse any templated segment
    (Bruno {{var}} or FastAPI {param}) to a single `*` so the two sides'
    naming conventions don't need to match."""
    # Drop everything up to and including the first single-segment host
    # variable, e.g. {{base_url}} or {{tickets_url}}.
    url = re.sub(r"^\{\{[a-zA-Z0-9_]+\}\}", "", url)
    url = url.split("?", 1)[0]
    if not url.startswith("/"):
        url = "/" + url
    return _TEMPLATE_SEGMENT_RE.sub("*", url)


def _bru_routes(collection_dir: Path) -> set[tuple[str, str]]:
    """(method, normalised path) of every request in the collection's .bru files, read from each
    file's `url { ... }` block (environments excluded)."""
    routes: set[tuple[str, str]] = set()
    for bru_file in collection_dir.rglob("*.bru"):
        if "environments" in bru_file.parts:
            continue
        text = bru_file.read_text(encoding="utf-8")
        method = None
        for line in text.splitlines():
            m = _URL_BLOCK_RE.match(line)
            if m:
                method = m.group(1).upper()
                continue
            if method:
                m2 = _URL_LINE_RE.match(line)
                if m2:
                    routes.add((method, _normalize_path(m2.group(1))))
                    method = None
    return routes


def _gateway_routes() -> set[tuple[str, str]]:
    """(method, normalised path) of every route in app.main's OpenAPI spec, plus _EXTRA_ROUTES.
    Imports the app directly: no server, no mock."""
    from app.main import app  # pylint: disable=import-outside-toplevel

    spec = app.openapi()
    routes: set[tuple[str, str]] = set(_EXTRA_ROUTES)
    for path, methods in spec.get("paths", {}).items():
        for method in methods:
            if method.upper() in _HTTP_METHODS:
                routes.add((method.upper(), _normalize_path(path)))
    return routes


def test_bruno_collection_covers_every_gateway_route():
    """Diffs the gateway's real routes against the collection's .bru requests in-process, so a
    new gateway route added without a matching .bru request fails the default suite, even when
    the full `bru run` (which needs live mocks) isn't run. Matches FastAPI's `{param}` and
    Bruno's `{{var}}` path templates loosely (both read as "this segment is templated")."""
    missing = sorted(_gateway_routes() - _bru_routes(_COLLECTION))
    assert not missing, f"gateway routes missing a .bru request: {missing}"


@pytest.mark.integration
@pytest.mark.skipif(skip_reason is not None, reason=str(skip_reason))
def test_bruno_run_against_live_mocks_and_gateway():
    """The real end-to-end check: runs the full collection against whatever
    mock/gateway stack is already up (see module docstring -- this test does
    not start one itself). Requires http://localhost:8000/health to already
    respond; otherwise every request in the collection would fail with a
    connection error, which is a misconfiguration of the test environment,
    not a contract failure -- so that case is an explicit skip, not a fail."""
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
    except (urllib.error.URLError, ConnectionError, OSError):
        pytest.skip(
            "gateway not reachable at http://localhost:8000/health -- "
            "run scripts/run_bruno.sh instead, or start the stack manually first"
        )

    junit_path = _REPO_ROOT / "logs" / "bruno_junit_pytest.xml"
    junit_path.parent.mkdir(exist_ok=True)
    result = subprocess.run(
        [
            "bru",
            "run",
            str(_COLLECTION),
            "--env",
            "mock",
            "--reporter-junit",
            str(junit_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(_REPO_ROOT),
    )
    assert result.returncode == 0, (
        f"bru run failed (exit {result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
