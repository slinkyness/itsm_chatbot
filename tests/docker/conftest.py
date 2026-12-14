"""
tests/docker/conftest.py
─────────────────────────
Shared infrastructure for testing the docker/mock-*/app.py FastAPI services
against a real MongoDB, per a settled decision of the ITSM-integration
contract migration: require the docker-compose `mongo` service (host port
27020, docker/docker-compose.yml) rather than adding mongomock as a new
dependency. Tests that need it are skipped cleanly (not failed) when Mongo
isn't reachable, so the rest of the suite stays runnable without Docker.

reload_mock_app_module mirrors tests/model_service/conftest.py::reload_app_module's
importlib.util.spec_from_file_location pattern -- needed because the
docker/mock-* directories are hyphenated and can't be imported as packages.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import uuid
from pathlib import Path

import httpx
import pytest
from pymongo import MongoClient
from pymongo.errors import PyMongoError

MONGO_TEST_URL = "mongodb://root:example@localhost:27020/"
_DOCKER_DIR = Path(__file__).resolve().parents[2] / "docker"


def _mongo_reachable() -> bool:
    try:
        MongoClient(MONGO_TEST_URL, serverSelectionTimeoutMS=500).admin.command("ping")
        return True
    except PyMongoError:
        return False


def reload_mock_app_module(mock_dir_name: str, module_name: str, mongo_db: str):
    """Load docker/<mock_dir_name>/app.py fresh, pointed at `mongo_db` on the
    docker-compose mongo instance. Loaded under a synthetic sys.modules name
    (never "app" -- see tests/model_service/conftest.py::reload_app_module's
    docstring for why that name specifically is unsafe to reuse here)."""
    os.environ["MONGO_URL"] = MONGO_TEST_URL
    os.environ["MONGO_DB"] = mongo_db

    sys.modules.pop(module_name, None)
    app_path = _DOCKER_DIR / mock_dir_name / "app.py"
    spec = importlib.util.spec_from_file_location(module_name, app_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class SyncASGIClient:
    """Sync-looking .get/.post/.patch wrapper over an in-process ASGI app for
    tests. httpx.ASGITransport implements only handle_async_request (no sync
    Client support in the installed httpx) -- each call here gets its own
    asyncio.run() + fresh httpx.AsyncClient. Cheap and safe to do per call:
    ASGITransport makes in-process calls directly into the app, no real
    sockets/connection pool to break across separate event loops."""

    def __init__(self, app) -> None:
        self._app = app

    def _call(self, method: str, url: str, **kwargs):
        async def _do():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self._app), base_url="http://testserver"
            ) as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(_do())

    def get(self, url: str, **kwargs):
        return self._call("GET", url, **kwargs)

    def post(self, url: str, **kwargs):
        return self._call("POST", url, **kwargs)

    def patch(self, url: str, **kwargs):
        return self._call("PATCH", url, **kwargs)


@pytest.fixture
def mongo_test_db():
    """A unique, empty database name on the docker-compose mongo instance,
    dropped in teardown. Skips the test cleanly if Mongo isn't reachable."""
    if not _mongo_reachable():
        pytest.skip("docker-compose mongo not running on localhost:27020 -- "
                     "run `docker compose up -d mongo` from docker/ first")
    db_name = f"test_{uuid.uuid4().hex[:12]}"
    yield db_name
    MongoClient(MONGO_TEST_URL).drop_database(db_name)
