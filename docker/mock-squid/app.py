"""
mock-squid/app.py
──────────────────────
MongoDB-backed mock of Squid's config-driven CMDB data API
(the Squid API (https://docs.arc46.io/squid/usage/api-call)), built for
support-org routing in the ITSM-integration contract migration. Each Squid "configName"
maps to one db_squid collection.

GET /api/x_a46gh_squidx/v1/data/{configName}?encodedQuery=...&sys_id=...&limit=...
  Response: {"metadata": {...}, "data": [...], "relations": {}, "referenced": {}}

filterOnTags/filterOnTeams/relations/updatedSince and the showBlank/showTags/
showConfig/metaData/preservePrefix/lenient flags are accepted but not
meaningfully implemented, a settled decision: full behavioral fidelity isn't worth building while
this stays a permanent mock.
"""

import os
import re

from fastapi import FastAPI, HTTPException
from pymongo import MongoClient

MONGO_URL = os.environ["MONGO_URL"]
MONGO_DB = os.environ.get("MONGO_DB", "db_squid")

_mongo = MongoClient(MONGO_URL)
db = _mongo[MONGO_DB]

app = FastAPI(title="Mock Squid Service", version="1.0.0")


def _clean(doc: dict) -> dict:
    doc.pop("_id", None)
    return doc


_IN_TERM = re.compile(r"^([A-Za-z0-9_]+)IN(.*)$")


def _parse_encoded_query(query_str: str) -> dict:
    """Minimal `field=value^field2INa,b` parser, mirroring
    docker/mock-tickets/app.py::_parse_query's convention -- Squid's exact
    encodedQuery grammar isn't specified beyond being ServiceNow-style.
    `fieldINa,b,c` is ServiceNow's "is one of" operator; lib/squid_client.py
    uses it to fetch the routing rows of several L1 values in one call."""
    if not query_str:
        return {}
    mongo_filter: dict = {}
    for part in query_str.split("^"):
        if "=" in part:
            field, value = part.split("=", 1)
            mongo_filter[field] = value
        elif match := _IN_TERM.match(part):
            mongo_filter[match.group(1)] = {"$in": match.group(2).split(",")}
    return mongo_filter


@app.get("/api/x_a46gh_squidx/v1/data/{config_name}")
async def get_data(
    config_name: str,
    encodedQuery: str = "",
    sys_id: str = "",
    limit: int = 0,
    updatedSince: str = "",
    filterOnTags: str = "",
    filterOnTeams: str = "",
    relations: str = "",
    showBlank: bool = False,
    showTags: bool = False,
    showConfig: bool = False,
    metaData: bool = False,
    preservePrefix: bool = False,
    lenient: bool = False,
):
    """The rows of the db_squid collection named `config_name` (404 CONFIG_NOT_FOUND when there is
    none), filtered by `encodedQuery` (field=value and fieldINa,b terms joined by ^) and `sys_id`,
    at most `limit` rows when limit > 0. The other query parameters are accepted and ignored (see
    the module docstring)."""
    if config_name not in db.list_collection_names():
        raise HTTPException(
            404,
            detail={"error": {"code": "CONFIG_NOT_FOUND", "message": f"Configuration {config_name} was not found"}},
        )

    mongo_filter = _parse_encoded_query(encodedQuery)
    if sys_id:
        mongo_filter["sys_id"] = sys_id

    cursor = db[config_name].find(mongo_filter)
    if limit:
        cursor = cursor.limit(limit)
    results = [_clean(doc) for doc in cursor]

    return {
        "metadata": {"config": config_name, "row_count": len(results)},
        "data": results,
        "relations": {},
        "referenced": {},
    }
