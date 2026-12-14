"""
mock-external-rag/app.py
─────────────────────────
MongoDB-backed mock of a SharePoint-style enterprise search endpoint: the
external RAG source the agent's knowledge lookup queries.
Deliberately NOT ITSM-contract-shaped (no id/number/title/rank/score/snippet/
link/fields envelope like docker/mock-knowledge/app.py's sn_km_api shape),
the whole point of this source is that it's a genuinely different contract,
so agent/tools.py::query_external_rag's mapping to KBArticle is a real
translation step, not a coincidence.

POST /_api/search/query
  Request:  {"querytext": "...", "rowlimit": 5}
  Response: {"PrimaryQueryResult": {"RelevantResults": {"RowCount": N,
             "Table": {"Rows": [{"Title", "Path", "HitHighlightedSummary",
             "Rank", "Score"}, ...]}}}}
"""

import os

from fastapi import FastAPI, Request
from pymongo import MongoClient

MONGO_URL = os.environ["MONGO_URL"]
MONGO_DB = os.environ.get("MONGO_DB", "db_external_rag")

_mongo = MongoClient(MONGO_URL)
db = _mongo[MONGO_DB]

app = FastAPI(title="Mock External RAG Service (SharePoint-shaped)", version="1.0.0")


@app.post("/_api/search/query")
async def search_query(req: Request):
    """SharePoint-style search. The terms of `querytext` longer than two characters are matched as
    substrings of each document's keywords; a document matching any term scores
    min(rank_base, rank_base x (share of terms matched + 0.5)), and the best `rowlimit` (default 5)
    are returned, ranked. A query without such a term returns the first `rowlimit` documents,
    scored by their rank_base (0.5 when absent)."""
    body = await req.json()
    query_text = (body.get("querytext") or "").lower()
    rowlimit = int(body.get("rowlimit", 5))

    terms = [t for t in query_text.split() if len(t) > 2]

    if not terms:
        docs = list(db["documents"].find().limit(rowlimit))
        rows = [_row(doc, rank=i) for i, doc in enumerate(docs, start=1)]
        return _envelope(rows)

    scored = []
    for doc in db["documents"].find():
        doc_keywords = [k.lower() for k in doc.get("keywords", [])]
        matches = sum(1 for t in terms if any(t in kw for kw in doc_keywords))
        if matches > 0:
            score = min(
                doc.get("rank_base", 0.8),
                doc["rank_base"] * (matches / len(terms) + 0.5),
            )
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    page = scored[:rowlimit]
    rows = [_row(doc, rank=i, score=score) for i, (score, doc) in enumerate(page, start=1)]
    return _envelope(rows)


def _row(doc: dict, *, rank: int, score: float | None = None) -> dict:
    """SharePoint Search REST API's row shape: Title/Path/HitHighlightedSummary
    field names, not KBArticle's article_id/title/snippet/url. The mapping to
    KBArticle happens client-side (agent/tools.py::_map_sharepoint_result)."""
    return {
        "Title": doc.get("title"),
        "Path": doc.get("path"),
        "HitHighlightedSummary": doc.get("summary"),
        "Rank": rank,
        "Score": score if score is not None else doc.get("rank_base", 0.5),
    }


def _envelope(rows: list[dict]) -> dict:
    return {
        "PrimaryQueryResult": {
            "RelevantResults": {
                "RowCount": len(rows),
                "Table": {"Rows": rows},
            }
        }
    }
