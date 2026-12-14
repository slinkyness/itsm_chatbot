"""
mock-knowledge/app.py
─────────────────────
MongoDB-backed mock of ServiceNow's Knowledge Management API (sn_km_api),
matching ServiceNow's public Knowledge Management REST API. Searches documents
in db_knowledge by keyword overlap: the scoring logic itself is unchanged
from before the fix that aligned this mock with its client; only
the route and envelope shape moved to match the real contract instead of a
bespoke POST /query the client never actually spoke.

GET /api/sn_km_api/knowledge/articles
  Query params: query, filter, fields, kb, language, limit, offset
  Response: {"result": {"meta": {...}, "articles": [...]}}
  Article fields: id, number, title, rank, score, snippet, link, fields
"""

import os

from fastapi import FastAPI
from pymongo import MongoClient

MONGO_URL = os.environ["MONGO_URL"]
MONGO_DB = os.environ.get("MONGO_DB", "db_knowledge")

_mongo = MongoClient(MONGO_URL)
db = _mongo[MONGO_DB]

app = FastAPI(title="Mock Knowledge Service", version="1.0.0")


@app.get("/api/sn_km_api/knowledge/articles")
async def search_articles(
    query: str = "",
    filter: str | None = None,
    fields: str | None = None,
    kb: str | None = None,
    language: str | None = None,
    limit: int = 10,
    offset: int = 0,
):
    """sn_km_api article search. The terms of `query` longer than two characters are matched as
    substrings of each document's keywords; a document matching any term scores
    min(score_base, score_base x (share of terms matched + 0.5)), and the ranked list is paged by
    `offset` and `limit`. `filter`, `fields`, `kb` and `language` are echoed in the meta block, not
    applied. A query without such a term pages through the collection with a flat score of 0.5."""
    query_text = query.lower()
    terms = [t for t in query_text.split() if len(t) > 2]

    if not terms:
        # No meaningful search terms - return whatever's in the collection,
        # flat-scored, same as before the contract fix.
        docs = list(db["documents"].find().skip(offset).limit(limit))
        articles = [_format(doc, 0.5, rank=i) for i, doc in enumerate(docs, start=1)]
        return _envelope(articles, query, filter, kb, language, fields, offset, count=len(articles))

    scored = []
    for doc in db["documents"].find():
        doc_keywords = [k.lower() for k in doc.get("keywords", [])]
        matches = sum(1 for t in terms if any(t in kw for kw in doc_keywords))
        if matches > 0:
            score = min(
                doc.get("score_base", 0.8),
                doc["score_base"] * (matches / len(terms) + 0.5),
            )
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    page = scored[offset : offset + limit]
    articles = [_format(doc, score, rank=i) for i, (score, doc) in enumerate(page, start=1)]
    return _envelope(articles, query, filter, kb, language, fields, offset, count=len(scored))


def _format(doc: dict, score: float, *, rank: int) -> dict:
    """Shaped per the Knowledge Management REST API's article
    fields (id/number/title/rank/score/snippet/link/fields): the mock honors
    the real sn_km_api contract directly, not src/schema/kg.py::KBArticle;
    agent/tools.py::_map_sn_km_article does that translation on the client
    side."""
    return {
        "id": doc.get("document_id"),
        "number": doc.get("number", ""),
        "title": doc.get("title"),
        "rank": rank,
        "score": round(score, 3),
        "snippet": doc.get("content"),
        "link": doc.get("source", ""),
        "fields": {"category": doc.get("category", "")},
    }


def _envelope(
    articles: list[dict],
    query: str,
    filter: str | None,
    kb: str | None,
    language: str | None,
    fields: str | None,
    offset: int,
    *,
    count: int,
) -> dict:
    return {
        "result": {
            "meta": {
                "start": offset,
                "end": offset + len(articles),
                "count": count,
                "query": query,
                "filter": filter,
                "kb": kb,
                "language": language,
                "fields": fields,
                "ts_query_id": "",
                "status": {"code": 200},
            },
            "articles": articles,
        }
    }
