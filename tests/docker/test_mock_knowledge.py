"""
tests/docker/test_mock_knowledge.py
────────────────────────────────────
Route-table coverage for docker/mock-knowledge/app.py's rewritten
sn_km_api-shaped search endpoint (ServiceNow's Knowledge Management REST
API). Requires a live Mongo (tests/docker/conftest.py's mongo_test_db fixture)
-- skips cleanly if docker-compose mongo isn't running.
"""

import pytest

from tests.docker.conftest import SyncASGIClient, reload_mock_app_module
from tests.conftest import checked

pytestmark = pytest.mark.requires_mongo


@pytest.fixture
def app(mongo_test_db):
    return reload_mock_app_module("mock-knowledge", "_mock_knowledge_app_under_test", mongo_test_db)


@pytest.fixture
def client(app):
    return SyncASGIClient(app.app)


def _seed(app, count=3):
    for i in range(count):
        app.db["documents"].insert_one(
            {
                "document_id": f"doc{i:03d}",
                "number": f"KB002{i:04d}",
                "title": f"VPN issue {i}",
                "content": f"content body {i}",
                "source": "runbook",
                "category": "network",
                "keywords": ["vpn", "network"],
                "score_base": 0.9,
            }
        )


def test_search_happy_path_matches_and_envelope(app, client):
    violations: list[str] = []
    _seed(app, count=1)
    resp = client.get("/api/sn_km_api/knowledge/articles", params={"query": "vpn issue"})
    with checked(violations, "articles_route_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"articles_route_answer_200: the articles route must answer 200, got {resp.status_code}: {resp.text}")
    body = resp.json()["result"]
    with checked(violations, "one_seeded_matching_article_give_count_1"):
        if not (body["meta"]["count"] == 1):
            violations.append(f"one_seeded_matching_article_give_count_1: one seeded matching article must give count 1, got {body['meta']['count']}")
    with checked(violations, "meta_echo_query"):
        if not (body["meta"]["query"] == "vpn issue"):
            violations.append(f"meta_echo_query: meta must echo the query, got {body['meta'].get('query')!r}")
    article = body["articles"][0]
    with checked(violations, "article_carry_exactly_sn_km_api_fields"):
        if not (set(article) == {"id", "number", "title", "rank", "score", "snippet", "link", "fields"}):
            violations.append(f"article_carry_exactly_sn_km_api_fields: an article must carry exactly the sn_km_api fields, got {sorted(article)}")
    with checked(violations, "article_seeded_document"):
        if not (article["id"] == "doc000"):
            violations.append(f"article_seeded_document: the article must be the seeded document, got {article['id']!r}")
    with checked(violations, "best_match_ranked_1"):
        if not (article["rank"] == 1):
            violations.append(f"best_match_ranked_1: the best match must be ranked 1, got {article['rank']!r}")

    if violations:
        raise AssertionError(
            f"Validation def search_happy_path_matches_and_envelope failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_search_no_match_returns_empty_result(app, client):
    """A genuine sn_km_api zero-match response is an empty articles list with
    count=0, not a synthetic placeholder row. A placeholder here would make
    agent/tools.py::query_itsm_knowledge_base's result look non-empty to
    enrichment_node, which agent/nodes.py's self-help gating
    relies on to decide whether anything worth showing was found."""
    violations: list[str] = []
    _seed(app, count=1)
    resp = client.get("/api/sn_km_api/knowledge/articles", params={"query": "completely unrelated"})
    with checked(violations, "articles_route_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"articles_route_answer_200: the articles route must answer 200, got {resp.status_code}: {resp.text}")
    result = resp.json()["result"]
    with checked(violations, "no_match_give_empty_articles_list_not"):
        if not (result["articles"] == []):
            violations.append(f"no_match_give_empty_articles_list_not: no match must give an empty articles list, not a placeholder row, got {result['articles']!r}")
    with checked(violations, "no_match_give_count_0"):
        if not (result["meta"]["count"] == 0):
            violations.append(f"no_match_give_count_0: no match must give count 0, got {result['meta']['count']}")

    if violations:
        raise AssertionError(
            f"Validation def search_no_match_returns_empty_result failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_pagination_returns_disjoint_slices(app, client):
    violations: list[str] = []
    _seed(app, count=5)
    first = client.get(
        "/api/sn_km_api/knowledge/articles", params={"query": "vpn", "limit": 2, "offset": 0}
    ).json()["result"]
    second = client.get(
        "/api/sn_km_api/knowledge/articles", params={"query": "vpn", "limit": 2, "offset": 2}
    ).json()["result"]

    first_ids = {a["id"] for a in first["articles"]}
    second_ids = {a["id"] for a in second["articles"]}
    with checked(violations, "limit_2_return_2_articles_on_first_page"):
        if not (len(first_ids) == 2):
            violations.append(f"limit_2_return_2_articles_on_first_page: limit=2 must return 2 articles on the first page, got {first_ids}")
    with checked(violations, "limit_2_return_2_articles_on_second_page"):
        if not (len(second_ids) == 2):
            violations.append(f"limit_2_return_2_articles_on_second_page: limit=2 must return 2 articles on the second page, got {second_ids}")
    with checked(violations, "offset_pages_not_overlap_shared"):
        if not (first_ids.isdisjoint(second_ids)):
            violations.append(f"offset_pages_not_overlap_shared: offset pages must not overlap, shared {first_ids & second_ids}")
    with checked(violations, "count_total_match_count_5_on_every_page"):
        if not (first["meta"]["count"] == 5 == second["meta"]["count"]):
            violations.append(f"count_total_match_count_5_on_every_page: count must be the total match count (5) on every page, got {first['meta']['count']} and {second['meta']['count']}")

    if violations:
        raise AssertionError(
            f"Validation def pagination_returns_disjoint_slices failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
