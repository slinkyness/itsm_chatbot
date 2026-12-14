"""
tests/docker/test_mock_external_rag.py
─────────────────────────────────────────
Route-table coverage for docker/mock-external-rag/app.py's SharePoint-shaped
search endpoint (the external knowledge source behind the self-help offer). Requires
a live Mongo (tests/docker/conftest.py's mongo_test_db fixture): skips
cleanly if docker-compose mongo isn't running.
"""

import pytest

from tests.docker.conftest import SyncASGIClient, reload_mock_app_module
from tests.conftest import checked

pytestmark = pytest.mark.requires_mongo


@pytest.fixture
def app(mongo_test_db):
    return reload_mock_app_module(
        "mock-external-rag", "_mock_external_rag_app_under_test", mongo_test_db
    )


@pytest.fixture
def client(app):
    return SyncASGIClient(app.app)


def _seed(app, count=3):
    for i in range(count):
        app.db["documents"].insert_one(
            {
                "title": f"VPN doc {i}",
                "path": f"https://example.com/doc{i}",
                "summary": f"summary body {i}",
                "keywords": ["vpn", "remote"],
                "rank_base": 0.8,
            }
        )


def test_search_happy_path_matches_and_envelope(app, client):
    violations: list[str] = []
    _seed(app, count=1)
    resp = client.post("/_api/search/query", json={"querytext": "vpn doc", "rowlimit": 5})
    with checked(violations, "search_route_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"search_route_answer_200: the search route must answer 200, got {resp.status_code}: {resp.text}")
    result = resp.json()["PrimaryQueryResult"]["RelevantResults"]
    with checked(violations, "one_seeded_matching_document_give"):
        if not (result["RowCount"] == 1):
            violations.append(f"one_seeded_matching_document_give: one seeded matching document must give RowCount 1, got {result['RowCount']}")
    row = result["Table"]["Rows"][0]
    with checked(violations, "row_carry_exactly_sharepoint_search"):
        if not (set(row) == {"Title", "Path", "HitHighlightedSummary", "Rank", "Score"}):
            violations.append(f"row_carry_exactly_sharepoint_search: a row must carry exactly the SharePoint search fields, got {sorted(row)}")
    with checked(violations, "row_seeded_document"):
        if not (row["Title"] == "VPN doc 0"):
            violations.append(f"row_seeded_document: the row must be the seeded document, got {row['Title']!r}")
    with checked(violations, "best_match_ranked_1"):
        if not (row["Rank"] == 1):
            violations.append(f"best_match_ranked_1: the best match must be ranked 1, got {row['Rank']!r}")

    if violations:
        raise AssertionError(
            f"Validation def search_happy_path_matches_and_envelope failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_search_no_match_returns_empty_result(app, client):
    """A genuine zero-match response is an empty Rows list, not a synthetic
    placeholder row, for the same self-help-gating reason
    tests/docker/test_mock_knowledge.py's equivalent test documents."""
    violations: list[str] = []
    _seed(app, count=1)
    resp = client.post("/_api/search/query", json={"querytext": "completely unrelated", "rowlimit": 5})
    with checked(violations, "search_route_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"search_route_answer_200: the search route must answer 200, got {resp.status_code}: {resp.text}")
    result = resp.json()["PrimaryQueryResult"]["RelevantResults"]
    with checked(violations, "no_match_give_rowcount_0"):
        if not (result["RowCount"] == 0):
            violations.append(f"no_match_give_rowcount_0: no match must give RowCount 0, got {result['RowCount']}")
    with checked(violations, "no_match_give_empty_rows_list_not"):
        if not (result["Table"]["Rows"] == []):
            violations.append(f"no_match_give_empty_rows_list_not: no match must give an empty Rows list, not a placeholder row, got {result['Table']['Rows']!r}")

    if violations:
        raise AssertionError(
            f"Validation def search_no_match_returns_empty_result failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_rowlimit_caps_results(app, client):
    _seed(app, count=5)
    resp = client.post("/_api/search/query", json={"querytext": "vpn", "rowlimit": 2})
    result = resp.json()["PrimaryQueryResult"]["RelevantResults"]
    assert len(result["Table"]["Rows"]) == 2, (
        f"rowlimit=2 must cap 5 matches at 2 rows, got {len(result['Table']['Rows'])}"
    )
