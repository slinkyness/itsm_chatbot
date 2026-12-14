"""
tests/docker/test_mock_squid.py
────────────────────────────────────
Route-table coverage for docker/mock-squid/app.py, the net-new mock of
Squid's config-driven CMDB data API (support-org routing). Requires a live Mongo (tests/docker/conftest.py's mongo_test_db fixture)
-- skips cleanly if docker-compose mongo isn't running.
"""

import pytest

from tests.docker.conftest import SyncASGIClient, reload_mock_app_module
from tests.conftest import checked

pytestmark = pytest.mark.requires_mongo


@pytest.fixture
def app(mongo_test_db):
    return reload_mock_app_module("mock-squid", "_mock_squid_app_under_test", mongo_test_db)


@pytest.fixture
def client(app):
    return SyncASGIClient(app.app)


def _seed_routing_table(app):
    app.db["routing_table"].insert_many(
        [
            {"sys_id": "rt001", "l1": "Network", "l2": "VPN", "assignment_group": "Network Operations"},
            {"sys_id": "rt002", "l1": "Software", "l2": "Email", "assignment_group": "Application Support"},
        ]
    )


def test_get_data_happy_path(app, client):
    violations: list[str] = []
    _seed_routing_table(app)
    resp = client.get("/api/x_a46gh_squidx/v1/data/routing_table")
    with checked(violations, "data_route_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"data_route_answer_200: the data route must answer 200, got {resp.status_code}: {resp.text}")
    body = resp.json()
    with checked(violations, "metadata_name_requested_config"):
        if not (body["metadata"]["config"] == "routing_table"):
            violations.append(f"metadata_name_requested_config: metadata must name the requested config, got {body['metadata'].get('config')!r}")
    with checked(violations, "row_count_equal_2_seeded_rows"):
        if not (body["metadata"]["row_count"] == 2):
            violations.append(f"row_count_equal_2_seeded_rows: row_count must equal the 2 seeded rows, got {body['metadata'].get('row_count')!r}")
    with checked(violations, "data_hold_both_seeded_rows"):
        if not (len(body["data"]) == 2):
            violations.append(f"data_hold_both_seeded_rows: data must hold both seeded rows, got {len(body['data'])}")
    with checked(violations, "no_relations_requested_means_empty"):
        if not (body["relations"] == {}):
            violations.append(f"no_relations_requested_means_empty: no relations requested means an empty relations map, got {body['relations']!r}")
    with checked(violations, "no_relations_requested_means_empty_2"):
        if not (body["referenced"] == {}):
            violations.append(f"no_relations_requested_means_empty_2: no relations requested means an empty referenced map, got {body['referenced']!r}")

    if violations:
        raise AssertionError(
            f"Validation def get_data_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unseeded_config_name_yields_404_config_not_found(client):
    violations: list[str] = []
    resp = client.get("/api/x_a46gh_squidx/v1/data/does_not_exist")
    with checked(violations, "unseeded_config_name_answer_404"):
        if not (resp.status_code == 404):
            violations.append(f"unseeded_config_name_answer_404: an unseeded config name must answer 404, got {resp.status_code}")
    with checked(violations, "404_carry_contract_config_not_found_code"):
        if not (resp.json()["detail"]["error"]["code"] == "CONFIG_NOT_FOUND"):
            violations.append(f"404_carry_contract_config_not_found_code: the 404 must carry the contract's CONFIG_NOT_FOUND code, got {resp.json()!r}")

    if violations:
        raise AssertionError(
            f"Validation def unseeded_config_name_yields_404_config_not_found failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_encoded_query_filters_by_field(app, client):
    violations: list[str] = []
    _seed_routing_table(app)
    resp = client.get(
        "/api/x_a46gh_squidx/v1/data/routing_table", params={"encodedQuery": "l1=Network"}
    )
    with checked(violations, "data_route_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"data_route_answer_200: the data route must answer 200, got {resp.status_code}: {resp.text}")
    data = resp.json()["data"]
    with checked(violations, "encodedquery_l1_network_keep_only"):
        if not (len(data) == 1):
            violations.append(f"encodedquery_l1_network_keep_only: encodedQuery l1=Network must keep only the Network row, got {data!r}")
    with checked(violations, "kept_row_match_filter"):
        if not (data[0]["l1"] == "Network"):
            violations.append(f"kept_row_match_filter: the kept row must match the filter, got {data[0]!r}")

    if violations:
        raise AssertionError(
            f"Validation def encoded_query_filters_by_field failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_limit_truncates_results(app, client):
    violations: list[str] = []
    _seed_routing_table(app)
    resp = client.get("/api/x_a46gh_squidx/v1/data/routing_table", params={"limit": 1})
    with checked(violations, "data_route_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"data_route_answer_200: the data route must answer 200, got {resp.status_code}: {resp.text}")
    with checked(violations, "limit_1_truncate_one_row"):
        if not (len(resp.json()["data"]) == 1):
            violations.append(f"limit_1_truncate_one_row: limit=1 must truncate to one row, got {len(resp.json()['data'])}")

    if violations:
        raise AssertionError(
            f"Validation def limit_truncates_results failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_encoded_query_in_operator_matches_any_listed_value(app, client):
    violations: list[str] = []
    _seed_routing_table(app)
    resp = client.get(
        "/api/x_a46gh_squidx/v1/data/routing_table",
        params={"encodedQuery": "l1INNetwork,Software,Hardware"},
    )
    with checked(violations, "data_route_answer_200"):
        if not (resp.status_code == 200):
            violations.append(f"data_route_answer_200: the data route must answer 200, got {resp.status_code}: {resp.text}")
    with checked(violations, "query_match_every_listed_value_that"):
        if not (sorted(row["l1"] for row in resp.json()["data"]) == ["Network", "Software"]):
            violations.append(f"query_match_every_listed_value_that: an IN query must match every listed value that exists, got {resp.json()['data']!r}")

    if violations:
        raise AssertionError(
            f"Validation def encoded_query_in_operator_matches_any_listed_value failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
