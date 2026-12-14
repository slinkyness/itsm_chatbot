"""
tests/lib/test_squid_client.py
──────────────────────────────────
ITSM-integration contract migration: SquidClient, built
net-new against Squid's config-driven CMDB data API
(https://docs.arc46.io/squid/usage/api-call). Stub-transport tests only
(exercises the client's own request construction) -- full mock-service route
coverage is tests/docker/test_mock_squid.py.
"""

import asyncio

import httpx

from lib.squid_client import SquidClient
from src.schema.app_config import AuthConfig, SquidConfig
from tests.conftest import checked

_CFG = SquidConfig(
    base_url="http://squid.test",
    auth=AuthConfig(type="basic", username="bot", password="secret", token=""),
    routing_config_name="routing_table",
    group_config_name="groups",
)
# The Squid API's data route; lib/squid_client.py
# builds it inline, so there is no constant to import.
_DATA_ROUTE = f"{_CFG.base_url}/api/x_a46gh_squidx/v1/data"


def _client(handler) -> SquidClient:
    return SquidClient(_CFG, transport=httpx.MockTransport(handler))


def test_get_data_serializes_relations_as_comma_joined():
    violations: list[str] = []
    captured = {}
    body = {"metadata": {}, "data": [], "relations": {}, "referenced": {}}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = request.url
        return httpx.Response(200, json=body)

    client = _client(handler)
    try:
        response = asyncio.run(
            client.get_data(_CFG.routing_config_name, encoded_query="l1=Network", relations=["a", "b"])
        )
    finally:
        asyncio.run(client.aclose())

    with checked(violations, "get_data_get_contract_data_route_for"):
        if not (str(captured["url"]).startswith(f"{_DATA_ROUTE}/{_CFG.routing_config_name}")):
            violations.append(f"get_data_get_contract_data_route_for: get_data must GET the contract's data route for the named config, got {captured['url']!s}")
    params = dict(captured["url"].params)
    with checked(violations, "relations_sent_comma_joined"):
        if not (params["relations"] == "a,b"):
            violations.append(f"relations_sent_comma_joined: relations must be sent comma-joined, got {params!r}")
    with checked(violations, "encoded_query_sent_as_encodedquery"):
        if not (params["encodedQuery"] == "l1=Network"):
            violations.append(f"encoded_query_sent_as_encodedquery: encoded_query must be sent as encodedQuery, got {params!r}")
    with checked(violations, "get_data_return_service_json_unchanged"):
        if not (response == body):
            violations.append(f"get_data_return_service_json_unchanged: get_data must return the service's JSON unchanged, got {response!r}")

    if violations:
        raise AssertionError(
            f"Validation def get_data_serializes_relations_as_comma_joined failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_error_status_propagates_via_raise_for_status():
    """429 is not special-cased: documents today's deliberately-simple behaviour, per a settled
    decision of the contract migration (full behavioural fidelity isn't worth building while this
    stays a permanent mock)."""
    violations: list[str] = []
    cases = [
        ("config_not_found", "nonexistent", 404, "CONFIG_NOT_FOUND"),
        ("rate_limited", _CFG.routing_config_name, 429, "RATE_LIMITED"),
    ]
    for label, config_name, status, code in cases:
        with checked(violations, label):

            def handler(request: httpx.Request, status=status, code=code) -> httpx.Response:
                return httpx.Response(status, json={"error": {"code": code, "message": "x"}})

            client = _client(handler)
            try:
                asyncio.run(client.get_data(config_name))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != status:
                    violations.append(
                        f"{label}: the raised error must carry the service's status {status}, "
                        f"got {exc.response.status_code}"
                    )
            else:
                violations.append(f"{label}: a {status} must raise httpx.HTTPStatusError, returned normally")
            finally:
                asyncio.run(client.aclose())

    if violations:
        raise AssertionError(
            f"Validation def SquidClient.get_data (error status) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


_ROUTING_ROWS = [
    {"sys_id": "r1", "l1": "Drivers", "l2": "USB", "assignment_group": "Drivers"},
    {"sys_id": "r2", "l1": "ACPI", "l2": "EC", "assignment_group": "ACPI"},
]


def _routing_handler(captured: list):
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200, json={"metadata": {}, "data": _ROUTING_ROWS, "relations": {}, "referenced": {}}
        )

    return handler


def test_routing_pairs():
    violations: list[str] = []

    with checked(violations, "expected_1_request"):
        captured: list[httpx.Request] = []
        client = _client(_routing_handler(captured))
        try:
            pairs = asyncio.run(client.routing_pairs(["Drivers", "ACPI", "Drivers"]))
        finally:
            asyncio.run(client.aclose())
        if len(captured) != 1:
            violations.append(f"expected_1_request: expected 1 request, got {len(captured)}")
        elif not str(captured[0].url).startswith(f"{_DATA_ROUTE}/{_CFG.routing_config_name}"):
            violations.append(
                f"asks_for_every_l1_in_one_call: must query the routing config's data route, got {captured[0].url!s}"
            )
        elif captured[0].url.params["encodedQuery"] != "l1INDrivers,ACPI":
            violations.append(
                f"asks_for_every_l1_in_one_call: values must be deduplicated with order kept in one IN query, "
                f"got {captured[0].url.params['encodedQuery']!r}"
            )
        want = {
            ("Drivers", "USB"): {"sys_id": "r1", "name": None, "assignment_group": "Drivers"},
            ("ACPI", "EC"): {"sys_id": "r2", "name": None, "assignment_group": "ACPI"},
        }
        if pairs != want:
            violations.append(f"asks_for_every_l1_in_one_call: expected {want!r}, got {pairs!r}")

    with checked(violations, "drops_rows_for_values_not_asked_for"):
        client = _client(_routing_handler([]))
        try:
            pairs = asyncio.run(client.routing_pairs(["Drivers"]))
        finally:
            asyncio.run(client.aclose())
        if list(pairs) != [("Drivers", "USB")]:
            violations.append(
                f"drops_rows_for_values_not_asked_for: rows for un-asked l1 values must be dropped, got {list(pairs)!r}"
            )

    with checked(violations, "no_values_yield_no_pairs"):
        captured = []
        client = _client(_routing_handler(captured))
        try:
            pairs = asyncio.run(client.routing_pairs([]))
        finally:
            asyncio.run(client.aclose())
        if pairs != {}:
            violations.append(f"no_values_yield_no_pairs: no values must yield no pairs, got {pairs!r}")
        if captured != []:
            violations.append(f"no_values_makes_no_call: no values must send no request, got {len(captured)}")

    with checked(violations, "rejects_value_an_in_list_cannot_express"):
        client = _client(_routing_handler([]))
        try:
            asyncio.run(client.routing_pairs(["Drivers,ACPI"]))
        except ValueError:
            pass
        else:
            violations.append(
                "rejects_value_an_in_list_cannot_express: a value containing ',' must raise ValueError, "
                "not be split silently"
            )
        finally:
            asyncio.run(client.aclose())

    if violations:
        raise AssertionError(
            f"Validation def SquidClient.routing_pairs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_verify_routing_returns_the_row_or_none():
    violations: list[str] = []
    client = _client(_routing_handler([]))
    try:
        with checked(violations, "routed_pair_return_row"):
            row = asyncio.run(client.verify_routing("Drivers", "USB"))
            if row is None or row["sys_id"] != "r1":
                violations.append(f"routed_pair_return_row: a routed pair must return its row, got {row!r}")
        with checked(violations, "unrouted_pair_return_none"):
            row = asyncio.run(client.verify_routing("Drivers", "EC"))
            if row is not None:
                violations.append(f"unrouted_pair_return_none: an unrouted pair must return None, got {row!r}")
    finally:
        asyncio.run(client.aclose())

    if violations:
        raise AssertionError(
            f"Validation def SquidClient.verify_routing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_basic_auth_header_sent():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"metadata": {}, "data": [], "relations": {}, "referenced": {}})

    client = _client(handler)
    try:
        asyncio.run(client.get_data(_CFG.routing_config_name))
    finally:
        asyncio.run(client.aclose())

    assert captured["authorization"] and captured["authorization"].startswith("Basic "), (
        f"auth type 'basic' must send a Basic Authorization header, got {captured['authorization']!r}"
    )
