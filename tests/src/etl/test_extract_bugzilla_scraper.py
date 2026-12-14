"""Unit tests for the HTTP-driven behaviour of src/etl/extract_bugzilla.py's
BugzillaScraper: pagination, product discovery, description fetching, and scrape().

Checkpointing, dataframe assembly, label filtering, and parser/main/run wiring live
in test_extract_bugzilla.py; this file holds the tests that drive the scraper through a
mocked aiohttp session.

One test function per production callable/behaviour group, each collecting every
failure into a `violations` list and raising once at the end, see
tests/README_TESTS.md. HTTP is mocked at the aiohttp session boundary; everything
else runs for real.
"""

import asyncio
from unittest.mock import ANY, AsyncMock, MagicMock, patch

from src.config.etl import BUGZILLA_URL
from tests.conftest import checked
from tests.src.etl.conftest import make_bug, make_bugzilla_scraper, mock_bugzilla_response

# ── description fetching ───────────────────────────────────────────────────────


def test_fetch_descriptions(tmp_path):
    violations: list[str] = []

    with checked(violations, "success_first_comment"):
        s = make_bugzilla_scraper(tmp_path)
        session, _ = mock_bugzilla_response(
            200, {"bugs": {"42": {"comments": [{"text": "first"}, {"text": "second"}]}}}
        )

        async def _run():
            with patch("asyncio.sleep", new_callable=AsyncMock), patch.object(s, "sem", asyncio.Semaphore(10)):
                return await s._fetch_description(session, 42)

        bug_id, text = asyncio.run(_run())
        if bug_id != 42:
            violations.append(f"success_first_comment: bug_id must round-trip, got {bug_id}")
        if text != "first":
            violations.append(f"success_first_comment: expected the first comment's text, got {text!r}")

    with checked(violations, "success_no_comments"):
        s = make_bugzilla_scraper(tmp_path)
        session, _ = mock_bugzilla_response(200, {"bugs": {"3": {"comments": []}}})

        async def _run():
            with patch("asyncio.sleep", new_callable=AsyncMock), patch.object(s, "sem", asyncio.Semaphore(10)):
                return await s._fetch_description(session, 3)

        _, text = asyncio.run(_run())
        if text != "":
            violations.append(f"success_no_comments: a bug with no comments must yield '', got {text!r}")

    with checked(violations, "http_failure_recorded"):
        s = make_bugzilla_scraper(tmp_path)
        session, _ = mock_bugzilla_response(404)

        async def _run():
            with patch("asyncio.sleep", new_callable=AsyncMock), patch.object(s, "sem", asyncio.Semaphore(10)):
                return await s._fetch_description(session, 7)

        bug_id, text = asyncio.run(_run())
        if bug_id != 7 or text != "":
            violations.append(f"http_failure_recorded: expected (7, ''), got ({bug_id}, {text!r})")
        if 7 not in s.failed:
            violations.append("http_failure_recorded: a non-200 response must be tracked in s.failed for retry")

    with checked(violations, "exception_swallowed_and_recorded"):
        s = make_bugzilla_scraper(tmp_path)
        session = MagicMock()
        session.get = MagicMock(side_effect=Exception("network error"))

        async def _run():
            with patch.object(s, "sem", asyncio.Semaphore(10)):
                return await s._fetch_description(session, 5)

        bug_id, text = asyncio.run(_run())
        if bug_id != 5 or text != "":
            violations.append(f"exception_swallowed_and_recorded: expected (5, ''), got ({bug_id}, {text!r})")
        if 5 not in s.failed:
            violations.append("exception_swallowed_and_recorded: a network exception must be tracked in s.failed")

    with checked(violations, "cache_hit_skips_fetch"):
        s = make_bugzilla_scraper(tmp_path)
        s._save_checkpoint(s.cp_description, {1: "cached", 2: "also cached"})
        result = asyncio.run(s.fetch_descriptions(MagicMock(), [1, 2]))
        if result.get(1) != "cached" or result.get(2) != "also cached":
            violations.append(f"cache_hit_skips_fetch: checkpointed bugs must be served from cache, got {result}")

    with checked(violations, "saves_checkpoint"):
        s = make_bugzilla_scraper(tmp_path)
        call_count = 0

        async def fake_fetch(session, bug_id):
            nonlocal call_count
            call_count += 1
            return bug_id, f"desc {bug_id}"

        s._fetch_description = fake_fetch
        asyncio.run(s.fetch_descriptions(MagicMock(), [10, 11, 12]))
        if call_count != 3:
            violations.append(f"saves_checkpoint: each uncached id must be fetched exactly once, got {call_count} calls")
        if not s.cp_description.exists():
            violations.append("saves_checkpoint: fetch_descriptions must persist a checkpoint file")

    with checked(violations, "retry_triggered_and_cleared"):
        s = make_bugzilla_scraper(tmp_path)
        s.failed = [99]
        retry_called = []

        async def fake_fetch(session, bug_id):
            return bug_id, f"desc {bug_id}"

        async def fake_retry_succeeds(session, cache):
            retry_called.append(True)
            s.failed = []
            return cache

        s._fetch_description = fake_fetch
        s._retry_failed = fake_retry_succeeds
        asyncio.run(s.fetch_descriptions(MagicMock(), []))
        if not retry_called:
            violations.append("retry_triggered_and_cleared: a non-empty s.failed must trigger a retry pass")

    with checked(violations, "persistent_failure_dropped_not_looped"):
        s = make_bugzilla_scraper(tmp_path)
        s.failed = [99]

        async def fake_fetch_empty(session, bug_id):
            return bug_id, ""

        async def fake_retry_still_fails(session, cache):
            s.failed = [99]
            return cache

        s._fetch_description = fake_fetch_empty
        s._retry_failed = fake_retry_still_fails
        asyncio.run(s.fetch_descriptions(MagicMock(), []))
        if s.failed != []:
            violations.append(
                f"persistent_failure_dropped_not_looped: an unrecoverable failure must be "
                f"dropped after one retry, not retried indefinitely — s.failed={s.failed}"
            )

    with checked(violations, "retry_failed_refetches_and_clears"):
        s = make_bugzilla_scraper(tmp_path)
        s.failed = [10, 11]

        async def fake_fetch(session, bug_id):
            return bug_id, f"retried {bug_id}"

        s._fetch_description = fake_fetch
        cache = asyncio.run(s._retry_failed(MagicMock(), {}))
        if cache.get(10) != "retried 10" or cache.get(11) != "retried 11":
            violations.append(f"retry_failed_refetches_and_clears: expected both ids re-fetched, got {cache}")
        if s.failed != []:
            violations.append(f"retry_failed_refetches_and_clears: s.failed must be cleared, got {s.failed}")

    if violations:
        raise AssertionError(
            f"Validation def fetch_descriptions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── bug fetching / pagination ──────────────────────────────────────────────────


def test_fetch_bugs(tmp_path):
    violations: list[str] = []

    with checked(violations, "pagination_stops_on_short_page"):
        s = make_bugzilla_scraper(tmp_path, page_size=3)
        pages = [[make_bug(1), make_bug(2), make_bug(3)], [make_bug(4)]]
        calls: list[int] = []

        async def fake_page(session, product, offset):
            calls.append(offset)
            return pages.pop(0) if pages else []

        s._fetch_bug_page = fake_page
        result = asyncio.run(s._fetch_all_bugs_for_product(None, "P"))
        if len(result) != 4:
            violations.append(f"pagination_stops_on_short_page: expected 4 bugs total, got {len(result)}")
        if len(calls) != 2:
            violations.append(
                f"pagination_stops_on_short_page: expected 2 page requests (stop once undersized), "
                f"got {len(calls)}"
            )

    with checked(violations, "single_undersized_page"):
        s = make_bugzilla_scraper(tmp_path, page_size=5)
        calls: list[int] = []

        async def fake_page(session, product, offset):
            calls.append(offset)
            return [make_bug(i) for i in range(3)]

        s._fetch_bug_page = fake_page
        asyncio.run(s._fetch_all_bugs_for_product(None, "P"))
        if len(calls) != 1:
            violations.append(
                f"single_undersized_page: a first page already below page_size must not trigger "
                f"a second request, got {len(calls)} calls"
            )

    with checked(violations, "no_bugs_yields_empty_list"):
        s = make_bugzilla_scraper(tmp_path)

        async def fake_page_empty(session, product, offset):
            return []

        s._fetch_bug_page = fake_page_empty
        result = asyncio.run(s._fetch_all_bugs_for_product(None, "Empty"))
        if result != []:
            violations.append(f"no_bugs_yields_empty_list: expected [], got {result}")

    with checked(violations, "product_exception_swallowed"):
        s = make_bugzilla_scraper(tmp_path)

        async def failing_product(session, product):
            if product == "Bad":
                raise RuntimeError("network")
            return [make_bug(1)]

        s._fetch_all_bugs_for_product = failing_product
        result = asyncio.run(s.fetch_all_bugs(MagicMock(), ["Good", "Bad"]))
        if len(result) != 1:
            violations.append(
                f"product_exception_swallowed: one product raising must not drop other products' "
                f"bugs, expected 1, got {len(result)}"
            )

    with checked(violations, "fetch_bug_page_returns_bugs"):
        s = make_bugzilla_scraper(tmp_path)
        session, resp = mock_bugzilla_response(200, {"bugs": [{"id": 1}, {"id": 2}]}, with_raise_for_status=True)

        async def _run():
            with patch("asyncio.sleep", new_callable=AsyncMock), patch.object(s, "sem", asyncio.Semaphore(10)):
                return await s._fetch_bug_page(session, "Drivers", 0)

        result = asyncio.run(_run())
        if len(result) != 2:
            violations.append(f"fetch_bug_page_returns_bugs: expected 2 bugs, got {len(result)}")

    if violations:
        raise AssertionError(
            f"Validation def _fetch_all_bugs_for_product failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── product discovery ──────────────────────────────────────────────────────────


def test_product_discovery(tmp_path):
    violations: list[str] = []

    with checked(violations, "get_product_ids"):
        s = make_bugzilla_scraper(tmp_path)
        session, resp = mock_bugzilla_response(200, {"ids": [1, 2, 3]}, with_raise_for_status=True)

        async def _run():
            with patch.object(s, "sem", asyncio.Semaphore(10)):
                result = await s._get_product_ids(session)
            resp.raise_for_status.assert_called_once()
            session.get.assert_called_once_with(f"{BUGZILLA_URL}/product_selectable")
            return result

        result = asyncio.run(_run())
        if result != [1, 2, 3]:
            violations.append(f"get_product_ids: expected [1, 2, 3], got {result}")

    with checked(violations, "fetch_product_chunk"):
        s = make_bugzilla_scraper(tmp_path)
        session, resp = mock_bugzilla_response(
            200, {"products": [{"name": "Drivers"}, {"name": "FS"}]}, with_raise_for_status=True
        )

        async def _run():
            with patch.object(s, "sem", asyncio.Semaphore(10)):
                result = await s._fetch_product_chunk(session, [1, 2])
            resp.raise_for_status.assert_called_once()
            session.get.assert_called_once_with(f"{BUGZILLA_URL}/product", params={"ids": [1, 2]}, timeout=ANY)
            return result

        result = asyncio.run(_run())
        if result != ["Drivers", "FS"]:
            violations.append(f"fetch_product_chunk: expected ['Drivers', 'FS'], got {result}")

    with checked(violations, "product_names_aggregate_all_chunks"):
        s = make_bugzilla_scraper(tmp_path)

        async def fake_chunk(session, ids):
            return [f"Product{i}" for i in ids]

        s._fetch_product_chunk = fake_chunk
        result = asyncio.run(s._get_product_names(MagicMock(), list(range(5))))
        expected = [f"Product{i}" for i in range(5)]
        if result != expected:
            violations.append(f"product_names_aggregate_all_chunks: expected {expected}, got {result}")

    with checked(violations, "one_chunk_exception_does_not_drop_others"):
        s = make_bugzilla_scraper(tmp_path)
        call = [0]

        async def fake_chunk(session, ids):
            call[0] += 1
            if call[0] == 1:
                raise RuntimeError("first chunk failed")
            return ["GoodProduct"]

        s._fetch_product_chunk = fake_chunk
        result = asyncio.run(s._get_product_names(MagicMock(), list(range(21))))
        if "GoodProduct" not in result:
            violations.append("one_chunk_exception_does_not_drop_others: a chunk exception must not drop other chunks' results")

    with checked(violations, "ids_fetched_before_names"):
        s = make_bugzilla_scraper(tmp_path)
        called: list[str] = []

        async def fake_ids(session):
            called.append("ids")
            return [1, 2]

        async def fake_names(session, ids):
            called.append("names")
            return ["A", "B"]

        s._get_product_ids = fake_ids
        s._get_product_names = fake_names
        asyncio.run(s.get_product_names(MagicMock()))
        if called != ["ids", "names"]:
            violations.append(f"ids_fetched_before_names: expected ['ids', 'names'] order, got {called}")

    if violations:
        raise AssertionError(
            f"Validation def get_product_names failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── scrape ─────────────────────────────────────────────────────────────────────


def test_scrape(tmp_path):
    async def fake_products(session):
        return ["Drivers"]

    violations: list[str] = []

    with checked(violations, "fetch_descriptions_false_leaves_body_empty"):
        s = make_bugzilla_scraper(tmp_path)
        bugs = [make_bug(i) for i in range(3)]

        async def fake_all_bugs(session, products):
            return bugs

        s.get_product_names = fake_products
        s.fetch_all_bugs = fake_all_bugs
        df = asyncio.run(s.scrape(fetch_descriptions=False))
        if len(df) != 3:
            violations.append(f"fetch_descriptions_false_leaves_body_empty: expected 3 rows, got {len(df)}")
        bodies = df["body"].to_list()
        if not all(v == "" for v in bodies):
            violations.append(f"fetch_descriptions_false_leaves_body_empty: expected all '', got {bodies}")

    with checked(violations, "limit_truncates_bug_list"):
        s = make_bugzilla_scraper(tmp_path)
        bugs = [make_bug(i) for i in range(10)]

        async def fake_all_bugs(session, products):
            return bugs

        s.get_product_names = fake_products
        s.fetch_all_bugs = fake_all_bugs
        n = len(asyncio.run(s.scrape(limit=3, fetch_descriptions=False)))
        if n != 3:
            violations.append(f"limit_truncates_bug_list: limit=3 must cap the output, got {n} rows")

    with checked(violations, "descriptions_joined_into_body"):
        s = make_bugzilla_scraper(tmp_path)
        bugs = [make_bug(i) for i in range(2)]

        async def fake_all_bugs(session, products):
            return bugs

        async def fake_descriptions(session, bug_ids):
            return {bid: f"desc {bid}" for bid in bug_ids}

        s.get_product_names = fake_products
        s.fetch_all_bugs = fake_all_bugs
        s.fetch_descriptions = fake_descriptions
        df = asyncio.run(s.scrape(fetch_descriptions=True))
        if df["body"][0] != "desc 0":
            violations.append(f"descriptions_joined_into_body: expected 'desc 0', got {df['body'][0]!r}")

    if violations:
        raise AssertionError(
            f"Validation def scrape failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
