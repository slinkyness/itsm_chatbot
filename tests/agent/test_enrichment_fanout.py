"""
tests/agent/test_enrichment_fanout.py
────────────────────────────────────────
Unit tests for enrichment_node's concurrent two-source fan-out (ITSM
knowledge base plus external RAG): calls enrichment_node directly (async), with
query_itsm_knowledge_base/query_external_rag patched to canned/failing/slow
stand-ins. The true I/O boundary (the two lib clients' HTTP calls) is what's
mocked here; enrichment_node's own merge/skip-on-failure/concurrency logic is
what's under test.
"""

import asyncio
import time

import httpx
import pytest

import agent.nodes as nodes
from tests.agent._shared import _FakeTool
from tests.conftest import checked


def _state(**overrides) -> dict:
    base = {"problem_description": "vpn issue", "session_id": "sess-1"}
    base.update(overrides)
    return base


async def test_enrichment_merges_both_sources(monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(
        nodes,
        "query_itsm_knowledge_base",
        _FakeTool(
            lambda p: [
                {
                    "article_id": "a1",
                    "title": "T1",
                    "snippet": "S1",
                    "url": "u1",
                    "relevance_score": 1.0,
                    "source": "itsm_kb",
                }
            ]
        ),
    )
    monkeypatch.setattr(
        nodes,
        "query_external_rag",
        _FakeTool(
            lambda p: [
                {
                    "article_id": "a2",
                    "title": "T2",
                    "snippet": "S2",
                    "url": "u2",
                    "relevance_score": 0.8,
                    "source": "external_rag",
                }
            ]
        ),
    )

    result = await nodes.enrichment_node(_state())

    with checked(violations, "both_sources_articles_present_merged"):
        if not (len(result["kb_articles"]) == 2):
            violations.append("both_sources_articles_present_merged: both sources' articles must be present in the merged result")
    with checked(violations, "articles_from_both_itsm_kb_external_rag"):
        if not ({a.article_id for a in result["kb_articles"]} == {"a1", "a2"}):
            violations.append("articles_from_both_itsm_kb_external_rag: articles from both the ITSM KB and external RAG source must be included")
    with checked(violations, "each_article_carry_source_tag"):
        if not ({a.source for a in result["kb_articles"]} == {"itsm_kb", "external_rag"}):
            violations.append("each_article_carry_source_tag: each article must carry the source tag of the integration that produced it")
    with checked(violations, "resolution_snippets_include_each_source"):
        if not (set(result["resolution_snippets"]) == {"S1", "S2"}):
            violations.append("resolution_snippets_include_each_source: resolution_snippets must include each source's snippet")

    if violations:
        raise AssertionError(
            f"Validation def enrichment_merges_both_sources failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_enrichment_one_source_failing_does_not_sink_the_other(monkeypatch):
    violations: list[str] = []
    def _raise(payload):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(nodes, "query_itsm_knowledge_base", _FakeTool(_raise))
    monkeypatch.setattr(
        nodes,
        "query_external_rag",
        _FakeTool(
            lambda p: [
                {
                    "article_id": "a2",
                    "title": "T2",
                    "snippet": "S2",
                    "url": "u2",
                    "relevance_score": 0.8,
                    "source": "external_rag",
                }
            ]
        ),
    )

    result = await nodes.enrichment_node(_state())

    with checked(violations, "surviving_source_article_still_returned"):
        if not (len(result["kb_articles"]) == 1):
            violations.append("surviving_source_article_still_returned: the surviving source's article must still be returned")
    with checked(violations, "surviving_source_article_id_preserved"):
        if not (result["kb_articles"][0].article_id == "a2"):
            violations.append("surviving_source_article_id_preserved: the surviving source's article id must be preserved")

    if violations:
        raise AssertionError(
            f"Validation def enrichment_one_source_failing_does_not_sink_the_other failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_enrichment_both_sources_failing_returns_empty_not_raise(monkeypatch):
    violations: list[str] = []
    def _raise(payload):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(nodes, "query_itsm_knowledge_base", _FakeTool(_raise))
    monkeypatch.setattr(nodes, "query_external_rag", _FakeTool(_raise))

    result = await nodes.enrichment_node(_state())

    with checked(violations, "both_sources_failing_return_empty_list"):
        if not (result["kb_articles"] == []):
            violations.append("both_sources_failing_return_empty_list: both sources failing must return an empty list, not raise")
    with checked(violations, "both_sources_failing_yield_no_snippets"):
        if not (result["resolution_snippets"] == []):
            violations.append("both_sources_failing_yield_no_snippets: both sources failing must yield no snippets, not raise")

    if violations:
        raise AssertionError(
            f"Validation def enrichment_both_sources_failing_returns_empty_not_raise failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_enrichment_with_empty_query_string(monkeypatch):
    violations: list[str] = []
    calls = []

    def _record(payload):
        calls.append(payload)
        return []

    monkeypatch.setattr(nodes, "query_itsm_knowledge_base", _FakeTool(_record))
    monkeypatch.setattr(nodes, "query_external_rag", _FakeTool(_record))

    result = await nodes.enrichment_node(_state(problem_description=""))

    with checked(violations, "empty_query_not_crash_fan_out"):
        if not (result["kb_articles"] == []):
            violations.append("empty_query_not_crash_fan_out: an empty query must not crash the fan-out")
    with checked(violations, "both_tools_still_invoked_with_empty"):
        if not (len(calls) == 2):
            violations.append("both_tools_still_invoked_with_empty: both tools must still be invoked with the empty query")

    if violations:
        raise AssertionError(
            f"Validation def enrichment_with_empty_query_string failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_enrichment_fans_out_concurrently_not_sequentially(monkeypatch):
    """Give both sources an artificial delay and assert the total elapsed
    time is close to ONE delay, not the sum of both: proving
    asyncio.gather actually runs them concurrently. This is the whole point
    of the agent MVP roadmap's knowledge-query item: "no reason for a
    user to wait on the sum of latencies instead of the slowest one"."""
    violations: list[str] = []
    delay = 0.2

    class _SlowFakeTool:
        def __init__(self, result: list[dict]) -> None:
            self._result = result

        async def ainvoke(self, payload):
            await asyncio.sleep(delay)
            return self._result

    monkeypatch.setattr(
        nodes,
        "query_itsm_knowledge_base",
        _SlowFakeTool(
            [
                {
                    "article_id": "a1",
                    "title": "T1",
                    "snippet": "S1",
                    "url": "u1",
                    "relevance_score": 1.0,
                    "source": "itsm_kb",
                }
            ]
        ),
    )
    monkeypatch.setattr(
        nodes,
        "query_external_rag",
        _SlowFakeTool(
            [
                {
                    "article_id": "a2",
                    "title": "T2",
                    "snippet": "S2",
                    "url": "u2",
                    "relevance_score": 0.8,
                    "source": "external_rag",
                }
            ]
        ),
    )

    start = time.perf_counter()
    result = await nodes.enrichment_node(_state())
    elapsed = time.perf_counter() - start

    with checked(violations, "both_sources_articles_still_present_when"):
        if not (len(result["kb_articles"]) == 2):
            violations.append("both_sources_articles_still_present_when: both sources' articles must still be present when the fan-out runs concurrently")
    with checked(violations, "elapsed"):
        if not (elapsed < delay * 1.5):
            violations.append(f"elapsed: elapsed={elapsed:.3f}s should be close to one delay ({delay}s), not the sum of "
                f"both ({delay * 2}s) — asyncio.gather must run both sources concurrently")

    if violations:
        raise AssertionError(
            f"Validation def enrichment_fans_out_concurrently_not_sequentially failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
