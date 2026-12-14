"""
tests/agent/test_graph_checkpointer.py
─────────────────────────────────────────
Tests for agent/checkpointer.py's backend selection (durable
checkpointing): proves the SQLite backend
actually survives a simulated "process restart" (durability), and that the
default MemorySaver does NOT (a negative control guarding against ever
silently reverting the fix). A real Postgres-testcontainer variant is an
explicit follow-on once AsyncPostgresSaver/PostgresSaver is exercised against
a live instance, and is not required here.

Also covers the checkpoint serializer's explicit type allowlist
(agent/checkpointer.py::state_serde, agent/state.py::STATE_MODELS): that the
list matches what AgentState actually holds, that every backend
build_checkpointer returns rebuilds those types without LangGraph's
"unregistered type" warning, and what an unlisted type turns into.
"""

import logging
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from typing import Annotated, get_args, get_origin, get_type_hints

import aiosqlite
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from agent.checkpointer import build_checkpointer, state_serde
from agent.graph import INTERRUPT_BEFORE, build_graph
from agent.state import STATE_MODELS, AgentState
from src.config.app import cfg
from src.schema.app import ConversationTurn, CreateIncidentRequest, HeadPrediction
from src.schema.kg import KBArticle
from tests.agent._shared import CONFIDENT_SCORE
from tests.conftest import checked

_SERDE_LOGGER = "langgraph.checkpoint.serde.jsonplus"


def _turn(message: str) -> ConversationTurn:
    return ConversationTurn(
        timestamp=datetime.now(timezone.utc).isoformat(), speaker="user", message=message
    )


async def test_sqlite_checkpointer_persists_across_recompile(tmp_path):
    db_path = str(tmp_path / "test_checkpoints.sqlite")
    config = {"configurable": {"thread_id": "sqlite-durability"}}

    async with aiosqlite.connect(db_path) as conn1:
        saver1 = AsyncSqliteSaver(conn1, serde=state_serde())
        graph1 = build_graph().compile(checkpointer=saver1, interrupt_before=INTERRUPT_BEFORE)
        # A high-confidence path requires the classifier/KB/ITSM tools; here we
        # only need to reach a paused, checkpointed state - an incomplete
        # (short) message that stops in clarification is enough to prove
        # persistence without needing those stubs.
        await graph1.ainvoke({"chat_log": [_turn("short")]}, config)
        state1 = await graph1.aget_state(config)
        problem_description_before = state1.values["problem_description"]

    # Simulate a process restart: a FRESH AsyncSqliteSaver instance and a
    # FRESH compiled graph object, pointed at the same backing file.
    async with aiosqlite.connect(db_path) as conn2:
        saver2 = AsyncSqliteSaver(conn2, serde=state_serde())
        graph2 = build_graph().compile(checkpointer=saver2, interrupt_before=INTERRUPT_BEFORE)
        state2 = await graph2.aget_state(config)

        assert state2.values.get("problem_description") == problem_description_before, (
            "state must survive being re-loaded from the same SQLite file by an "
            "independent saver/graph instance — this is the durability MemorySaver "
            "does not provide"
        )


async def test_memory_checkpointer_does_not_persist_across_new_instance():
    violations: list[str] = []
    config = {"configurable": {"thread_id": "memory-no-durability"}}

    saver1 = MemorySaver(serde=state_serde())
    graph1 = build_graph().compile(checkpointer=saver1, interrupt_before=INTERRUPT_BEFORE)
    await graph1.ainvoke({"chat_log": [_turn("short")]}, config)
    state1 = await graph1.aget_state(config)
    with checked(violations, "sanity_check_state_was_actually_written"):
        if not (state1.values.get("problem_description")):
            violations.append("sanity_check_state_was_actually_written: sanity check: state was actually written")

    # A second, independent MemorySaver has no way to see the first one's data.
    saver2 = MemorySaver(serde=state_serde())
    graph2 = build_graph().compile(checkpointer=saver2, interrupt_before=INTERRUPT_BEFORE)
    state2 = await graph2.aget_state(config)

    with checked(violations, "fresh_memorysaver_instance_not_see"):
        if not (not state2.values):
            violations.append("fresh_memorysaver_instance_not_see: a fresh MemorySaver instance must NOT see the previous instance's state — "
                "demonstrating exactly the non-durability gap the durable backends fix for sqlite/"
                "postgres, and guarding against ever silently reverting that fix")

    if violations:
        raise AssertionError(
            f"Validation def memory_checkpointer_does_not_persist_across_new_instance failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_checkpointer_selects_memory_by_default(monkeypatch):
    monkeypatch.setattr(cfg.checkpointer, "kind", "memory")
    assert isinstance(build_checkpointer(), MemorySaver), (
        "cfg.checkpointer.kind='memory' must select a MemorySaver backend"
    )


def test_build_checkpointer_selects_sqlite_when_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg.checkpointer, "kind", "sqlite")
    monkeypatch.setattr(cfg.checkpointer, "sqlite_path", str(tmp_path / "cfg_test.sqlite"))

    saver = build_checkpointer()
    assert isinstance(saver, AsyncSqliteSaver), (
        "cfg.checkpointer.kind='sqlite' must select an AsyncSqliteSaver backend"
    )


def test_build_checkpointer_raises_on_unknown_kind(monkeypatch):
    monkeypatch.setattr(cfg.checkpointer, "kind", "not_a_real_backend")
    with pytest.raises(ValueError, match="Unknown checkpointer.kind"):
        build_checkpointer()


# ── Checkpoint serializer allowlist ───────────────────────────────────────────


def _value_types(tp):
    """Every concrete class a value annotated `tp` can be: unwraps Annotated,
    Optional/Union and container parameters. Literal's arguments are values,
    not classes, so they drop out."""
    origin = get_origin(tp)
    if origin is Annotated:
        yield from _value_types(get_args(tp)[0])
    elif origin is not None:
        for arg in get_args(tp):
            yield from _value_types(arg)
    elif isinstance(tp, type):
        yield tp


class _Unlisted(BaseModel):
    note: str


def _sample_models() -> dict:
    turn = ConversationTurn(timestamp="2026-10-10T00:00:00+00:00", speaker="user", message="hi")
    return {
        ConversationTurn: turn,
        CreateIncidentRequest: CreateIncidentRequest(
            partner_id="p",
            partner_incident_id="i",
            channel="vendor",
            description="VPN drops every few minutes",
            short_description="VPN drops",
            conversation_history=[turn],
        ),
        HeadPrediction: HeadPrediction(label="Incident", class_id=3, confidence=CONFIDENT_SCORE),
        KBArticle: KBArticle(
            article_id="a",
            title="t",
            snippet="s",
            url="u",
            relevance_score=0.5,
            source="itsm_kb",
        ),
    }


def test_state_models_lists_exactly_the_types_agent_state_holds():
    hints = get_type_hints(AgentState, include_extras=True)
    held = {
        tp
        for annotation in hints.values()
        for tp in _value_types(annotation)
        if tp.__module__ != "builtins"
    }
    assert held == set(STATE_MODELS), (
        "agent/state.py::STATE_MODELS must list every non-builtin type an AgentState field "
        "holds — an unlisted one is read back from a checkpoint as a plain dict. "
        f"Missing: {sorted(t.__name__ for t in held - set(STATE_MODELS))}; "
        f"no longer held: {sorted(t.__name__ for t in set(STATE_MODELS) - held)}"
    )


def test_sample_models_cover_state_models():
    assert set(_sample_models()) == set(STATE_MODELS), (
        "_sample_models must build one instance per STATE_MODELS entry so the round-trip "
        "tests below exercise every registered type"
    )


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_checkpointer_serde_rebuilds_state_models_without_warning(
    kind, monkeypatch, tmp_path, caplog
):
    violations: list[str] = []
    monkeypatch.setattr(cfg.checkpointer, "kind", kind)
    monkeypatch.setattr(cfg.checkpointer, "sqlite_path", str(tmp_path / "serde.sqlite"))
    serde = build_checkpointer().serde

    samples = _sample_models()
    with caplog.at_level(logging.WARNING, logger=_SERDE_LOGGER):
        restored = serde.loads_typed(serde.dumps_typed(list(samples.values())))

    with checked(violations, "every_state_model_round_trip_through"):
        if not (restored == list(samples.values())):
            violations.append(f"every_state_model_round_trip_through: every state model must round-trip through the serde unchanged, got {restored!r}")
    with checked(violations, "the"):
        if not ([type(value) for value in restored] == list(samples)):
            violations.append(f"the: the {kind} checkpointer must rebuild every STATE_MODELS type as itself")
    with checked(violations, "registered_type_not_trigger_langgraph"):
        if not (not [r for r in caplog.records if r.name == _SERDE_LOGGER]):
            violations.append("registered_type_not_trigger_langgraph: a registered type must not trigger LangGraph's unregistered/blocked-type warning")

    if violations:
        raise AssertionError(
            f"Validation def checkpointer_serde_rebuilds_state_models_without_warning failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_state_serde_reads_an_unlisted_model_back_as_a_dict(caplog):
    violations: list[str] = []
    serde = state_serde()
    with caplog.at_level(logging.WARNING, logger=_SERDE_LOGGER):
        restored = serde.loads_typed(serde.dumps_typed(_Unlisted(note="n")))

    with checked(violations, "type_outside_allowlist_not_rebuilt_this"):
        if not (restored == {"note": "n"}):
            violations.append("type_outside_allowlist_not_rebuilt_this: a type outside the allowlist is not rebuilt — this is the behaviour "
                "test_state_models_lists_exactly_the_types_agent_state_holds guards against")
    with checked(violations, "unlisted_model_blocked_with_warning_not"):
        if not (any("Blocked deserialization" in r.getMessage() for r in caplog.records)):
            violations.append("unlisted_model_blocked_with_warning_not: an unlisted model must be blocked with a warning, not rebuilt silently")

    if violations:
        raise AssertionError(
            f"Validation def state_serde_reads_an_unlisted_model_back_as_a_dict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sqlite_checkpointer_works_and_lets_the_process_exit(tmp_path):
    """build_checkpointer's sqlite backend must (a) still have a usable
    connection once build_checkpointer has returned, and (b) not keep the
    interpreter alive afterwards, both failed before the backend was built
    directly (agent/checkpointer.py module docstring, note 4). A subprocess,
    because (b) is about interpreter shutdown."""
    violations: list[str] = []
    script = textwrap.dedent(
        f"""
        import asyncio
        from src.config.app import cfg
        cfg.checkpointer.kind = "sqlite"
        cfg.checkpointer.sqlite_path = {str(tmp_path / "exit.sqlite")!r}
        from agent.checkpointer import build_checkpointer
        saver = build_checkpointer()
        print(asyncio.run(saver.aget_tuple({{"configurable": {{"thread_id": "none"}}}})))
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )
    with checked(violations, "done_returncode"):
        if not (done.returncode == 0):
            violations.append("done_returncode: " + str(done.stderr[-2000:]))
    with checked(violations, "sqlite_checkpointer_work_let_process"):
        if not (done.stdout.strip().splitlines()[-1] == "None"):
            violations.append(f"sqlite_checkpointer_work_let_process: the sqlite checkpointer must work and let the process exit, got {done.stdout!r} / {done.stderr!r}")

    if violations:
        raise AssertionError(
            f"Validation def sqlite_checkpointer_works_and_lets_the_process_exit failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
