"""
agent/checkpointer.py
──────────────────────
Resolves the configured checkpointer backend for agent/graph.py's compiled
graph. memory/sqlite/postgres are NOT interchangeable once more than one
conversation can be in flight at the same time.

Implementation notes (verified against the actually-installed versions,
langgraph-checkpoint-sqlite 3.1.1 / langgraph-checkpoint-postgres 3.1.1;
these correct an earlier unverified sketch):

1. `SqliteSaver`/`PostgresSaver` (the SYNC classes) both explicitly raise
   `NotImplementedError` from their async methods (`aget_tuple` etc., not
   thread-wrapped fallbacks): confirmed by reading the installed source.
   Since agent/graph.py's whole graph is driven via `ainvoke()` (the concurrent
   enrichment fan-out made enrichment_node/dispatch_node async), only the
   ASYNC-native `AsyncSqliteSaver`/`AsyncPostgresSaver` classes actually work
   here. The sync classes remain useful only for tooling that never calls
   `ainvoke()` (none of this codebase's callers qualify).

2. `AsyncSqliteSaver.from_conn_string(...)`/`AsyncPostgresSaver.from_conn_string(...)`
   are both ASYNC context managers (`AsyncIterator[...]`), not plain
   constructors. Entering one requires `await cm.__aenter__()`, but this
   module's `build_checkpointer()` is called synchronously at plain import
   time (`agent/graph.py`'s module-level `checkpointer = build_checkpointer()`)
   - before any event loop is running, for every real entry point in this
   codebase (scripts/chat_repl.py imports agent.graph before its own
   `asyncio.run(main())` call; FastAPI/uvicorn import app.main during
   startup, before the server's event loop begins serving requests). We use
   `asyncio.run(cm.__aenter__())` to bridge that one synchronous call: this
   is the same "outermost caller, no already-running loop" situation
   scripts/chat_repl.py's own sync-to-async boundary relies on, not the
   nested-loop hazard the enrichment fan-out fixed elsewhere. Both context managers are entered
   once and kept open for the process's lifetime, mirroring how
   agent/graph.py's module-level `graph` singleton is itself never
   explicitly torn down.

3. Every backend gets `state_serde()`, a serializer with an explicit allowlist
   of the models AgentState holds (agent/state.py::STATE_MODELS). LangGraph's
   default serializer rebuilds ANY class a checkpoint names and warns that it
   will stop doing so ("Deserializing unregistered type ... will be blocked in
   a future version", langgraph-checkpoint 4.1.1); with an explicit list it
   rebuilds only the listed types plus its own built-in safe set, and hands
   anything else back as a plain dict.

4. The sqlite backend is constructed directly, not through
   `AsyncSqliteSaver.from_conn_string`. That classmethod takes no serializer,
   and entering it with `asyncio.run(cm.__aenter__())` (note 2) does not keep
   its connection open: `asyncio.run` finalizes the suspended context manager
   on the way out, which closes the connection, and aiosqlite cannot reopen
   one (measured on aiosqlite 0.22.1: the first read raised "threads can only
   be started once"). The connection opened here stays open, on a worker
   thread marked daemon: aiosqlite's default non-daemon thread would keep a
   finished script, or a stopped gateway, from ever exiting, since nothing
   closes a connection held for the process lifetime. SQLite's own journal
   makes an unclosed connection safe for committed writes.
"""

from __future__ import annotations

import asyncio

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agent.state import STATE_MODELS
from src.config.app import cfg


def state_serde() -> JsonPlusSerializer:
    """The checkpoint serializer for AgentState, see module docstring note 3.
    Anything that builds its own checkpointer for this graph (rather than
    calling build_checkpointer) should pass this as `serde=`."""
    return JsonPlusSerializer(allowed_msgpack_modules=STATE_MODELS)


async def _init_sqlite_checkpointer():
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    # kept open for process lifetime, on a daemon thread - see module docstring note 4
    conn = aiosqlite.connect(cfg.checkpointer.sqlite_path)
    conn._thread.daemon = True  # pylint: disable=protected-access
    await conn
    return AsyncSqliteSaver(conn, serde=state_serde())


def _sqlite_checkpointer():
    return asyncio.run(_init_sqlite_checkpointer())


def _postgres_conn_string() -> str:
    """Reuses the MLflow Postgres instance's connection info
    (src/tracking/mlflow_db.py::build_pg_uri(), a `postgresql+psycopg2://`
    SQLAlchemy URL) but under its OWN schema, not colocated with MLflow's own
    tables (a checkpoint-write spike shouldn't affect MLflow
    query performance or vice versa). `options=-csearch_path=...` is the
    standard libpq/psycopg way to set a connection's default schema; the
    schema itself must already exist (`CREATE SCHEMA IF NOT EXISTS ...`),
    psycopg does not create it implicitly via search_path alone."""
    from src.tracking.mlflow_db import build_pg_uri

    uri = build_pg_uri().replace("postgresql+psycopg2://", "postgresql://")
    schema = cfg.checkpointer.postgres_schema
    sep = "&" if "?" in uri else "?"
    return f"{uri}{sep}options=-csearch_path%3D{schema}"


async def _init_postgres_checkpointer():
    import psycopg
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    conn_string = _postgres_conn_string()
    schema = cfg.checkpointer.postgres_schema

    # AsyncPostgresSaver.setup() creates its own tables but not the schema
    # itself - ensure it exists first, on a throwaway connection
    # (search_path doesn't matter for a CREATE SCHEMA IF NOT EXISTS statement).
    plain_uri = conn_string.split("?", 1)[0]
    async with await psycopg.AsyncConnection.connect(plain_uri, autocommit=True) as setup_conn:
        await setup_conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')

    cm = AsyncPostgresSaver.from_conn_string(conn_string, serde=state_serde())
    saver = await cm.__aenter__()  # kept open for process lifetime - see module docstring
    await saver.setup()
    return saver


def _postgres_checkpointer():
    return asyncio.run(_init_postgres_checkpointer())


def build_checkpointer():
    """Returns a ready-to-use checkpointer per cfg.checkpointer.kind. Raises
    ValueError on an unrecognized kind rather than silently defaulting,
    a misconfigured deployment target should fail loudly, not quietly fall
    back to a non-durable MemorySaver."""
    kind = cfg.checkpointer.kind
    if kind == "memory":
        return MemorySaver(serde=state_serde())
    if kind == "sqlite":
        return _sqlite_checkpointer()
    if kind == "postgres":
        return _postgres_checkpointer()
    raise ValueError(f"Unknown checkpointer.kind={kind!r} — expected memory|sqlite|postgres")
