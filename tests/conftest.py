"""
Fixtures/hooks shared across the entire test suite (etl/model/schema/utils).
Directory-specific fixtures live in the conftest.py of that directory instead
(see tests/src/etl/conftest.py, tests/src/model/conftest.py): this file is for things
genuinely needed everywhere.
"""

import json
import logging
import math
import os
import re
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import mlflow
import pytest

# Must run before any test module imports src.evaluation.scoring, which does `from
# matplotlib import pyplot as plt` at module level -- that import resolves
# matplotlib's backend immediately, so setting this in a fixture would be too
# late. Forces the headless Agg backend so plotting tests don't depend on a
# working Tk installation.
os.environ.setdefault("MPLBACKEND", "Agg")

# Pin the checkpointer backend to "memory" for the whole test session, no
# matter what config.yaml recommends for real deployments (config.yaml.example
# now recommends "sqlite" -- see README.md's Checkpointer backend section).
# This has to happen here, at conftest module load time, rather than inside a
# fixture: agent/graph.py builds its module-level `graph` object
# (checkpointer=build_checkpointer()) the moment agent/graph.py is imported,
# and agent/chat.py (pulled in by app/main.py, which many test modules
# import) triggers that import before any per-test fixture could reach in
# and monkeypatch cfg.checkpointer.kind. A durable backend during tests would
# also leave real checkpoint files/rows behind between runs, the same kind of
# pollution data/feedback_events.jsonl had (see
# _isolate_feedback_and_timing_logs, tests/agent/conftest.py).
#
# src.config.app loads its config file at import, so the suite points it at the
# tracked config.yaml.example first: tests see the documented defaults, not a
# local config.yaml (which a clean clone does not have). Set ITSM_CONFIG
# yourself to run the suite against another file.
os.environ.setdefault(
    "ITSM_CONFIG",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml.example"
    ),
)

# utils.logging_setup opens logs/model_pipeline.log at import, and test subprocesses (db_migrate,
# CLI parses, the model service app) re-import it with their own handlers, so before this they
# appended to the real log, which db_migrate's log backfills parse. ITSM_LOGS_DIR (utils/paths.py)
# moves LOGS_DIR to a session temp dir before anything imports utils; subprocesses inherit it.
os.environ.setdefault("ITSM_LOGS_DIR", tempfile.mkdtemp(prefix="itsm_test_logs_"))


def _declares_test_db(env_file: str) -> bool:
    """True when env_file sets MLFLOW_PG_ENV=test (the throwaway docker/test_db database)."""
    try:
        with open(env_file, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return False
    return any(
        line.split("=", 1)[1].split("#", 1)[0].strip().lower() == "test"
        for line in (l.strip() for l in lines)
        if line.startswith("MLFLOW_PG_ENV=")
    )


# The MLflow Postgres store: every credential the code reads (src/tracking/mlflow_db.py's
# build_pg_uri, get_pg_env, describe_pg_target) comes from the file that ITSM_ENV_FILE names,
# and without it from the repo's .env, which on a dev machine is the production MLflow database.
# An MlflowClient opens its store when it is constructed, so a test that forgot to mock the client
# would connect to production (and on a clean clone, which has no .env, fail or hang instead).
# The suite therefore points ITSM_ENV_FILE at a file that does not exist: every credential lookup
# comes back empty, build_pg_uri raises at once with a missing-key error, and requires_postgres
# tests skip, since a target without MLFLOW_PG_ENV=test counts as production. An ITSM_ENV_FILE you
# set yourself is kept only when it declares MLFLOW_PG_ENV=test (docker/test_db, localhost:55432).
if not _declares_test_db(os.environ.get("ITSM_ENV_FILE", "")):
    os.environ["ITSM_ENV_FILE"] = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "no-mlflow-credentials-in-tests.env"
    )

import src.config.app as _app_config  # pylint: disable=wrong-import-position
from src.tracking import mlflow_db as _mlflow_db  # pylint: disable=wrong-import-position

_app_config.cfg.checkpointer.kind = "memory"

# ── Fail-complete assertion convention ────────────────────────────────────────
#
# Tests that cover several cases of one production callable collect every failure
# into a `violations: list[str]` and raise once at the end, so a single run reports
# every broken invariant instead of only the first. See tests/README_TESTS.md.
#
# The list alone only captures *assertion* failures: an unexpected exception raised
# by production code partway through would still abort the function and hide every
# case after it. `checked` closes that hole - it turns a crash into one more entry
# and lets the remaining cases run.


@contextmanager
def checked(violations: list[str], label: str):
    """Run one case of a fail-complete test; a crash becomes a violation, not an abort.

    Usage::

        with checked(violations, "within_budget"):
            result = truncate_texts(cleaner, [text])[0]
            if sep in result:
                violations.append(f"within_budget: separator survived, got {result!r}")
    """
    try:
        yield
    except Exception as exc:  # noqa: BLE001 -- deliberate: report and continue
        violations.append(f"{label}: raised {type(exc).__name__}: {exc}")


class Page(list):
    """One page of MlflowClient search results: a list with the next page's `token`. Shared by
    the tests of every paging MLflow reader (tests/src/evaluation, tests/model_service)."""

    token = None


# The final raise stays written out in each test rather than hidden behind a helper,
# so the failure surfaces at the test's own line and reads without indirection:
#
#     if violations:
#         raise AssertionError(
#             f"Validation def <callable> failed with {len(violations)} error(s):\n"
#             + "\n".join(violations)
#         )


# ── MLflow / model fixtures ──────────────────────────────────────────────────
#
# Shared by tests/model_service/ and tests/agent/ - both need a throwaway
# MLflow tracking dir, a minimal vocab dir, and an offline tiny ByT5 encoder
# to exercise real model-loading code paths (docker/model_service/app.py's
# mlflow.pytorch.load_model, src/model/training_loop.py's load_byt5_checkpoint)
# without network access or a real trained checkpoint.


@pytest.fixture
def mlflow_scratch(tmp_path):
    """Point MLflow at a throwaway local tracking backend for this test only.

    sqlite, not a bare file:// dir: mlflow>=3's FileStore tracking backend is
    now maintenance-only and raises on writes ("Please migrate to a database
    backend"): sqlite is the lightest DB-backed store that still needs zero
    external services, matching the error message's own suggested fix."""
    # A run some earlier test left active (fluent API, other tracking URI)
    # would make this test's own mlflow.start_run() raise "already active",
    # so the result would depend on test order. End it here, and end this
    # test's own leftovers on the way out.
    while mlflow.active_run() is not None:
        mlflow.end_run()
    tracking_uri = f"sqlite:///{tmp_path / 'tracking.sqlite'}"
    mlflow.set_tracking_uri(tracking_uri)
    yield tracking_uri

    while mlflow.active_run() is not None:
        mlflow.end_run()

    # MLflow caches a SqlAlchemyStore (own Engine + connection pool) per
    # resolved tracking URI in a process-lifetime lru_cache. Since this
    # fixture hands out a brand-new sqlite file (hence URI) per test, that
    # cache accumulates engines for the life of the pytest session unless
    # cleared here - left unbounded, it eventually exhausts process memory.
    from mlflow.tracking._tracking_service.utils import _tracking_store_registry

    _tracking_store_registry._get_store_with_resolved_uri.cache_clear()


@pytest.fixture
def mlflow_scratch_client(mlflow_scratch, tmp_path, monkeypatch):
    """An MlflowClient on the mlflow_scratch store, for code that takes a client. An experiment
    that mlflow_db.ensure_experiment creates keeps its artifacts under tmp_path, never under
    docs/artifacts."""
    monkeypatch.setattr(_mlflow_db, "MLFLOW_ARTIFACT_ROOT", tmp_path / "artifacts")
    return mlflow.MlflowClient(tracking_uri=mlflow_scratch)


# A three-head multi_lang vocabulary ({head}_encoded -> {class id: label}) for the System One
# classifier tests (tests/src/model/test_system_one_service.py, tests/agent).
SYSTEM_ONE_VOCAB = {
    "type_encoded": {0: "Incident", 1: "Request"},
    "priority_encoded": {0: "low", 1: "high"},
    "label_encoded": {0: "Billing", 1: "IT Support", 2: "Returns"},
}


@pytest.fixture
def vocab_dir(tmp_path):
    """Minimal per-head vocab files matching utils.logging_setup.load_all_vocabs'
    {column}_vocab.json -> {head}_encoded shape, covering multi_lang's three
    heads (type/priority/queue -> CORPUS_HEAD_MAP columns type_encoded/
    priority_encoded/label_encoded)."""
    d = tmp_path / "vocab"
    d.mkdir()
    (d / "type_vocab.json").write_text(json.dumps({"0": "Incident", "1": "Request"}))
    (d / "priority_vocab.json").write_text(json.dumps({"0": "low", "1": "high"}))
    (d / "label_vocab.json").write_text(json.dumps({"0": "group_0", "1": "group_1"}))
    return d


def build_tiny_byt5_dir(out_dir: Path) -> Path:
    """Build+save a byte-level-tokenizer-only, randomly-initialized, tiny ByT5
    encoder to out_dir: no network access, but exercises the real
    T5EncoderModel/ByT5Tokenizer from_pretrained() code path src/model/byt5_model.py
    uses, just pointed at a local directory instead of the HF hub.

    Plain function (not a fixture), matching this repo's existing
    build_*()-plus-fixture-wrapper convention (tests/src/model/conftest.py's
    build_ticket_texts/make_ticket_texts). Raises on failure; callers decide
    whether to pytest.skip (see tiny_byt5_dir below)."""
    from transformers import ByT5Tokenizer, T5Config, T5EncoderModel

    config = T5Config(
        d_model=8, d_ff=16, num_layers=1, num_heads=1, vocab_size=384, feed_forward_proj="relu"
    )
    T5EncoderModel(config).save_pretrained(out_dir)
    ByT5Tokenizer().save_pretrained(out_dir)
    return out_dir


@pytest.fixture
def tiny_byt5_dir(tmp_path_factory):
    """Fixture wrapper around build_tiny_byt5_dir: skips (rather than failing
    the suite) if transformers isn't available or the installed version's
    save/load round-trip doesn't behave as expected here."""
    out_dir = tmp_path_factory.mktemp("tiny_byt5")
    try:
        return build_tiny_byt5_dir(out_dir)
    except Exception as exc:  # pylint: disable=broad-except
        pytest.skip(f"could not build tiny ByT5 fixture: {exc}")


# ── Benchmark grouping ─────────────────────────────────────────────────────────
#
# pytest-benchmark's default grouping puts every benchmark in the session into
# one implicit group, so the printed (ratio) next to each mean/min/max/stddev
# compares every benchmark against the single fastest one overall (typically a
# sub-microsecond microbenchmark) -- e.g. a 2.5s dedup benchmark shown as
# "(>1000.0)" against a coercion benchmark it has nothing to do with. That's
# noise, not a regression signal.
#
# This hook adds a "scale_ladder" grouping mode (activated via
# --benchmark-group-by=scale_ladder in tests/suite.py) that strips a trailing
# datasize/batch/seq/step token from each benchmark name so scale variants of
# the same operation (test_bench_cleaning_clean_1k/10k/100k) land in one group
# and compare only against each other. Used by bench_*.py files in both
# tests/src/etl/ and tests/src/model/, hence living at the top level.
_DATASIZE_SUFFIX_RE = re.compile(
    r"_(?:\d+k\d*|b\d+|seq\d+|step\d+|frac\d+|flat\d+k|no_dupes|exact_dupes)$"
)


def _scale_ladder_group(name: str) -> str:
    prev = None
    while prev != name:
        prev = name
        name = _DATASIZE_SUFFIX_RE.sub("", name)
    return name


@pytest.hookimpl(wrapper=True, optionalhook=True)
def pytest_benchmark_group_stats(config, benchmarks, group_by):
    # pytest-benchmark's own builtin implementation raises NotImplementedError
    # for any group_by value it doesn't recognise -- and it raises from *inside*
    # the yielded inner call, not after checking group_by first, so "scale_ladder"
    # must be caught here rather than handled purely in the post-yield branch.
    try:
        outcome = yield
    except NotImplementedError:
        outcome = None
    if group_by == "scale_ladder":
        groups = defaultdict(list)
        for bench in benchmarks:
            groups[_scale_ladder_group(bench["name"])].append(bench)
        for group in groups.values():
            group.sort(key=lambda b: b["name"])
        return sorted(groups.items(), key=lambda pair: pair[0] or "")
    if outcome is None:
        raise NotImplementedError(f"Unsupported grouping {group_by!r}.")
    return outcome


# ── Benchmark scaling guard ─────────────────────────────────────────────────────
#
# Replaces hand-typed absolute thresholds (tests/suite.py's old _BENCH_THRESHOLDS)
# with a check anchored on the benchmark's own smaller rungs: does mean(n) grow the
# way its declared complexity predicts, not "is mean(n) under some number someone
# guessed." This is machine-independent - it compares rungs measured seconds apart
# in the same process, so CPU speed and thermal state cancel in the ratio - which is
# what makes it safe to assert on, unlike an absolute wall-clock budget.
#
# BENCH_SCALING_TOLERANCE is provisional until calibrated from a real run (see
# tests/suite.py's --update-bench-baseline and the worst observed stddev/mean
# across tests/bench_baseline.json once one exists).
BENCH_SCALING_TOLERANCE = 19.5
BENCH_SCALING_FLOOR = 5e-3  # below this, timer noise dominates -- never fail

_COMPLEXITY: dict[str, Callable[[int], float]] = {
    "linear": lambda n: float(n),
    "n_log_n": lambda n: n * math.log2(max(n, 2)),
    "quadratic": lambda n: float(n) * n,
}

# Matches the sample-size token this suite's bench names use (1k, 10k, 100k, ...),
# wherever it sits in the name -- unlike _DATASIZE_SUFFIX_RE above, this pulls out
# ONLY that one axis, leaving the rest of the name (e.g. a seq64/seq256 tag) intact,
# so scaling_guard never conflates two configurations with different constant
# factors under one ladder.
_SIZE_TOKEN_RE = re.compile(r"_(?:flat)?(\d+)k\d*(?=_|$)")


def split_scale_key(name: str) -> tuple[str, int | None]:
    """'test_bench_pretok_tokenize_split_seq64_10k' -> ('pretok_tokenize_split_seq64', 10_000).

    Returns (name, None) if the benchmark carries no size token (e.g. a fixed-size
    benchmark like checkpoint_roundtrip) -- scaling_guard treats that as "not a
    ladder" and never fails on it.
    """
    match = _SIZE_TOKEN_RE.search(name)
    if not match:
        return name.removeprefix("test_bench_"), None
    n = int(match.group(1)) * 1000
    family = (name[: match.start()] + name[match.end() :]).removeprefix("test_bench_")
    return family, n


@pytest.fixture(scope="session")
def bench_ladder() -> dict[str, dict[int, float]]:
    """family -> {n: mean_seconds}, filled in as each rung's benchmark runs.

    Rungs run in file definition order within one worker (suite.py runs benchmarks
    serially, single-process, never under xdist), so by the time a 100k rung calls
    scaling_guard its smaller siblings have already recorded their means here.
    """
    return {}


@pytest.fixture()
def scaling_guard(bench_ladder, request):
    def _guard(benchmark, complexity: str = "linear", tolerance: float = BENCH_SCALING_TOLERANCE) -> None:
        family, n = split_scale_key(request.node.name)
        mean = benchmark.stats["mean"]

        if n is None:
            return  # not a size-ladder benchmark (e.g. checkpoint_roundtrip) -- nothing to compare against

        rungs = bench_ladder.setdefault(family, {})
        rungs[n] = mean
        smaller = sorted((k, v) for k, v in rungs.items() if k < n)
        if not smaller:
            return  # no smaller rung recorded -- a benchmark must never fail for running alone

        if mean < BENCH_SCALING_FLOOR:
            return  # sub-5ms means are timer noise, not signal

        f = _COMPLEXITY[complexity]
        if len(smaller) >= 2:
            (n0, m0), (n1, m1) = smaller[-2], smaller[-1]
            b = (m1 - m0) / (f(n1) - f(n0)) if f(n1) != f(n0) else 0.0
            c = m0 - b * f(n0)
            if b <= 0:
                n0, m0 = smaller[-1]
                predicted = m0 * f(n) / f(n0)
                fit_desc = f"single-anchor ratio from {n0}={m0:.4f}s (two-point fit was non-positive)"
            else:
                predicted = c + b * f(n)
                fit_desc = f"fit c={c:.4g}s, b={b:.4g} s/unit from {n0}/{n1}"
        else:
            n0, m0 = smaller[-1]
            predicted = m0 * f(n) / f(n0)
            fit_desc = f"single-anchor ratio from {n0}={m0:.4f}s"

        if mean <= tolerance * predicted:
            return

        observed_exponent = math.log(mean / smaller[0][1]) / math.log(n / smaller[0][0])
        declared_exponent = {"linear": "1.00", "n_log_n": "~1.00 (+log factor)", "quadratic": "2.00"}[complexity]
        anchors = ", ".join(f"{k}={v:.4f}s" for k, v in smaller)
        raise AssertionError(
            f"{family} {n}: mean {mean:.3f}s exceeds {tolerance}x the predicted {predicted:.3f}s\n"
            f"  anchors: {anchors}  ({fit_desc}, declared {complexity!r})\n"
            f"  observed scaling between {smaller[0][0]} and {n} is n^{observed_exponent:.2f}, "
            f"not the declared n^{declared_exponent}\n"
            f"  -> a {complexity} op became slower than declared; check for a new per-row Python "
            f"loop or an accidental quadratic join"
        )

    return _guard


# ── Logger patch ──────────────────────────────────────────────────────────────
#
# utils/logging_setup.py calls setup_logger() which sets propagate=False and attaches its
# own StreamHandler + FileHandler directly to each named logger ("ETL", "Model",
# etc.).  pytest's caplog fixture captures records by injecting a handler into
# the ROOT logger - it never sees records from loggers with propagate=False.
#
# This autouse session fixture saves each production logger's state, clears its
# handlers, and re-enables propagation so caplog works normally.  Everything is
# restored after the session so the loggers behave normally outside of tests.
# Used by tests in etl/model/schema/utils alike, hence living at the top level.
@pytest.fixture(scope="session", autouse=True)
def _patch_loggers_for_caplog():
    logger_names = ["ETL", "Model"]
    saved = {}
    for name in logger_names:
        log = logging.getLogger(name)
        saved[name] = {
            "propagate": log.propagate,
            "handlers": log.handlers[:],
            "level": log.level,
        }
        log.handlers.clear()
        log.propagate = True

    yield

    for name, state in saved.items():
        log = logging.getLogger(name)
        log.handlers.clear()
        for h in state["handlers"]:
            log.addHandler(h)
        log.propagate = state["propagate"]
        log.setLevel(state["level"])
