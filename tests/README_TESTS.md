# Test Suite

## Running

```bash
python -m tests.suite                    # unit tests + benchmarks + coverage (gate: 80%)
python -m tests.suite --no-bench         # skip bench_*.py
python -m tests.suite --workers 1        # exact coverage total (parallel runs undercount)
python -m tests.suite --update-bench-baseline
pytest tests/src/etl/test_transform_cleaning.py   # one file
pytest -m "not benchmark"                # deselect benchmarks
```

Markers (`pyproject.toml`): `requires_mongo` (docker-compose mongo on :27020),
`requires_postgres` (a non-production Postgres, `docker/test_db` on :55432), `integration`,
`slow`, `benchmark`, `xfail_known_gap`. Tests whose service is missing skip.

`tests/conftest.py` points `ITSM_CONFIG` at `config.yaml.example`, so the suite runs on a
clean clone without `config.yaml`.

The Bruno collection (`tests/bruno/itsm-gateway`, see its README) is not collected by pytest.
Run it with `bru run tests/bruno/itsm-gateway --env mock` against a running
`docker compose up` stack and gateway, or through `tests/integration/test_bruno_contracts.py`
with `BRUNO=1`.

## Layout

One test file per production module, in a tree that mirrors the source:

| Tests | Code under test |
|---|---|
| `tests/src/<subpackage>/` | `src/<subpackage>/` (etl, model, hpo, schema, config, evaluation, tracking) |
| `tests/agent/` | `agent/` and `app/` |
| `tests/lib/` | `lib/` clients (stub transport) |
| `tests/docker/` | `docker/mock-*` services |
| `tests/model_service/` | `docker/model_service` |
| `tests/eda/` | the `eda/_*.py` notebook helpers and notebook imports |
| `tests/scripts/`, `tests/utils/` | `scripts/`, `utils/` |
| `tests/integration/` | opt-in wrapper around the Bruno collection |

A module's tests are split into several files only along a real seam (a distinct feature, or
a slow or infrastructure-gated fixture), never by length. Each split file's docstring names its
seam. Benchmarks (`bench_*.py`) sit beside the unit tests of the same module.

Fixtures live in the `conftest.py` closest to their users; a fixture shared across directories
goes one level up. Check the directory's `conftest.py` before adding a new one. Test helpers
that several files import (`tests/agent/_shared.py`, `tests/src/evaluation/hpo_sim.py`,
`tests/src/tracking/_db_migrate_synthetic.py`) are plain modules, not tests.

## Conventions

### Assertion messages

Every `assert` states the rule that a failure breaks, not the expression:

```python
assert "[URL]" in result, "URLs must be masked as [URL]"
assert chr(cp) not in result, f"control char U+{cp:04X} must be stripped"
```

### Fail-complete convention

A test with more than one check collects every failure instead of stopping at the first. This
applies to several inputs of one callable as much as to several outcomes of one call. Each check
is a `checked` case (`tests/conftest.py`), which also turns an exception into a violation so the
remaining cases still run:

```python
def test_truncate():
    violations: list[str] = []

    with checked(violations, "strip_separator_within_budget"):
        result = truncate_texts(cleaner, [text])[0]
        if BODY_SUBJECT_SEPARATOR.decode() in result:
            violations.append(f"strip_separator_within_budget: separator survived, got {result!r}")

    with checked(violations, "escape_byte_accounting"):
        ...

    if violations:
        raise AssertionError(
            f"Validation def _truncate failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
```

- One `violations` list per test and one `raise` at the end, written inline in the test.
- Messages read `f"{case}: {invariant}, got {actual!r}"`.
- A `pytest.raises` beside other checks becomes `try` / `except` / `else` inside `checked`
  (pytest's `Failed` is not caught by `checked`).
- A test with a single check stays a plain `assert` with a message.

### No hardcoded expectations

Expected values come from the production code: its constants, `src/config/*.py`,
`utils/paths.py`, or a dataclass default (`CleanConfig.max_length`, not `1024`). Documented
configuration defaults are read from `config.yaml.example`, never from `config.yaml`. The one
exception is a mask placeholder with no production constant (`[URL]`, `[EMAIL]`, ...).

### Known defects

A confirmed defect is recorded with `known_gap` / `gap_test`
(`tests/src/evaluation/test_hpo_stats_contract.py`): a strict xfail marked `xfail_known_gap`,
so the run fails once the defect is fixed and the mark must be removed. Do not use a skip.

## Benchmarks

Names follow `test_bench_<file-short>_<functionality>[_<variant>][_<tier>]`.

- A benchmark in a scale ladder ends with its tier: `1k`, `10k`, `50k` or `100k` for row
  counts, or an axis such as `_b32` / `_b512` (batch size) or `_step5` (step parameter). Any
  other variant goes before the tier (`tokenize_split_seq64_10k`, `run_no_dupes_10k`).
- A benchmark outside a ladder has no tier and may carry a variant (`_soft`, `_svm`).

| Bench file | file-short | Example |
|---|---|---|
| `bench_extract_bugzilla.py` | `bugzilla` | `test_bench_bugzilla_build_dataframe_100k` |
| `bench_transform_cleaning.py` | `cleaning` | `test_bench_cleaning_clean_100k` |
| `bench_transform_deduplication.py` | `dedup` | `test_bench_dedup_build_signatures_50k` |
| `bench_transform_normalize.py` | `normalize` | `test_bench_normalize_process_raw_100k` |
| `bench_load_model.py` | `pretok` | `test_bench_pretok_tokenize_split_seq64_10k` |
| `bench_tfidf_model.py` | `tfidf` | `test_bench_tfidf_run_phase_svm_10k` |
| `bench_tfidf_sampling.py` | `tfidf_worker` | `test_bench_tfidf_worker_run_phase_10k` |
| `bench_subword_model.py` | `subword` | `test_bench_subword_pool_mean_b512` |
| `bench_logging_schemas.py` | `logging_schemas` | `test_bench_logging_schemas_coerce_int` |
| `bench_graph_latency.py` | `graph` | `test_bench_graph_clarification_node` |

How a benchmark fails:

- `tests/src/etl`: `scaling_guard(benchmark, complexity)` (`tests/conftest.py`) fits the
  ladder's smaller rungs and fails a rung slower than `BENCH_SCALING_TOLERANCE` times the
  prediction. The tier in the name is parsed, so it must be correct. A benchmark whose fixture
  changes the per-row cost between tiers uses a plain `assert` instead, with a comment.
- `tests/src/model`, `tests/src/tracking`: checked against `_BENCH_THRESHOLDS` in `suite.py`.
- `tests/bench_baseline.json` holds absolute means, generated by `--update-bench-baseline`.
  It is compared only on the machine that recorded it.

## Known limitations

- `src/tracking/db_migrate.py`, `src/schema/app.py` and `src/schema/kg.py` are omitted from
  coverage (`pyproject.toml`). The migration's pure transforms are tested in
  `db_migrate_transforms.py` and `db_migrate_log_backfills.py`; its database calls need a live
  Postgres and MLflow.
- `tests/model_service/*` are slow (about 10 to 15 s each): each logs a real model and reloads
  the service.
- Real tokenisers are not exercised: `load_model` tests use a mock tokenizer, and no test
  guards a model short name containing an underscore.
- OOM recovery in `test_transformer_worker_trial.py` is simulated, with the CUDA cleanup calls
  mocked.
- PyMC-based `hierarchical_level_effects` / `config_win_probabilities` are not unit tested
  (too slow).
