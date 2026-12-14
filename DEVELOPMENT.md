# Development

Notes for working on the code. The project overview and usage are in `README.md`; the test-suite
conventions are in `tests/README_TESTS.md`.

## Environment

- Python 3.12. Training and HPO run on Linux (WSL or Colab).
- Install the extras you need, or all of them for development:
  `pip install -e ".[train,etl,eval,eda,agent,test,dev]"` (`pyproject.toml` lists what each extra
  is for).
- `config.yaml`, `.env` and `docker/.env` are local files created from their `*.example`
  twins. They are gitignored because the real ones hold credentials.
- **`uv.lock`** follows the installed training environment, not the other way round. MLflow
  compares the exported pins with the installed versions when it logs a model, and raises on a
  mismatch. After the environment changes:
  1. regenerate the generated `constraint-dependencies` block in `pyproject.toml` from the
     installed packages;
  2. run `uv lock`.

  Never `uv sync` or `uv run` against the training environment.
- **`requirements.txt`** is generated from the base dependencies plus the `train` extra, which is
  what the Colab notebook installs. Change `pyproject.toml`, not this file.
- **Colab.** Set `MLFLOW_UV_AUTO_DETECT=false` there, since the notebook's environment is not the
  locked one.

## Formatting, linting and type checks

```bash
black .                         # line length 100, target py312
isort .                         # black profile
pylint $(git ls-files '*.py')   # pyproject.toml: fail-under 7; eda/, docker/, tests/ ignored
mypy .                          # pyproject.toml: docker/, tests/, eda/, docs/, scripts/ excluded
```

Design limits are raised for the ML signatures (`max-args` 10, `max-locals` 25,
`[tool.pylint.design]`). Non-ML code is expected to stay near pylint's defaults anyway.

`.github/workflows/commit-quality.yml` runs on every push. It reports black and isort without
failing the build, and it runs pylint and mypy. It does not run the test suite yet.

## Running the tests

```bash
python -m tests.suite                          # unit tests, benchmarks, coverage report (gate 80%)
python -m tests.suite --no-bench --no-cov      # unit tests only
python -m tests.suite --workers 1              # serial run, for an exact coverage figure
python -m tests.suite --update-bench-baseline  # rewrite tests/bench_baseline.json on this machine
```

- **Parallel runs.** `--workers` defaults to up to six xdist workers. The parallel run can
  under-report coverage when the per-worker data is combined, so use `--workers 1` when the gate
  number matters.
- **One coverage run at a time per checkout.** Concurrent runs corrupt the `.coverage.*` files.
- **Benchmark baseline.** `tests/bench_baseline.json` is machine-specific and gitignored.

Services some tests need:

| Marker | Start with |
|---|---|
| `requires_mongo` | `cd docker && docker compose up -d mongo` (port 27020) |
| `requires_postgres` | `docker compose -f docker/test_db/docker-compose.yml up -d` (port 55432), with `ITSM_ENV_FILE` pointing at an env file for that database |
| `integration` | the full mock stack plus `uvicorn app.main:app`; `BRUNO=1` and the `bru` CLI (Node 20 or newer) for `tests/integration/test_bruno_contracts.py` |

The Bruno collection runs directly with `bru run --env mock` from `tests/bruno/itsm-gateway/`.
`scripts/run_bruno.sh` brings up the stack and runs it.
`tests/integration/test_bruno_contracts.py::test_bruno_collection_covers_every_gateway_route`
fails if a gateway route has no request file.

## The test database and MLflow migrations

`src/tracking/db_migrate.py` migrates the MLflow store to the current logging schema: renames,
backfills and soft-deletes. Rehearse it on the disposable database in `docker/test_db/` before
running it on production. That container restores a local snapshot of the MLflow database, which
is not distributed, on the first start of a fresh volume.

```bash
docker compose -f docker/test_db/docker-compose.yml down -v   # a fresh volume reloads the snapshot
docker compose -f docker/test_db/docker-compose.yml up -d
ITSM_ENV_FILE=./.env.test python -m src.tracking.db_migrate --dry-run --verbose
```

- **Dry run.** `--dry-run` is fully read-only unless the target sets `MLFLOW_PG_ENV=test`.
- **Provenance.** Every backfill tags what it writes with its provenance, so a later version can
  supersede an earlier estimate. A check of presence alone is not enough.
- **Commit ids.** Run-to-code provenance comes from MLflow's `mlflow.source.git.commit` tag. The
  repository's history was rewritten on 2026-10-19, so commit ids recorded before that date do
  not exist in this repository's history.

## Conventions

- **Line endings.** The repository stores LF line endings.
- **Tests.** The layout mirrors `src/`, multi-check tests are fail-complete, and config defaults
  come from `config.yaml.example`, never `config.yaml`. `tests/README_TESTS.md` has the details.
- **Comments.** Explain the reason in place. Do not point a reader at a document or file that is
  not in the repository.
- **Names.** Use the API or domain term for names.
- **MLflow metric and parameter names.** They come from `src/schema/mlflow_naming.py`, and
  hyperparameter keys from `src/schema/hp_registry.py`. A new key is added there first.
