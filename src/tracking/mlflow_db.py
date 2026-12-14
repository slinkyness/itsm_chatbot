"""
src/tracking/mlflow_db.py: connection settings and bootstrap helpers for the MLflow store.

- Credentials: .env's MLFLOW_PG_* keys (ITSM_ENV_FILE points at another file, e.g. the test
  DB's) -> build_pg_uri (SQLAlchemy URI, the MLflow tracking URI), get_pg_connection (raw
  psycopg2, for the trial loaders' SQL).
- Safety: MLFLOW_PG_ENV names the target ("production" when unset); is_production_db() and
  db_target_banner() let writers and notebooks refuse or warn before touching production.
- Bootstrap and run helpers: setup_mlflow / ensure_experiment, find_or_create_run,
  search_all_runs (every page of a run search), mark_run_failed, load_cross_pass_scores.

The .env helpers have no mlflow/psycopg2 dependency, so WASM notebooks can import them.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

# src.schema.mlflow_naming is deliberately import-light (no torch/mlflow deps - see
# its own module docstring) and cheap enough to justify importing from src.schema
# here despite utils/ normally sitting below model/ in the dependency direction.
from src.schema.mlflow_naming import AGG_STD, MetricKey
from utils.paths import MLFLOW_ARTIFACT_ROOT, ROOT_DIR

# mlflow/psycopg2 are imported lazily inside the specific functions that use
# them (get_pg_connection, get_mlflow_client,
# setup_mlflow, find_or_create_run, load_cross_pass_scores) rather than here at
# module level - every eda/*.py WASM notebook imports this module in its first
# cell just to reach build_pg_uri/get_pg_env/describe_pg_target/is_production_db/
# db_target_banner (plain .env text parsing, no DB/mlflow dependency), and
# neither package has a WASM wheel - an eager top-level import here broke page
# bootstrap even for those DB-free helpers. `from __future__ import annotations`
# (above) keeps every mlflow.*-typed signature in this file lazy too, so the
# type hints don't force the same eager import back in.
# TYPE_CHECKING import intentionally omitted - mypy/pyright resolve `mlflow`
# fine from the real package at check time without it, since annotations are
# strings at runtime either way.

log = logging.getLogger(__name__)


def _load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def _env_file_path() -> Path:
    """.env by default; override with ITSM_ENV_FILE (used by the db_migrate.py
    test-DB verification harness so it never has to touch the real credentials file)."""
    override = os.environ.get("ITSM_ENV_FILE")
    return Path(override) if override else ROOT_DIR / ".env"


def build_pg_uri() -> str:
    """Build a postgresql+psycopg2 SQLAlchemy URI from .env's
    MLFLOW_PG_* credentials, for connecting directly to the MLflow backing DB."""
    env = _load_env(_env_file_path())
    try:
        user = env["MLFLOW_PG_USER"]
        password = env["MLFLOW_PG_PASSWORD"]
        host = env["MLFLOW_PG_HOST"]
        db = env["MLFLOW_PG_DB"]
    except KeyError as e:
        raise RuntimeError(
            f"Missing key {e} in {_env_file_path()} — copy .env.example and fill it in."
        ) from None
    port = env.get("MLFLOW_PG_PORT", "5432")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


def get_pg_env() -> str:
    """Return MLFLOW_PG_ENV from .env ('production' if unset)."""
    env = _load_env(_env_file_path())
    return env.get("MLFLOW_PG_ENV", "production")


def describe_pg_target() -> str:
    """Non-secret summary of the resolved Postgres target, safe to log,
    host/port/dbname/env only, never the user or password."""
    env = _load_env(_env_file_path())
    host = env.get("MLFLOW_PG_HOST", "?")
    port = env.get("MLFLOW_PG_PORT", "5432")
    db = env.get("MLFLOW_PG_DB", "?")
    return f"{host}:{port}/{db} (MLFLOW_PG_ENV={get_pg_env()!r})"


def resolve_tracking_uri() -> str:
    """Single entry point for "how does the gateway/model_service side reach
    MLflow": prefers config.yaml's mlflow.tracking_uri (utils/app.py)
    when set, else falls back to build_pg_uri()'s direct postgres connection
    (today's only working path).

    Anticipates MLflow moving to its own docker image: once that happens, set
    mlflow.tracking_uri in config.yaml (e.g. "http://mlflow:5000") and this
    function starts preferring it automatically: no caller needs to change.
    Training-side code (src/hpo/hpo_stage_*.py and friends) calls build_pg_uri()
    directly today and is unaffected either way; only new gateway/model_service
    -side code should call this function instead of hardcoding a URI.
    """
    # pylint: disable=import-outside-toplevel
    # src.config.app pulls in FastAPI/pydantic - optional `agent`-extra
    # dependencies (see pyproject.toml), not core deps. Keeping this import
    # local means training-side code that never calls resolve_tracking_uri()
    # doesn't need those extras installed.
    from src.config.app import cfg

    if cfg.mlflow.tracking_uri:
        return cfg.mlflow.tracking_uri
    return build_pg_uri()


def is_production_db() -> bool:
    """Fail closed: anything other than the literal 'test' is treated as production."""
    return get_pg_env().strip().lower() != "test"


def db_target_banner() -> str:
    """One-line, notebook-ready banner text for whichever DB ITSM_ENV_FILE currently
    resolves to: every eda/*.py notebook that opens a DB connection renders this near
    the top so a production connection is never mistaken for the test DB (or vice
    versa). Wraps describe_pg_target()/is_production_db(); no secrets, safe to display."""
    _marker = "\U0001f534 PRODUCTION" if is_production_db() else "\U0001f7e2 TEST"
    return f"{_marker} — {describe_pg_target()}"


def get_pg_connection() -> "psycopg2.extensions.connection":  # type: ignore [name-defined]
    """Raw psycopg2 connection to the MLflow Postgres DB (for direct SQL, outside MLflow's API)."""
    import psycopg2  # pylint: disable=import-error,import-outside-toplevel

    m = re.match(
        r"postgresql\+psycopg2://([^:]+):([^@]+)@([^:/]+):(\d+)/(.+)",
        build_pg_uri(),
    )
    if not m:
        raise RuntimeError(f"Cannot parse tracking URI: {build_pg_uri()!r}")
    user, password, host, port, dbname = m.groups()
    return psycopg2.connect(host=host, port=int(port), dbname=dbname, user=user, password=password)


def get_mlflow_client() -> mlflow.MlflowClient:  # type: ignore [name-defined]
    """Point mlflow at the shared Postgres tracking DB and return a client for it."""
    import mlflow  # pylint: disable=import-error,import-outside-toplevel,redefined-outer-name,undefined-variable

    mlflow.set_tracking_uri(build_pg_uri())
    return mlflow.MlflowClient()


def ensure_experiment(client: mlflow.MlflowClient, experiment: str) -> str:  # type: ignore[name-defined] # pylint: disable=undefined-variable
    """
    Returns the id of `experiment` on `client`'s store, creating it (artifacts under
    docs/artifacts/<experiment>/<run_id>) or restoring a deleted one. Moves no global
    tracking URI, so it is safe for a client on any store.
    """
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return client.create_experiment(
            experiment, artifact_location=(MLFLOW_ARTIFACT_ROOT / experiment).as_uri()
        )
    if exp.lifecycle_stage == "deleted":
        client.restore_experiment(exp.experiment_id)
    return exp.experiment_id


def setup_mlflow(experiment: str) -> str:
    """
    Returns experiment_id in the shared PostgreSQL-backed MLflow database and makes it the
    active experiment.

    Artifacts are stored under docs/artifacts/<experiment>/<run_id>.
    """
    import mlflow  # pylint: disable=import-error,import-outside-toplevel,redefined-outer-name

    # log_model would otherwise try `uv export` for the model's requirements, find no uv (this
    # project never runs uv against its training environment) and log two fallback warnings per
    # model. Colab sets the same value in its install cell; an explicit setting still wins.
    os.environ.setdefault("MLFLOW_UV_AUTO_DETECT", "false")
    mlflow.set_tracking_uri(build_pg_uri())
    exp_id = ensure_experiment(mlflow.MlflowClient(), experiment)
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def mark_run_failed(client: mlflow.MlflowClient, run_id: str) -> None:  # type: ignore[name-defined] # pylint: disable=undefined-variable
    """Best effort, from the handler of a failed write: the store may be unreachable for this
    call too, and the original error is the one the caller re-raises, so this one is only
    logged. Readers that take FINISHED runs only skip the run either way."""
    try:
        client.set_terminated(run_id, "FAILED")
    # Any store error here would mask the write error being handled.
    except Exception as exc:  # pylint: disable=broad-exception-caught
        log.warning("could not mark run %s FAILED (%r)", run_id, exc)


def search_all_runs(client: mlflow.MlflowClient, experiment_id: str, filter_string: str) -> list:  # type: ignore[name-defined] # pylint: disable=undefined-variable
    """Every matching active run (mlflow.entities.Run objects) of one experiment, following
    MLflow's page token (one page is 1000 runs). `filter_string` is MLflow search syntax,
    e.g. "attributes.status = 'FINISHED' AND tags.stage = 'sh4'"."""
    out: list = []
    token = None
    while True:
        page = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=filter_string,
            max_results=1000,
            page_token=token,
        )
        out.extend(page)
        token = getattr(page, "token", None)
        if not isinstance(token, str) or not token:
            return out


def find_or_create_run(
    client: mlflow.MlflowClient,  # type: ignore[name-defined] # pylint: disable=undefined-variable
    experiment_id: str,
    tags: dict[str, str],
    run_name: str,
) -> tuple[str, bool]:
    """
    Return ``(run_id, created)`` for a run matching ALL given tags.

    ``created`` is True when a new run was made, False when an existing one
    was found.  Callers that log params on creation must gate on this flag,
    MLflow raises MlflowException if you attempt to overwrite an already-logged
    param value.
    """
    if tags:
        parts = [f"tags.`{k}` = '{v}'" for k, v in tags.items()]
        filter_string = " AND ".join(parts)
    else:
        filter_string = ""
    hits = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=filter_string,
        max_results=1,
    )
    if hits:
        return hits[0].info.run_id, False
    run = client.create_run(experiment_id=experiment_id, run_name=run_name, tags=tags)
    return run.info.run_id, True


def load_cross_pass_scores(
    client: mlflow.MlflowClient,  # type: ignore[name-defined] # pylint: disable=undefined-variable
    experiment_id: str,
    corpus: str,
    head: str,
    model_name: str,
    stage: str,
    metric_key: str,
    run_name: str | None = None,
) -> list[float]:
    """
    Every historical ``metric_key`` value from runs tagged
    ``stage``/``corpus``/``head``/``model_name``: one value per independently-seeded
    pass, used to make final model-family selection cross-seed-agreement-aware
    instead of trusting a single pass's point estimate. MLflow-SDK search_runs,
    same tag-filter pattern TF4Stage already uses: no raw SQL needed.

    ``run_name`` defaults to ``None`` (no ``mlflow.runName`` filter: every run
    carrying the tags is a candidate). TF3Stage used to log its phase result on a
    nested ``trial__eval`` child rather than the (head, model) parent, so this
    filtered on that run name specifically to select the child over its
    (metric-less) parent; TF3Stage now logs directly on the parent (every
    (head, model) pair already has its own dedicated parent, so the extra nesting
    was never load-bearing, see src/hpo/hpo_stage_tfidf.py's TF3Stage docstring),
    so there's no longer a same-tagged sibling to exclude by name. Pass an
    explicit ``run_name`` to restore the old narrower filter if some other
    caller ever needs it.

    Only passes that recorded a std alongside the mean are pooled. Pre-rewrite tf3
    passes logged the *same* ``f1__{head}__all__m`` key from a single-fold
    StratifiedShuffleSplit search selected by raw-mean argmax; averaging those into
    ``cross_pass_mean``/``cross_pass_std`` would mix incomparable estimators into
    the very family-selection decision this function exists to protect. The companion
    ``__s`` key is the discriminator because every post-rewrite pass logs it
    unconditionally (TF3Stage.run) and no pre-rewrite pass has one at all,
    ``n_splits`` alone does not work, since some legacy passes were invoked with
    ``--n_splits 5`` yet still used the old splitter and selection rule. Same
    "measured std ⇒ stability-adjusted" test that the tf2/tf3 candidate ranking
    (tfidf_hpo.prior_phase_candidates) keys its median-std imputation on. That same
    metric-presence check is also what makes the ``run_name`` filter safe to drop:
    a bare parent run from before this rewrite never had ``metric_key`` logged on
    it directly, so it's excluded here regardless of run name: old
    ``trial__eval``-tagged rows and new parent-tagged rows resolve through the
    same query without special-casing.
    """
    # MetricKey.with_agg, not `key[:-1] + "s"`: that string surgery silently
    # produced a wrong-but-existing key for any agg longer than one character.
    parsed = MetricKey.parse(metric_key)
    if parsed is None:
        raise ValueError(f"MetricKey {metric_key} not recognized")
    std_key = str(parsed.with_agg(AGG_STD))
    filter_string = (
        f"tags.stage = '{stage}' AND tags.corpus = '{corpus}' "
        f"AND tags.head = '{head}' AND tags.model_name = '{model_name}'"
    )
    if run_name is not None:
        filter_string += f" AND tags.`mlflow.runName` = '{run_name}'"
    runs = client.search_runs(experiment_ids=[experiment_id], filter_string=filter_string)
    return [
        r.data.metrics[metric_key]
        for r in runs
        if metric_key in r.data.metrics and std_key in r.data.metrics
    ]
