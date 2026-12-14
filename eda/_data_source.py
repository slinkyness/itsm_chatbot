"""Data-source picker and the WASM-safe file read shared by the eda/ notebooks.

Two runtimes, two branches:

- **Browser (Pyodide export).** This file is installed as a wheel, so `__file__` points into
  site-packages; only the notebook directory and its `public/` folder are served, and no
  `.env*` file exists. Everything is read through `mo.notebook_location() / "public" / ...`
  (a URL path there) with `read_text_any`, and env files are never touched.
- **Native (`marimo edit` / script mode).** The docker-test target is selected by pointing
  `ITSM_ENV_FILE` at the repo root's `.env.test` (resolved lazily from `utils.paths.ROOT_DIR`,
  only on this branch), which src/tracking/mlflow_db.py reads.

The picker offers only the DB targets scripts/precompute_hpo_cache.py recorded as reachable
in `public/precomputed/manifest.json`; the export ships only those targets' data, so an
exported page never offers a target it has no data for.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party marimo; first-party none. `pyodide.http` (browser) and `utils.paths` (native)
are imported lazily inside the branch that needs them.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import marimo as mo  # pylint: disable=import-error

_PRODUCTION = "Production DB"
_DOCKER_TEST = "Docker test DB (localhost:55432)"
# The trimmed MLflow mirror staged under public/precomputed/mlflow_trim/production/ (the
# advisors' published data). Natively it is the default whenever it is staged, so an
# `--execute` export bakes from exactly the data the browser later reads.
_SNAPSHOT = "Published snapshot (no DB)"

_LABEL_TO_TARGET = {_PRODUCTION: "production", _DOCKER_TEST: "docker_test", _SNAPSHOT: "production"}
_TARGET_TO_LABEL = {"production": _PRODUCTION, "docker_test": _DOCKER_TEST}


def is_browser() -> bool:
    """True inside a Pyodide (WASM) export."""
    return sys.platform == "emscripten"


def read_text_any(path) -> str:
    """Read a small text file from either a real local Path (has `.read_text`) or a
    `mo.notebook_location()`-derived `URLPath`.

    In WASM `notebook_location()` returns a `URLPath(pathlib.PurePosixPath)` with no
    filesystem methods (no `read_text`/`exists`/`glob`, only path joining), so the URL
    branch fetches it. `str(path)` is required there: `URLPath.__str__` is what restores
    the "://" a plain PurePosixPath would collapse to ":/". Uses Pyodide's own
    `pyodide.http.open_url` (always available under Pyodide, unlike `urllib.request`,
    which needs the `pyodide-http` patch)."""
    if hasattr(path, "read_text"):
        return path.read_text(encoding="utf-8")
    from pyodide.http import open_url  # pylint: disable=import-error,import-outside-toplevel

    return open_url(str(path)).read()


def _docker_test_env_file() -> Path:
    from utils.paths import ROOT_DIR  # pylint: disable=import-outside-toplevel  (native only)

    # Matches docker/test_db/docker-compose.yml's 55432:5432 port mapping.
    return ROOT_DIR / ".env.test"


def _reachable_targets_from_manifest(manifest: dict) -> set[str]:
    """Target names marked reachable in manifest.json's `{target: {"reachable": bool, ...}}`
    shape. Pure, so it is unit-testable without a notebook context."""
    return {target for target, info in manifest.items() if info.get("reachable")}


def _read_reachable_targets() -> set[str] | None:
    """Reachable targets from `public/precomputed/manifest.json`, or None (no pruning) when
    the manifest can't be read, e.g. under `marimo edit` before the precompute script has run.

    Decided at build time from a static bundled file, never probed live from the page:
    `@mo.persistent_cache` does not survive a fresh WASM page load (the export embeds one
    rendered snapshot and the cache's FileStore lives in the browser's ephemeral virtual
    filesystem), so a cached live probe would still attempt a psycopg2 connection on every
    visitor's first load.
    """
    try:
        text = read_text_any(mo.notebook_location() / "public" / "precomputed" / "manifest.json")
        return _reachable_targets_from_manifest(json.loads(text))
    except Exception:  # pylint: disable=broad-except
        return None


def _prune_db_labels(db_labels: list[str], reachable: set[str] | None) -> list[str]:
    """Labels whose target is reachable; `reachable=None` (manifest unreadable) keeps all."""
    if reachable is None:
        return db_labels
    return [lbl for lbl in db_labels if _LABEL_TO_TARGET[lbl] in reachable]


def current_target() -> str:
    """The DB target the environment already implies (e.g. `export ITSM_ENV_FILE=...` before
    launch), so the picker's first render reflects it instead of overriding it. Always
    "production" in the browser, which has no env files."""
    override = os.environ.get("ITSM_ENV_FILE")
    if override and not is_browser() and Path(override).resolve() == _docker_test_env_file().resolve():
        return "docker_test"
    return "production"


def _snapshot_staged() -> bool:
    """Whether the trimmed MLflow mirror is staged next to this notebook (natively)."""
    path = mo.notebook_location() / "public" / "precomputed" / "mlflow_trim" / "production"
    return hasattr(path, "exists") and (path / "experiments.parquet").exists()


def render_data_source_picker(snapshot: bool = False) -> "mo.ui.radio":
    """Radio over the reachable DB targets (see `_read_reachable_targets`). When the manifest
    marks nothing reachable it still offers both, since every loading cell handles an empty
    precomputed file.

    `snapshot=True` (the notebooks that read the trimmed MLflow mirror) puts "Published
    snapshot" first: the only option in the browser, and natively the default whenever it is
    staged (unless ITSM_ENV_FILE already selects the docker test DB), with the live DBs one
    click away."""
    options = _prune_db_labels([_PRODUCTION, _DOCKER_TEST], _read_reachable_targets()) or [
        _PRODUCTION,
        _DOCKER_TEST,
    ]
    default_label = _TARGET_TO_LABEL.get(current_target(), options[0])
    if default_label not in options:
        default_label = options[0]
    if snapshot and is_browser():
        return mo.ui.radio([_SNAPSHOT], value=_SNAPSHOT, label="Data source")
    if snapshot and _snapshot_staged():
        if current_target() != "docker_test":
            default_label = _SNAPSHOT
        options = [_SNAPSHOT, *options]
    return mo.ui.radio(options, value=default_label, label="Data source")


def uses_snapshot(selection: str) -> bool:
    """Whether a picker selection reads the trimmed MLflow mirror instead of a live DB."""
    return is_browser() or selection == _SNAPSHOT


def apply_data_source(selection: str) -> str:
    """The DB target ("production" | "docker_test") for a picker label. Natively it also
    sets or clears `os.environ["ITSM_ENV_FILE"]` to match; in the browser it only names the
    `public/precomputed/<notebook>/<target>/` subdirectory every loading cell reads (see
    scripts/precompute_hpo_cache.py)."""
    target = _LABEL_TO_TARGET.get(selection, "production")
    if not is_browser():
        if target == "docker_test":
            os.environ["ITSM_ENV_FILE"] = str(_docker_test_env_file())
        else:
            os.environ.pop("ITSM_ENV_FILE", None)
    return target
