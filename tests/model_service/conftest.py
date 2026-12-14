"""
tests/model_service/conftest.py
────────────────────────────────
Fixtures for docker/model_service's fixture-based smoke tests: no real
trained model required (the model-serving contract's fixture-based smoke tests).

mlflow_scratch/vocab_dir/tiny_byt5_dir live in the top-level tests/conftest.py
now (also needed by tests/agent/): this file keeps only what's genuinely
model_service-specific: the sys.path setup for its flat-import layout and the
manifest/module-reload helpers.

docker/model_service/app.py uses flat imports (`from model_manifest import
ModelManifest`) matching how the Dockerfile lays files out at /app, so tests
import it the same way: docker/model_service is put on sys.path rather than
treated as a package.
"""

import json
import sys
from pathlib import Path

_MODEL_SERVICE_DIR = Path(__file__).resolve().parents[2] / "docker" / "model_service"
if str(_MODEL_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODEL_SERVICE_DIR))


def write_manifest(tmp_path: Path, **fields) -> Path:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(fields))
    return manifest_path


_APP_MODULE_NAME = "_model_service_app_under_test"


def reload_app_module():
    """app.py reads MODEL_MANIFEST_PATH and loads the model at *import* time,
    each test needs a fresh module import after setting its own env var/mocks,
    not the cached module from a previous test.

    Loaded under a synthetic sys.modules name, NOT "app": this repo also has
    its own top-level app/ package (app/main.py, app/dependencies.py: the
    FastAPI gateway). agent/tools.py imports agent/incidents.py, which imports
    app.dependencies, so by the time any test here runs, the real "app"
    package may already be resolved and cached under sys.modules["app"].
    Popping that key and re-importing "app" is exactly the kind of thing whose
    result depends on sys.path/import-cache state at that moment: sometimes
    it finds docker/model_service/app.py (this file), sometimes it re-resolves
    the real app/ package instead, silently returning a module with no `.app`
    FastAPI instance. Loading by explicit file path under a name that cannot
    collide with anything sidesteps the ambiguity entirely, see
    importlib.util.spec_from_file_location.

    model_manifest.py (app.py's own `from model_manifest import ModelManifest`)
    doesn't collide with anything in this repo, so it's still resolved via the
    plain sys.path insertion above, only the "app" name itself needed this."""
    import importlib.util

    sys.modules.pop("model_manifest", None)
    sys.modules.pop(_APP_MODULE_NAME, None)

    spec = importlib.util.spec_from_file_location(_APP_MODULE_NAME, _MODEL_SERVICE_DIR / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_APP_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module
