"""Runtime import-weight guard for the src modules the eda/ notebooks and the HPO tests load
(the AST-only counterpart for the notebooks themselves is tests/eda/test_wasm_import_closure.py).

src/tracking/trial_frames.py and src/evaluation/hpo_report.py both read the sweep-space
tables that live under src/hpo/, and for a long time that meant a module-level
`src.hpo.hpo_search_space` -> `torch` chain. The consequence was not slowness: on any machine whose CUDA stack is broken (a torch
import failure, or WSL host-RAM exhaustion killing the import mid-way) the whole
statistics test suite became UNCOLLECTABLE, which is how `_mark_params_complete` shipped with
two defects on its only code path and was found by hand instead of by CI.

Each import runs in a fresh subprocess: `sys.modules` in this process is already
polluted by whatever the rest of the suite imported, so an in-process assertion
would be meaningless.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]

_PROBE = """
import json, sys
import {module}
print(json.dumps(sorted(m for m in sys.modules if "." not in m)))
"""


def _toplevel_modules(module: str) -> set[str]:
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE.format(module=module)],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"importing {module} failed:\n{proc.stderr}"
    return set(json.loads(proc.stdout.strip().splitlines()[-1]))


@pytest.mark.parametrize(
    "module", ["src.tracking.trial_frames", "src.evaluation.hpo_report", "src.hpo.hpo_param_contract"]
)
@pytest.mark.parametrize("forbidden", ["torch", "transformers", "altair"])
def test_statistics_layer_imports_without_training_stack(module, forbidden):
    """Neither statistics module may drag the training stack (or a chart library) in at
    import time. altair used to arrive through the chart module the loader lived in, which
    bloated every notebook bundle that imported the statistics engine.

    torch arrives via src.hpo.hpo_search_space's batch-size clamp (now lazily imported
    from src.model.train_runtime) and transformers via src.config.model's download
    helpers (now imported inside those two functions).
    """
    loaded = _toplevel_modules(module)
    assert forbidden not in loaded, (
        f"{module} imports {forbidden} at module scope — this is what makes "
        f"the statistics tests uncollectable on a machine with a broken CUDA stack. "
        f"Import it lazily inside the function that needs it."
    )


# sklearn is deliberately NOT asserted against for the statistics modules.
# src.hpo.hpo_search_space builds the TF-IDF param tables from real TFIDFModel objects,
# which pulls sklearn in through hpo_param_contract.required_child_params; deferring that behind a lazy
# accessor was tried and reverted as more indirection than the saving justified.
# sklearn is cheap next to torch, and unlike torch it does not fail to import on a
# machine with no working GPU - which is the failure mode this file exists to prevent.


@pytest.mark.parametrize("module", ["src.tracking.mlflow_db", "src.tracking.mlflow_logging"])
@pytest.mark.parametrize("forbidden", ["torch", "mlflow", "psycopg2", "sklearn"])
def test_mlflow_helpers_import_without_db_or_training_stack(module, forbidden):
    """src/tracking/mlflow_db.py and src/tracking/mlflow_logging.py are imported by every eda/*.py
    WASM notebook's first cell, just to reach DB-free helpers (build_pg_uri/
    db_target_banner/is_production_db, EXPERIMENT_TFIDF/MBERT/XLMR/BYT5/
    EXPERIMENT_BY_FAMILY): none of which need mlflow, psycopg2, torch, or sklearn.
    None of the four has a WASM wheel bundled by default (psycopg2 has no WASM wheel
    at all; torch none either; mlflow/sklearn aren't in the Pyodide lockfile), so an
    eager top-level import of any of them breaks every WASM page's bootstrap, not
    just the specific cell that legitimately needs one.

    Confirmed the hard way (2026-09-16): a stale eager `import mlflow`/`import
    psycopg2` here reproduced as an actual multi-minute hang under a real
    `marimo export html-wasm` + browser run (Step 0's original, then-unexplained
    "Part B hangs indefinitely" finding): best-effort explanation is marimo/
    Pyodide's auto-install-on-missing-import path trying to resolve mlflow's large
    transitive dependency graph over the network. `src.model.train_runtime` (torch) and
    `src.model.tfidf_model` (sklearn) arrive transitively: via mlflow_logging.
    log_transformer_trial's now-lazy get_train_runtime/resolve_early_stopping import
    and the TF-IDF stages, respectively, not directly from either module's own
    top-level code.
    """
    loaded = _toplevel_modules(module)
    assert forbidden not in loaded, (
        f"{module} imports {forbidden} at module scope — every eda/*.py WASM "
        f"notebook imports this module just for its DB-free helpers/constants, so "
        f"this breaks page bootstrap even when nothing on the page needs {forbidden}. "
        f"Import it lazily inside the specific function that needs it."
    )
