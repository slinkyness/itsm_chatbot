"""Every marimo notebook in eda/ must actually be importable.

A past find/replace pointed `get_pg_connection` / `get_mlflow_client` imports across eda/ at
a helper module that never defined them. `eda/worker_analysis.py` was therefore unrunnable
from that commit until it was noticed
during the notebook split -- and it kept passing every check we had, because `py_compile`
only parses and `marimo check` only inspects the cell graph. Neither executes an import.

This test executes each notebook's imports cell for real. It deliberately does NOT run the
notebook (that would need a live tracking DB); it runs exactly the statements that failed
silently for months.

Notebooks are located by scanning eda/ rather than by a hardcoded list, so a new notebook
is covered the day it lands instead of the day someone remembers to add it here.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

_EDA = Path(__file__).resolve().parents[2] / "eda"


def _notebooks() -> list[Path]:
    """Only files that are actually marimo notebooks -- a plain helper script that
    happens to live in eda/ (e.g. one meant to be run directly under WSL, not opened
    as a notebook) must not be misclassified just for having an import somewhere."""
    return sorted(
        p
        for p in _EDA.glob("*.py")
        if not p.name.startswith("_") and "import marimo" in p.read_text(encoding="utf-8")
    )


def _is_cell_decorator(dec: ast.expr) -> bool:
    """Matches `@app.cell` and `@app.cell(hide_code=True)` -- not any decorator."""
    if isinstance(dec, ast.Call):
        dec = dec.func
    return isinstance(dec, ast.Attribute) and dec.attr == "cell"


def _imports_cell_source(path: Path) -> str | None:
    """The body of the first `@app.cell` that contains imports, as runnable source.

    Marimo notebooks put their imports inside a decorated function, so the module-level
    `import` statements a normal linter would check simply are not there. Pulling the body
    out and running it is the only way to find out whether the names resolve.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if not any(_is_cell_decorator(dec) for dec in node.decorator_list):
            continue
        if not any(isinstance(sub, (ast.Import, ast.ImportFrom)) for sub in ast.walk(node)):
            continue
        # Drop the trailing `return (...)` -- the names are cell exports, meaningless here.
        body = [s for s in node.body if not isinstance(s, ast.Return)]
        if not body:
            return None
        module = ast.Module(body=body, type_ignores=[])
        ast.fix_missing_locations(module)
        return ast.unparse(module)
    return None


# The probe runs every notebook's imports cell inside ONE interpreter and reports per-file
# results as JSON. One subprocess per notebook is the obvious design and was the first
# attempt, but it costs a fresh torch import each time -- ~10 minutes for eight notebooks,
# which is long enough that nobody would run it. Sharing the interpreter cannot mask a
# failure: `from x import y` still raises ImportError for a missing `y` no matter how many
# times module `x` has already been imported.
_PROBE = """
import json, runpy, sys, traceback
from pathlib import Path

results = {}
for name, src_path in json.loads(sys.argv[1]).items():
    try:
        # runpy.run_path does not add src_path's own directory to sys.path, so a
        # notebook's sibling imports (e.g. `import _eda_helpers`) fail even though
        # the probe file sits right next to them in eda/ -- add it explicitly.
        nb_dir = str(Path(src_path).parent)
        if nb_dir not in sys.path:
            sys.path.insert(0, nb_dir)
        runpy.run_path(src_path, run_name="__notebook_probe__")
        results[name] = ""
    except BaseException:
        results[name] = traceback.format_exc()
print("@@PROBE@@" + json.dumps(results))
"""


@pytest.fixture(scope="session")
def probe_results() -> dict[str, str]:
    """{notebook name: "" if its imports cell executed, else the traceback}."""
    written: dict[str, str] = {}
    created: list[Path] = []
    for nb in _notebooks():
        source = _imports_cell_source(nb)
        if source is None:
            continue
        # Written into eda/ itself, not tmp_path: every notebook bootstraps sys.path from
        # `Path(__file__).parent.parent`, so the probe has to sit where the notebook sits
        # or that resolves to the wrong root. (`python -c` is worse still -- it leaves
        # __file__ undefined and every notebook fails identically, proving nothing.)
        target = _EDA / f"_import_probe_{nb.stem}.py"
        target.write_text(source, encoding="utf-8")
        created.append(target)
        written[nb.name] = str(target)

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE, json.dumps(written)],
            cwd=_EDA.parent,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
    finally:
        for path in created:
            path.unlink(missing_ok=True)

    marker = "@@PROBE@@"
    if marker not in proc.stdout:
        pytest.fail(
            "import probe did not report back -- it likely crashed before finishing:\n"
            f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
        )
    return json.loads(proc.stdout.rsplit(marker, 1)[1].strip())


@pytest.mark.slow
@pytest.mark.parametrize("notebook", _notebooks(), ids=lambda p: p.name)
def test_notebook_imports_resolve(notebook: Path, probe_results: dict[str, str]):
    if notebook.name not in probe_results:
        pytest.skip(f"{notebook.name} has no imports cell")
    error = probe_results[notebook.name]
    assert not error, (
        f"{notebook.name}'s imports cell does not execute -- the notebook cannot be "
        f"opened at all:\n{error[-2000:]}"
    )
