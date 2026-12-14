"""AST-only guard for the browser (Pyodide/WASM) exports of the eda/ notebooks.

What broke those exports was never importing `src` itself, but a heavy, non-Pyodide package
imported at module level somewhere in a browser-reached module's closure (torch, mlflow,
psycopg2 and the like). This walks each exportable notebook's import closure statically,
executing nothing, and fails when it reaches the blocklist:

- module level = a module's top-level statements; in a notebook, also every
  `@app.cell` / `@app.function` body and `with app.setup:` block, since those run on load;
- skipped = imports inside a plain function body (lazy) or under `if TYPE_CHECKING:`, and
  the native arm of an `if` that tests for emscripten/wasm/pyodide;
- first-party names resolve to repo files (`src.*`, `utils.*`) and, from a file in eda/, to
  the bare sibling helpers (`_chart_helpers`), which marimo bundles as wheels.

It also holds the eda/ helpers to the rule that makes them work in the browser at all:
no `Path(__file__)` (inside a wheel it points into site-packages, not the notebook dir).
"""

from __future__ import annotations

import ast
import sys
from collections import deque
from pathlib import Path

import pytest
from tests.conftest import checked

_ROOT = Path(__file__).resolve().parents[2]
_EDA = _ROOT / "eda"

EXPORTABLE = ["eda.py", "data_statistics.py", "hpo_advisor.py", "tfidf_hpo_advisor.py", "worker_analysis.py", "cost_report.py", "findings.py"]
BLOCKLIST = {"torch", "transformers", "mlflow", "psycopg", "psycopg2", "sqlalchemy", "spacy", "pymc"}
_FIRST_PARTY = {"src", "utils"}


def _resolve(dotted: str, from_dir: Path) -> Path | None:
    parts = dotted.split(".")
    base = _ROOT if parts[0] in _FIRST_PARTY else from_dir
    p = base.joinpath(*parts)
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    return None


def _guard_is_native_body(test: ast.expr) -> bool | None:
    text = ast.unparse(test).lower()
    if not any(k in text for k in ("emscripten", "wasm", "pyodide")):
        return None
    return "!=" in text or text.startswith("not ") or " not in " in text


def _is_cell(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(("app.cell" in ast.unparse(d)) or ("app.function" in ast.unparse(d)) for d in fn.decorator_list)


def _module_level_imports(tree: ast.Module, notebook: bool) -> list[tuple[str, list[str]]]:
    found: list[tuple[str, list[str]]] = []

    def visit(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.Import):
                found.extend((a.name, []) for a in st.names)
            elif isinstance(st, ast.ImportFrom):
                if st.level == 0 and st.module:
                    found.append((st.module, [a.name for a in st.names]))
            elif isinstance(st, ast.If):
                if "TYPE_CHECKING" in ast.unparse(st.test):
                    continue
                native_body = _guard_is_native_body(st.test)
                if native_body is None:
                    visit(st.body)
                    visit(st.orelse)
                elif native_body:
                    visit(st.orelse)
                else:
                    visit(st.body)
            elif isinstance(st, ast.Try):
                visit(st.body)
                for handler in st.handlers:
                    visit(handler.body)
                visit(st.orelse)
                visit(st.finalbody)
            elif isinstance(st, (ast.With, ast.For, ast.While, ast.ClassDef)):
                visit(st.body)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and notebook and _is_cell(st):
                visit(st.body)

    visit(tree.body)
    return found


def _closure(start: Path) -> tuple[dict[Path, Path | None], dict[str, Path]]:
    """(first-party file -> the file that imported it, third-party root -> first importer)."""
    seen: dict[Path, Path | None] = {start: None}
    third: dict[str, Path] = {}
    queue = deque([start])
    while queue:
        f = queue.popleft()
        source = f.read_text(encoding="utf-8")
        notebook = f.parent == _EDA and "marimo.App(" in source
        for dotted, names in _module_level_imports(ast.parse(source), notebook):
            target = _resolve(dotted, f.parent)
            if target is None:
                third.setdefault(dotted.split(".")[0], f)
                continue
            parts = dotted.split(".")
            hits = [_resolve(".".join(parts[:i]), f.parent) for i in range(1, len(parts))]
            hits += [target] + [_resolve(f"{dotted}.{n}", f.parent) for n in names]
            for hit in hits:
                if hit is not None and hit not in seen:
                    seen[hit] = f
                    queue.append(hit)
    return seen, third


def _chain(seen: dict[Path, Path | None], f: Path | None) -> str:
    out = []
    while f is not None:
        out.append(f.relative_to(_ROOT).as_posix())
        f = seen[f]
    return " <- ".join(out)


@pytest.mark.parametrize("notebook", EXPORTABLE)
def test_exportable_notebook_closure_avoids_the_blocklist(notebook):
    seen, third = _closure(_EDA / notebook)
    reached = {root: importer for root, importer in third.items() if root in BLOCKLIST}
    assert not reached, "\n".join(
        f"{notebook} reaches {root} at module level: {_chain(seen, importer)}"
        for root, importer in sorted(reached.items())
    )


@pytest.mark.parametrize("helper", sorted(p.name for p in _EDA.glob("_*.py")))
def test_eda_helpers_never_resolve_paths_from_dunder_file(helper):
    tree = ast.parse((_EDA / helper).read_text(encoding="utf-8"))
    offenders = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).split(".")[-1] == "Path"
        and any(isinstance(a, ast.Name) and a.id == "__file__" for a in node.args)
    ]
    assert not offenders, (
        f"eda/{helper} builds a path from __file__ (lines {offenders}); in a WASM export it "
        "points into site-packages. Use mo.notebook_location() / 'public' / ... instead."
    )


def test_the_walk_sees_a_blocked_import_when_one_is_there(tmp_path, monkeypatch):
    """The guard itself must be able to fail: a cell-level and a transitive heavy import are
    both caught, and a native-guarded or function-level one is not."""
    violations: list[str] = []
    (tmp_path / "_helper.py").write_text("import mlflow\n", encoding="utf-8")
    nb = tmp_path / "nb.py"
    nb.write_text(
        "import marimo\napp = marimo.App()\n"
        "@app.cell\ndef _():\n    import _helper\n    import sys\n"
        "    if sys.platform != 'emscripten':\n        import torch\n"
        "    def lazy():\n        import psycopg2\n    return\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "_EDA", tmp_path)
    _, third = _closure(nb)
    with checked(violations, "walk_see_blocked_import_that_there"):
        if not ("mlflow" in third):
            violations.append(f"walk_see_blocked_import_that_there: the walk must see a blocked import that is there, got {sorted(third)}")
    with checked(violations, "walk_not_report_imports_that_absent"):
        if not ("torch" not in third and "psycopg2" not in third):
            violations.append(f"walk_not_report_imports_that_absent: the walk must not report imports that are absent, got {sorted(third)}")

    if violations:
        raise AssertionError(
            f"Validation def the_walk_sees_a_blocked_import_when_one_is_there failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
