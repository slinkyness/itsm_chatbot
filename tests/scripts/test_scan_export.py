"""
tests/scripts/test_scan_export.py
---------------------------------
scripts/scan_export.py: every rule on synthetic files of each kind it reads (text, baked page,
parquet, wheel/zip, gzip, data: URL), the narrow allowances, the review class for corpus text,
the command line, and one scan of the real eda/public/ (skipped when it is empty).

Secret-shaped strings are assembled at run time, so that this file itself holds none.
"""

import base64
import gzip
import io
import json
import urllib.parse
import warnings
import zipfile
from pathlib import Path

import polars as pl
import pytest

from scripts.scan_export import TERMS_ENV, Scanner, load_terms, main
from tests.conftest import checked

ROOT = Path(__file__).resolve().parents[2]

AT = "@"
EMAIL = f"jane.roe{AT}corp-mail.io"
HOME = "/".join(["", "home", "jroe", "work"])
CREDENTIAL_URL = "https:" + f"//svc:hunter2secret{AT}files.corp-mail.io/x"
ENDPOINT = "localhost" + ":5432"
TOKEN = "sk-" + "a1B2" * 8
TERM = "zzpartnerword"


def _scan(tmp_path: Path, files: dict[str, bytes | str], **options) -> Scanner:
    """Write `files` under a fresh folder and scan it."""
    root = tmp_path / f"case{len(list(tmp_path.iterdir()))}"
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)
    root.mkdir(exist_ok=True)
    scanner = Scanner(**options)
    scanner.scan(root)
    return scanner


def _rules(scanner: Scanner, level: str = "leak") -> set[str]:
    return {f.rule for f in scanner.findings.values() if f.level == level}


def _parquet(frame: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.write_parquet(buffer)
    return buffer.getvalue()


def _zip(members: dict[str, bytes | str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def test_generic_rules(tmp_path):
    violations: list[str] = []
    cases = {
        "user-path": [HOME, "/root/" + "eda_out", "/mnt/" + "c/Projects", "C:" + "\\Users\\jroe",
                      json.dumps({"p": "C:" + "\\Users\\nadia"}), "file://" + HOME],
        "email": [f"contact {EMAIL}.", json.dumps(f"line\n{EMAIL}"), EMAIL.replace(AT, "\\u0040")],
        "url-credentials": [CREDENTIAL_URL],
        "db-endpoint": [ENDPOINT, "localhost:" + "55433", "10.0.0.5:" + "55432", "db.corp-mail.io:" + "27017", "postgresql:" + "//reader/mlflow",
                        "host=" + "dbbox user=x port=5432"],
        "token": [TOKEN, "ghp_" + "A1" * 20, "hf_" + "b2" * 18, "AKIA" + "ABCDEFGH12345678",
                  "-----BEGIN RSA " + "PRIVATE KEY-----"],
    }
    for rule, texts in cases.items():
        for i, text in enumerate(texts):
            with checked(violations, f"{rule}#{i}"):
                found = _rules(_scan(tmp_path, {"notes.md": text}))
                if rule not in found:
                    violations.append(f"{rule}#{i}: not reported, found {sorted(found)}")
    clean = ["see https://example.org/home/page and /home/pyodide/x", f"user{AT}example.com",
             "task-ticket-classification-overview-2", "a:3306 and time 12:54", "@app.cell",
             "postgresql://{user}:{password}" + AT + "{host}/db", "https://api.example.org/Users/list",
             "Docker test DB (localhost:" + "55432)"]
    for i, text in enumerate(clean):
        with checked(violations, f"clean#{i}"):
            scanner = _scan(tmp_path, {"notes.md": text})
            if scanner.findings:
                violations.append(f"clean#{i}: false finding {sorted(_rules(scanner))} in {text!r}")
    if violations:
        raise AssertionError(f"generic rules failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_containers_are_opened(tmp_path):
    violations: list[str] = []
    payload = base64.b64encode(f"name\n{EMAIL}\n".encode()).decode()
    frame = pl.DataFrame({"name": ["x"]})
    cases = {
        "parquet value": ({"t.parquet": _parquet(pl.DataFrame({"src": [HOME]}))}, "user-path"),
        "parquet column name": ({"t.parquet": _parquet(frame.rename({"name": HOME}))}, "user-path"),
        "parquet list of struct": (
            {"t.parquet": _parquet(pl.DataFrame({"v": [[{"who": EMAIL}]]}))}, "email"),
        "parquet categorical": (
            {"t.parquet": _parquet(pl.DataFrame({"c": [ENDPOINT]}, schema={"c": pl.Categorical}))},
            "db-endpoint"),
        "wheel member": ({"w-1-py3-none-any.whl": _zip({"pkg/mod.py": f"P = '{HOME}'"})}, "user-path"),
        "nested zip": ({"a.zip": _zip({"b.zip": _zip({"c.txt": TOKEN})})}, "token"),
        "gzip": ({"s.json.gz": gzip.compress(json.dumps({"p": HOME}).encode())}, "user-path"),
        "data url": ({"index.html": f'<a href="data:text/csv;base64,{payload}">x</a>'}, "email"),
        "parquet in data url": (
            {"index.html": '"data:application/octet-stream;base64,'
                           + base64.b64encode(_parquet(pl.DataFrame({"src": [HOME]}))).decode() + '"'},
            "user-path"),
        "notebook source": (
            {"index.html": f'<marimo-code hidden="">{urllib.parse.quote(EMAIL, safe="")}</marimo-code>'},
            "email"),
        "html entity": ({"index.html": EMAIL.replace(AT, "&#64;")}, "email"),
    }
    for label, (files, rule) in cases.items():
        with checked(violations, label):
            scanner = _scan(tmp_path, files)
            if rule not in _rules(scanner):
                violations.append(f"{label}: {rule} not reported, found {sorted(_rules(scanner))}")
            if scanner.errors:
                violations.append(f"{label}: errors {scanner.errors}")
    with checked(violations, "unreadable file"):
        scanner = _scan(tmp_path, {"broken.parquet": b"PAR1 not a table"})
        if not scanner.errors:
            violations.append("unreadable file: a file that cannot be opened must be an error")
    if violations:
        raise AssertionError(f"containers failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_language_mix(tmp_path):
    violations: list[str] = []
    mix_rows = pl.DataFrame({"basis": ["partner_mix"], "group": ["partner mix"], "partner_share": [0.9]})
    unset = pl.DataFrame({"basis": ["detected"], "group": ["de"], "partner_share": [None]},
                         schema_overrides={"partner_share": pl.Float64})
    flagged = {
        "parquet rows": {"languages.parquet": _parquet(mix_rows)},
        "parquet group only": {"t.parquet": _parquet(pl.DataFrame({"group": ["partner_mix"]}))},
        "parquet share only": {"t.parquet": _parquet(pl.DataFrame({"partner_share": [None, 0.5]}))},
        "json rows": {"r.json": json.dumps([{"group": "partner mix", "f1": 0.5}])},
        "json share column": {"r.json": json.dumps({"partner_share": [None, 0.4]})},
        "escaped in page": {"index.html": json.dumps(json.dumps({"partner_share": 0.25}))},
        "csv": {"r.csv": "group,partner_share\nde,0.5\n"},
    }
    for label, files in flagged.items():
        with checked(violations, label):
            if "language-mix" not in _rules(_scan(tmp_path, files)):
                violations.append(f"{label}: not reported")
            if "language-mix" in _rules(_scan(tmp_path, files, allow_language_mix=True)):
                violations.append(f"{label}: reported although allowed")
    clean = {
        "unset parquet": {"languages.parquet": _parquet(unset)},
        "null json": {"r.json": json.dumps({"partner_share": None, "rows": {"partner_share": [None, None]}})},
        "empty csv": {"r.csv": "group,partner_share\nde,\n"},
        "source code": {"m.py": 'rows.filter(pl.col("basis") == "partner_mix").select("partner_share")'},
    }
    for label, files in clean.items():
        with checked(violations, label):
            found = _rules(_scan(tmp_path, files))
            if found:
                violations.append(f"{label}: false finding {sorted(found)}")
    if violations:
        raise AssertionError(f"language mix failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_private_words(tmp_path, monkeypatch):
    violations: list[str] = []
    terms_file = tmp_path / "terms.txt"
    terms_file.write_text(f"# words that must not ship\n{TERM}  # partner\n\nMyXY\n", encoding="utf-8")
    with checked(violations, "load"):
        monkeypatch.setenv(TERMS_ENV, str(terms_file))
        if load_terms() != (TERM, "MyXY"):
            violations.append(f"load: got {load_terms()}")
        monkeypatch.delenv(TERMS_ENV)
        if load_terms() != ():
            violations.append("load: words without a named file")
    cases = {
        "upper case": {"a.md": TERM.upper()},
        "path segment": {"a.md": f"x/{TERM}_2/y"},
        "file name": {f"{TERM}.md": "nothing"},
        "folder name": {f"{TERM}/a.md": "nothing"},
        "zip member name": {"a.zip": _zip({f"{TERM}/a.md": "nothing"})},
        "binary": {"a.png": b"\x89PNG\x00\x00" + TERM.encode()},
        "parquet": {"t.parquet": _parquet(pl.DataFrame({"v": [f"the {TERM}"]}))},
    }
    for label, files in cases.items():
        with checked(violations, label):
            if "private-word" not in _rules(_scan(tmp_path, files, terms=(TERM,))):
                violations.append(f"{label}: not reported")
    with checked(violations, "inside a longer word"):
        if _scan(tmp_path, {"a.js": "this.myXyz = amyxy"}, terms=("MyXY",)).findings:
            violations.append("inside a longer word: reported")
    with checked(violations, "corpus text is still a leak"):
        files = {"public/data/normalized/a.csv": f"t\n{TERM}\n"}
        if "private-word" not in _rules(_scan(tmp_path, files, terms=(TERM,))):
            violations.append("corpus text is still a leak: not a leak")
    if violations:
        raise AssertionError(f"private words failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_classes_allowances_and_masking(tmp_path):
    violations: list[str] = []
    body = f"text\n{EMAIL} {HOME} {TOKEN} {CREDENTIAL_URL}\n"
    with checked(violations, "corpus review"):
        files = {"public/data/normalized/a.csv": body,
                 "public/data/cleaned/c/train.parquet": _parquet(pl.DataFrame({"t": [body]}))}
        for label, scanner in (("folder", _scan(tmp_path, files)),
                               ("zip", _scan(tmp_path, {"b.zip": _zip({f"s/eda/{k}": v
                                                                       for k, v in files.items()})}))):
            if scanner.leaks() or "email" not in _rules(scanner, "review"):
                violations.append(f"corpus review ({label}): {scanner.report()}")
    with checked(violations, "outside the corpora"):
        if "email" not in _rules(_scan(tmp_path, {"public/precomputed/a.csv": body})):
            violations.append("outside the corpora: an e-mail address must be a leak")
    with checked(violations, "vendored"):
        noise = f"var t=\"nO{AT}x.HSQ\";route('/home/" + "recent_files')"
        if _scan(tmp_path, {"assets/index-Ab12_d-9.js": noise}).findings:
            violations.append("vendored: allowance did not apply")
        if _rules(_scan(tmp_path, {"assets/index.js": noise})) != {"email", "user-path"}:
            violations.append("vendored: allowance applied to a file without a build hash")
        if _rules(_scan(tmp_path, {"assets/index-Ab12_d-9.js": f"{EMAIL} {HOME}"})) != {"email", "user-path"}:
            violations.append("vendored: real address or home folder accepted in a build file")
    with checked(violations, "masking"):
        report = _scan(tmp_path, {f"{TERM}.md": f"{body}{TERM}"}, terms=(TERM,)).report()
        for secret in (EMAIL, "jroe", TOKEN, "hunter2secret", TERM):
            if secret in report:
                violations.append(f"masking: the report shows {secret!r}")
    if violations:
        raise AssertionError(f"classes failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_command_line(tmp_path, monkeypatch, capsys):
    violations: list[str] = []
    monkeypatch.delenv(TERMS_ENV, raising=False)
    clean, dirty, mix = tmp_path / "clean.md", tmp_path / "dirty.md", tmp_path / "mix.json"
    clean.write_text("nothing here", encoding="utf-8")
    dirty.write_text(HOME, encoding="utf-8")
    mix.write_text(json.dumps({"group": "partner_mix"}), encoding="utf-8")
    cases = {
        "clean": ([str(clean)], 0),
        "leak": ([str(clean), str(dirty)], 1),
        "mix": ([str(mix)], 1),
        "mix allowed": ([str(mix), "--allow-language-mix"], 0),
        "missing path": ([str(tmp_path / "absent")], 2),
    }
    for label, (argv, expected) in cases.items():
        with checked(violations, label):
            status = main(argv)
            if status != expected:
                violations.append(f"{label}: exit {status}, expected {expected}: {capsys.readouterr().out}")
    with checked(violations, "missing word list"):
        monkeypatch.setenv(TERMS_ENV, str(tmp_path / "absent.txt"))
        if main([str(clean)]) != 2:
            violations.append("missing word list: a named file that is absent must not pass")
    if violations:
        raise AssertionError(f"command line failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_published_folder_holds_no_leak():
    public = ROOT / "eda" / "public"
    if not any(p.is_file() and p.name != ".gitkeep" for p in public.rglob("*")):
        pytest.skip("eda/public is empty: nothing to scan")
    scanner = Scanner(terms=load_terms())
    scanner.scan(public)
    if scanner.reviews():
        warnings.warn("leak scan, findings to review:\n" + scanner.report(), stacklevel=1)
    # Raised rather than asserted: pytest would append the repr of every finding to the report.
    if scanner.errors or scanner.leaks():
        raise AssertionError(f"leaks or unscanned files in eda/public:\n{scanner.report()}")
