"""Leak scanner for files about to be shared: exported notebook pages, staged data, zips.

Usage:
    python scripts/scan_export.py PATH [PATH ...] [--allow-language-mix]

PATH is a folder, a zip or a single file. Scanned: text (HTML, JS, JSON, CSV, Markdown, ...),
parquet and Arrow column names and string values, zip / wheel / gzip members, decoded `data:`
URLs and the URL-encoded notebook source of a baked page. Other binary files are searched for
private words only.

Rules: user-path (home and mount folders), email, url-credentials, db-endpoint, token,
language-mix (share-weighted rows, unless --allow-language-mix) and private-word. Private words
are read from the untracked file named by the environment variable ITSM_SCAN_TERMS (one word or
phrase per line, `#` starts a comment); a word matches in any case, but not inside a longer word.

Classes: a `leak` fails the run. A `review` finding (a generic rule hit inside the text corpora
under public/data/normalized or public/data/cleaned, which is published third-party text) is
reported but does not fail it.

Exit status: 0 no leak, 1 leaks found, 2 nothing could be scanned as asked.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import gzip
import html
import io
import os
import re
import sys
import urllib.parse
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import polars as pl

TERMS_ENV = "ITSM_SCAN_TERMS"
LEAK = "leak"
REVIEW = "review"
_MAX_DEPTH = 6  # nesting of archives and embedded payloads

_TEXT_SUFFIXES = {".html", ".htm", ".js", ".mjs", ".css", ".json", ".jsonl", ".csv", ".tsv", ".md",
                  ".txt", ".py", ".toml", ".yml", ".yaml", ".svg", ".xml", ".map", ".webmanifest",
                  ".cfg", ".ini", ".sh", ".env"}
_MARKUP_SUFFIXES = {".html", ".htm", ".svg", ".xml"}
_CORPUS_PATH = re.compile(r"(?:^|[/!])public/data/(?:normalized|cleaned)/")
# The notebook runtime's own build output (hashed file names under assets/). Two narrow
# allowances apply to it, see _is_vendored_noise.
_VENDORED_PATH = re.compile(r"(?:^|[/!])assets/[^/!]+-[A-Za-z0-9_-]{8}\.(?:js|css)$")
_VENDORED_HOME_ROUTES = {"workspace_files", "tutorial", "shutdown_session", "running_notebooks",
                         "recent_files"}
# Home folders of the browser Python runtimes, the same on every machine.
_RUNTIME_HOMES = {"pyodide", "web_user"}
# The throwaway test database of the tracked docker/test_db compose file; the notebooks' data
# source picker names it in its label. Only this host and port: every other endpoint is a leak.
_PUBLISHED_ENDPOINTS = {"localhost:55432"}
# Domains reserved for documentation (RFC 2606).
_PLACEHOLDER_DOMAINS = re.compile(r"@(?:[a-z0-9-]+\.)*example(?:\.(?:com|org|net))?$", re.IGNORECASE)


@dataclass(frozen=True)
class Rule:
    """One generic pattern. `hints` are literals of which a matching text must hold one, so
    that the pattern only runs where it can match; group `keep`, when present, is the part of
    a match that a report may show unmasked."""

    name: str
    pattern: re.Pattern[str]
    hints: tuple[str, ...]


_DB_PORTS = r"(?:5432|5433|5434|55432|55433|27017|27020|3306|6379)"
_SEP = r"(?:\\{1,4}|/)"

RULES: tuple[Rule, ...] = (
    Rule("user-path", re.compile(
        rf"(?<![A-Za-z0-9._-])(?P<keep>/home/|/Users/|[A-Za-z]:{_SEP}Users{_SEP})(?P<who>[A-Za-z0-9._-]+)"),
         ("/home/", "Users")),
    Rule("user-path", re.compile(r"(?<![A-Za-z0-9._-])(?P<keep>/root/)[A-Za-z0-9._-]+"), ("/root/",)),
    Rule("user-path", re.compile(r"(?<![A-Za-z0-9._-])(?P<keep>/mnt/[a-z]/|/content/drive/)[A-Za-z0-9._-]+"),
         ("/mnt/", "/content/drive/")),
    Rule("email", re.compile(
        r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}(?![A-Za-z0-9])"),
         ("@",)),
    Rule("url-credentials", re.compile(
        r"(?<![A-Za-z0-9+.-])(?P<keep>[A-Za-z][A-Za-z0-9+.-]{1,30}://)"
        r"[^\s/:@\"'<>{}$`\\]{1,100}:[^\s/@\"'<>{}$`\\]{1,200}@[A-Za-z0-9\[]"),
         ("://",)),
    Rule("db-endpoint", re.compile(
        r"(?<![A-Za-z0-9._-])(?:localhost|127\.0\.0\.1|host\.docker\.internal|(?:\d{1,3}\.){3}\d{1,3}"
        r"|[A-Za-z][A-Za-z0-9-]{0,62}(?:\.[A-Za-z0-9-]{1,63}){1,8}|postgres|mongo|mongodb|redis|db)"
        rf":{_DB_PORTS}(?![0-9])"),
         (":5432", ":5433", ":5434", ":55432", ":55433", ":27017", ":27020", ":3306", ":6379")),
    Rule("db-endpoint", re.compile(
        r"(?<![A-Za-z0-9+.-])(?P<keep>(?:postgres(?:ql)?|mysql|mongodb|redis|amqp)(?:\+[a-z0-9]+)?://)"
        r"[A-Za-z0-9\[][^\s\"'<>{}$`\\]*"),
         ("://",)),
    Rule("db-endpoint", re.compile(
        r"(?<![A-Za-z0-9_])(?P<keep>host=)[A-Za-z0-9._-]+[ \t]+(?:[a-z]+=[^\s\"']+[ \t]+){0,3}port=\d{2,5}"),
         ("host=",)),
    Rule("token", re.compile(
        r"(?<![A-Za-z0-9_-])(?:sk-(?:ant-|proj-)?(?=[A-Za-z_-]{0,60}\d)[A-Za-z0-9_-]{20,}"
        r"|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,}|glpat-[A-Za-z0-9_-]{20,}"
        r"|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[abprs]-[A-Za-z0-9-]{20,}"
        r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"),
         ("sk-", "gh", "glpat-", "hf_", "AKIA", "AIza", "xox", "eyJ")),
    Rule("token", re.compile(r"(?P<keep>-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----)"), ("PRIVATE KEY",)),
)

# Share-weighted language rows as they appear in JSON, chart specifications and baked tables.
_MIX_TEXT = (
    re.compile(r"[\"'](?:group|basis)[\"']\s*:\s*[\"']partner[_ ]mix[\"']"),
    re.compile(r"[\"']partner_share[\"']\s*:\s*(?:\"?-?\.?\d|\[[^\]]{0,2000}?\d)"),
)
_MIX_VALUES = ["partner_mix", "partner mix"]
_MIX_SHARE = "partner_share"

_DATA_URL = re.compile(
    r"data:(?P<mime>[A-Za-z0-9.+-]+/[A-Za-z0-9.+-]+)?(?P<params>(?:;[A-Za-z0-9=._-]+)*),"
    r"(?P<body>[A-Za-z0-9+/=%._~-]{16,})")
_NOTEBOOK_SOURCE = re.compile(r"(<marimo-code[^>]*>)(.*?)(</marimo-code>)", re.DOTALL)
_ESCAPED_UNICODE = re.compile(r"\\{1,4}u([0-9a-fA-F]{4})")
_ESCAPED_BLANK = re.compile(r"(?<!\\)((?:\\\\)*)\\[ntr]")


@dataclass
class Finding:
    """All hits of one rule in one file (or archive member)."""

    path: str
    rule: str
    level: str
    count: int = 0
    sample: str = ""


@dataclass
class Scanner:
    """Collects findings over any number of paths. `terms` are the private words."""

    terms: tuple[str, ...] = ()
    allow_language_mix: bool = False
    findings: dict[tuple[str, str], Finding] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    files: int = 0

    def __post_init__(self) -> None:
        alternatives = "|".join(re.escape(t) for t in sorted(self.terms, key=len, reverse=True))
        self._term_pattern = (re.compile(rf"(?<![^\W\d_])(?:{alternatives})(?![^\W\d_])", re.IGNORECASE)
                              if alternatives else None)
        hints = sorted({h for rule in RULES for h in rule.hints} | {"partner"})
        self._prefilter = "|".join([re.escape(h) for h in hints]
                                   + [f"(?i:{re.escape(t)})" for t in self.terms])

    # -- results ---------------------------------------------------------------------------

    def leaks(self) -> list[Finding]:
        """The findings that fail a run."""
        return [f for f in self.findings.values() if f.level == LEAK]

    def reviews(self) -> list[Finding]:
        """The findings to look at that do not fail a run."""
        return [f for f in self.findings.values() if f.level == REVIEW]

    def report(self) -> str:
        """The findings as text, leaks first, every sample masked."""
        lines = [f"scanned {self.files} files and members"]
        for title, found in (("LEAKS", self.leaks()), ("REVIEW (does not fail the run)", self.reviews())):
            lines.append(f"{title}: {sum(f.count for f in found)} hits in {len({f.path for f in found})} files")
            for f in sorted(found, key=lambda f: (f.rule, f.path)):
                lines.append(f"  {f.rule:<15} {f.count:>7}  {self._mask_terms(f.path)}  [{f.sample}]")
        lines += [f"ERROR {self._mask_terms(e)}" for e in self.errors]
        return "\n".join(lines)

    def _mask_terms(self, text: str) -> str:
        return self._term_pattern.sub(lambda m: _mask(m.group(0), 1), text) if self._term_pattern else text

    def _add(self, path: str, rule: str, sample: str, count: int = 1) -> None:
        level = REVIEW if rule not in ("private-word", "language-mix") and _CORPUS_PATH.search(path) else LEAK
        found = self.findings.setdefault((path, rule), Finding(path, rule, level, sample=sample))
        found.count += count

    # -- walking ---------------------------------------------------------------------------

    def scan(self, target: Path) -> None:
        """Scan a folder, an archive or a single file."""
        if not target.exists():
            self.errors.append(f"{target}: does not exist")
            return
        root = target.resolve()
        members = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
        for member in members:
            try:
                data = member.read_bytes()
            except OSError as exc:
                self.errors.append(f"{member}: unreadable ({type(exc).__name__})")
                continue
            name = member.relative_to(root).as_posix() if member != root else member.name
            self._scan_terms(member.as_posix(), name)
            self.scan_bytes(member.as_posix(), data)
        self._shorten(root.parent.as_posix().rstrip("/") + "/")

    def _shorten(self, prefix: str) -> None:
        """Report paths from the scanned target's name on, not from the machine's root."""
        for key, found in list(self.findings.items()):
            if found.path.startswith(prefix):
                del self.findings[key]
                found.path = found.path[len(prefix):]
                self.findings[(found.path, found.rule)] = found

    def scan_bytes(self, path: str, data: bytes, depth: int = 0) -> None:
        """Scan one file's content, choosing the reader by its first bytes, then its suffix."""
        self.files += 1
        if depth > _MAX_DEPTH:
            self.errors.append(f"{path}: nested deeper than {_MAX_DEPTH} levels, not scanned")
            return
        suffix = Path(path.rsplit("!", 1)[-1]).suffix.lower()
        try:
            if data[:4] == b"PK\x03\x04":
                self._scan_zip(path, data, depth)
            elif data[:2] == b"\x1f\x8b":
                self.scan_bytes(f"{path}!{Path(path).stem}", gzip.decompress(data), depth + 1)
            elif data[:4] == b"PAR1":
                self._scan_frame(path, pl.read_parquet(io.BytesIO(data)))
            elif data[:6] == b"ARROW1":
                self._scan_frame(path, pl.read_ipc(io.BytesIO(data), memory_map=False))
            elif data[:4] == b"\xff\xff\xff\xff":
                self._scan_frame(path, pl.read_ipc_stream(io.BytesIO(data)))
            elif suffix in _TEXT_SUFFIXES or b"\x00" not in data[:8192]:
                self._scan_text(path, data.decode("utf-8", errors="replace"), suffix, depth)
            else:
                self._scan_terms(path, data.decode("latin-1"))
        # A file that cannot be opened has not been checked: that is an error of the run.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.errors.append(f"{path}: could not be read ({type(exc).__name__})")

    def _scan_zip(self, path: str, data: bytes, depth: int) -> None:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    self._scan_terms(f"{path}!{info.filename}", info.filename)
                    self.scan_bytes(f"{path}!{info.filename}", archive.read(info), depth + 1)

    # -- text ------------------------------------------------------------------------------

    def _scan_text(self, path: str, text: str, suffix: str, depth: int) -> None:
        if "<marimo-code" in text:
            text = _NOTEBOOK_SOURCE.sub(lambda m: m[1] + urllib.parse.unquote(m[2]) + m[3], text)
        if "\\" in text:
            text = _ESCAPED_UNICODE.sub(lambda m: chr(int(m[1], 16)), text)
            text = text.replace("\\/", "/")
        if "data:" in text:
            text = _DATA_URL.sub(lambda m: self._scan_payload(path, m, depth), text)
        if suffix in _MARKUP_SUFFIXES and "&" in text:
            text = html.unescape(text)
        if "\\" in text:
            text = _ESCAPED_BLANK.sub(r"\1 ", text).replace('\\"', '"')
        self._apply_rules(path, text)
        self._scan_terms(path, text)
        if not self.allow_language_mix:
            for pattern in _MIX_TEXT:
                if "partner" in text:
                    for match in pattern.finditer(text):
                        self._add(path, "language-mix", match.group(0)[:20] + "...")
            if suffix in (".csv", ".tsv"):
                self._scan_mix_table(path, text, "\t" if suffix == ".tsv" else ",")

    def _scan_payload(self, path: str, match: re.Match[str], depth: int) -> str:
        """Scan the decoded content of one data: URL and return the URL without its payload."""
        body = match["body"]
        if "base64" in match["params"]:
            try:
                decoded = base64.b64decode(body + "=" * (-len(body) % 4))
            except (binascii.Error, ValueError):
                return match.group(0)
        else:
            decoded = urllib.parse.unquote_to_bytes(body)
        mime = match["mime"] or "text/plain"
        if not mime.startswith(("image/", "font/", "audio/", "video/")) or mime == "image/svg+xml":
            suffix = {"text/csv": ".csv", "application/json": ".json", "text/html": ".html",
                      "image/svg+xml": ".svg"}.get(mime, "")
            self.scan_bytes(f"{path}!data{suffix}", decoded, depth + 1)
        else:
            self._scan_terms(path, decoded.decode("latin-1"))
        return f"data:{mime},"

    def _apply_rules(self, path: str, text: str) -> None:
        vendored = bool(_VENDORED_PATH.search(path))
        for rule in RULES:
            if not any(hint in text for hint in rule.hints):
                continue
            for match in rule.pattern.finditer(text):
                if _is_allowed(rule.name, match, vendored):
                    continue
                keep = match.groupdict().get("keep")
                self._add(path, rule.name, _mask(match.group(0), len(keep) if keep else _SHOWN[rule.name]))

    def _scan_terms(self, path: str, text: str) -> None:
        if self._term_pattern:
            for match in self._term_pattern.finditer(text):
                self._add(path, "private-word", _mask(match.group(0), 1))

    def _scan_mix_table(self, path: str, text: str, separator: str) -> None:
        header = text.split("\n", 1)[0]
        if not any(name in header for name in (_MIX_SHARE, "group", "basis")):
            return
        frame = pl.read_csv(io.BytesIO(text.encode()), separator=separator, infer_schema=False,
                            truncate_ragged_lines=True)
        self._scan_mix_columns(path, frame)

    # -- tables ----------------------------------------------------------------------------

    def _scan_frame(self, path: str, frame: pl.DataFrame) -> None:
        """Scan column names and every string value of a table, nested ones included."""
        self._apply_rules(path, "\n".join(frame.columns))
        self._scan_terms(path, "\n".join(frame.columns))
        if not self.allow_language_mix:
            self._scan_mix_columns(path, frame)
        for values in _string_series(frame):
            hits = values.filter(values.str.contains(self._prefilter))
            if hits.len():
                # One value per line: no pattern spans a newline into the next value.
                text = "\n".join(hits.to_list())
                self._apply_rules(path, text)
                self._scan_terms(path, text)
                if not self.allow_language_mix:
                    for pattern in _MIX_TEXT:
                        for match in pattern.finditer(text):
                            self._add(path, "language-mix", match.group(0)[:20] + "...")

    def _scan_mix_columns(self, path: str, frame: pl.DataFrame) -> None:
        if _MIX_SHARE in frame.columns:
            share = frame[_MIX_SHARE]
            filled = frame.height - share.null_count()
            if share.dtype == pl.String:
                filled = int(share.str.strip_chars().str.len_bytes().gt(0).sum())
            if filled:
                self._add(path, "language-mix", f"{_MIX_SHARE} has values", filled)
        for column in ("group", "basis"):
            if column in frame.columns:
                rows = int(frame[column].cast(pl.String, strict=False).is_in(_MIX_VALUES).sum())
                if rows:
                    self._add(path, "language-mix", f"{column} == partner mix", rows)


# Leading characters of a match a report shows when the rule names no safe part.
_SHOWN = {"user-path": 6, "email": 2, "url-credentials": 6, "db-endpoint": 4, "token": 4}


def _mask(value: str, shown: int) -> str:
    """The first `shown` characters (never more than half the value) and the length."""
    shown = min(shown, len(value) // 2)
    return f"{value[:shown]}***({len(value)} chars)"


def _is_allowed(rule: str, match: re.Match[str], vendored: bool) -> bool:
    who = match.groupdict().get("who")
    if rule == "user-path" and who is not None:
        return who.rstrip(".") in _RUNTIME_HOMES or (vendored and who in _VENDORED_HOME_ROUTES)
    if rule == "db-endpoint":
        return match.group(0) in _PUBLISHED_ENDPOINTS
    if rule == "email":
        return bool(_PLACEHOLDER_DOMAINS.search(match.group(0))) or (vendored and _is_vendored_noise(match.group(0)))
    return False


def _is_vendored_noise(value: str) -> bool:
    """Minified parser tables contain `x@y.ZZ` runs; a real address's domain is lower case."""
    domain = value.split("@", 1)[1]
    return domain != domain.lower()


def _string_series(frame: pl.DataFrame) -> Iterator[pl.Series]:
    """Every string-valued series of a table, looking into lists, arrays and structs."""
    pending = list(frame.get_columns())
    while pending:
        series = pending.pop()
        dtype = series.dtype
        if dtype == pl.Struct:
            pending += series.struct.unnest().get_columns()
        elif dtype in (pl.List, pl.Array):
            pending.append(series.explode(empty_as_null=True))
        elif dtype in (pl.String, pl.Categorical, pl.Enum):
            yield series.cast(pl.String).drop_nulls()
        elif dtype == pl.Binary:
            yield series.drop_nulls().map_elements(lambda b: b.decode("utf-8", "replace"), return_dtype=pl.String)


def load_terms(path: str | os.PathLike[str] | None = None) -> tuple[str, ...]:
    """The private words of `path`, else of the file named by ITSM_SCAN_TERMS; empty when
    neither is given. Raises OSError when a named file cannot be read."""
    path = path or os.environ.get(TERMS_ENV)
    if not path:
        return ()
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return tuple(dict.fromkeys(t for t in (line.split("#", 1)[0].strip() for line in lines) if t))


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("paths", nargs="+", type=Path, help="folders, zips or files to scan")
    parser.add_argument("--allow-language-mix", action="store_true",
                        help="accept share-weighted language rows (opted in for this release)")
    args = parser.parse_args(argv)
    try:
        terms = load_terms()
    except OSError as exc:
        print(f"the file named by {TERMS_ENV} cannot be read ({type(exc).__name__})", file=sys.stderr)
        return 2
    if not terms:
        print(f"NOTE: {TERMS_ENV} names no words, the private-word rule is off", file=sys.stderr)
    scanner = Scanner(terms=terms, allow_language_mix=args.allow_language_mix)
    for path in args.paths:
        scanner.scan(path)
    print(scanner.report())
    if scanner.leaks():
        return 1
    return 2 if scanner.errors or not scanner.files else 0


if __name__ == "__main__":
    sys.exit(main())
