"""
tests/suite.py: ETL test suite runner

Default: runs everything: unit tests, benchmarks, and coverage report.

Flags narrow what runs:
  --no-bench                skip benchmark files
  --no-cov                  skip coverage measurement
  --update-bench-baseline   run benchmarks and rewrite tests/bench_baseline.json
                             from the results (see BENCHMARK BASELINES below)

Usage
-----
  python tests/suite.py                          # everything
  python tests/suite.py --no-bench               # units + coverage, no benchmarks
  python tests/suite.py --no-cov                 # units + benchmarks, no coverage
  python tests/suite.py --update-bench-baseline   # record a fresh bench_baseline.json

BENCHMARK BASELINES
--------------------
tests/src/etl's bench_*.py files assert their own pass/fail via the scaling_guard
fixture (tests/conftest.py): it compares each rung against its own smaller
siblings, so it needs no absolute number and works on any machine. What this
file prints in the benchmark report is informational only: current mean vs. a
recorded baseline mean, when one exists at tests/bench_baseline.json AND the
recording machine matches the current one (a baseline from a different machine
says nothing about a regression here, so it's shown as a delta, not a verdict).
Regenerate the baseline with --update-bench-baseline after a real perf change;
review the diff like any other file: the numbers it holds came from an actual
run, never typed in by hand.

tests/src/model's and tests/src/tracking's bench_*.py files are not part of this
scheme yet; they keep the older hand-written absolute thresholds in _BENCH_THRESHOLDS below.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path

TESTS_DIR = Path(__file__).parent
REPO_ROOT = TESTS_DIR.parent
BENCH_BASELINE_PATH = TESTS_DIR / "bench_baseline.json"

SOURCE_DIRS = ["agent", "app", "lib", "src", "utils"]
UNIT_PATTERN = "test_*.py"
BENCH_PATTERN = "bench_*.py"
COVERAGE_TARGET = 80

# Files excluded from the coverage report: read from [tool.coverage.run] omit in
# pyproject.toml (which pytest-cov applies), so the two cannot drift apart. Used
# only so the summary can print an explicit ⊘ marker instead of silently dropping them.
_PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
COVERAGE_OMIT: list[str] = _PYPROJECT["tool"]["coverage"]["run"]["omit"]

BENCHMARK_HEADER = (
    "  BENCHMARK INTERPRETATION\n"
    "  Naming: test_bench_<file-short>_<functionality>[_<variant>][_<tier>]  "
    "(see tests/README_TESTS.md for full file-short mapping)\n"
    "  Benchmarks are grouped by scale-ladder (e.g. all *_1k/*_10k/*_100k variants of\n"
    "  the same operation), so the ratio column compares scale variants against each\n"
    "  other rather than against an unrelated microbenchmark elsewhere in the suite.\n"
    "  A live PASS/WARN report against the thresholds below is printed after the run."
)

# tests/src/model's and tests/src/tracking's bench_*.py files are out of scope for
# the tests/src/etl rewrite (see module docstring) and keep the older scheme: (threshold_seconds, fix_hint) typed
# by hand, keyed by the test name with "test_bench_" stripped. Cross-checked
# against real --benchmark-json output after every run so an entry for a deleted
# bench just stops being useful, and a new bench shows "no threshold tracked"
# until one is added here.
_BENCH_THRESHOLDS: dict[str, tuple[float, str]] = {
    "tfidf_build_svm": (0.1, "pipeline construction overhead crept into __init__"),
    "tfidf_build_logreg": (0.1, "pipeline construction overhead crept into __init__"),
    "tfidf_build_cnb": (0.1, "pipeline construction overhead crept into __init__"),
    "tfidf_run_phase_svm_10k": (
        10.0,  # ~2.1s measured; was 30s (too loose to regress on), matches the sibling 10k bench
        "CalibratedClassifierCV; switch to LinearSVC or reduce n_iter",
    ),
    "subword_pool_mean_b512": (0.5, "masked sum/fill+max over B×T×H; check for unnecessary copies"),
    "subword_pool_max_b512": (0.5, "masked sum/fill+max over B×T×H; check for unnecessary copies"),
    "tfidf_worker_run_phase_10k": (8.0, "CV on 10k; reduce max_features or switch to CNB"),
    "logging_schemas_coerce_string": (0.001, "coercion overhead crept into the hot path"),
    "logging_schemas_coerce_batch_1k": (0.05, "batch coercion overhead crept into the hot path"),
    "logging_schemas_parse_fixed_params_50k": (0.5, "parsing overhead crept into the hot path"),
    "logging_schemas_parse_clip_ranges_50k": (0.5, "parsing overhead crept into the hot path"),
    "logging_schemas_expand_drop_models_all_four": (
        0.001,
        "lookup overhead crept into the hot path",
    ),
    "logging_schemas_joint_strat_key_100k": (0.01, "switch to vectorised numpy broadcasting"),
    "logging_schemas_phase2_distributions_candidates_100k": (
        1.0,
        "IQR-narrowing loop overhead; profile per-param cost",
    ),
    # ── TF-IDF search (sklearn CV; O(n·features·n_iter·cv))
    "tfidf_run_phase_svm_50k": (9.0, "CalibratedClassifierCV CV on 50k; reduce n_iter/features"),
    "tfidf_run_phase_logreg_10k": (3.0, "LogReg SAGA CV on 10k; check convergence/max_iter"),
    "tfidf_worker_all_models_1k": (4.0, "all four model families searched; per-model CV overhead"),
    "tfidf_worker_iter30_1k": (2.5, "30-iter RandomizedSearch; scales ~linearly in n_iter"),
}

# tests/src/etl's bench_*.py files: the failing check is scaling_guard, run inline by
# the benchmark itself (tests/conftest.py) - these two dicts are informational
# only, printed alongside the baseline delta. _BENCH_COMPLEXITY mirrors the
# complexity each bench function declares to its own scaling_guard() call; keep
# the two in sync by hand (there is no way to introspect a running subprocess's
# fixture arguments from here). Family keys have no size-tier suffix - matches
# the (family, n) pair split_scale_key() below produces.
_BENCH_COMPLEXITY: dict[str, str] = {
    "cleaning_clean": "linear",
    "cleaning_truncate": "linear",
    "cleaning_nfc_normalize": "linear",
    "cleaning_encode_labels": "n_log_n",
    "cleaning_transform": "linear",
    "cleaning_split": "n_log_n",
    "pretok_extract_labels": "linear",
    "pretok_tokenize_split_seq64": "linear",
    "pretok_tokenize_split_seq256": "linear",
    "pretok_tokenize_split_seq512": "linear",
    "pretok_process_cache": "linear",
    "normalize_process_raw": "linear",
    "normalize_transform_raw": "linear",
    "bugzilla_build_dataframe": "linear",
    "bugzilla_filter_rare_labels": "linear",
    "dedup_build_signatures": "linear",
    "dedup_build_signatures_long_texts": "linear",
    "dedup_lsh_candidates": "linear",
    "dedup_lsh_candidates_near_heavy": "linear",
    "dedup_score_candidates_near_heavy": "linear",
    "dedup_score_candidates_lenient_near_heavy": "linear",
    "dedup_run_no_dupes": "linear",
    "dedup_run_exact_dupes": "linear",
    "dedup_pipeline_clean_then": "linear",
    "dedup_pipeline_full": "linear",
}

_BENCH_NOTES: dict[str, str] = {
    "cleaning_clean": "regex chain in a map_batches Python loop; vectorise with str.replace_many",
    "cleaning_truncate": "byte-truncate map_batches loop; vectorise with str.slice",
    "cleaning_nfc_normalize": "unicodedata.normalize per row; needs the Python loop for correctness",
    "cleaning_encode_labels": "unique().sort() ranking; switch to pl.col.rank() + join if it regresses",
    "cleaning_transform": "full clean pipeline; attribute with the component benches above",
    "cleaning_split": "stratified sample + sort; bottleneck is pl.sample() on large n",
    "pretok_extract_labels": "list→tensor per label head; consider torch.stack or a Polars→torch path",
    "pretok_tokenize_split_seq64": "tokenise loop + torch.cat; batch the encode calls",
    "pretok_tokenize_split_seq256": "tokenise loop + torch.cat; batch the encode calls",
    "pretok_tokenize_split_seq512": "tokenise loop + torch.cat; batch the encode calls",
    "pretok_process_cache": "tokenise + cache write; I/O and tokenise bound",
    "normalize_process_raw": "CSV parse + concat_str; consider str.join_horizontal()",
    "normalize_transform_raw": "per-file open/parse overhead; batch-read with scan_csv + concat",
    "bugzilla_build_dataframe": "Python list→dict iteration before pl.DataFrame; push construction to Polars",
    "bugzilla_filter_rare_labels": "Polars group_by+filter; only slow if the vocab is very large",
    "dedup_build_signatures": "MinHash triple Python loop (shingle→hash→perm); vectorise with numpy broadcasting",
    "dedup_build_signatures_long_texts": "shingle count scales with text length, not just row count",
    "dedup_lsh_candidates": "band self-join; O(n) on unique data, super-linear on duplicate-heavy input",
    "dedup_lsh_candidates_near_heavy": "no smaller near-heavy rung exists (1k is the cap, see module docstring) — guarded by its own inline absolute assert, not scaling_guard",
    "dedup_score_candidates_near_heavy": "Jaccard over candidate pairs; no smaller near-heavy rung to compare against",
    "dedup_score_candidates_lenient_near_heavy": "Jaccard over candidate pairs; no smaller near-heavy rung to compare against",
    "dedup_run_no_dupes": "full dedup (exact+near passes); dominated by _build_signatures",
    "dedup_run_exact_dupes": "full dedup on duplicate-heavy input; no smaller exact_dupes rung exists yet",
    "dedup_pipeline_clean_then": "dedup only, on pre-cleaned text; single tier, no smaller rung yet",
    "dedup_pipeline_full": "clean+dedup composition; single tier, no smaller rung yet",
}

# Mirrors tests/conftest.py's split_scale_key() -- duplicated rather than imported
# so this standalone script (which only shells out to pytest in subprocesses)
# doesn't have to pull in tests/conftest.py's mlflow/matplotlib-adjacent imports
# just to parse a benchmark name.
_SIZE_TOKEN_RE = re.compile(r"_(?:flat)?(\d+)k\d*(?=_|$)")


def _split_scale_key(name: str) -> tuple[str, int | None]:
    match = _SIZE_TOKEN_RE.search(name)
    if not match:
        return name, None
    n = int(match.group(1)) * 1000
    return name[: match.start()] + name[match.end() :], n


def _current_machine() -> dict[str, str]:
    return {
        "platform": sys.platform,
        "python": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
    }


def update_bench_baseline(json_path: Path) -> None:
    """Derive tests/bench_baseline.json straight from a --benchmark-json run --
    never hand-typed. See the BENCHMARK BASELINES section of the module docstring."""
    try:
        data = json.loads(json_path.read_text())
    except (OSError, ValueError):
        print("No benchmark results to record — the bench run may have failed before producing output.")
        return
    benchmarks = data.get("benchmarks", [])
    if not benchmarks:
        print("No benchmark results to record.")
        return

    baseline = {
        "recorded": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": _current_machine(),
        "benchmarks": {
            b["name"].removeprefix("test_bench_"): {
                "mean": b["stats"]["mean"],
                "stddev": b["stats"]["stddev"],
                "rounds": b["stats"]["rounds"],
            }
            for b in benchmarks
        },
    }
    BENCH_BASELINE_PATH.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")

    spreads = [
        v["stddev"] / v["mean"] for v in baseline["benchmarks"].values() if v["mean"] > 0
    ]
    print(f"Wrote {BENCH_BASELINE_PATH} ({len(benchmarks)} benchmark(s)).")
    if spreads:
        worst = max(spreads)
        suggested = round(1 + 4 * worst, 1)
        print(
            f"Worst observed stddev/mean across this run: {worst:.2f}. "
            f"Suggested BENCH_SCALING_TOLERANCE ~= {suggested} (not applied automatically — "
            "update the constant in tests/conftest.py by hand if you accept it)."
        )


def _print_benchmark_report(json_path: Path) -> None:
    """Parse --benchmark-json output and print a report.

    tests/etl families (_BENCH_COMPLEXITY): informational only -- the pass/fail
    already happened inside the benchmark via scaling_guard. Shows the fix hint
    and, if tests/bench_baseline.json exists and was recorded on this same
    machine, the delta against the recorded mean.

    tests/model families still in _BENCH_THRESHOLDS: unchanged absolute PASS/WARN.

    Anything else: mean only, "(no threshold tracked)".
    """
    try:
        data = json.loads(json_path.read_text())
    except (OSError, ValueError):
        return
    benchmarks = data.get("benchmarks", [])
    if not benchmarks:
        return

    baseline = None
    baseline_matches_machine = False
    if BENCH_BASELINE_PATH.exists():
        try:
            baseline = json.loads(BENCH_BASELINE_PATH.read_text())
            baseline_matches_machine = baseline.get("machine") == _current_machine()
        except (OSError, ValueError):
            baseline = None

    print(f"\n{'─' * 100}")
    print(f"  BENCHMARK REPORT ({len(benchmarks)} benchmark(s) ran)")
    print(f"{'─' * 100}")
    for b in sorted(benchmarks, key=lambda x: x["name"]):
        short = b["name"].removeprefix("test_bench_")
        mean = b["stats"]["mean"]
        family, _ = _split_scale_key(short)

        if family in _BENCH_COMPLEXITY:
            line = f"  ·  {short:<55} mean={mean * 1000:>9.2f}ms  [{_BENCH_COMPLEXITY[family]}, verdict via scaling_guard]"
            if baseline is not None:
                recorded = baseline.get("benchmarks", {}).get(short)
                if recorded is None:
                    line += "\n       (no baseline recorded for this benchmark)"
                elif not baseline_matches_machine:
                    delta = (mean - recorded["mean"]) / recorded["mean"] * 100
                    line += f"\n       vs baseline (different machine, informational only): {delta:+.1f}%"
                else:
                    delta = (mean - recorded["mean"]) / recorded["mean"] * 100
                    line += f"\n       vs baseline: {delta:+.1f}% (recorded {baseline['recorded']})"
            hint = _BENCH_NOTES.get(family)
            if hint:
                line += f"\n       → {hint}"
            print(line)
            continue

        entry = _BENCH_THRESHOLDS.get(short)
        if entry is None:
            print(f"  ·  {short:<55} mean={mean * 1000:>9.2f}ms  (no threshold tracked)")
            continue
        threshold, hint = entry
        ok = mean <= threshold
        flag = "✓" if ok else "⚠"
        line = f"  {flag}  {short:<55} mean={mean * 1000:>9.2f}ms  (threshold {threshold * 1000:.0f}ms)"
        if not ok:
            line += f"\n       → {hint}"
        print(line)
    print(f"{'─' * 100}\n")


def _print_coverage_summary(json_path: Path) -> int | None:
    """Parse --cov-report=json output and print a per-file PASS/FAIL table.

    Replaces the old text-column parsing of pytest-cov's term-missing report
    (fragile against column-width/formatting drift) with coverage.py's own
    structured JSON, filtered to files under SOURCE_DIRS. Returns the total
    percent covered (rounded), or None if the report couldn't be read.
    """
    try:
        data = json.loads(json_path.read_text())
    except (OSError, ValueError):
        return None

    print(f"\n{'─' * 70}")
    print(f"  COVERAGE SUMMARY  (target {COVERAGE_TARGET}%)")
    print(f"{'─' * 70}")

    for path, info in sorted(data.get("files", {}).items()):
        posix_path = path.replace("\\", "/")
        if posix_path.split("/")[0] not in SOURCE_DIRS:
            continue
        pct = round(info["summary"]["percent_covered"])
        flag = "✓" if pct >= COVERAGE_TARGET else "✗"
        print(f"  {flag}  {posix_path:<45} {pct:>3}%")

    for omitted in COVERAGE_OMIT:
        print(f"  ⊘  {omitted:<45} (omitted from coverage)")

    total_pct = data.get("totals", {}).get("percent_covered")
    if total_pct is None:
        return None
    total_pct = round(total_pct)
    met = total_pct >= COVERAGE_TARGET
    print(f"\n  Total: {total_pct}%  ({'✓ MET' if met else '✗ NOT MET'})")
    return total_pct


def _collect(pattern: str, base: Path | None = None) -> list[str]:
    root = base if base is not None else TESTS_DIR
    return sorted(str(p) for p in root.glob(f"**/{pattern}"))


def run(
    bench: bool = True,
    cov: bool = True,
    workers: int = 1,
    update_baseline: bool = False,
) -> int:
    if update_baseline:
        bench_files = _collect(BENCH_PATTERN)
        if not bench_files:
            print("No bench files found.")
            return 1
        print(f"\n{'═'*70}")
        print("  RECORDING BENCH BASELINE")
        print(f"  bench files : {len(bench_files)}")
        print(f"{'═'*70}\n")
        bench_json_fd, bench_json_name = tempfile.mkstemp(suffix=".json")
        os.close(bench_json_fd)
        bench_json_path = Path(bench_json_name)
        bench_cmd = [
            sys.executable,
            "-m",
            "pytest",
            *bench_files,
            "-v",
            "--benchmark-sort=name",
            f"--benchmark-json={bench_json_path}",
        ]
        bench_result = subprocess.run(bench_cmd, cwd=REPO_ROOT)
        update_bench_baseline(bench_json_path)
        bench_json_path.unlink(missing_ok=True)
        return bench_result.returncode

    unit_files = _collect(UNIT_PATTERN)
    bench_files = _collect(BENCH_PATTERN) if bench else []
    coverage_paths = [str(REPO_ROOT / d) for d in SOURCE_DIRS]

    if not unit_files and not bench_files:
        print("No test files found.")
        return 1

    print(f"\n{'═'*70}")
    print("  TEST SUITE")
    print(f"  unit files  : {len(unit_files)}")
    print(f"  bench files : {len(bench_files)}" + (" (skipped)" if not bench else ""))
    print(f"  workers     : {workers} (xdist, --dist=loadfile)")
    if cov:
        print(f"  targets     : {', '.join(SOURCE_DIRS)}")
    print(f"{'═'*70}\n")

    # ── Unit tests: parallel (file-level, via xdist), coverage in one pass ─────
    unit_result = None
    cov_json_path: Path | None = None
    if unit_files:
        unit_cmd = (
            [sys.executable, "-m", "pytest"]
            + unit_files
            + [
                "-v",
                "-n",
                str(workers),
                "--dist=loadfile",
                "-p",
                "no:benchmark",
            ]
        )

        if cov:
            cov_json_fd, cov_json_name = tempfile.mkstemp(suffix=".json")
            os.close(cov_json_fd)
            cov_json_path = Path(cov_json_name)
            unit_cmd += [f"--cov={d}" for d in coverage_paths] + [
                "--cov-report=term-missing",
                f"--cov-report=json:{cov_json_path}",
            ]

        unit_result = subprocess.run(unit_cmd, cwd=REPO_ROOT)

    if cov and cov_json_path is not None:
        _print_coverage_summary(cov_json_path)
        cov_json_path.unlink(missing_ok=True)

    # ── Benchmarks: serial, separate from the parallel unit run ────────────────
    bench_result = None
    if bench and bench_files:
        print(BENCHMARK_HEADER)
        print()

        bench_json_fd, bench_json_name = tempfile.mkstemp(suffix=".json")
        os.close(bench_json_fd)
        bench_json_path = Path(bench_json_name)
        bench_cmd = (
            [sys.executable, "-m", "pytest"]
            + bench_files
            + [
                "-v",
                "--benchmark-sort=name",
                "--benchmark-columns=mean,min,max,rounds,stddev",
                "--benchmark-group-by=scale_ladder",
                f"--benchmark-json={bench_json_path}",
            ]
        )
        bench_result = subprocess.run(bench_cmd, cwd=REPO_ROOT)
        _print_benchmark_report(bench_json_path)
        bench_json_path.unlink(missing_ok=True)

    # ── Final banner ──────────────────────────────────────────────────────────
    failed = (unit_result is not None and unit_result.returncode != 0) or (
        bench_result is not None and bench_result.returncode != 0
    )
    print(f"\n{'═'*70}")
    if not failed:
        print("  ✓  ALL TESTS PASSED")
    else:
        print("  ✗  SOME TESTS FAILED — see output above")
    print(f"{'═'*70}\n")

    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the test suite.")
    parser.add_argument("--no-bench", action="store_true", help="Skip benchmark files")
    parser.add_argument("--no-cov", action="store_true", help="Skip coverage measurement")
    parser.add_argument(
        "--update-bench-baseline",
        action="store_true",
        help="Run only the benchmarks and rewrite tests/bench_baseline.json from the results",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 1),
        help="Parallel pytest workers for unit tests (xdist --dist=loadfile)",
    )
    args = parser.parse_args()
    sys.exit(
        run(
            bench=not args.no_bench,
            cov=not args.no_cov,
            workers=args.workers,
            update_baseline=args.update_bench_baseline,
        )
    )


if __name__ == "__main__":
    main()
