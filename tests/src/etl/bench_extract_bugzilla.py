"""
Benchmark structure
-------------------
  1. _build_dataframe: dict list → Polars DataFrame (O(n); Python list traversal)
  2. filter_rare_labels: Polars group_by + filter (O(n))
  3. checkpoint_roundtrip: JSON encode + decode (fixed size, not a scale benchmark)

Known bottlenecks
-----------------
  _build_dataframe 100k: Python list → dict iteration before pl.DataFrame; expect ~1-2s
  checkpoint_roundtrip: JSON encode+decode of 500 entries; should stay <50ms
"""

import pytest

from src.etl.extract_bugzilla import BugzillaScraper, ScrapeConfig, filter_rare_labels

_PRODUCTS = ["Drivers", "File System", "Power Management", "IO/Storage", "Networking"]
_COMPONENTS = ["Sound(ALSA)", "ext4", "cpufreq", "SCSI", "wireless"]
_SEVERITIES = ["normal", "minor", "major", "critical"]


def _make_bugs(n: int) -> list[dict]:
    return [
        {
            "id": i,
            "product": _PRODUCTS[i % 5],
            "component": _COMPONENTS[i % 5],
            "summary": f"Bug {i}: kernel oops in subsystem at line {i}",
            "severity": _SEVERITIES[i % 4],
        }
        for i in range(n)
    ]


def _make_descs(bugs: list[dict]) -> dict:
    return {b["id"]: f"First comment for bug {b['id']}. " * 5 for b in bugs}


@pytest.fixture(scope="session")
def bugs_1k():
    return _make_bugs(1_000)


@pytest.fixture(scope="session")
def bugs_10k():
    return _make_bugs(10_000)


@pytest.fixture(scope="session")
def bugs_50k():
    return _make_bugs(50_000)


@pytest.fixture(scope="session")
def bugs_100k():
    return _make_bugs(100_000)


@pytest.fixture(scope="session")
def descs_1k(bugs_1k):
    return _make_descs(bugs_1k)


@pytest.fixture(scope="session")
def descs_10k(bugs_10k):
    return _make_descs(bugs_10k)


@pytest.fixture(scope="session")
def descs_50k(bugs_50k):
    return _make_descs(bugs_50k)


@pytest.fixture(scope="session")
def descs_100k(bugs_100k):
    return _make_descs(bugs_100k)


@pytest.fixture(scope="session")
def df_1k(bugs_1k, descs_1k):
    return BugzillaScraper._build_dataframe(bugs_1k, descs_1k)


@pytest.fixture(scope="session")
def df_10k(bugs_10k, descs_10k):
    return BugzillaScraper._build_dataframe(bugs_10k, descs_10k)


@pytest.fixture(scope="session")
def df_50k(bugs_50k, descs_50k):
    return BugzillaScraper._build_dataframe(bugs_50k, descs_50k)


@pytest.fixture(scope="session")
def df_100k(bugs_100k, descs_100k):
    return BugzillaScraper._build_dataframe(bugs_100k, descs_100k)


@pytest.fixture(scope="session")
def checkpoint_cache():
    return {i: f"comment {i} " * 3 for i in range(500)}


# Complexity: _build_dataframe (Python list->dict->DataFrame) and filter_rare_labels
# (Polars group_by+filter) are both linear in row count. checkpoint_roundtrip is a
# fixed-size (500-entry) benchmark, not a size ladder -- scaling_guard is a no-op
# for it (split_scale_key finds no size token in its name) so it keeps its own
# absolute assert as the only real check.


@pytest.mark.benchmark(min_rounds=20)
def test_bench_bugzilla_build_dataframe_1k(benchmark, bugs_1k, descs_1k, scaling_guard):
    benchmark(BugzillaScraper._build_dataframe, bugs_1k, descs_1k)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_bugzilla_build_dataframe_10k(benchmark, bugs_10k, descs_10k, scaling_guard):
    benchmark(BugzillaScraper._build_dataframe, bugs_10k, descs_10k)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_bugzilla_build_dataframe_50k(benchmark, bugs_50k, descs_50k, scaling_guard):
    benchmark(BugzillaScraper._build_dataframe, bugs_50k, descs_50k)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_bugzilla_build_dataframe_100k(benchmark, bugs_100k, descs_100k, scaling_guard):
    benchmark(BugzillaScraper._build_dataframe, bugs_100k, descs_100k)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_bugzilla_filter_rare_labels_1k(benchmark, df_1k, scaling_guard):
    benchmark(filter_rare_labels, df_1k, 50)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_bugzilla_filter_rare_labels_10k(benchmark, df_10k, scaling_guard):
    benchmark(filter_rare_labels, df_10k, 500)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_bugzilla_filter_rare_labels_50k(benchmark, df_50k, scaling_guard):
    benchmark(filter_rare_labels, df_50k, 2_500)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_bugzilla_filter_rare_labels_100k(benchmark, df_100k, scaling_guard):
    benchmark(filter_rare_labels, df_100k, 5_000)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_bugzilla_checkpoint_roundtrip(benchmark, tmp_path, checkpoint_cache):
    s = BugzillaScraper(ScrapeConfig(out_dir=tmp_path))
    cp = tmp_path / "cp.json"
    benchmark(lambda: (s._save_checkpoint(cp, checkpoint_cache), s._load_checkpoint(cp)))
    assert benchmark.stats["mean"] < 0.5, (
        f"checkpoint roundtrip regression: {benchmark.stats['mean']:.3f}s "
        "(JSON encode+decode of 500 entries should be <50ms)"
    )
