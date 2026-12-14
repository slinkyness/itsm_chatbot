"""
Benchmark structure
-------------------
  1. process_raw(): reads a single CSV, renames columns, produces a raw_text column
                       Bottleneck is CSV I/O + concat_str; scales linearly with row count
  2. transform_raw(): reads multiple CSVs, concatenates, writes parquet shards
                       Scales with number of files × rows per file

Known bottlenecks
-----------------
  process_raw 100k: CSV I/O + concat_str; replace with str.join_horizontal() if super-linear
  transform_raw 100k: per-file open/parse/close overhead; batch-read with scan_csv + concat
"""

import polars as pl
import pytest

from src.etl.transform_normalize import _process, transform
from tests.src.etl.conftest import _LANGS

# Raw (pre-normalize) column values; smaller than the conftest's cleaned-frame vocabularies.
_QUEUES = ["billing", "technical", "shipping"]
_PRIOS = ["low", "high", "normal"]
_TYPES = ["q", "r", "s"]


def _make_multilang_csv(tmp_path, n: int, lang: str, idx: int):
    fp = tmp_path / f"corpus-multi_lang-{idx}.csv"
    pl.DataFrame(
        {
            "subject": [f"Subject {j}" for j in range(n)],
            "body": [f"Body {j}. " * 4 for j in range(n)],
            "queue": [_QUEUES[j % 3] for j in range(n)],
            "language": [lang] * n,
            "priority": [_PRIOS[j % 3] for j in range(n)],
            "type": [_TYPES[j % 3] for j in range(n)],
        }
    ).write_csv(fp)
    return fp


@pytest.fixture(scope="session")
def process_csv_1k(tmp_path_factory):
    return _make_multilang_csv(tmp_path_factory.mktemp("proc_1k"), 1_000, "en", 0)


@pytest.fixture(scope="session")
def process_csv_10k(tmp_path_factory):
    return _make_multilang_csv(tmp_path_factory.mktemp("proc_10k"), 10_000, "en", 0)


@pytest.fixture(scope="session")
def process_csv_50k(tmp_path_factory):
    return _make_multilang_csv(tmp_path_factory.mktemp("proc_50k"), 50_000, "en", 0)


@pytest.fixture(scope="session")
def process_csv_100k(tmp_path_factory):
    return _make_multilang_csv(tmp_path_factory.mktemp("proc_100k"), 100_000, "en", 0)


@pytest.fixture(scope="session")
def multi_lang_1k_files(tmp_path_factory):
    base = tmp_path_factory.mktemp("multi_1k")
    return [_make_multilang_csv(base, 200, _LANGS[i], i) for i in range(5)]


@pytest.fixture(scope="session")
def multi_lang_10k_files(tmp_path_factory):
    base = tmp_path_factory.mktemp("multi_10k")
    return [_make_multilang_csv(base, 2_000, _LANGS[i], i) for i in range(5)]


@pytest.fixture(scope="session")
def multi_lang_50k_files(tmp_path_factory):
    base = tmp_path_factory.mktemp("multi_50k")
    return [_make_multilang_csv(base, 10_000, _LANGS[i], i) for i in range(5)]


@pytest.fixture(scope="session")
def multi_lang_100k_files(tmp_path_factory):
    langs = ["en", "de", "fr", "es", "pt", "it", "nl", "pl", "sv", "cs"]
    base = tmp_path_factory.mktemp("multi_100k")
    return [_make_multilang_csv(base, 10_000, langs[i], i) for i in range(10)]


# Complexity: both process_raw (CSV parse + concat_str) and transform_raw (per-file
# parse + concat + parquet write) are linear in row count. Caveat for transform_raw:
# the 1k/10k/50k fixtures hold file count fixed at 5 and scale rows-per-file, but
# the 100k fixture doubles file count to 10 (module docstring: "Scales with number
# of files × rows per file") -- if per-file overhead is non-trivial relative to
# per-row cost, that jump alone could trip scaling_guard at the 100k rung with no
# real regression. If it fires, check whether it's the file-count step before
# assuming a code regression.


@pytest.mark.benchmark(min_rounds=20)
def test_bench_normalize_process_raw_1k(benchmark, process_csv_1k, scaling_guard):
    benchmark(_process, process_csv_1k)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_normalize_process_raw_10k(benchmark, process_csv_10k, scaling_guard):
    benchmark(_process, process_csv_10k)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_normalize_process_raw_50k(benchmark, process_csv_50k, scaling_guard):
    benchmark(_process, process_csv_50k)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_normalize_process_raw_100k(benchmark, process_csv_100k, scaling_guard):
    benchmark(_process, process_csv_100k)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_normalize_transform_raw_1k(benchmark, multi_lang_1k_files, tmp_path, scaling_guard):
    out = tmp_path / "out_1k"
    out.mkdir()
    benchmark(transform, multi_lang_1k_files, out)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_normalize_transform_raw_10k(benchmark, multi_lang_10k_files, tmp_path, scaling_guard):
    out = tmp_path / "out_10k"
    out.mkdir()
    benchmark(transform, multi_lang_10k_files, out)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_normalize_transform_raw_50k(benchmark, multi_lang_50k_files, tmp_path, scaling_guard):
    out = tmp_path / "out_50k"
    out.mkdir()
    benchmark(transform, multi_lang_50k_files, out)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_normalize_transform_raw_100k(benchmark, multi_lang_100k_files, tmp_path, scaling_guard):
    out = tmp_path / "out_100k"
    out.mkdir()
    benchmark(transform, multi_lang_100k_files, out)
    scaling_guard(benchmark)
