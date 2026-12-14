"""
Benchmark structure
-------------------
  1. _build_signatures: shingle → hash → permutation loop (O(n); triple Python loop)
  2. _lsh_candidates: band join self-join (O(n) for unique data; explodes with dupes)
  3. _score_candidates: Jaccard computation on candidate pairs
  4. run(): end-to-end: all three stages + exact-dedup pass
  5. pipeline clean→dedup: realistic ETL composition at 10k rows

Scale ladder: 1k / 10k / 50k rows; 100k with reduced n_perm=64 to avoid OOM.
Near-heavy fixtures capped at 1k: LSH self-join exhausts memory at 10k on Windows.

Known bottlenecks
-----------------
  _build_signatures 100k: ~2.66s; triple Python loop (shingle→hash→perm);
                           fix: vectorise inner loop with numpy broadcasting
  run() 100k: ~2.97s; dominated by _build_signatures
  _lsh_candidates near-heavy: bucket collision explosion; tune n_bands/band_rows
"""

import numpy as np
import polars as pl
import pytest

from src.config.etl import CORPUS_SPECS
from src.etl.transform_cleaning import CleanConfig, DataCleaner
from src.etl.transform_deduplication import DedupeConfig, Deduplicator
from tests.src.etl.conftest import _LABELS, _LANGS, _PRIOS, _TYPES


def _unique_texts(n: int) -> list[str]:
    return [
        f"<{_LANGS[i % 5]}> Subject {i}|Body https://example.com/{i} "
        f"user{i}@domain.org error AB-{1000 + i} code {10 ** 8 + i}"
        for i in range(n)
    ]


def _near_heavy_texts(n: int, dupe_rate: float = 0.10) -> list[str]:
    base = ("the quick brown fox jumps over the lazy dog " * 8).strip()
    near = (
        "the quick brown fox jumps over the lazy dog " * 7
        + "the quick brown fox jumps over the lazy cat"
    ).strip()
    dupe_every = max(1, int(1 / dupe_rate))
    return [near if i % dupe_every == 0 else f"{base} ticket {i}" for i in range(n)]


def _exact_heavy_texts(n: int, dupe_rate: float = 0.10) -> list[str]:
    unique = [f"ticket subject {i} body error AB-{1000 + i}" for i in range(n)]
    dupe_every = max(1, int(1 / dupe_rate))
    return [unique[i // 2] if i % dupe_every == 0 else unique[i] for i in range(n)]


def _long_texts(n: int) -> list[str]:
    body = "word " * 180
    return [f"Subject {i}|{body}{i}" for i in range(n)]


def _make_lf(texts: list[str]) -> pl.LazyFrame:
    n = len(texts)
    return pl.LazyFrame(
        {
            "raw_text": texts,
            "priority": [_PRIOS[i % 4] for i in range(n)],
            "label": [_LABELS[i % 5] for i in range(n)],
            "type": [_TYPES[i % 3] for i in range(n)],
            "language": [_LANGS[i % 5] for i in range(n)],
        }
    )


@pytest.fixture(scope="session")
def dc() -> DataCleaner:
    return DataCleaner(CleanConfig(max_length=512))


@pytest.fixture(scope="session")
def dd() -> Deduplicator:
    """Session-scoped twin of the standard n_perm=256 config, for this file's
    session-scoped scale_* fixtures: they can't depend on the function-scoped
    `deduplicator` from tests/src/etl/conftest.py without a ScopeMismatch."""
    return Deduplicator(DedupeConfig(seed=0))


@pytest.fixture(scope="session")
def scale_1k(dd):
    texts = pl.Series(_unique_texts(1_000))
    idx = np.arange(1_000, dtype=np.int64)
    sigs = dd._build_signatures(idx, texts)
    return texts, idx, sigs


@pytest.fixture(scope="session")
def scale_10k(dd):
    texts = pl.Series(_unique_texts(10_000))
    idx = np.arange(10_000, dtype=np.int64)
    sigs = dd._build_signatures(idx, texts)
    return texts, idx, sigs


@pytest.fixture(scope="session")
def scale_50k(dd):
    texts = pl.Series(_unique_texts(50_000))
    idx = np.arange(50_000, dtype=np.int64)
    sigs = dd._build_signatures(idx, texts)
    return texts, idx, sigs


@pytest.fixture(scope="session")
def near_heavy_1k(dd):
    texts = pl.Series(_near_heavy_texts(1_000, dupe_rate=0.10))
    idx = np.arange(1_000, dtype=np.int64)
    sigs = dd._build_signatures(idx, texts)
    return texts, idx, sigs


@pytest.fixture(scope="session")
def long_texts_10k(dd):
    texts = pl.Series(_long_texts(10_000))
    idx = np.arange(10_000, dtype=np.int64)
    sigs = dd._build_signatures(idx, texts)
    return texts, idx, sigs


@pytest.fixture(scope="session")
def cleaned_lf_10k(dc) -> pl.LazyFrame:
    lf = _make_lf(_unique_texts(10_000))
    df, _ = dc.transform(lf, spec=CORPUS_SPECS["multi_lang"])
    return df.lazy()


@pytest.fixture(scope="session")
def dd_100k() -> Deduplicator:
    return Deduplicator(DedupeConfig(n_perm=64, n_bands=8, band_rows=8, seed=0))


@pytest.fixture(scope="session")
def scale_100k(dd_100k):
    texts = pl.Series(_unique_texts(100_000))
    idx = np.arange(100_000, dtype=np.int64)
    sigs = dd_100k._build_signatures(idx, texts)
    return texts, idx, sigs


# Complexity: _build_signatures/_lsh_candidates/run are all linear in n on unique
# data (see module docstring); the 1k/10k/50k tiers below share the standard
# n_perm=256 `dd` config so scaling_guard compares like with like.


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_build_signatures_1k(benchmark, dd, scale_1k, scaling_guard):
    texts, idx, _ = scale_1k
    benchmark(dd._build_signatures, idx, texts)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_build_signatures_10k(benchmark, dd, scale_10k, scaling_guard):
    texts, idx, _ = scale_10k
    benchmark(dd._build_signatures, idx, texts)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_dedup_build_signatures_50k(benchmark, dd, scale_50k, scaling_guard):
    texts, idx, _ = scale_50k
    benchmark(dd._build_signatures, idx, texts)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_build_signatures_long_texts_10k(benchmark, dd, long_texts_10k, scaling_guard):
    texts, idx, _ = long_texts_10k
    benchmark(dd._build_signatures, idx, texts)
    scaling_guard(benchmark)  # no smaller long_texts rung exists yet -- currently a no-op


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_lsh_candidates_1k(benchmark, dd, scale_1k, scaling_guard):
    _, idx, sigs = scale_1k
    benchmark(dd._lsh_candidates, idx, sigs)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_lsh_candidates_10k(benchmark, dd, scale_10k, scaling_guard):
    _, idx, sigs = scale_10k
    benchmark(dd._lsh_candidates, idx, sigs)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_dedup_lsh_candidates_50k(benchmark, dd, scale_50k, scaling_guard):
    _, idx, sigs = scale_50k
    benchmark(dd._lsh_candidates, idx, sigs)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_lsh_candidates_near_heavy_1k(benchmark, dd, near_heavy_1k, scaling_guard):
    _, idx, sigs = near_heavy_1k
    benchmark(dd._lsh_candidates, idx, sigs)
    scaling_guard(benchmark)  # no smaller near_heavy rung exists -- currently a no-op
    # Coarse guard on the one super-linear risk in dedup: on duplicate-heavy data
    # the band self-join's candidate set can explode (near-quadratic) - the reason
    # near-heavy fixtures are capped at 1k (10k OOMs on Windows, see module
    # docstring). Normal 1k runtime is well under 100ms; this catches a catastrophic
    # blow-up (the actual scaling failure mode), not fine-grained drift. Not
    # replaced by scaling_guard: there is no smaller near-heavy rung to anchor on.
    assert benchmark.stats["mean"] < 2.0, (
        f"_lsh_candidates near-heavy 1k regression: {benchmark.stats['mean']:.3f}s "
        "— possible super-linear candidate-set explosion on duplicate-heavy data"
    )


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_score_candidates_near_heavy_1k(benchmark, dd, near_heavy_1k, scaling_guard):
    _, idx, sigs = near_heavy_1k
    cands = dd._lsh_candidates(idx, sigs)
    benchmark(dd._score_candidates, idx, sigs, cands)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_score_candidates_lenient_near_heavy_1k(
    benchmark, deduplicator_lenient, near_heavy_1k, scaling_guard
):
    _, idx, sigs = near_heavy_1k
    cands = deduplicator_lenient._lsh_candidates(idx, sigs)
    benchmark(deduplicator_lenient._score_candidates, idx, sigs, cands)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_run_no_dupes_1k(benchmark, deduplicator, scaling_guard):
    lf = pl.LazyFrame({"raw_text": pl.Series(_unique_texts(1_000))})
    benchmark(lambda: deduplicator.run(lf, "raw_text").collect())
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_run_no_dupes_10k(benchmark, deduplicator, scaling_guard):
    lf = pl.LazyFrame({"raw_text": pl.Series(_unique_texts(10_000))})
    benchmark(lambda: deduplicator.run(lf, "raw_text").collect())
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_run_exact_dupes_10k(benchmark, deduplicator, scaling_guard):
    lf = pl.LazyFrame({"raw_text": pl.Series(_exact_heavy_texts(10_000))})
    benchmark(lambda: deduplicator.run(lf, "raw_text").collect())
    scaling_guard(benchmark)  # no smaller exact_dupes rung exists yet -- currently a no-op


@pytest.mark.benchmark(min_rounds=20)
def test_bench_dedup_pipeline_clean_then_10k(benchmark, deduplicator, cleaned_lf_10k, scaling_guard):
    benchmark(lambda: deduplicator.run(cleaned_lf_10k, "full").collect())
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_dedup_pipeline_full_10k(benchmark, dc, deduplicator, scaling_guard):
    lf = _make_lf(_unique_texts(10_000))

    def _run():
        df, _ = dc.transform(lf, spec=CORPUS_SPECS["multi_lang"])
        deduplicator.run(df.lazy(), "full").collect()

    benchmark(_run)
    scaling_guard(benchmark)


# dd_100k uses a deliberately reduced n_perm=64 (vs. the standard 256) to avoid
# OOM at 100k rows - see module docstring. That changes the per-row cost, so this
# tier is NOT a valid ladder point against the 1k/10k/50k benches above; comparing
# them through scaling_guard would compare two different algorithms, not a size
# regression. These two keep their original absolute-ceiling asserts instead.


@pytest.mark.benchmark(min_rounds=5)
def test_bench_dedup_build_signatures_100k(benchmark, dd_100k, scale_100k):
    texts, idx, _ = scale_100k
    benchmark(dd_100k._build_signatures, idx, texts)
    assert benchmark.stats["mean"] < 15.0, (
        f"_build_signatures 100k (n_perm=64) regression: {benchmark.stats['mean']:.3f}s "
        "(expected ~2.66s; bottleneck is the triple Python shingle→hash→perm loop)"
    )


@pytest.mark.benchmark(min_rounds=5)
def test_bench_dedup_run_no_dupes_100k(benchmark, dd_100k):
    lf = pl.LazyFrame({"raw_text": pl.Series(_unique_texts(100_000))})
    benchmark(lambda: dd_100k.run(lf, "raw_text").collect())
    assert benchmark.stats["mean"] < 20.0, (
        f"run() 100k (n_perm=64) regression: {benchmark.stats['mean']:.3f}s "
        "(expected ~2.97s; dominated by _build_signatures Python loop)"
    )
