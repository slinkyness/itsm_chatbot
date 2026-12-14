"""
Benchmark structure
-------------------
  1. Private methods: _clean, _truncate, _nfc_normalize, _encode_labels
  2. API: transform, split

Known bottlenecks
-------------------------------------------------------
  _nfc_normalize() 100k: map_batches pattern needed for unicode.normalization
  _truncate() 100k: map_batches pattern;
                possible fix: pl.col("t").str.split_exact("<SEP>", n=1) + str.slice()
"""

import polars as pl
import pytest

from src.config.etl import CORPUS_SPECS
from src.etl.transform_cleaning import DataCleaner

# Complexity: _clean/_truncate/_nfc_normalize/transform are linear (regex chain or a
# per-row map_batches loop); _encode_labels/split are n_log_n (unique().sort() / a
# stratified sample+sort). See scaling_guard in tests/conftest.py.


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_clean_1k(benchmark, dc_default, clean_df_1k, scaling_guard):
    benchmark(clean_df_1k.select, dc_default._clean(pl.col("x")))
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_clean_10k(benchmark, dc_default, clean_df_10k, scaling_guard):
    benchmark(clean_df_10k.select, dc_default._clean(pl.col("x")))
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_clean_50k(benchmark, dc_default, clean_df_50k, scaling_guard):
    benchmark(clean_df_50k.select, dc_default._clean(pl.col("x")))
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_clean_100k(benchmark, dc_default, clean_df_100k, scaling_guard):
    benchmark(clean_df_100k.select, dc_default._clean(pl.col("x")))
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_truncate_1k(benchmark, dc_512, truncate_df_1k, scaling_guard):
    benchmark(
        lambda: dc_512._add_truncated_column(truncate_df_1k.lazy(), "x", "truncated").collect()
    )
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_truncate_10k(benchmark, dc_512, truncate_df_10k, scaling_guard):
    benchmark(
        lambda: dc_512._add_truncated_column(truncate_df_10k.lazy(), "x", "truncated").collect()
    )
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_truncate_50k(benchmark, dc_512, truncate_df_50k, scaling_guard):
    benchmark(
        lambda: dc_512._add_truncated_column(truncate_df_50k.lazy(), "x", "truncated").collect()
    )
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_truncate_100k(benchmark, dc_512, truncate_df_100k, scaling_guard):
    benchmark(
        lambda: dc_512._add_truncated_column(truncate_df_100k.lazy(), "x", "truncated").collect()
    )
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_nfc_normalize_1k(benchmark, dc_default, nfc_df_1k, scaling_guard):
    benchmark(nfc_df_1k.select, dc_default._nfc_normalize(pl.col("t")))
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_nfc_normalize_10k(benchmark, dc_default, nfc_df_10k, scaling_guard):
    benchmark(nfc_df_10k.select, dc_default._nfc_normalize(pl.col("t")))
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_nfc_normalize_50k(benchmark, dc_default, nfc_df_50k, scaling_guard):
    benchmark(nfc_df_50k.select, dc_default._nfc_normalize(pl.col("t")))
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_nfc_normalize_100k(benchmark, dc_default, nfc_df_100k, scaling_guard):
    benchmark(nfc_df_100k.select, dc_default._nfc_normalize(pl.col("t")))
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_encode_labels_1k(benchmark, labels_df_1k, scaling_guard):
    benchmark(lambda: DataCleaner._encode_labels_join(labels_df_1k.lazy(), "label").collect())
    scaling_guard(benchmark, "n_log_n")


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_encode_labels_10k(benchmark, labels_df_10k, scaling_guard):
    benchmark(lambda: DataCleaner._encode_labels_join(labels_df_10k.lazy(), "label").collect())
    scaling_guard(benchmark, "n_log_n")


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_encode_labels_50k(benchmark, labels_df_50k, scaling_guard):
    benchmark(lambda: DataCleaner._encode_labels_join(labels_df_50k.lazy(), "label").collect())
    scaling_guard(benchmark, "n_log_n")


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_encode_labels_100k(benchmark, labels_df_100k, scaling_guard):
    benchmark(lambda: DataCleaner._encode_labels_join(labels_df_100k.lazy(), "label").collect())
    scaling_guard(benchmark, "n_log_n")


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_transform_1k(benchmark, dc_512, lazy_frame_1k, scaling_guard):
    benchmark(dc_512.transform, lazy_frame_1k, spec=CORPUS_SPECS["multi_lang"])
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_transform_10k(benchmark, dc_512, lazy_frame_10k, scaling_guard):
    benchmark(dc_512.transform, lazy_frame_10k, spec=CORPUS_SPECS["multi_lang"])
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_transform_50k(benchmark, dc_512, lazy_frame_50k, scaling_guard):
    benchmark(dc_512.transform, lazy_frame_50k, spec=CORPUS_SPECS["multi_lang"])
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_transform_100k(benchmark, dc_512, lazy_frame_100k, scaling_guard):
    benchmark(dc_512.transform, lazy_frame_100k, spec=CORPUS_SPECS["multi_lang"])
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_split_1k(benchmark, dc_default, split_df_1k, scaling_guard):
    benchmark(dc_default.split, split_df_1k, 0.2, 42)
    scaling_guard(benchmark, "n_log_n")


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_split_10k(benchmark, dc_default, split_df_10k, scaling_guard):
    benchmark(dc_default.split, split_df_10k, 0.2, 42)
    scaling_guard(benchmark, "n_log_n")


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_split_50k(benchmark, dc_default, split_df_50k, scaling_guard):
    benchmark(dc_default.split, split_df_50k, 0.2, 42)
    scaling_guard(benchmark, "n_log_n")


@pytest.mark.benchmark(min_rounds=20)
def test_bench_cleaning_split_100k(benchmark, dc_default, split_df_100k, scaling_guard):
    benchmark(dc_default.split, split_df_100k, 0.2, 42)
    scaling_guard(benchmark, "n_log_n")
