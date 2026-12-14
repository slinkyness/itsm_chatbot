"""
Benchmark structure
-------------------
  1. _extract_labels: list → tensor construction per label head (O(n × n_heads))
  2. _tokenize_split: batched mock-tokenizer calls + torch.cat loop
       seq=64 baseline, seq=256 to surface padding cost
  3. process_cache: end-to-end: tokenise × 2 splits + torch.save × 2

Known bottlenecks
-----------------
  _tokenize_split 100k: loop overhead + torch.cat; real HF tokenizers 10–100× slower
  process_cache 1k: torch.save dominates at small n; tokenisation dominates large n
"""

import pytest

from src.etl.load_model import PreTokenizer

# Complexity: every family below is linear (O(n)) -- per-row list->tensor
# construction, a mocked-tokenizer loop + torch.cat, or tokenize+save x2 splits.
# See scaling_guard in tests/conftest.py for what the guard call verifies.


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_extract_labels_1k(benchmark, sample_df_1k, scaling_guard):
    benchmark(PreTokenizer._extract_labels, sample_df_1k, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_extract_labels_10k(benchmark, sample_df_10k, scaling_guard):
    benchmark(PreTokenizer._extract_labels, sample_df_10k, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_extract_labels_50k(benchmark, sample_df_50k, scaling_guard):
    benchmark(PreTokenizer._extract_labels, sample_df_50k, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_extract_labels_100k(benchmark, sample_df_100k, scaling_guard):
    benchmark(PreTokenizer._extract_labels, sample_df_100k, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_tokenize_split_seq64_1k(benchmark, pre_tok, sample_df_1k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_1k, "full", 64, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_tokenize_split_seq64_10k(benchmark, pre_tok, sample_df_10k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_10k, "full", 64, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_tokenize_split_seq64_50k(benchmark, pre_tok, sample_df_50k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_50k, "full", 64, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_tokenize_split_seq64_100k(benchmark, pre_tok, sample_df_100k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_100k, "full", 64, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_tokenize_split_seq256_1k(benchmark, pre_tok, sample_df_1k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_1k, "full", 256, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_tokenize_split_seq256_10k(benchmark, pre_tok, sample_df_10k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_10k, "full", 256, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_tokenize_split_seq256_50k(benchmark, pre_tok, sample_df_50k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_50k, "full", 256, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_tokenize_split_seq256_100k(benchmark, pre_tok, sample_df_100k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_100k, "full", 256, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_tokenize_split_seq512_1k(benchmark, pre_tok, sample_df_1k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_1k, "full", 512, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_tokenize_split_seq512_10k(benchmark, pre_tok, sample_df_10k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_10k, "full", 512, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_tokenize_split_seq512_50k(benchmark, pre_tok, sample_df_50k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_50k, "full", 512, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_tokenize_split_seq512_100k(benchmark, pre_tok, sample_df_100k, scaling_guard):
    benchmark(pre_tok._tokenize_split, sample_df_100k, "full", 512, "multi_lang")
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_pretok_process_cache_1k(benchmark, tmp_path, fake_tokenizer, sample_df_1k, scaling_guard):
    corpus = "multi_lang"
    cache_dir = tmp_path / corpus / "mbert_64_full"
    cache_dir.mkdir(parents=True)
    dfs = {corpus: {"train": sample_df_1k, "test": sample_df_1k}}
    pt = PreTokenizer("mbert", fake_tokenizer)
    benchmark(pt.process_cache, cache_dir, dfs, True)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_process_cache_10k(benchmark, tmp_path, fake_tokenizer, sample_df_10k, scaling_guard):
    corpus = "multi_lang"
    cache_dir = tmp_path / corpus / "mbert_64_full"
    cache_dir.mkdir(parents=True)
    dfs = {corpus: {"train": sample_df_10k, "test": sample_df_10k}}
    pt = PreTokenizer("mbert", fake_tokenizer)
    benchmark(pt.process_cache, cache_dir, dfs, True)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_process_cache_50k(benchmark, tmp_path, fake_tokenizer, sample_df_50k, scaling_guard):
    corpus = "multi_lang"
    cache_dir = tmp_path / corpus / "mbert_64_full"
    cache_dir.mkdir(parents=True)
    dfs = {corpus: {"train": sample_df_50k, "test": sample_df_50k}}
    pt = PreTokenizer("mbert", fake_tokenizer)
    benchmark(pt.process_cache, cache_dir, dfs, True)
    scaling_guard(benchmark)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_pretok_process_cache_100k(benchmark, tmp_path, fake_tokenizer, sample_df_100k, scaling_guard):
    corpus = "multi_lang"
    cache_dir = tmp_path / corpus / "mbert_64_full"
    cache_dir.mkdir(parents=True)
    dfs = {corpus: {"train": sample_df_100k, "test": sample_df_100k}}
    pt = PreTokenizer("mbert", fake_tokenizer)
    benchmark(pt.process_cache, cache_dir, dfs, True)
    scaling_guard(benchmark)

