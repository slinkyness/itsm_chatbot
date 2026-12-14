"""
Benchmarks sklearn sampling/search internals used by the tfidf HPO workers,
SVMModel/ComplementNBModel/TFIDFModel.make_models() and run_phase() from
src/model/tfidf_model.py, not src/hpo/hpo_stage_tfidf.py's TF1Stage.run() directly
(that's covered by test_hpo_stage_tfidf_search.py's unit tests instead).

Benchmark structure
-------------------
  1. Fraction sampling setup: SSS(test_size=1−frac) at 1k/10k/50k/100k; frac=0.20
     Resulting samples: 200 / 2k / 10k / 20k rows
  2. Flat sampling setup: SSS with constant flat_n=1000 at same dataset sizes
     Both section 1 & 2 are O(n_total): setup cost is the same regardless of sample count.
  3. n_iter scaling: run_phase at fixed 1k sample, n_iter=3/10/30
     Training cost scales near-linearly in n_iter; y-intercept ≈ setup cost.
  4. Sample size scaling: run_phase at fixed n_iter=3, sample=1k/10k
     Reveals O(n_samples) training cost growth.
  5. Multi-model iteration: single SVMModel vs all TFIDFModel.make_models() on 1k sample
     Gap = cost of running extra model families sequentially; ratio reveals parallelism gain.
  6. Shared vs independent seed: all models on same sample vs each resampling independently
     Timing gap = extra SSS per model; shared seed is also scientifically correct for HPO.
  7. Fraction vs flat total cost: run_phase on samples derived by fraction (grows with
     dataset size) vs flat (constant), showing where fraction becomes expensive.

  Scale ladders: dataset 1k/10k/50k/100k; sample 1k/10k; n_iter 3/10/30.

Known bottlenecks
-----------------
  run_phase SVM 10k n_iter=3  ~1.3s  (CalibratedClassifierCV CV overhead)
  fraction_vs_flat at 50k: fraction → 10k samples, flat → 1k; ~10× training cost gap
  iter30_1k: near-linear n_iter scaling; threshold <25s for CI headroom
"""

import numpy as np
import pytest
from sklearn.model_selection import StratifiedShuffleSplit

from src.model.tfidf_model import ComplementNBModel, SVMModel, TFIDFModel, run_phase
from src.schema.training import ComplementNBConfig, SVMConfig, TFIDFModelConfig, TFIDFRunConfig
from tests.src.model.conftest import build_phase_cfg
from tests.src.model.conftest import build_ticket_texts as _texts_and_labels


def _phase_cfg(model, n_iter: int) -> TFIDFRunConfig:
    # StratifiedShuffleSplit, not StratifiedKFold: this file benchmarks the
    # sample-then-single-holdout shape tfidf_worker's sampling internals use,
    # not the k-fold CV every real HPO stage search runs under - a real
    # difference in what's being measured, not incidental duplication.
    cv = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    return build_phase_cfg(model, cv, n_iter=n_iter, tag=f"bench | {model.name}")


def _svm(max_features: int = 500) -> SVMModel:
    return SVMModel(SVMConfig(max_features=max_features, min_df=1))


def _cnb() -> ComplementNBModel:
    return ComplementNBModel(ComplementNBConfig(min_df=1))


def _fraction_sample(texts: list, labels: np.ndarray, frac: float):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - frac, random_state=0)
    s_idx, _ = next(sss.split(texts, labels))
    return [texts[i] for i in s_idx], labels[s_idx]


def _flat_sample(texts: list, labels: np.ndarray, flat_n: int):
    n = len(texts)
    if flat_n >= n:
        return texts, labels
    sss = StratifiedShuffleSplit(n_splits=1, test_size=(n - flat_n) / n, random_state=0)
    s_idx, _ = next(sss.split(texts, labels))
    return [texts[i] for i in s_idx], labels[s_idx]


@pytest.fixture(scope="session")
def data_1k():
    return _texts_and_labels(1_000)


@pytest.fixture(scope="session")
def data_10k():
    return _texts_and_labels(10_000)


@pytest.fixture(scope="session")
def data_50k():
    return _texts_and_labels(50_000)


@pytest.fixture(scope="session")
def data_100k():
    return _texts_and_labels(100_000)


@pytest.fixture(scope="session")
def sample_1k(data_1k):
    return data_1k


@pytest.fixture(scope="session")
def sample_10k(data_10k):
    return data_10k


@pytest.fixture(scope="session")
def frac20_from_10k(data_10k):
    texts, labels = data_10k
    return _fraction_sample(texts, labels, 0.20)


@pytest.fixture(scope="session")
def flat1k_from_10k(data_10k):
    texts, labels = data_10k
    return _flat_sample(texts, labels, 1_000)


@pytest.mark.benchmark(min_rounds=10)
def test_bench_tfidf_worker_sample_frac_1k(benchmark, data_1k):
    texts, labels = data_1k
    benchmark(_fraction_sample, texts, labels, 0.20)


@pytest.mark.benchmark(min_rounds=10)
def test_bench_tfidf_worker_sample_frac_10k(benchmark, data_10k):
    texts, labels = data_10k
    benchmark(_fraction_sample, texts, labels, 0.20)


@pytest.mark.benchmark(min_rounds=10)
def test_bench_tfidf_worker_sample_frac_50k(benchmark, data_50k):
    texts, labels = data_50k
    benchmark(_fraction_sample, texts, labels, 0.20)
    assert benchmark.stats["mean"] < 0.5, (
        f"Fraction SSS 50k regression: {benchmark.stats['mean']*1000:.1f}ms "
        "(SSS on 50k rows; observed ~25ms)"
    )


@pytest.mark.benchmark(min_rounds=10)
def test_bench_tfidf_worker_sample_frac_100k(benchmark, data_100k):
    texts, labels = data_100k
    benchmark(_fraction_sample, texts, labels, 0.20)
    assert benchmark.stats["mean"] < 1.0, (
        f"Fraction SSS 100k regression: {benchmark.stats['mean']*1000:.1f}ms "
        "(SSS on 100k rows; should stay close to linear vs 50k)"
    )


@pytest.mark.benchmark(min_rounds=10)
def test_bench_tfidf_worker_sample_flat_1k(benchmark, data_1k):
    texts, labels = data_1k
    benchmark(_flat_sample, texts, labels, 1_000)


@pytest.mark.benchmark(min_rounds=10)
def test_bench_tfidf_worker_sample_flat_10k(benchmark, data_10k):
    texts, labels = data_10k
    benchmark(_flat_sample, texts, labels, 1_000)


@pytest.mark.benchmark(min_rounds=10)
def test_bench_tfidf_worker_sample_flat_50k(benchmark, data_50k):
    texts, labels = data_50k
    benchmark(_flat_sample, texts, labels, 1_000)
    assert benchmark.stats["mean"] < 0.5, (
        f"Flat SSS 50k regression: {benchmark.stats['mean']*1000:.1f}ms "
        "(SSS on 50k rows; observed ~18ms)"
    )


@pytest.mark.benchmark(min_rounds=10)
def test_bench_tfidf_worker_sample_flat_100k(benchmark, data_100k):
    texts, labels = data_100k
    benchmark(_flat_sample, texts, labels, 1_000)
    assert benchmark.stats["mean"] < 1.0, (
        f"Flat SSS 100k regression: {benchmark.stats['mean']*1000:.1f}ms "
        "(SSS on 100k rows; should stay close to linear vs 50k)"
    )


@pytest.mark.benchmark(min_rounds=10, warmup=True)
def test_bench_tfidf_worker_iter3_1k(benchmark, sample_1k):
    texts, labels = sample_1k
    benchmark(run_phase, texts, labels, _phase_cfg(_cnb(), n_iter=3))


@pytest.mark.benchmark(min_rounds=10, warmup=True)
def test_bench_tfidf_worker_iter10_1k(benchmark, sample_1k):
    texts, labels = sample_1k
    benchmark(run_phase, texts, labels, _phase_cfg(_cnb(), n_iter=10))


@pytest.mark.benchmark(min_rounds=5, warmup=True)
def test_bench_tfidf_worker_iter30_1k(benchmark, sample_1k):
    texts, labels = sample_1k
    benchmark(run_phase, texts, labels, _phase_cfg(_cnb(), n_iter=30))
    assert benchmark.stats["mean"] < 25.0, (
        f"n_iter=30 1k regression: {benchmark.stats['mean']:.2f}s "
        "(30 CV fits on 1k with CNB; expect ~10× iter3 cost)"
    )


@pytest.mark.benchmark(min_rounds=10, warmup=True)
def test_bench_tfidf_worker_run_phase_1k(benchmark, sample_1k):
    texts, labels = sample_1k
    benchmark(run_phase, texts, labels, _phase_cfg(_svm(max_features=500), n_iter=3))


@pytest.mark.benchmark(min_rounds=3, warmup=True)
def test_bench_tfidf_worker_run_phase_10k(benchmark, sample_10k):
    texts, labels = sample_10k
    benchmark(run_phase, texts, labels, _phase_cfg(_svm(max_features=2_000), n_iter=3))
    assert benchmark.stats["mean"] < 8.0, (
        f"run_phase 10k regression: {benchmark.stats['mean']:.2f}s "
        "(CV on 10k rows; bottleneck: CalibratedClassifierCV overhead)"
    )


def _run_all_models(texts, labels, n_iter: int = 5) -> None:
    cfg = TFIDFModelConfig(min_df=1, max_features=500)
    for model in TFIDFModel.make_models(cfg):
        run_phase(texts, labels, _phase_cfg(model, n_iter=n_iter))


@pytest.mark.benchmark(min_rounds=10, warmup=True)
def test_bench_tfidf_worker_single_model_1k(benchmark, sample_1k):
    texts, labels = sample_1k
    benchmark(run_phase, texts, labels, _phase_cfg(_svm(), n_iter=5))


@pytest.mark.benchmark(min_rounds=5, warmup=True)
def test_bench_tfidf_worker_all_models_1k(benchmark, sample_1k):
    texts, labels = sample_1k
    benchmark(_run_all_models, texts, labels, 5)


def _run_all_shared_seed(texts: list, labels: np.ndarray, n_iter: int = 5) -> None:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.8, random_state=42)
    s_idx, _ = next(sss.split(texts, labels))
    s_texts = [texts[i] for i in s_idx]
    s_labels = labels[s_idx]
    cfg = TFIDFModelConfig(min_df=1, max_features=500)
    for model in TFIDFModel.make_models(cfg):
        run_phase(s_texts, s_labels, _phase_cfg(model, n_iter=n_iter))


def _run_all_independent_seed(texts: list, labels: np.ndarray, n_iter: int = 5) -> None:
    cfg = TFIDFModelConfig(min_df=1, max_features=500)
    for seed, model in enumerate(TFIDFModel.make_models(cfg)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.8, random_state=seed)
        s_idx, _ = next(sss.split(texts, labels))
        s_texts = [texts[i] for i in s_idx]
        s_labels = labels[s_idx]
        run_phase(s_texts, s_labels, _phase_cfg(model, n_iter=n_iter))


@pytest.mark.benchmark(min_rounds=5, warmup=True)
def test_bench_tfidf_worker_shared_seed_all_1k(benchmark, data_1k):
    texts, labels = data_1k
    benchmark(_run_all_shared_seed, texts, labels, 5)


@pytest.mark.benchmark(min_rounds=5, warmup=True)
def test_bench_tfidf_worker_independent_seed_all_1k(benchmark, data_1k):
    texts, labels = data_1k
    benchmark(_run_all_independent_seed, texts, labels, 5)


@pytest.mark.benchmark(min_rounds=5, warmup=True)
def test_bench_tfidf_worker_fraction_vs_flat_frac20(benchmark, frac20_from_10k):
    texts, labels = frac20_from_10k
    benchmark(run_phase, texts, labels, _phase_cfg(_cnb(), n_iter=3))


@pytest.mark.benchmark(min_rounds=5, warmup=True)
def test_bench_tfidf_worker_fraction_vs_flat_flat1k(benchmark, flat1k_from_10k):
    texts, labels = flat1k_from_10k
    benchmark(run_phase, texts, labels, _phase_cfg(_cnb(), n_iter=3))
