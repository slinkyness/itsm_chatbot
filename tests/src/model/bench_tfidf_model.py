"""
Benchmark structure
-------------------
  1. build(): pipeline construction (<5ms; regression canary)
  2. _log10_neighbours(): O(step) set comprehension; scale: step=5/10/20
  3. run_phase() SVMModel: scale ladder: 1k / 10k / 50k / 100k rows
  4. run_phase() LogReg: 10k only (compare to SVM at same scale)

Known bottlenecks
-----------------
  run_phase SVM 10k  ~2.28s  (sklearn CV fitting; O(n_samples × n_features × n_iter))
                      Fix: reduce max_features or use LinearSVC without calibration.
"""

import pytest
from sklearn.model_selection import StratifiedKFold

from src.model.tfidf_model import (
    ComplementNBModel,
    LogRegModelSAGA,
    SVMModel,
    _log10_neighbours,
    run_phase,
)
from src.schema.training import ComplementNBConfig, LogRegSAGAConfig, SVMConfig, TFIDFRunConfig
from tests.src.model.conftest import build_phase_cfg
from tests.src.model.conftest import build_ticket_texts as _texts_and_labels


def _svm_phase_cfg(model: SVMModel, n_iter: int = 3) -> TFIDFRunConfig:
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=0)
    return build_phase_cfg(model, cv, n_iter=n_iter, tag="bench | SVM")


def _logreg_phase_cfg(model: LogRegModelSAGA, n_iter: int = 3) -> TFIDFRunConfig:
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=0)
    return build_phase_cfg(model, cv, n_iter=n_iter, tag="bench | LogReg")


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


@pytest.mark.benchmark(min_rounds=20)
def test_bench_tfidf_build_svm(benchmark):
    benchmark(SVMModel(SVMConfig()).build)
    assert benchmark.stats["mean"] < 0.1, (
        f"SVMModel.build() regression: {benchmark.stats['mean']*1000:.1f}ms "
        "(pipeline construction should be <5ms)"
    )


@pytest.mark.benchmark(min_rounds=20)
def test_bench_tfidf_build_logreg(benchmark):
    benchmark(LogRegModelSAGA(LogRegSAGAConfig()).build)
    assert (
        benchmark.stats["mean"] < 0.1
    ), f"LogRegModelSAGA.build() regression: {benchmark.stats['mean']*1000:.1f}ms"


@pytest.mark.benchmark(min_rounds=20)
def test_bench_tfidf_build_cnb(benchmark):
    benchmark(ComplementNBModel(ComplementNBConfig()).build)
    assert (
        benchmark.stats["mean"] < 0.1
    ), f"ComplementNBModel.build() regression: {benchmark.stats['mean']*1000:.1f}ms"


@pytest.mark.benchmark(min_rounds=20)
def test_bench_tfidf_log10_neighbours_step5(benchmark):
    benchmark(_log10_neighbours, 1.0, 1e-4, 1e4, 5)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_tfidf_log10_neighbours_step10(benchmark):
    benchmark(_log10_neighbours, 1.0, 1e-4, 1e4, 10)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_tfidf_log10_neighbours_step20(benchmark):
    benchmark(_log10_neighbours, 1.0, 1e-4, 1e4, 20)
    assert benchmark.stats["mean"] < 0.01, (
        f"_log10_neighbours step=20 regression: {benchmark.stats['mean']*1000:.2f}ms "
        "(O(step) set comprehension; should be <1ms)"
    )


@pytest.mark.benchmark(min_rounds=20)
def test_bench_tfidf_run_phase_svm_1k(benchmark, data_1k):
    texts, labels = data_1k
    model = SVMModel(SVMConfig(max_features=1_000, min_df=1))
    benchmark(run_phase, texts, labels, _svm_phase_cfg(model, n_iter=3))


@pytest.mark.benchmark(min_rounds=5)
def test_bench_tfidf_run_phase_svm_10k(benchmark, data_10k):
    texts, labels = data_10k
    model = SVMModel(SVMConfig(max_features=2_000, min_df=1))
    benchmark(run_phase, texts, labels, _svm_phase_cfg(model, n_iter=3))
    # ~2.28s expected; ~4x headroom for CI hardware. Kept consistent with the
    # sibling 10k SVM run_phase bench in bench_tfidf_sampling.py (was 30s here
    # vs 8s there for the same-shaped work - the 30s was too loose to regress on).
    assert benchmark.stats["mean"] < 10.0, (
        f"run_phase SVM 10k regression: {benchmark.stats['mean']:.3f}s "
        "(expected ~2.28s; bottleneck is CalibratedClassifierCV CV overhead)"
    )


@pytest.mark.benchmark(min_rounds=5)
def test_bench_tfidf_run_phase_svm_50k(benchmark, data_50k):
    texts, labels = data_50k
    model = SVMModel(SVMConfig(max_features=2_000, min_df=2))
    benchmark(run_phase, texts, labels, _svm_phase_cfg(model, n_iter=2))


@pytest.mark.benchmark(min_rounds=3)
def test_bench_tfidf_run_phase_svm_100k(benchmark, data_100k):
    texts, labels = data_100k
    model = SVMModel(SVMConfig(max_features=2_000, min_df=3))
    benchmark(run_phase, texts, labels, _svm_phase_cfg(model, n_iter=2))


@pytest.mark.benchmark(min_rounds=5)
def test_bench_tfidf_run_phase_logreg_10k(benchmark, data_10k):
    texts, labels = data_10k
    model = LogRegModelSAGA(LogRegSAGAConfig(max_features=2_000, min_df=1))
    benchmark(run_phase, texts, labels, _logreg_phase_cfg(model, n_iter=3))
