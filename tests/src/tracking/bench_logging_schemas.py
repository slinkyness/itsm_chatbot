"""
Benchmark structure
-------------------
  1. _coerce_mlflow_param: int / float / bool / tuple / string; scale: 1 / 1k calls
  2. parse_fixed_params: scale ladder: 1k / 10k / 50k / 100k entries
  3. parse_clip_ranges: scale ladder: 1k / 10k / 50k / 100k entries
  4. expand_drop_models: single short name / all four / passthrough
  5. build_distributions(iqr=True): scale ladder: 1k / 10k / 50k / 100k candidates

Known bottlenecks
-----------------
  build_distributions(iqr=True) 100k candidates  ~O(n×params) loop; expected <5ms
"""

import numpy as np
import pytest

from src.model.tfidf_model import build_distributions
from src.model.tfidf_worker import (
    expand_drop_models,
    parse_clip_ranges,
    parse_fixed_params,
)
from src.schema.mlflow_naming import _coerce_mlflow_param

# ── fixtures ──────────────────────────────────────────────────────────────────


def _candidates(n: int) -> list[dict]:
    rng = np.random.default_rng(0)
    return [
        {
            "params": {
                "clf__C": float(rng.uniform(0.01, 100.0)),
                "tfidf__min_df": int(rng.integers(1, 15)),
                "tfidf__max_features": int(rng.integers(5_000, 200_000)),
                "tfidf__ngram_range": (1, 2),
                "tfidf__sublinear_tf": bool(rng.integers(0, 2)),
            },
            "score": float(rng.uniform(0, 1)),
        }
        for _ in range(n)
    ]


@pytest.fixture(scope="session")
def cands_1k():
    return _candidates(1_000)


@pytest.fixture(scope="session")
def cands_10k():
    return _candidates(10_000)


@pytest.fixture(scope="session")
def cands_50k():
    return _candidates(50_000)


@pytest.fixture(scope="session")
def cands_100k():
    return _candidates(100_000)


# ── _coerce_mlflow_param ──────────────────────────────────────────────────────


@pytest.mark.benchmark(min_rounds=50)
def test_bench_logging_schemas_coerce_int(benchmark):
    benchmark(_coerce_mlflow_param, "42")


@pytest.mark.benchmark(min_rounds=50)
def test_bench_logging_schemas_coerce_float(benchmark):
    benchmark(_coerce_mlflow_param, "3.14159")


@pytest.mark.benchmark(min_rounds=50)
def test_bench_logging_schemas_coerce_bool(benchmark):
    benchmark(_coerce_mlflow_param, "true")


@pytest.mark.benchmark(min_rounds=50)
def test_bench_logging_schemas_coerce_tuple(benchmark):
    benchmark(_coerce_mlflow_param, "(1, 2)")


@pytest.mark.benchmark(min_rounds=50)
def test_bench_logging_schemas_coerce_string(benchmark):
    benchmark(_coerce_mlflow_param, "saga")
    assert (
        benchmark.stats["mean"] < 0.001
    ), f"_coerce_mlflow_param string regression: {benchmark.stats['mean']*1e6:.1f}µs"


def _coerce_batch(vals: list[str]) -> list:
    return [_coerce_mlflow_param(v) for v in vals]


@pytest.fixture(scope="session")
def mixed_vals_1k():
    return ["42", "3.14", "true", "(1, 2)", "saga"] * 200


@pytest.mark.benchmark(min_rounds=20)
def test_bench_logging_schemas_coerce_batch_1k(benchmark, mixed_vals_1k):
    benchmark(_coerce_batch, mixed_vals_1k)
    assert (
        benchmark.stats["mean"] < 0.05
    ), f"_coerce_mlflow_param 1k batch regression: {benchmark.stats['mean']*1000:.1f}ms"


# ── parse_fixed_params ────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def fixed_params_1k():
    return [f"clf__param_{i}=1.{i}" for i in range(1_000)]


@pytest.fixture(scope="session")
def fixed_params_10k():
    return [f"clf__param_{i}=1.{i}" for i in range(10_000)]


@pytest.fixture(scope="session")
def fixed_params_50k():
    return [f"step__param_{i}={'true' if i % 3 == 0 else str(i)}" for i in range(50_000)]


@pytest.fixture(scope="session")
def fixed_params_100k():
    return [f"step__param_{i}={'true' if i % 3 == 0 else str(i)}" for i in range(100_000)]


@pytest.mark.benchmark(min_rounds=30)
def test_bench_logging_schemas_parse_fixed_params_1k(benchmark, fixed_params_1k):
    benchmark(parse_fixed_params, fixed_params_1k)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_logging_schemas_parse_fixed_params_10k(benchmark, fixed_params_10k):
    benchmark(parse_fixed_params, fixed_params_10k)


@pytest.mark.benchmark(min_rounds=10)
def test_bench_logging_schemas_parse_fixed_params_50k(benchmark, fixed_params_50k):
    benchmark(parse_fixed_params, fixed_params_50k)
    assert (
        benchmark.stats["mean"] < 0.5
    ), f"parse_fixed_params 50k entries regression: {benchmark.stats['mean']*1000:.2f}ms"


@pytest.mark.benchmark(min_rounds=5)
def test_bench_logging_schemas_parse_fixed_params_100k(benchmark, fixed_params_100k):
    benchmark(parse_fixed_params, fixed_params_100k)
    assert (
        benchmark.stats["mean"] < 1.0
    ), f"parse_fixed_params 100k entries regression: {benchmark.stats['mean']*1000:.2f}ms"


# ── parse_clip_ranges ─────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def clip_ranges_1k():
    return [f"step__param_{i}={0.1*i},{10.0*i+1}" for i in range(1, 1_001)]


@pytest.fixture(scope="session")
def clip_ranges_10k():
    return [f"step__param_{i}={0.1*i},{10.0*i+1}" for i in range(1, 10_001)]


@pytest.fixture(scope="session")
def clip_ranges_50k():
    return [f"step__param_{i}={0.1*i},{10.0*i+1}" for i in range(1, 50_001)]


@pytest.fixture(scope="session")
def clip_ranges_100k():
    return [f"step__param_{i}={0.1*i},{10.0*i+1}" for i in range(1, 100_001)]


@pytest.mark.benchmark(min_rounds=30)
def test_bench_logging_schemas_parse_clip_ranges_1k(benchmark, clip_ranges_1k):
    benchmark(parse_clip_ranges, clip_ranges_1k)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_logging_schemas_parse_clip_ranges_10k(benchmark, clip_ranges_10k):
    benchmark(parse_clip_ranges, clip_ranges_10k)


@pytest.mark.benchmark(min_rounds=10)
def test_bench_logging_schemas_parse_clip_ranges_50k(benchmark, clip_ranges_50k):
    benchmark(parse_clip_ranges, clip_ranges_50k)
    assert (
        benchmark.stats["mean"] < 0.5
    ), f"parse_clip_ranges 50k entries regression: {benchmark.stats['mean']*1000:.2f}ms"


@pytest.mark.benchmark(min_rounds=5)
def test_bench_logging_schemas_parse_clip_ranges_100k(benchmark, clip_ranges_100k):
    benchmark(parse_clip_ranges, clip_ranges_100k)
    assert (
        benchmark.stats["mean"] < 1.0
    ), f"parse_clip_ranges 100k entries regression: {benchmark.stats['mean']*1000:.2f}ms"


# ── expand_drop_models ────────────────────────────────────────────────────────


@pytest.mark.benchmark(min_rounds=100)
def test_bench_logging_schemas_expand_drop_models_single(benchmark):
    benchmark(expand_drop_models, ["svm"])


@pytest.mark.benchmark(min_rounds=100)
def test_bench_logging_schemas_expand_drop_models_all_four(benchmark):
    benchmark(expand_drop_models, ["svm", "cnb", "logreg_saga", "logreg_lbfgs"])
    assert (
        benchmark.stats["mean"] < 0.001
    ), f"expand_drop_models all-four regression: {benchmark.stats['mean']*1e6:.1f}µs"


@pytest.mark.benchmark(min_rounds=100)
def test_bench_logging_schemas_expand_drop_models_passthrough(benchmark):
    benchmark(expand_drop_models, ["UnknownModel"])


# ── build_distributions(iqr=True) ────────────────────────────────────────────


@pytest.mark.benchmark(min_rounds=20)
def test_bench_logging_schemas_phase2_distributions_candidates_1k(benchmark, cands_1k):
    benchmark(build_distributions, cands_1k, iqr=True)


@pytest.mark.benchmark(min_rounds=10)
def test_bench_logging_schemas_phase2_distributions_candidates_10k(benchmark, cands_10k):
    benchmark(build_distributions, cands_10k, iqr=True)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_logging_schemas_phase2_distributions_candidates_50k(benchmark, cands_50k):
    benchmark(build_distributions, cands_50k, iqr=True)


@pytest.mark.benchmark(min_rounds=5)
def test_bench_logging_schemas_phase2_distributions_candidates_100k(benchmark, cands_100k):
    benchmark(build_distributions, cands_100k, iqr=True)
    assert benchmark.stats["mean"] < 1.0, (
        f"build_distributions(iqr=True) 100k candidates regression: "
        f"{benchmark.stats['mean']*1000:.1f}ms (O(n×params) percentile loop)"
    )
