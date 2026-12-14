"""
Benchmark structure
-------------------
  1. pool_cls / pool_mean / pool_max: batch-size scaling: B=32 / 128 / 512
  2. multilabel_loss: queue path (3 heads) vs hierarchical (3 heads + l2)
  3. HierarchicalHead.forward(): conditioning strategies: independent / soft / hard
  4. Training step: forward + loss + backward + AdamW on B=32 / 128

  Scale note: benchmarks measure batch-size (B) scaling, not row-count.
  Per-epoch cost = (n_samples / B) × per-batch time.

Known bottlenecks
-----------------
  pool_mean / pool_max B=512  ~84ms  (masked sum/fill+max over B×T×H; expected <500ms CI)
  training_step hier_b32 vs queue_b32: gap = l2 conditioning overhead (one extra linear)
"""

import pytest
import torch

from src.model.model_helpers import (
    HierarchicalHead,
    MultiLabelHead,
    multilabel_loss,
    pool_cls,
    pool_max,
    pool_mean,
)
from src.model.subword_model import TransformerEncoderConfig

H = 768
T = 128


def _hidden(b: int) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(b, T, H)


def _mask(b: int, n_real: int = None) -> torch.Tensor:
    m = torch.zeros(b, T, dtype=torch.long)
    m[:, : (n_real or T // 2)] = 1
    return m


def _cfg_multi(pooling: str = "mean") -> TransformerEncoderConfig:
    return TransformerEncoderConfig(
        corpus="multi_lang", model_name="xlmr", pooling=pooling, max_seq_length=128
    )


def _cfg_linux(conditioning: str = "soft") -> TransformerEncoderConfig:
    return TransformerEncoderConfig(
        corpus="linux_bugs", model_name="mbert", max_seq_length=128, cascade_mode=conditioning
    )


@pytest.fixture(scope="session")
def hidden_32():
    return _hidden(32)


@pytest.fixture(scope="session")
def hidden_128():
    return _hidden(128)


@pytest.fixture(scope="session")
def hidden_512():
    return _hidden(512)


@pytest.fixture(scope="session")
def mask_32():
    return _mask(32)


@pytest.fixture(scope="session")
def mask_128():
    return _mask(128)


@pytest.fixture(scope="session")
def mask_512():
    return _mask(512)


@pytest.fixture(scope="session")
def x_64():
    torch.manual_seed(1)
    return torch.randn(64, H)


@pytest.fixture(scope="session")
def x_32():
    torch.manual_seed(2)
    return torch.randn(32, H)


@pytest.fixture(scope="session")
def x_128():
    torch.manual_seed(3)
    return torch.randn(128, H)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_cls_b32(benchmark, hidden_32, mask_32):
    benchmark(pool_cls, hidden_32, mask_32)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_cls_b128(benchmark, hidden_128, mask_128):
    benchmark(pool_cls, hidden_128, mask_128)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_cls_b512(benchmark, hidden_512, mask_512):
    benchmark(pool_cls, hidden_512, mask_512)
    assert benchmark.stats["mean"] < 0.5, (
        f"pool_cls B=512 regression: {benchmark.stats['mean']*1000:.1f}ms "
        "(index op; expected ~<1ms on CPU)"
    )


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_mean_b32(benchmark, hidden_32, mask_32):
    benchmark(pool_mean, hidden_32, mask_32)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_mean_b128(benchmark, hidden_128, mask_128):
    benchmark(pool_mean, hidden_128, mask_128)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_mean_b512(benchmark, hidden_512, mask_512):
    benchmark(pool_mean, hidden_512, mask_512)
    assert benchmark.stats["mean"] < 0.5, (
        f"pool_mean B=512 regression: {benchmark.stats['mean']*1000:.1f}ms "
        "(masked sum+div over B×T×H; bottleneck if >5× pool_cls at same B)"
    )


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_max_b32(benchmark, hidden_32, mask_32):
    benchmark(pool_max, hidden_32, mask_32)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_max_b128(benchmark, hidden_128, mask_128):
    benchmark(pool_max, hidden_128, mask_128)


@pytest.mark.benchmark(min_rounds=20)
def test_bench_subword_pool_max_b512(benchmark, hidden_512, mask_512):
    benchmark(pool_max, hidden_512, mask_512)
    assert benchmark.stats["mean"] < 0.5, (
        f"pool_max B=512 regression: {benchmark.stats['mean']*1000:.1f}ms "
        "(fill(-1e9) + max over B×T×H; should be comparable to pool_mean)"
    )


def _queue_logits_labels(b: int):
    cfg = _cfg_multi()
    logits = {
        "priority": torch.randn(b, cfg.num_classes["priority"]),
        "type": torch.randn(b, cfg.num_classes["type"]),
        "queue": torch.randn(b, cfg.num_classes["queue"]),
    }
    labels = {k: torch.zeros(b, dtype=torch.long) for k in logits}
    return logits, labels


def _hier_logits_labels(b: int):
    cfg = _cfg_linux()
    logits = {
        "priority": torch.randn(b, cfg.num_classes["priority"]),
        "l1": torch.randn(b, cfg.num_classes["l1"]),
        "l2": torch.randn(b, cfg.num_classes["l2"]),
    }
    labels = {k: torch.zeros(b, dtype=torch.long) for k in logits}
    return logits, labels


@pytest.mark.benchmark(min_rounds=15)
def test_bench_subword_multilabel_loss_queue_b32(benchmark):
    logits, labels = _queue_logits_labels(32)
    benchmark(multilabel_loss, logits, labels)


@pytest.mark.benchmark(min_rounds=15)
def test_bench_subword_multilabel_loss_queue_b128(benchmark):
    logits, labels = _queue_logits_labels(128)
    benchmark(multilabel_loss, logits, labels)


@pytest.mark.benchmark(min_rounds=15)
def test_bench_subword_multilabel_loss_hier_b32(benchmark):
    logits, labels = _hier_logits_labels(32)
    benchmark(multilabel_loss, logits, labels)


@pytest.mark.benchmark(min_rounds=15)
def test_bench_subword_multilabel_loss_hier_b128(benchmark):
    logits, labels = _hier_logits_labels(128)
    benchmark(multilabel_loss, logits, labels)


@pytest.mark.benchmark(min_rounds=15)
def test_bench_subword_hierarchical_head_independent(benchmark, x_64):
    head = HierarchicalHead(H, _cfg_linux("independent"))
    benchmark(head, x_64)


@pytest.mark.benchmark(min_rounds=15)
def test_bench_subword_hierarchical_head_soft(benchmark, x_64):
    head = HierarchicalHead(H, _cfg_linux("soft"))
    benchmark(head, x_64)


@pytest.mark.benchmark(min_rounds=15)
def test_bench_subword_hierarchical_head_hard(benchmark, x_64):
    head = HierarchicalHead(H, _cfg_linux("hard"))
    benchmark(head, x_64)


@pytest.mark.benchmark(min_rounds=15, warmup=True)
def test_bench_subword_training_step_queue_b32(benchmark, x_32):
    head = MultiLabelHead(H, _cfg_multi())
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
    _, labels = _queue_logits_labels(32)

    def _step():
        opt.zero_grad()
        out = head(x_32)
        total_loss, _ = multilabel_loss(out, labels)
        total_loss.backward()
        opt.step()

    benchmark(_step)


@pytest.mark.benchmark(min_rounds=15, warmup=True)
def test_bench_subword_training_step_queue_b128(benchmark, x_128):
    head = MultiLabelHead(H, _cfg_multi())
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
    _, labels = _queue_logits_labels(128)

    def _step():
        opt.zero_grad()
        out = head(x_128)
        total_loss, _ = multilabel_loss(out, labels)
        total_loss.backward()
        opt.step()

    benchmark(_step)


@pytest.mark.benchmark(min_rounds=15, warmup=True)
def test_bench_subword_training_step_hier_b32(benchmark, x_32):
    head = HierarchicalHead(H, _cfg_linux("soft"))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
    _, labels = _hier_logits_labels(32)

    def _step():
        opt.zero_grad()
        out = head(x_32)
        total_loss, _ = multilabel_loss(out, labels)
        total_loss.backward()
        opt.step()

    benchmark(_step)
