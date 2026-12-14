"""
Pooling-strategy tests for src/model/byt5_model.py's shared pooling helpers
(src/model/model_helpers.py :: pool_eos / apply_pooling).

Kept apart from test_byt5_model.py because pooling is a self-contained concern: it only touches
pool_eos/apply_pooling and needs no HF mocking, unlike the rest of the
ByT5Classifier/EnsembleByT5Classifier suite left in test_byt5_model.py.

Covers:
  - pool_eos: shape, last-attended position, all-real tokens,
                         all-zero-mask edge case
  - byt5_pool: dispatch to eos / mean / max, all-zero-mask edge case
"""

import pytest
import torch

from src.model.byt5_model import ByT5Classifier
from src.model.model_helpers import (
    aggregate_hidden_layers,
    apply_pooling,
    pool_eos,
    pooled_hidden_size,
)
from src.schema.training import TransformerEncoderConfig
from tests.src.model.conftest import patch_hf_backbone
from tests.conftest import checked

# ── constants ─────────────────────────────────────────────────────────────────

B, T, H = 4, 16, 32  # batch, seq_len, hidden_size


def _hidden(b=B, t=T, h=H) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(b, t, h)


def _mask(b=B, t=T, n_real: int = 10) -> torch.Tensor:
    """First n_real positions attended, rest padding."""
    m = torch.zeros(b, t, dtype=torch.long)
    m[:, :n_real] = 1
    return m


def _all_real_mask(b=B, t=T) -> torch.Tensor:
    return torch.ones(b, t, dtype=torch.long)


# ── pool_eos ──────────────────────────────────────────────────────────────────


def test_pool_eos_output_shape():
    out = pool_eos(_hidden(), _mask())
    assert out.shape == (B, H), "pool_eos must return one pooled vector per batch item"


def test_pool_eos_selects_last_attended_position():
    """EOS pooling must return the hidden state at the last non-padding position."""
    hidden = torch.zeros(1, 6, 3)
    # positions 0-3 real, 4-5 padding; EOS = position 3
    hidden[0, 3] = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
    out = pool_eos(hidden, mask)
    expected = torch.tensor([[1.0, 2.0, 3.0]])
    assert torch.allclose(out, expected), "pool_eos must select the hidden state at the last attended position"


def test_pool_eos_all_real_selects_last_position():
    """When all tokens are real (no padding), EOS = final position."""
    hidden = torch.zeros(1, 4, 2)
    hidden[0, 3] = torch.tensor([9.0, 8.0])
    mask = _all_real_mask(b=1, t=4)
    out = pool_eos(hidden, mask)
    assert torch.allclose(out, torch.tensor([[9.0, 8.0]])), (
        "with no padding, pool_eos must select the final sequence position"
    )


def test_pool_eos_batch_independent():
    """Each example in a batch must index its own last real position."""
    violations: list[str] = []
    hidden = torch.zeros(2, 5, 2)
    hidden[0, 1] = torch.tensor([1.0, 0.0])  # last real at position 1
    hidden[1, 3] = torch.tensor([0.0, 1.0])  # last real at position 3
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 0]])
    out = pool_eos(hidden, mask)
    with checked(violations, "batch_item_0_own_last_real_position"):
        if not (torch.allclose(out[0], torch.tensor([1.0, 0.0]))):
            violations.append("batch_item_0_own_last_real_position: batch item 0's own last real position must be selected, not another item's")
    with checked(violations, "batch_item_1_own_last_real_position"):
        if not (torch.allclose(out[1], torch.tensor([0.0, 1.0]))):
            violations.append("batch_item_1_own_last_real_position: batch item 1's own last real position must be selected, not another item's")

    if violations:
        raise AssertionError(
            f"Validation def pool_eos_batch_independent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── byt5_pool ─────────────────────────────────────────────────────────────────


def test_byt5_pool_eos_equals_pool_eos():
    h, m = _hidden(), _mask()
    assert torch.allclose(apply_pooling("eos", h, m), pool_eos(h, m)), (
        "apply_pooling('eos', ...) must dispatch to the same result as calling pool_eos directly"
    )


@pytest.mark.parametrize("pooling", ["mean", "max"])
def test_byt5_pool_shape(pooling):
    out = apply_pooling(pooling, _hidden(), _mask())
    assert out.shape == (B, H), f"{pooling} pooling must return one pooled vector per batch item"


def test_byt5_pool_mean_differs_from_eos():
    """EOS (last token) and mean (average) should generally produce different outputs."""
    h, m = _hidden(), _mask(n_real=8)
    eos = apply_pooling("eos", h, m)
    mean = apply_pooling("mean", h, m)
    assert not torch.allclose(eos, mean), "eos and mean pooling must produce distinct outputs when they diverge"


# ── critical edge cases ───────────────────────────────────────────────────────


def test_pool_eos_all_zero_mask_uses_last_position():
    """
    All-zero attention_mask gives lengths = -1, which PyTorch interprets as
    the LAST position.  This is silent wrong-value behaviour, not a crash,
    document it so a future clamp fix has a failing test to drive it.
    """
    violations: list[str] = []
    hidden = torch.zeros(1, 4, 2)
    hidden[0, -1] = torch.tensor([7.0, 8.0])  # position 3 (the "last")
    mask = torch.zeros(1, 4, dtype=torch.long)  # all padding
    out = pool_eos(hidden, mask)
    # Silently returns position -1 (== position 3) rather than raising.
    with checked(violations, "pool_eos_not_crash_or_change_output"):
        if not (out.shape == (1, 2)):
            violations.append("pool_eos_not_crash_or_change_output: pool_eos must not crash or change output shape on an all-padding mask")
    with checked(violations, "pool_eos_with_all_zero_mask_uses"):
        if not (torch.allclose(out, torch.tensor([[7.0, 8.0]]))):
            violations.append("pool_eos_with_all_zero_mask_uses: pool_eos with all-zero mask uses position -1 (last); "
                "add clamp(min=0) to make all-pad return position 0 instead.")

    if violations:
        raise AssertionError(
            f"Validation def pool_eos_all_zero_mask_uses_last_position failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_pool_mean_all_zero_mask_no_nan():
    """Mean pooling must not produce NaN when every token is padding."""
    hidden = torch.randn(2, 8, H)
    mask = torch.zeros(2, 8, dtype=torch.long)
    out = apply_pooling("mean", hidden, mask)
    assert not torch.isnan(out).any(), "mean pool produced NaN on all-zero mask"


# ── aggregate_hidden_layers / pooled_hidden_size ────────────────────────────
# The layer-aggregation axis (after Zangari et al., 2023) - which hidden layer(s) feed the pool_* functions above,
# orthogonal to pooling basis (cls/mean/max/eos).


def _layered_hidden(n_layers_plus_embeddings: int = 5, b=2, t=3, h=4) -> tuple:
    """A hidden_states tuple where layer i is filled entirely with value i,
    lets tests check exactly which layers got selected/combined, not just shapes."""
    return tuple(torch.full((b, t, h), float(i)) for i in range(n_layers_plus_embeddings))


def test_aggregate_hidden_layers_last_returns_final_layer_unchanged():
    hidden_states = _layered_hidden()
    out = aggregate_hidden_layers(hidden_states, "last", n_layers=1)
    assert torch.equal(out, hidden_states[-1]), "layer_aggregation='last' must return the final layer as-is"


@pytest.mark.parametrize(
    "aggregation, expected_shape, message",
    [
        ("avg_h", (2, 3, 4), "avg_h must not change the per-layer shape"),
        ("concat_h", (2, 3, 12), "concat_h must concatenate n_layers layers on the feature dim (H*n_layers)"),
    ],
)
def test_aggregate_hidden_layers_shape(aggregation, expected_shape, message):
    hidden_states = _layered_hidden(b=2, t=3, h=4)
    out = aggregate_hidden_layers(hidden_states, aggregation, n_layers=3)
    assert out.shape == expected_shape, message


def test_aggregate_hidden_layers_avg_h_averages_last_n_layers():
    """hidden_states here are filled with their own layer index (see
    _layered_hidden), so avg_h over the last 3 of 5 layers (indices 2,3,4)
    must equal their numeric mean, 3.0 -- not the first 3 or all 5."""
    hidden_states = _layered_hidden(n_layers_plus_embeddings=5)
    out = aggregate_hidden_layers(hidden_states, "avg_h", n_layers=3)
    assert torch.allclose(out, torch.full_like(out, 3.0)), (
        "avg_h must average exactly the LAST n_layers layers, not the first n or all of them"
    )


def test_aggregate_hidden_layers_concat_h_orders_oldest_to_newest():
    """Concatenation order must be the layers' original (increasing-index)
    order, not reversed -- callers computing hidden_size = H*n_layers assume a
    stable, predictable layout."""
    violations: list[str] = []
    hidden_states = _layered_hidden(n_layers_plus_embeddings=5)
    out = aggregate_hidden_layers(hidden_states, "concat_h", n_layers=3)
    h = hidden_states[0].shape[-1]
    with checked(violations, "first_concatenated_chunk_layer_index_2"):
        if not (torch.allclose(out[..., 0:h], hidden_states[2])):
            violations.append("first_concatenated_chunk_layer_index_2: first concatenated chunk must be layer index 2 (the oldest of the last 3)")
    with checked(violations, "second_concatenated_chunk_layer_index_3"):
        if not (torch.allclose(out[..., h : 2 * h], hidden_states[3])):
            violations.append("second_concatenated_chunk_layer_index_3: second concatenated chunk must be layer index 3")
    with checked(violations, "third_concatenated_chunk_final_layer"):
        if not (torch.allclose(out[..., 2 * h : 3 * h], hidden_states[4])):
            violations.append("third_concatenated_chunk_final_layer: third concatenated chunk must be the final layer")

    if violations:
        raise AssertionError(
            f"Validation def aggregate_hidden_layers_concat_h_orders_oldest_to_newest failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_aggregate_hidden_layers_n_layers_exceeds_available_raises():
    """n_layers larger than the backbone's actual depth must raise -- Python's
    [-n_layers:] slicing degrades silently otherwise, which would corrupt the
    caller's pre-computed hidden_size*n_layers assumption into a confusing
    shape mismatch far from this function."""
    hidden_states = _layered_hidden(n_layers_plus_embeddings=3)
    with pytest.raises(ValueError, match="n_layers"):
        aggregate_hidden_layers(hidden_states, "concat_h", n_layers=5)


def test_aggregate_hidden_layers_unknown_strategy_raises():
    hidden_states = _layered_hidden()
    with pytest.raises(ValueError, match="layer_aggregation"):
        aggregate_hidden_layers(hidden_states, "bogus", n_layers=2)


def test_aggregate_hidden_layers_n_layers_one_concat_h_degenerates_to_single_layer():
    hidden_states = _layered_hidden(n_layers_plus_embeddings=4)
    out = aggregate_hidden_layers(hidden_states, "concat_h", n_layers=1)
    assert torch.equal(out, hidden_states[-1]), "concat_h with n_layers=1 must reduce to the final layer alone"


def test_pooled_hidden_size_last_unchanged():
    assert pooled_hidden_size(768, "last", n_layers=1) == 768, "'last' must never change hidden_size"


def test_pooled_hidden_size_avg_h_unchanged():
    assert pooled_hidden_size(768, "avg_h", n_layers=3) == 768, "'avg_h' averages layers, so hidden_size stays the base size"


def test_pooled_hidden_size_concat_h_multiplies_by_n_layers():
    assert pooled_hidden_size(768, "concat_h", n_layers=3) == 768 * 3, (
        "'concat_h' concatenates n_layers layers, so hidden_size must scale by n_layers"
    )


# ── end-to-end through a real ByT5Classifier ────────────────────────────────
# tests/src/model/conftest.py's patch_hf_backbone exposes 4 encoder layers by
# default, real enough (a real nn.Module, only HF weight loading mocked) to
# exercise concat_h/avg_h through ByT5Classifier.encode() itself.

_BYT5_HIDDEN = 8


def _byt5_model(**cfg_kwargs) -> ByT5Classifier:
    cfg_kwargs.setdefault("unfreeze_encoder_layers", None)
    cfg_kwargs.setdefault("model_name", "byt5")
    with patch_hf_backbone(_BYT5_HIDDEN):
        cfg = TransformerEncoderConfig(corpus="multi_lang", **cfg_kwargs)
        return ByT5Classifier(cfg)


def test_byt5_encode_concat_h_scales_pooled_hidden_size():
    model = _byt5_model(layer_aggregation="concat_h", n_layers=3)
    ids = torch.zeros(2, T, dtype=torch.long)
    mask = torch.ones(2, T, dtype=torch.long)
    pooled = model.encode(ids, mask)
    assert pooled.shape == (2, _BYT5_HIDDEN * 3), (
        "concat_h with n_layers=3 must concatenate 3 layers, tripling the pooled hidden size"
    )


def test_byt5_encode_avg_h_keeps_pooled_hidden_size():
    model = _byt5_model(layer_aggregation="avg_h", n_layers=2)
    ids = torch.zeros(2, T, dtype=torch.long)
    mask = torch.ones(2, T, dtype=torch.long)
    pooled = model.encode(ids, mask)
    assert pooled.shape == (2, _BYT5_HIDDEN), "avg_h averages layers, so pooled hidden size must stay unchanged"


def test_byt5_n_layers_exceeding_backbone_depth_raises_at_construction():
    with pytest.raises(ValueError, match="n_layers"):
        _byt5_model(layer_aggregation="concat_h", n_layers=10)
