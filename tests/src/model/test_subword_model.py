"""
Tests for src/model/subword_model.py's SubwordEncoder.encode() (the convenience
no-grad pooled-embedding path, not exercised by train_epoch/evaluate, which
only ever call forward()) and EnsembleSubwordEncoder (the frozen-specialist
"ML-BERT"/UH combiner wrapper).

SubwordEncoder.__init__/forward() are already covered end-to-end (real
instances, real losses/metrics) by test_training_loop_family_adapter.py
and test_training_loop_helpers.py, not duplicated here,
per testing principle #1 (prefer production classes; don't re-test what's
already covered elsewhere).

Uses REAL SubwordEncoder/EnsembleSubwordEncoder instances against the tiny
fake HF backbone (tests/src/model/conftest.py's patch_hf_backbone), only HF
weight/config loading is mocked, the true I/O boundary.
"""

import pytest
import torch

from src.model.subword_model import EnsembleSubwordEncoder, SubwordEncoder
from src.schema.training import EnsembleHeadConfig, TransformerEncoderConfig
from tests.conftest import checked
from tests.src.model.conftest import patch_hf_backbone

_HIDDEN = 8


def _subword_model(corpus: str = "multi_lang", **cfg_kwargs) -> SubwordEncoder:
    cfg_kwargs.setdefault("unfreeze_encoder_layers", None)
    with patch_hf_backbone(_HIDDEN):
        cfg = TransformerEncoderConfig(corpus=corpus, **cfg_kwargs)
        return SubwordEncoder(cfg)


def _batch(b: int = 4, seq_len: int = 5):
    input_ids = torch.randint(1, 100, (b, seq_len))
    attention_mask = torch.ones(b, seq_len, dtype=torch.long)
    return input_ids, attention_mask


# ── SubwordEncoder.encode() ─────────────────────────────────────────────────


def test_encode_returns_pooled_embedding_without_grad():
    violations: list[str] = []
    model = _subword_model()
    input_ids, attention_mask = _batch()
    pooled = model.encode(input_ids, attention_mask)
    with checked(violations, "encode_return_one_pooled_embedding"):
        if not (pooled.shape == (4, _HIDDEN)):
            violations.append("encode_return_one_pooled_embedding: encode() must return one pooled embedding vector per batch item")
    with checked(violations, "encode_no_grad_convenience_path_output"):
        if not (pooled.requires_grad is False):
            violations.append("encode_no_grad_convenience_path_output: encode() is a no-grad convenience path; its output must not require grad")

    if violations:
        raise AssertionError(
            f"Validation def encode_returns_pooled_embedding_without_grad failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_encode_pooling_strategy_changes_output():
    """cls vs mean pooling over a non-uniform sequence must diverge: a
    regression guard that encode() actually threads self.pooling through to
    model_helpers.encode_pooled rather than hardcoding one strategy."""
    violations: list[str] = []
    input_ids, attention_mask = _batch(b=2, seq_len=6)
    cls_model = _subword_model(pooling="cls")
    mean_model = _subword_model(pooling="mean")
    cls_out = cls_model.encode(input_ids, attention_mask)
    mean_out = mean_model.encode(input_ids, attention_mask)
    with checked(violations, "both_pooling_strategies_produce_equally"):
        if not (cls_out.shape == mean_out.shape == (2, _HIDDEN)):
            violations.append("both_pooling_strategies_produce_equally: both pooling strategies must produce equally shaped pooled embeddings")
    with checked(violations, "cls_mean_pooling_produce_different"):
        if not (not torch.allclose(cls_out, mean_out)):
            violations.append("cls_mean_pooling_produce_different: cls and mean pooling must produce different embeddings over a non-uniform sequence")

    if violations:
        raise AssertionError(
            f"Validation def encode_pooling_strategy_changes_output failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_encode_all_masked_tokens_stays_finite():
    """Adversarial: an attention_mask of all zeros (a fully-padded row) must
    not produce NaN/Inf through masked mean/max pooling."""
    model = _subword_model(pooling="mean")
    input_ids = torch.randint(1, 100, (3, 5))
    attention_mask = torch.zeros(3, 5, dtype=torch.long)
    pooled = model.encode(input_ids, attention_mask)
    assert torch.isfinite(pooled).all(), "an all-padding attention_mask must not produce NaN/Inf via masked pooling"


def test_encode_matches_forward_pooled_representation():
    """encode() must feed the same pooled vector the heads see in forward(),
    checked indirectly via the priority head's linear applied to encode()'s
    output matching forward()'s priority logits (both start from the same
    pooled representation, no dropout active in eval mode)."""
    model = _subword_model()
    model.eval()
    input_ids, attention_mask = _batch()
    pooled = model.encode(input_ids, attention_mask)
    out = model(input_ids, attention_mask)
    priority_linear = model.heads["flat"].heads["head_priority"].linear
    assert torch.allclose(priority_linear(pooled), out.logits["priority"], atol=1e-5), (
        "encode()'s pooled vector must be the same representation forward()'s heads consume"
    )


# ── layer_aggregation axis ──────────────────────────────────────────────────
# tests/src/model/conftest.py's _FakeHFBackbone exposes 4 encoder layers by default
# (patch_hf_backbone's num_layers param), each offset by its own index, so
# concat_h/avg_h can be exercised end-to-end through a real SubwordEncoder.


def test_encode_concat_h_scales_pooled_hidden_size():
    model = _subword_model(layer_aggregation="concat_h", n_layers=3)
    input_ids, attention_mask = _batch()
    pooled = model.encode(input_ids, attention_mask)
    assert pooled.shape == (4, _HIDDEN * 3), (
        "concat_h with n_layers=3 must concatenate 3 layers, tripling the pooled hidden size"
    )


def test_encode_avg_h_keeps_pooled_hidden_size():
    model = _subword_model(layer_aggregation="avg_h", n_layers=2)
    input_ids, attention_mask = _batch()
    pooled = model.encode(input_ids, attention_mask)
    assert pooled.shape == (4, _HIDDEN), "avg_h averages layers, so pooled hidden size must stay unchanged"


def test_concat_h_head_input_dim_matches_scaled_hidden_size():
    """The priority head's linear layer must be built at the *scaled* hidden
    size, not the backbone's raw hidden_size, or forward() would shape-mismatch."""
    model = _subword_model(layer_aggregation="concat_h", n_layers=3)
    priority_linear = model.heads["flat"].heads["head_priority"].linear
    assert priority_linear.in_features == _HIDDEN * 3, (
        "the flat head's input dim must be built from the concat_h-scaled hidden size"
    )


def test_n_layers_exceeding_backbone_depth_raises_at_construction():
    """The fake backbone exposes 4 encoder layers (patch_hf_backbone's default)
    -- requesting more must fail fast at model construction, not deep inside a
    forward() call with a confusing shape-mismatch error."""
    with pytest.raises(ValueError, match="n_layers"):
        _subword_model(layer_aggregation="concat_h", n_layers=10)


# ── EnsembleSubwordEncoder ───────────────────────────────────────────────────


def _ensemble_cfg(corpus: str = "multi_lang", **overrides) -> EnsembleHeadConfig:
    return EnsembleHeadConfig(corpus=corpus, **overrides)


def _specialists(corpus: str = "multi_lang", hidden_size: int = _HIDDEN):
    cfg = _ensemble_cfg(corpus)
    with patch_hf_backbone(hidden_size):
        return {
            head: SubwordEncoder(TransformerEncoderConfig(corpus=corpus, unfreeze_encoder_layers=None))
            for head in cfg.heads
        }


def test_ensemble_forward_returns_logits_for_every_head():
    corpus = "multi_lang"
    cfg = _ensemble_cfg(corpus)
    specialists = _specialists(corpus)
    model = EnsembleSubwordEncoder(specialists, cfg)
    input_ids, attention_mask = _batch()
    out = model(input_ids, attention_mask)
    violations: list[str] = []
    with checked(violations, "every_head_present"):
        if set(out.keys()) != set(cfg.heads):
            violations.append(
                f"every_head_present: ensemble output must expose logits for every configured head, got {sorted(out)}"
            )
    for head in cfg.heads:
        with checked(violations, head):
            if out[head].shape != (4, cfg.head_sizes[head]):
                violations.append(
                    f"{head}: logits must match its configured head size {(4, cfg.head_sizes[head])}, "
                    f"got {tuple(out[head].shape)}"
                )
            if not torch.isfinite(out[head]).all():
                violations.append(f"{head}: logits must be finite")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleSubwordEncoder.forward failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_specialists_are_frozen_and_pinned_to_eval():
    corpus = "linux_bugs"
    cfg = _ensemble_cfg(corpus)
    specialists = _specialists(corpus)
    model = EnsembleSubwordEncoder(specialists, cfg)
    violations: list[str] = []
    for head in cfg.heads:
        with checked(violations, f"frozen_eval/{head}"):
            spec = model.specialist(head)
            if any(p.requires_grad for p in spec.parameters()):
                violations.append(f"frozen_eval/{head}: the specialist must be frozen")
            if spec.training is not False:
                violations.append(f"frozen_eval/{head}: the specialist must be pinned to eval mode")
    model.train()  # combiner enters train mode
    with checked(violations, "train_put_combiner_head_into_training"):
        if model.head.training is not True:
            violations.append("train_put_combiner_head_into_training: train() must put the combiner head into training mode")
    for head in cfg.heads:
        with checked(violations, f"stays_eval_after_train/{head}"):
            if model.specialist(head).training is not False:
                violations.append(f"stays_eval_after_train/{head}: train() must not un-freeze specialists")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleSubwordEncoder freezing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_only_combiner_head_receives_gradient():
    corpus = "multi_lang"
    cfg = _ensemble_cfg(corpus)
    specialists = _specialists(corpus)
    model = EnsembleSubwordEncoder(specialists, cfg)
    model.train()
    input_ids, attention_mask = _batch()
    out = model(input_ids, attention_mask)
    loss = sum(logits.sum() for logits in out.values())
    loss.backward()
    violations: list[str] = []
    for head in cfg.heads:
        with checked(violations, f"specialist_ungraded/{head}"):
            graded = [name for name, p in model.specialist(head).named_parameters() if p.grad is not None]
            if graded:
                violations.append(
                    f"specialist_ungraded/{head}: a frozen specialist must receive no gradient, "
                    f"got grads on {graded[:3]!r}"
                )
    with checked(violations, "combiner_head_receive_gradients_from"):
        if not any(p.grad is not None for p in model.head.parameters()):
            violations.append("combiner_head_receive_gradients_from: the combiner head must receive gradients from the backward pass")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleSubwordEncoder backward failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_mismatched_specialist_hidden_size_builds_projection():
    """Hidden-size relaxation (mixed-family ensembles, after Zangari et al., 2023):
    a specialist with a different hidden_size than its peers must get its own
    projection to a shared common_dim, not raise -- this is what makes a literal
    cross-architecture ensemble (e.g. mBERT + ByT5 specialists) possible."""
    violations: list[str] = []
    corpus = "multi_lang"
    cfg = _ensemble_cfg(corpus)
    specialists = _specialists(corpus, hidden_size=_HIDDEN)
    mismatched_head = cfg.heads[0]
    with patch_hf_backbone(_HIDDEN * 2):
        specialists[mismatched_head] = SubwordEncoder(
            TransformerEncoderConfig(corpus=corpus, unfreeze_encoder_layers=None)
        )
    model = EnsembleSubwordEncoder(specialists, cfg)
    with checked(violations, "common_dim_default_largest_specialist"):
        if not (model.common_dim == _HIDDEN * 2):
            violations.append("common_dim_default_largest_specialist: common_dim must default to the largest specialist's hidden_size")
    # mismatched_head was bumped UP to _HIDDEN*2 -- the new largest -- so it
    # defines common_dim itself and needs no projection; the other, still-at-
    # _HIDDEN heads are the ones that now need projecting up to common_dim.
    with checked(violations, "specialist_that_common_dim_not_get"):
        if not (f"head__{mismatched_head}" not in model.projections):
            violations.append("specialist_that_common_dim_not_get: the specialist that IS common_dim must not get a redundant projection layer")
    other_head = cfg.heads[1]
    with checked(violations, "specialist_smaller_than_common_dim_get"):
        if not (f"head__{other_head}" in model.projections):
            violations.append("specialist_smaller_than_common_dim_get: a specialist smaller than common_dim must get its own projection layer")
    input_ids, attention_mask = _batch()
    out = model(input_ids, attention_mask)
    with checked(violations, "mismatched_hidden_size_specialists_still"):
        if not (set(out.keys()) == set(cfg.heads)):
            violations.append("mismatched_hidden_size_specialists_still: mismatched-hidden-size specialists must still produce output for every head")
    for head in cfg.heads:
        with checked(violations, head):
            if not torch.isfinite(out[head]).all():
                violations.append(f"{head}: logits must be finite after projection")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleSubwordEncoder.forward (mismatched sizes) failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


def test_ensemble_hierarchical_cascade_child_reads_parent_signal():
    """linux_bugs' l2 is a cascade child of l1 (cfg.cascade). In "soft" mode,
    perturbing the l1 combiner net must change l2's output (l2's input is
    cat([fused, softmax(l1_logits)])); in "independent" mode it must not (l2
    reads the fused vector only, per EnsembleHeadConfig's cascade_mode docs)."""
    corpus = "linux_bugs"
    input_ids, attention_mask = _batch()

    violations: list[str] = []
    for cascade_mode, expect_change in [("soft", True), ("independent", False)]:
        with checked(violations, cascade_mode):
            specialists = _specialists(corpus)
            cfg = _ensemble_cfg(corpus, cascade_mode=cascade_mode)
            model = EnsembleSubwordEncoder(specialists, cfg)
            model.eval()
            before = model(input_ids, attention_mask)["l2"].clone()
            with torch.no_grad():
                model.head.net("l1").weight.mul_(5.0)
            after = model(input_ids, attention_mask)["l2"]
            if torch.allclose(before, after) == expect_change:
                violations.append(
                    f"{cascade_mode}: l2 output change from perturbing l1 must be "
                    f"{'observed' if expect_change else 'absent'}"
                )

    if violations:
        raise AssertionError(
            f"Validation def EnsembleSubwordEncoder cascade failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
