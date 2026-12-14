"""
Tests for src/model/byt5_model.py

Pooling-strategy tests (pool_eos / byt5_pool) live in
test_byt5_model_pooling.py: pooling is a self-contained concern that needs
no HF mocking, unlike everything below.

Covers:
  - ByT5EncoderConfig: validation, is_hierarchical, l2_in_dim
  - ClassificationHead: output shape, parameter count
  - loss (shared multilabel_loss): finite total, ABSENT_LABEL ignored, missing
                         task skipped, l2_weight multiplier applied (ByT5HeadLoss
                         removed: ByT5Classifier now shares subword's loss
                         formula, following the upstream HF precedent)
  - ByT5Classifier: mocked HF; forward output keys (multi_lang / linux_bugs),
                         cascade_mode paths, encode shape, no-grad encode,
                         attention_mask auto-constructed from input_ids
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from src.config.etl import ABSENT_LABEL
from src.config.model import PINNED_ONLY_SEQUENCE_LENGTHS, SEQUENCE_LENGTHS
from src.model.byt5_model import (
    ByT5Classifier,
    EnsembleByT5Classifier,
)
from src.model.model_helpers import ClassificationHead, multilabel_loss
from src.schema.training import EnsembleHeadConfig, TransformerEncoderConfig
from tests.conftest import checked

# ── constants ─────────────────────────────────────────────────────────────────

B, T, H = 4, 16, 32  # batch, seq_len, hidden_size


# ── ByT5EncoderConfig ─────────────────────────────────────────────────────────


def _cfg_multi(**kw) -> TransformerEncoderConfig:
    kw.setdefault("model_name", "byt5")
    return TransformerEncoderConfig(corpus="multi_lang", **kw)


def _cfg_linux(**kw) -> TransformerEncoderConfig:
    kw.setdefault("model_name", "byt5")
    return TransformerEncoderConfig(corpus="linux_bugs", **kw)


def test_config_invalid_corpus_raises():
    with pytest.raises(ValueError, match="Invalid corpus"):
        TransformerEncoderConfig(corpus="nonexistent")


def test_config_valid_multi_lang():
    violations: list[str] = []
    cfg = _cfg_multi()
    with checked(violations, "config_retain_corpus_name_was"):
        if not (cfg.corpus == "multi_lang"):
            violations.append("config_retain_corpus_name_was: config must retain the corpus name it was constructed with")
    with checked(violations, "multi_lang_config_expose_positive_queue"):
        if not (cfg.num_classes["queue"] > 0):
            violations.append("multi_lang_config_expose_positive_queue: multi_lang config must expose a positive queue class count")
    with checked(violations, "multi_lang_config_expose_positive"):
        if not (cfg.num_classes["priority"] > 0):
            violations.append("multi_lang_config_expose_positive: multi_lang config must expose a positive priority class count")

    if violations:
        raise AssertionError(
            f"Validation def config_valid_multi_lang failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_config_valid_linux_bugs():
    violations: list[str] = []
    cfg = _cfg_linux()
    with checked(violations, "linux_bugs_config_expose_positive_l1"):
        if not (cfg.num_classes["l1"] > 0):
            violations.append("linux_bugs_config_expose_positive_l1: linux_bugs config must expose a positive l1 class count")
    with checked(violations, "linux_bugs_config_expose_positive_l2"):
        if not (cfg.num_classes["l2"] > 0):
            violations.append("linux_bugs_config_expose_positive_l2: linux_bugs config must expose a positive l2 class count")

    if violations:
        raise AssertionError(
            f"Validation def config_valid_linux_bugs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_config_pinned_only_sequence_length():
    violations: list[str] = []
    pinned = PINNED_ONLY_SEQUENCE_LENGTHS["byt5"][0]
    with checked(violations, "byt5_accepts_pinned_only_length"):
        cfg = _cfg_multi(max_seq_length=pinned)
        if cfg.max_seq_length != pinned:
            violations.append(
                f"byt5_accepts_pinned_only_length: max_seq_length={pinned} must be kept, "
                f"got {cfg.max_seq_length}"
            )
    with checked(violations, "pinned_only_length_outside_search_space"):
        if pinned in SEQUENCE_LENGTHS["byt5"]:
            violations.append(
                f"pinned_only_length_outside_search_space: {pinned} must not enter the searched "
                f"SEQUENCE_LENGTHS['byt5'] {SEQUENCE_LENGTHS['byt5']}"
            )
    with checked(violations, "subword_rejects_byt5_only_length"):
        try:
            _cfg_multi(model_name="mbert", pooling="mean", max_seq_length=pinned)
            violations.append(
                f"subword_rejects_byt5_only_length: mbert must reject max_seq_length={pinned}"
            )
        except ValueError as exc:
            if "max_seq_length" not in str(exc):
                violations.append(
                    f"subword_rejects_byt5_only_length: expected a max_seq_length error, got {exc}"
                )

    if violations:
        raise AssertionError(
            f"Validation def config_pinned_only_sequence_length failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_config_is_hierarchical_flag_per_corpus():
    violations: list[str] = []
    with checked(violations, "linux_bugs_hierarchical_corpus_report"):
        if not (_cfg_linux().is_hierarchical is True):
            violations.append("linux_bugs_hierarchical_corpus_report: linux_bugs is a hierarchical corpus and must report is_hierarchical=True")
    with checked(violations, "multi_lang_flat_corpus_report"):
        if not (_cfg_multi().is_hierarchical is False):
            violations.append("multi_lang_flat_corpus_report: multi_lang is a flat corpus and must report is_hierarchical=False")

    if violations:
        raise AssertionError(
            f"Validation def config_is_hierarchical_flag_per_corpus failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# l2_in_dim tests removed - the property itself was dead code (never used in
# production; ByT5Classifier's hierarchical branch computes each level's input
# dimension via the shared model_helpers.HierarchicalHead, which reads
# cfg.num_classes directly) and was removed when the ByT5 head switched to
# the upstream classification-head precedent.


# ── ClassificationHead ────────────────────────────────────────────────────────


def test_classification_head_output_shape():
    head = ClassificationHead(hidden_size=H, num_classes=10)
    x = torch.randn(B, H)
    out = head(x)
    assert out.shape == (B, 10), "ClassificationHead output must have shape (batch, num_classes)"


def test_classification_head_has_dropout():
    head = ClassificationHead(hidden_size=H, num_classes=5, dropout=0.2)
    assert isinstance(head.dropout, nn.Dropout), "ClassificationHead must apply dropout regularization"


def test_classification_head_deterministic_at_eval():
    head = ClassificationHead(hidden_size=H, num_classes=5, dropout=0.5)
    head.eval()
    x = torch.randn(B, H)
    with torch.no_grad():
        o1 = head(x)
        o2 = head(x)
    assert torch.allclose(o1, o2), "ClassificationHead in eval mode must be deterministic across repeated calls"


# ── loss (shared multilabel_loss) ────────────────────────────────────────────
# ByT5HeadLoss removed 2026-07-24 - ByT5Classifier now calls the same
# src.model.model_helpers.multilabel_loss subword uses, for full loss-formula
# parity (inverse-frequency class weighting, no label smoothing), as part of the HF-convention / loss-unification refactor.


def _queue_logits_labels(b=B):

    cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
    logits = {
        "priority": torch.randn(b, cfg.num_classes["priority"]),
        "type": torch.randn(b, cfg.num_classes["type"]),
        "queue": torch.randn(b, cfg.num_classes["queue"]),
    }
    labels = {k: torch.zeros(b, dtype=torch.long) for k in logits}
    return logits, labels


def test_byt5_loss_finite_queue_path():
    violations: list[str] = []
    logits, labels = _queue_logits_labels()
    total, per_task = multilabel_loss(logits, labels)
    with checked(violations, "multilabel_loss_return_finite_total_loss"):
        if not (torch.isfinite(total)):
            violations.append("multilabel_loss_return_finite_total_loss: multilabel_loss must return a finite total loss")
    with checked(violations, "multilabel_loss_report_per_task_loss"):
        if not ("priority" in per_task):
            violations.append("multilabel_loss_report_per_task_loss: multilabel_loss must report a per-task loss entry for every head with valid labels")

    if violations:
        raise AssertionError(
            f"Validation def byt5_loss_finite_queue_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_loss_absent_label_ignored():
    """Rows labelled ABSENT_LABEL must not contribute to loss."""
    logits, labels = _queue_logits_labels(b=4)
    labels_absent = {k: torch.full((4,), ABSENT_LABEL, dtype=torch.long) for k in logits}
    total_full, _ = multilabel_loss(logits, labels)
    total_absent, _ = multilabel_loss(logits, labels_absent)
    # All-absent → loss should be 0 (nan_to_num clamps nan→0)
    assert torch.allclose(total_absent, torch.tensor(0.0)), (
        "an all-ABSENT_LABEL batch must contribute zero loss, not NaN"
    )


def test_byt5_loss_missing_task_skipped():
    """A label present in the labels dict but absent from logits must be silently skipped."""
    violations: list[str] = []
    cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
    logits = {"priority": torch.randn(B, cfg.num_classes["priority"])}
    labels = {
        "priority": torch.zeros(B, dtype=torch.long),
        "queue": torch.zeros(B, dtype=torch.long),
    }
    total, per_task = multilabel_loss(logits, labels)
    with checked(violations, "multilabel_loss_remain_finite_when"):
        if not (torch.isfinite(total)):
            violations.append("multilabel_loss_remain_finite_when: multilabel_loss must remain finite when a labeled task has no matching logits")
    with checked(violations, "label_with_no_matching_logits_entry"):
        if not ("queue" not in per_task):
            violations.append("label_with_no_matching_logits_entry: a label with no matching logits entry must be silently skipped, not reported")

    if violations:
        raise AssertionError(
            f"Validation def byt5_loss_missing_task_skipped failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_loss_l2_weight_scales_l2():
    """child_weight > 1 must produce a larger total loss than child_weight=1
    (child_weight is the generalized, per-level successor to the old
    single l2_weight scalar: len(levels)-1 == 1 for this 2-level corpus,
    so a plain float still broadcasts correctly)."""
    cfg = TransformerEncoderConfig(corpus="linux_bugs", model_name="byt5")
    torch.manual_seed(0)
    logits = {
        "priority": torch.randn(B, cfg.num_classes["priority"]),
        "l1": torch.randn(B, cfg.num_classes["l1"]),
        "l2": torch.randn(B, cfg.num_classes["l2"]),
    }
    labels = {k: torch.zeros(B, dtype=torch.long) for k in logits}
    total_1, _ = multilabel_loss(logits, labels, levels=cfg.levels, child_weight=1.0)
    total_big, _ = multilabel_loss(logits, labels, levels=cfg.levels, child_weight=5.0)
    assert total_big.item() > total_1.item(), (
        "a larger child_weight must increase the total loss relative to child_weight=1"
    )


def test_byt5_loss_class_weighting_matches_subword_formula():
    """ByT5's loss now uses the same inverse-frequency class weighting as
    subword's class_weighted_loss: full parity, no label smoothing axis
    remains (label_smoothing was removed along with ByT5HeadLoss)."""
    logits, labels = _queue_logits_labels()
    cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
    n_queue = cfg.num_classes["queue"]
    # Weighting only changes the *mean* CE loss when targets span more than
    # one class (with a single shared class, the per-sample weight cancels
    # between numerator and denominator of the weighted mean) - alternate 0/1
    # so class_counts' skew actually shows up.
    labels["queue"] = torch.arange(B) % 2
    class_counts = {"queue": torch.tensor([100] + [1] * (n_queue - 1))}
    total_unweighted, _ = multilabel_loss(logits, labels)
    total_weighted, _ = multilabel_loss(logits, labels, class_counts=class_counts)
    # Weighting changes the loss value for a head with real class_counts - a
    # regression check that class_counts still has an effect end to end.
    assert not torch.allclose(total_unweighted, total_weighted), (
        "class_counts-based inverse-frequency weighting must change the loss when classes are imbalanced"
    )


# ── ByT5Classifier - mocked HF loading ───────────────────────────────────────


def _mock_t5_encoder(b=B, t=T, h=H):
    """Return mock T5EncoderModel whose forward returns last_hidden_state."""
    mock = MagicMock()
    mock.return_value.last_hidden_state = torch.randn(b, t, h)
    mock.parameters.return_value = iter([])
    mock.encoder.block = [MagicMock()] * 6
    mock.encoder.final_layer_norm.parameters.return_value = iter([])
    return mock


def _mock_hf_cfg(h=H):
    cfg = MagicMock()
    cfg.d_model = h
    cfg.pad_token_id = 0
    cfg.num_layers = 6  # matches _mock_t5_encoder's 6-block mock.encoder.block
    return cfg


@pytest.fixture()
def mock_hf():
    """Patch HF loaders so ByT5Classifier.__init__ runs without model weights."""
    mock_encoder = _mock_t5_encoder()
    with (
        patch("src.model.model_helpers.ensure_local_model", return_value="/fake"),
        patch("src.model.model_helpers.AutoConfig.from_pretrained", return_value=_mock_hf_cfg()),
        patch("src.model.byt5_model.T5EncoderModel.from_pretrained", return_value=mock_encoder),
    ):
        yield mock_encoder


def test_byt5_classifier_multi_lang_output_keys(mock_hf):
    violations: list[str] = []
    cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
    model = ByT5Classifier(cfg)
    ids = torch.zeros(B, T, dtype=torch.long)
    mask = torch.ones(B, T, dtype=torch.long)
    out = model(ids, mask)["logits"]
    with checked(violations, "multi_lang_forward_output_include"):
        if not ("priority" in out):
            violations.append("multi_lang_forward_output_include: multi_lang forward output must include a priority logits entry")
    with checked(violations, "multi_lang_forward_output_include_queue"):
        if not ("queue" in out):
            violations.append("multi_lang_forward_output_include_queue: multi_lang forward output must include a queue logits entry")

    if violations:
        raise AssertionError(
            f"Validation def byt5_classifier_multi_lang_output_keys failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_classifier_multi_lang_no_l1_l2_keys(mock_hf):
    cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
    model = ByT5Classifier(cfg)
    out = model(torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.long))["logits"]
    assert "l1" not in out and "l2" not in out, (
        "a flat multi_lang model must not produce hierarchical l1/l2 logits"
    )


def test_byt5_classifier_linux_bugs_output_keys(mock_hf):
    violations: list[str] = []
    cfg = TransformerEncoderConfig(corpus="linux_bugs", model_name="byt5")
    model = ByT5Classifier(cfg)
    out = model(torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.long))["logits"]
    with checked(violations, "linux_bugs_forward_output_include_both"):
        if not ("l1" in out and "l2" in out):
            violations.append("linux_bugs_forward_output_include_both: linux_bugs forward output must include both hierarchical logits")
    with checked(violations, "linux_bugs_not_flat_corpus_not_produce"):
        if not ("queue" not in out):
            violations.append("linux_bugs_not_flat_corpus_not_produce: linux_bugs is not a flat corpus and must not produce a queue logits entry")

    if violations:
        raise AssertionError(
            f"Validation def byt5_classifier_linux_bugs_output_keys failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize(
    "corpus, heads",
    [("multi_lang", ("priority", "queue")), ("linux_bugs", ("l1", "l2"))],
)
def test_byt5_classifier_output_shapes(mock_hf, corpus, heads):
    violations: list[str] = []
    cfg = TransformerEncoderConfig(corpus=corpus, model_name="byt5")
    model = ByT5Classifier(cfg)
    out = model(torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.long))["logits"]
    for head in heads:
        with checked(violations, f"{head}_logits_have_shape_batch_num_{head}"):
            if not (out[head].shape == (B, cfg.num_classes[head])):
                violations.append(f"{head}_logits_have_shape_batch_num_{head}: {head} logits must have shape (batch, num_{head}_classes)")

    if violations:
        raise AssertionError(
            f"Validation def byt5_classifier_output_shapes ({corpus}) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_classifier_auto_mask_from_input_ids(mock_hf):
    """Omitting attention_mask must auto-derive it from input_ids.ne(0)."""
    cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
    model = ByT5Classifier(cfg)
    ids = torch.zeros(B, T, dtype=torch.long)
    # Should not raise, and output keys should be present
    out = model(ids)["logits"]
    assert "priority" in out, "omitting attention_mask must still produce valid output via an auto-derived mask"


def test_byt5_classifier_independent_cascade(mock_hf):
    """cascade_mode=independent must produce l1 and l2 shapes without l1 signal."""
    violations: list[str] = []
    cfg = TransformerEncoderConfig(corpus="linux_bugs", model_name="byt5", cascade_mode="independent")
    model = ByT5Classifier(cfg)
    out = model(torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.long))["logits"]
    with checked(violations, "independent_cascade_mode_still_produce"):
        if not (out["l1"].shape == (B, cfg.num_classes["l1"])):
            violations.append("independent_cascade_mode_still_produce: independent cascade_mode must still produce correctly shaped l1 logits")
    with checked(violations, "independent_cascade_mode_still_produce_2"):
        if not (out["l2"].shape == (B, cfg.num_classes["l2"])):
            violations.append("independent_cascade_mode_still_produce_2: independent cascade_mode must still produce correctly shaped l2 logits")

    if violations:
        raise AssertionError(
            f"Validation def byt5_classifier_independent_cascade failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_classifier_hard_cascade_with_teacher(mock_hf):
    """cascade_mode=hard with parent_labels uses teacher-forcing one-hot signal.
    parent_labels is keyed per level (like SubwordEncoder's HierarchicalHead),
    {"l1": ...} since l1 is l2's parent in linux_bugs' cascade."""
    cfg = TransformerEncoderConfig(corpus="linux_bugs", model_name="byt5", cascade_mode="hard")
    model = ByT5Classifier(cfg)
    parent_labels = {"l1": torch.zeros(B, dtype=torch.long)}
    out = model(
        torch.zeros(B, T, dtype=torch.long),
        torch.ones(B, T, dtype=torch.long),
        parent_labels=parent_labels,
    )["logits"]
    assert out["l2"].shape == (B, cfg.num_classes["l2"]), (
        "hard cascade with teacher-forced parent_labels must still produce correctly shaped l2 logits"
    )


def test_byt5_classifier_soft_cascade_l2_shape(mock_hf):
    """cascade_mode=soft (detached softmax over the parent's logits, always
    concatenated raw -- see model_helpers.build_cascade_signal; there is no
    learned-bottleneck/emb_proj alternative) must still produce correct l2
    shape."""
    cfg = TransformerEncoderConfig(corpus="linux_bugs", model_name="byt5", cascade_mode="soft")
    model = ByT5Classifier(cfg)
    out = model(torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.long))["logits"]
    assert out["l2"].shape == (B, cfg.num_classes["l2"]), (
        "soft cascade must still produce correctly shaped l2 logits"
    )


def test_byt5_classifier_encode_shape(mock_hf):
    """encode() must return (B, H) pooled embedding."""
    cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
    model = ByT5Classifier(cfg)
    pooled = model.encode(torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.long))
    assert pooled.shape == (B, H), "encode() must return one pooled embedding vector per batch item"


def test_byt5_classifier_encode_no_grad(mock_hf):
    """encode() is decorated @no_grad: result must not require gradient."""
    cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
    model = ByT5Classifier(cfg)
    pooled = model.encode(torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.long))
    assert not pooled.requires_grad, "encode() is @no_grad-decorated; its output must never require gradient"


# ByT5Classifier has no runtime unfreeze_encoder() method - freezing is a
# construction-time-only concern (configure_encoder/model_helpers.unfreeze_layers,
# driven by cfg.unfreeze_encoder_layers), mirroring SubwordEncoder. See the
# "freeze direction (real parameters, not mocks)" block below for the actual
# freeze/unfreeze behavior coverage; a MagicMock encoder can't meaningfully
# exercise unfreeze_layers's real nn.ModuleList/embedding traversal (see
# _tiny_real_encoder), so that's tested with real nn.Module structure instead.


# ── freeze direction (real parameters, not mocks) ────────────────────────────
#
# Regression guards for the unfreeze_encoder_layers semantics: 0 = fully frozen
# (heads-only), N = last N blocks (+ final layer norm) trainable. Embeddings
# are always frozen - configure_encoder hardcodes freeze_embeddings=True on
# every call, regardless of N (model_helpers.configure_encoder).


def _tiny_real_encoder(h=H, n_blocks=4):
    """T5EncoderModel's real top-level embedding attribute is `.shared` (tied
    embedding, see model_helpers.unfreeze_layers's `.embeddings`-then-`.shared`
    fallback comment), not `.embed_tokens` (that name lives one level down, on
    the inner T5Stack): matters here since unfreeze_layers looks it up by
    that exact attribute name."""
    enc = torch.nn.Module()
    inner = torch.nn.Module()
    inner.block = torch.nn.ModuleList(torch.nn.Linear(h, h) for _ in range(n_blocks))
    inner.final_layer_norm = torch.nn.LayerNorm(h)
    enc.encoder = inner
    enc.shared = torch.nn.Embedding(16, h)
    return enc


def _real_encoder_patches(h=H):
    enc = _tiny_real_encoder(h)
    return enc, (
        patch("src.model.model_helpers.ensure_local_model", return_value="/fake"),
        patch("src.model.model_helpers.AutoConfig.from_pretrained", return_value=_mock_hf_cfg(h)),
        patch("src.model.byt5_model.T5EncoderModel.from_pretrained", return_value=enc),
    )


def test_byt5_default_config_freezes_every_encoder_param():
    enc, (p1, p2, p3) = _real_encoder_patches()
    with p1, p2, p3:
        ByT5Classifier(TransformerEncoderConfig(corpus="multi_lang", model_name="byt5", gradient_checkpointing=False))
    assert all(not p.requires_grad for p in enc.parameters()), (
        "the default config (unfreeze_encoder_layers=0) must freeze every encoder parameter"
    )


def test_byt5_unfreeze_last_n_trains_only_last_blocks():
    violations: list[str] = []
    enc, (p1, p2, p3) = _real_encoder_patches()
    with p1, p2, p3:
        ByT5Classifier(
            TransformerEncoderConfig(
                corpus="multi_lang",
                model_name="byt5",
                unfreeze_encoder_layers=2,
                gradient_checkpointing=False,
            )
        )
    blocks = list(enc.encoder.block)
    with checked(violations, "blocks_outside_last_remain_frozen"):
        if not (all(not p.requires_grad for b in blocks[:-2] for p in b.parameters())):
            violations.append("blocks_outside_last_remain_frozen: blocks outside the last N must remain frozen")
    with checked(violations, "last_blocks_trainable"):
        if not (all(p.requires_grad for b in blocks[-2:] for p in b.parameters())):
            violations.append("last_blocks_trainable: the last N blocks must be trainable")
    with checked(violations, "final_layer_norm_trainable_whenever_any"):
        if not (all(p.requires_grad for p in enc.encoder.final_layer_norm.parameters())):
            violations.append("final_layer_norm_trainable_whenever_any: the final layer norm must be trainable whenever any blocks are unfrozen")
    with checked(violations, "tied_embedding_stay_frozen_even_when"):
        if not (all(not p.requires_grad for p in enc.shared.parameters())):
            violations.append("tied_embedding_stay_frozen_even_when: the tied embedding must stay frozen even when encoder blocks are unfrozen")

    if violations:
        raise AssertionError(
            f"Validation def byt5_unfreeze_last_n_trains_only_last_blocks failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_unfreeze_full_block_count_unfreezes_every_block_but_not_embeddings():
    """N ≥ the block count unfreezes every block + final layer norm, but the
    tied embedding (`shared`) stays frozen regardless of N: configure_encoder
    always passes freeze_embeddings=True (model_helpers.configure_encoder)."""
    violations: list[str] = []
    enc, (p1, p2, p3) = _real_encoder_patches()
    with p1, p2, p3:
        ByT5Classifier(
            TransformerEncoderConfig(
                corpus="multi_lang",
                model_name="byt5",
                unfreeze_encoder_layers=99,
                gradient_checkpointing=False,
            )
        )
    with checked(violations, "unfreeze_count_block_count_unfreeze"):
        if not (all(p.requires_grad for b in enc.encoder.block for p in b.parameters())):
            violations.append("unfreeze_count_block_count_unfreeze: an unfreeze count >= the block count must unfreeze every block")
    with checked(violations, "final_layer_norm_trainable_when_all"):
        if not (all(p.requires_grad for p in enc.encoder.final_layer_norm.parameters())):
            violations.append("final_layer_norm_trainable_when_all: the final layer norm must be trainable when all blocks are unfrozen")
    with checked(violations, "tied_embedding_stay_frozen_regardless"):
        if not (all(not p.requires_grad for p in enc.shared.parameters())):
            violations.append("tied_embedding_stay_frozen_regardless: the tied embedding must stay frozen regardless of unfreeze count")

    if violations:
        raise AssertionError(
            f"Validation def byt5_unfreeze_full_block_count_unfreezes_every_block_but_not_embeddings failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_classifier_hard_cascade_without_teacher_uses_argmax(mock_hf):
    """cascade_mode=hard without parent_labels must fall back to l1-argmax one-hot
    instead of teacher-forced labels."""
    cfg = TransformerEncoderConfig(corpus="linux_bugs", model_name="byt5", cascade_mode="hard")
    model = ByT5Classifier(cfg)
    out = model(
        torch.zeros(B, T, dtype=torch.long),
        torch.ones(B, T, dtype=torch.long),
        parent_labels=None,
    )["logits"]
    assert out["l2"].shape == (B, cfg.num_classes["l2"]), (
        "hard cascade without parent_labels must fall back to argmax and still produce correctly shaped l2 logits"
    )


# ── critical edge cases ───────────────────────────────────────────────────────


def test_byt5_loss_all_zero_logits_no_nan():
    """Zero-initialised logits (common at model init) must not produce NaN loss."""
    from src.config.etl import CORPUS_SPECS

    n_classes = CORPUS_SPECS["multi_lang"].head_classes["priority"]
    logits = {"priority": torch.zeros(4, n_classes)}
    labels = {"priority": torch.randint(0, n_classes, (4,))}
    loss, _ = multilabel_loss(logits, labels)
    assert torch.isfinite(loss), f"Loss was not finite: {loss}"


# ── EnsembleByT5Classifier (Option A combiner) ───────────────────────────────


def _ens_cfg(combiner_arch="linear") -> EnsembleHeadConfig:
    return EnsembleHeadConfig(corpus="linux_bugs", combiner_arch=combiner_arch)


def _four_byt5_specialists(mock_hf) -> dict:
    return {
        "l1": ByT5Classifier(TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")),
        "l2": ByT5Classifier(TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")),
        "priority": ByT5Classifier(TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")),
        "flattened": ByT5Classifier(TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")),
    }


def test_ensemble_byt5_output_keys(mock_hf):
    specs = _four_byt5_specialists(mock_hf)
    ens = EnsembleByT5Classifier(specs, _ens_cfg())
    ids = torch.zeros(B, T, dtype=torch.long)
    mask = torch.ones(B, T, dtype=torch.long)
    out = ens(ids, mask)
    assert set(out.keys()) == {"l1", "l2", "priority", "flattened"}, (
        "ensemble output must expose exactly the four specialist heads' keys"
    )


def test_ensemble_byt5_output_shapes(mock_hf):
    violations: list[str] = []
    specs = _four_byt5_specialists(mock_hf)
    cfg = _ens_cfg()
    ens = EnsembleByT5Classifier(specs, cfg)
    ids = torch.zeros(B, T, dtype=torch.long)
    mask = torch.ones(B, T, dtype=torch.long)
    out = ens(ids, mask)
    with checked(violations, "ensemble_l1_output_match_combiner"):
        if not (out["l1"].shape == (B, cfg.head_sizes["l1"])):
            violations.append("ensemble_l1_output_match_combiner: ensemble l1 output must match the combiner's configured l1 head size")
    with checked(violations, "ensemble_l2_output_match_combiner"):
        if not (out["l2"].shape == (B, cfg.head_sizes["l2"])):
            violations.append("ensemble_l2_output_match_combiner: ensemble l2 output must match the combiner's configured l2 head size")

    if violations:
        raise AssertionError(
            f"Validation def ensemble_byt5_output_shapes failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_byt5_auto_mask_from_input_ids(mock_hf):
    """Omitting attention_mask must still work: each specialist's own encode()
    auto-derives attention_mask from input_ids.ne(0)."""
    specs = _four_byt5_specialists(mock_hf)
    ens = EnsembleByT5Classifier(specs, _ens_cfg())
    ids = torch.ones(B, T, dtype=torch.long)
    out = ens(ids)
    assert "l1" in out and "l2" in out, (
        "omitting attention_mask on the ensemble must still work via each specialist's auto-derived mask"
    )


def test_ensemble_byt5_hidden_size_mismatch_builds_projection(mock_hf):
    """Hidden-size relaxation (mixed-family ensembles, after Zangari et al., 2023):
    a mismatched specialist must get its own projection layer, not raise. Only
    the attribute is mutated here (not a real differently-sized backbone), so
    this checks construction-time wiring only, not a forward() pass."""
    violations: list[str] = []
    specs = _four_byt5_specialists(mock_hf)
    specs["l2"].hidden_size = specs["l2"].hidden_size + 1  # simulate a mismatched (larger) backbone
    ens = EnsembleByT5Classifier(specs, _ens_cfg())
    # l2 was bumped to the new largest hidden_size, so it defines common_dim
    # itself and needs no projection; the other, still-original-size
    # specialists are the ones that now need projecting up to common_dim.
    with checked(violations, "specialist_that_common_dim_not_get"):
        if not ("head__l2" not in ens.projections):
            violations.append("specialist_that_common_dim_not_get: the specialist that IS common_dim must not get a redundant projection layer")
    with checked(violations, "specialist_smaller_than_common_dim_get"):
        if not ("head__l1" in ens.projections):
            violations.append("specialist_smaller_than_common_dim_get: a specialist smaller than common_dim must get its own projection layer")

    if violations:
        raise AssertionError(
            f"Validation def ensemble_byt5_hidden_size_mismatch_builds_projection failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_byt5_specialists_frozen(mock_hf):
    specs = _four_byt5_specialists(mock_hf)
    ens = EnsembleByT5Classifier(specs, _ens_cfg())
    violations: list[str] = []
    for head, spec in ens.specialists.items():
        with checked(violations, f"specialist_frozen/{head}"):
            if any(p.requires_grad for p in spec.parameters()):
                violations.append(f"specialist_frozen/{head}: every ensemble specialist must be frozen")
    with checked(violations, "ensemble_combiner_head_remain_trainable"):
        if not any(p.requires_grad for p in ens.head.parameters()):
            violations.append("ensemble_combiner_head_remain_trainable: the ensemble combiner head must remain trainable")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleByT5Classifier freezing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_byt5_backward_leaves_specialists_ungraded(mock_hf):
    """Mirrors the subword-side test: a backward pass through the combiner must
    not populate .grad on any frozen specialist's parameters."""
    specs = _four_byt5_specialists(mock_hf)
    ens = EnsembleByT5Classifier(specs, _ens_cfg())
    ids = torch.zeros(B, T, dtype=torch.long)
    mask = torch.ones(B, T, dtype=torch.long)
    out = ens(ids, mask)
    sum(v.sum() for v in out.values()).backward()
    violations: list[str] = []
    for head, spec in ens.specialists.items():
        with checked(violations, f"specialist_ungraded/{head}"):
            graded = [name for name, p in spec.named_parameters() if p.grad is not None]
            if graded:
                violations.append(
                    f"specialist_ungraded/{head}: a backward pass through the combiner must not populate .grad "
                    f"on frozen specialist parameters, got grads on {graded[:3]!r}"
                )
    with checked(violations, "combiner_head_receive_gradients_from"):
        if not any(p.grad is not None for p in ens.head.parameters()):
            violations.append("combiner_head_receive_gradients_from: the combiner head must receive gradients from the backward pass")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleByT5Classifier backward failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_byt5_train_mode_keeps_specialists_eval(mock_hf):
    """EnsembleByT5Classifier.train() must not propagate training=True into the
    frozen specialists, see EnsembleSubwordEncoder's equivalent test for why."""
    specs = _four_byt5_specialists(mock_hf)
    ens = EnsembleByT5Classifier(specs, _ens_cfg())
    ens.train()
    violations: list[str] = []
    with checked(violations, "ensemble_in_training_mode"):
        if ens.training is not True:
            violations.append(
                "ensemble_in_training_mode: calling train() on the ensemble must set the ensemble itself to training mode"
            )
    for head, spec in ens.specialists.items():
        with checked(violations, f"specialist_stays_eval/{head}"):
            if spec.training is not False:
                violations.append(
                    f"specialist_stays_eval/{head}: train() on the ensemble must not propagate training=True "
                    f"into frozen specialists"
                )

    if violations:
        raise AssertionError(
            f"Validation def EnsembleByT5Classifier.train failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
