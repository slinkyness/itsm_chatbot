"""
Tests for src/model/model_helpers.py's fusion_point axis (after Zangari et al.,
2023): PostClassifier-
HierarchicalHead (DH-BERT-style post-classifier logit blend) as a sibling to
the existing HierarchicalHead (pre-classifier signal fusion), and
build_head_dict's dispatch between them.

No dedicated file previously existed for HierarchicalHead itself (it was only
tested indirectly through each family's SubwordEncoder/ByT5Classifier wrapper)
- a new mechanism this size warrants its own isolated coverage, mirroring the
test_byt5_model_pooling.py split precedent.
"""

import pytest
import torch

from src.model.model_helpers import (
    HierarchicalHead,
    PostClassifierHierarchicalHead,
    build_head_dict,
)
from src.schema.training import TransformerEncoderConfig
from tests.conftest import checked

_HIDDEN = 8


def _cfg(**overrides) -> TransformerEncoderConfig:
    overrides.setdefault("corpus", "linux_bugs")
    overrides.setdefault("cascade_mode", "independent")
    return TransformerEncoderConfig(**overrides)


# ── build_head_dict dispatch ─────────────────────────────────────────────────


def test_build_head_dict_default_fusion_point_uses_hierarchical_head():
    cfg = _cfg(cascade_mode="soft")  # fusion_point defaults to "pre"
    heads = build_head_dict(_HIDDEN, cfg)
    assert isinstance(heads["hierarchical"], HierarchicalHead), (
        "fusion_point='pre' (the default) must build the existing HierarchicalHead, unchanged"
    )


def test_build_head_dict_post_uses_post_classifier_hierarchical_head():
    cfg = _cfg(fusion_point="post")
    heads = build_head_dict(_HIDDEN, cfg)
    assert isinstance(heads["hierarchical"], PostClassifierHierarchicalHead), (
        "fusion_point='post' must dispatch to PostClassifierHierarchicalHead"
    )


def test_build_head_dict_pre_builds_flattened_in_hierarchical_head_not_multilabelhead():
    """Since l1->flattened joined the cascade (tests/src/config/test_etl.py),
    'flattened' is now a
    cfg.levels entry, so MultiLabelHead's generic `key not in cfg.levels`
    exclusion drops it from the flat heads under 'pre' too, and
    HierarchicalHead builds it as a genuine cascade child of 'l1' instead."""
    violations: list[str] = []
    cfg = _cfg(cascade_mode="soft")
    heads = build_head_dict(_HIDDEN, cfg)
    with checked(violations, "fusion_point_pre_no_longer_build"):
        if not ("head_flattened" not in heads["flat"].heads):
            violations.append("fusion_point_pre_no_longer_build: fusion_point='pre' must no longer build a disconnected 'flattened' head in MultiLabelHead")
    with checked(violations, "fusion_point_pre_build_flattened_inside"):
        if not ("head_flattened" in heads["hierarchical"].heads):
            violations.append("fusion_point_pre_build_flattened_inside: fusion_point='pre' must build 'flattened' inside HierarchicalHead, as a cascade child of 'l1'")

    if violations:
        raise AssertionError(
            f"Validation def build_head_dict_pre_builds_flattened_in_hierarchical_head_not_multilabelhead failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_head_dict_post_excludes_flattened_from_multilabelhead():
    violations: list[str] = []
    cfg = _cfg(fusion_point="post")
    heads = build_head_dict(_HIDDEN, cfg)
    with checked(violations, "fusion_point_post_exclude_flattened_from"):
        if not ("head_flattened" not in heads["flat"].heads):
            violations.append("fusion_point_post_exclude_flattened_from: fusion_point='post' must exclude 'flattened' from MultiLabelHead -- "
                "PostClassifierHierarchicalHead's blend layer is the sole source of that head's logits")
    with checked(violations, "fusion_point_post_not_affect_unrelated"):
        if not ("head_priority" in heads["flat"].heads):
            violations.append("fusion_point_post_not_affect_unrelated: fusion_point='post' must not affect unrelated flat heads (priority)")

    if violations:
        raise AssertionError(
            f"Validation def build_head_dict_post_excludes_flattened_from_multilabelhead failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── PostClassifierHierarchicalHead ───────────────────────────────────────────


@pytest.fixture
def post_head() -> tuple[TransformerEncoderConfig, PostClassifierHierarchicalHead]:
    cfg = _cfg(fusion_point="post")
    return cfg, PostClassifierHierarchicalHead(_HIDDEN, cfg)


def test_post_classifier_hierarchical_head_output_keys(post_head):
    _, head = post_head
    x = torch.randn(3, _HIDDEN)
    out = head(x)
    assert set(out.keys()) == {"l1", "l2", "flattened"}, (
        "PostClassifierHierarchicalHead must output every level plus the blended 'flattened' prediction"
    )


def test_post_classifier_hierarchical_head_output_shapes(post_head):
    violations: list[str] = []
    cfg, head = post_head
    x = torch.randn(3, _HIDDEN)
    out = head(x)
    with checked(violations, "l1_logits_match_configured_class_count"):
        if not (out["l1"].shape == (3, cfg.num_classes["l1"])):
            violations.append("l1_logits_match_configured_class_count: l1 logits must match its configured class count")
    with checked(violations, "l2_logits_match_configured_class_count"):
        if not (out["l2"].shape == (3, cfg.num_classes["l2"])):
            violations.append("l2_logits_match_configured_class_count: l2 logits must match its configured class count")
    with checked(violations, "blended_flattened_logits_match_flattened"):
        if not (out["flattened"].shape == (3, cfg.num_classes["flattened"])):
            violations.append("blended_flattened_logits_match_flattened: the blended flattened logits must match the flattened head's configured class count")

    if violations:
        raise AssertionError(
            f"Validation def post_classifier_hierarchical_head_output_shapes failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_post_classifier_hierarchical_head_levels_are_independent():
    """The defining structural difference from HierarchicalHead: each level
    reads the shared `x` directly, with no cascade signal between them --
    perturbing l1's head must not change l2's output at all."""
    cfg = _cfg(fusion_point="post")
    torch.manual_seed(0)
    head = PostClassifierHierarchicalHead(_HIDDEN, cfg)
    head.eval()  # dropout must be off, or the two forward() calls differ by random mask alone
    x = torch.randn(3, _HIDDEN)
    before = head(x)["l2"].clone()
    with torch.no_grad():
        head.heads["head_l1"].linear.weight.mul_(5.0)
    after = head(x)["l2"]
    assert torch.allclose(before, after), (
        "perturbing l1's head must not change l2's output -- levels are computed independently, "
        "unlike HierarchicalHead's pre-classifier signal fusion"
    )


def test_post_classifier_hierarchical_head_blend_gradient_reaches_both_levels(post_head):
    violations: list[str] = []
    _, head = post_head
    x = torch.randn(3, _HIDDEN)
    out = head(x)
    out["flattened"].sum().backward()
    with checked(violations, "backpropagating_through_blended"):
        if not (head.heads["head_l1"].linear.weight.grad is not None):
            violations.append("backpropagating_through_blended: backpropagating through the blended 'flattened' output must reach l1's head")
    with checked(violations, "backpropagating_through_blended_2"):
        if not (head.heads["head_l2"].linear.weight.grad is not None):
            violations.append("backpropagating_through_blended_2: backpropagating through the blended 'flattened' output must reach l2's head")
    with checked(violations, "blend_layer_itself_also_receive_gradient"):
        if not (head.post_blend.weight.grad is not None):
            violations.append("blend_layer_itself_also_receive_gradient: the blend layer itself must also receive gradient")

    if violations:
        raise AssertionError(
            f"Validation def post_classifier_hierarchical_head_blend_gradient_reaches_both_levels failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_post_classifier_hierarchical_head_missing_flattened_head_raises():
    """A corpus with levels but no wired-up 'flattened' head must fail fast at
    construction, not silently build a broken/mis-sized blend layer."""
    cfg = _cfg(fusion_point="post")
    cfg.num_classes = {k: v for k, v in cfg.num_classes.items() if k != "flattened"}
    with pytest.raises(KeyError):
        PostClassifierHierarchicalHead(_HIDDEN, cfg)


def test_post_classifier_hierarchical_head_blend_excludes_flattened_as_a_source(post_head):
    """'flattened' is now in cfg.levels (l1->flattened cascade edge),
    but must stay out of the
    blend's *sources* here -- it's this class's own output, not an input.
    Regression guard: blend_in must be l1+l2's classes only (90), not also
    counting flattened's own 83, and no redundant head_flattened classifier
    should exist alongside the blend."""
    violations: list[str] = []
    cfg, head = post_head
    with checked(violations, "postclassifierhierarchicalhead_not_build"):
        if not ("head_flattened" not in head.heads):
            violations.append("postclassifierhierarchicalhead_not_build: PostClassifierHierarchicalHead must not build its own 'flattened' classifier -- "
                "post_blend is the sole source")
    expected_blend_in = cfg.num_classes["l1"] + cfg.num_classes["l2"]
    with checked(violations, "blend_sized_from_l1_l2_only"):
        if not (head.post_blend.in_features == expected_blend_in):
            violations.append(f"blend_sized_from_l1_l2_only: blend_in must be sized from l1+l2 only ({expected_blend_in}), not inflated by "
                f"flattened's own {cfg.num_classes['flattened']} classes")

    if violations:
        raise AssertionError(
            f"Validation def post_classifier_hierarchical_head_blend_excludes_flattened_as_a_source failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── fusion_point config validation ──────────────────────────────────────────


def test_fusion_point_defaults_to_pre():
    cfg = TransformerEncoderConfig(corpus="linux_bugs")
    assert cfg.fusion_point == "pre", "fusion_point must default to 'pre', preserving today's behavior"


def test_fusion_point_invalid_value_raises():
    with pytest.raises(ValueError, match="fusion_point"):
        TransformerEncoderConfig(corpus="linux_bugs", fusion_point="bogus")


def test_fusion_point_post_requires_independent_cascade_mode():
    with pytest.raises(ValueError, match="cascade_mode"):
        TransformerEncoderConfig(corpus="linux_bugs", fusion_point="post", cascade_mode="soft")


def test_fusion_point_post_with_independent_cascade_mode_is_valid():
    cfg = TransformerEncoderConfig(corpus="linux_bugs", fusion_point="post", cascade_mode="independent")
    assert cfg.fusion_point == "post", (
        f"fusion_point post must be accepted with independent cascade mode, got {cfg.fusion_point!r}"
    )


# ── HierarchicalHead: l1 -> flattened cascade ──


def test_hierarchical_head_flattened_is_a_cascade_child_of_l1():
    """linux_bugs' cascade is now {"l2": "l1", "flattened": "l1"} -- l2 and
    flattened are parallel children of l1, not a 3-deep chain. Under a
    non-independent cascade_mode, flattened's classifier input must be
    hidden_size + num_classes['l1'] (raw concat, same shape rule as l2's)."""
    violations: list[str] = []
    cfg = _cfg(cascade_mode="hard")
    head = HierarchicalHead(_HIDDEN, cfg)
    expected_in = _HIDDEN + cfg.num_classes["l1"]
    with checked(violations, "flattened_head_take_hidden_size_l1_class"):
        if not (head.heads["head_flattened"].linear.weight.shape[1] == expected_in):
            violations.append("flattened_head_take_hidden_size_l1_class: flattened's head must take hidden_size + l1's class count as input under cascade_mode='hard'")
    # l2 gets the identical treatment -- both are l1's children.
    with checked(violations, "l2_head_input_match_cascade_width"):
        if not (head.heads["head_l2"].linear.weight.shape[1] == expected_in):
            violations.append(f"l2_head_input_match_cascade_width: l2's head input must match the cascade width, expected {expected_in}, got {head.heads['head_l2'].linear.weight.shape[1]}")

    if violations:
        raise AssertionError(
            f"Validation def hierarchical_head_flattened_is_a_cascade_child_of_l1 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_hierarchical_head_independent_flattened_matches_old_disconnected_shape():
    """cascade_mode='independent' must be a strict no-op for flattened, same as
    for l2 -- reproducing the pre-change disconnected MultiLabelHead shape
    exactly (input = hidden_size only, no parent signal concatenated)."""
    cfg = _cfg(cascade_mode="independent")
    head = HierarchicalHead(_HIDDEN, cfg)
    assert head.heads["head_flattened"].linear.weight.shape[1] == _HIDDEN, (
        "cascade_mode='independent' must leave flattened's input at hidden_size, unchanged from today"
    )


def test_hierarchical_head_flattened_forward_output_shape():
    violations: list[str] = []
    cfg = _cfg(cascade_mode="soft")
    head = HierarchicalHead(_HIDDEN, cfg)
    x = torch.randn(3, _HIDDEN)
    out = head(x)
    with checked(violations, "forward_return_every_hierarchical_head"):
        if not (set(out.keys()) == {"l1", "l2", "flattened"}):
            violations.append(f"forward_return_every_hierarchical_head: forward must return every hierarchical head, got {sorted(out)}")
    with checked(violations, "flattened_logits_batch_classes"):
        if not (out["flattened"].shape == (3, cfg.num_classes["flattened"])):
            violations.append(f"flattened_logits_batch_classes: flattened's logits must be (batch, n_classes), got {tuple(out['flattened'].shape)}")

    if violations:
        raise AssertionError(
            f"Validation def hierarchical_head_flattened_forward_output_shape failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_hierarchical_head_flattened_conditioned_on_l1_under_soft():
    """The defining behavior this change adds: perturbing l1's head must now
    change flattened's output under a non-independent cascade_mode (l1's
    signal reaches flattened), unlike the pre-change disconnected head."""
    cfg = _cfg(cascade_mode="soft")
    torch.manual_seed(0)
    head = HierarchicalHead(_HIDDEN, cfg)
    head.eval()
    x = torch.randn(3, _HIDDEN)
    before = head(x)["flattened"].clone()
    with torch.no_grad():
        head.heads["head_l1"].linear.weight.mul_(5.0)
    after = head(x)["flattened"]
    assert not torch.allclose(before, after), (
        "perturbing l1's head must change flattened's output under cascade_mode='soft' -- "
        "flattened is now a genuine cascade child of l1"
    )


def test_hierarchical_head_flattened_unaffected_by_l1_under_independent():
    """Symmetric check to the above -- under cascade_mode='independent' (the
    ML-BERT/paper-comparable baseline), flattened must stay fully disconnected
    from l1, exactly as before this change."""
    cfg = _cfg(cascade_mode="independent")
    torch.manual_seed(0)
    head = HierarchicalHead(_HIDDEN, cfg)
    head.eval()
    x = torch.randn(3, _HIDDEN)
    before = head(x)["flattened"].clone()
    with torch.no_grad():
        head.heads["head_l1"].linear.weight.mul_(5.0)
    after = head(x)["flattened"]
    assert torch.allclose(before, after), (
        "perturbing l1's head must NOT change flattened's output under cascade_mode='independent'"
    )
