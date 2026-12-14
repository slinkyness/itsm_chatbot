"""
Tests for src/model/ensemble_base.py's EnsembleHierarchicalHead directly: no
dedicated file existed for it before (it was only tested indirectly through
each family's Ensemble*Encoder/Classifier wrapper in test_subword_model.py/
test_byt5_model.py). The per-head hidden-size projection (for mixed-family
ensembles, after Zangari et al., 2023) is family-agnostic combiner
logic that deserves isolated, fast coverage independent of either backbone.
"""

import pytest
import torch

from src.model.ensemble_base import EnsembleHierarchicalHead
from src.schema.training import EnsembleHeadConfig
from tests.conftest import checked


def _cfg(**overrides) -> EnsembleHeadConfig:
    overrides.setdefault("corpus", "linux_bugs")
    return EnsembleHeadConfig(**overrides)


def _embeddings(sizes: dict, b: int = 3) -> dict:
    return {h: torch.randn(b, h_size) for h, h_size in sizes.items()}


# ── uniform hidden_size (today's only-ever case, backward compat) ──────────


def test_uniform_int_hidden_size_builds_no_projections():
    violations: list[str] = []
    cfg = _cfg()
    head = EnsembleHierarchicalHead(4, cfg)
    with checked(violations, "single_uniform_hidden_size_build_zero"):
        if not (len(head.projections) == 0):
            violations.append("single_uniform_hidden_size_build_zero: a single uniform hidden_size must build zero projection layers")
    with checked(violations, "uniform_int_hidden_size_common_dim"):
        if not (head.common_dim == 4):
            violations.append(f"uniform_int_hidden_size_common_dim: a uniform int hidden size must be the common dim without projections, got {head.common_dim}")

    if violations:
        raise AssertionError(
            f"Validation def uniform_int_hidden_size_builds_no_projections failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_uniform_int_hidden_size_forward_matches_dict_form():
    """Passing hidden_sizes as a single int must be exactly equivalent to
    passing the same value for every head as a dict."""
    cfg = _cfg()
    torch.manual_seed(0)
    head_int = EnsembleHierarchicalHead(4, cfg)
    torch.manual_seed(0)
    head_dict = EnsembleHierarchicalHead({h: 4 for h in cfg.heads}, cfg)
    embs = _embeddings({h: 4 for h in cfg.heads})
    head_int.eval()
    head_dict.eval()
    out_int = head_int(embs)
    out_dict = head_dict(embs)
    violations: list[str] = []
    for h in cfg.heads:
        with checked(violations, h):
            if not torch.allclose(out_int[h], out_dict[h]):
                violations.append(f"{h}: int-form and dict-form construction must give the same logits")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleHierarchicalHead (int vs dict hidden size) failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


# ── mismatched per-head hidden sizes ───────────────────────────────────────


@pytest.fixture
def mismatched_sizes() -> tuple[EnsembleHeadConfig, dict]:
    """The default config, with the first head's specialist on a larger backbone (8) than the rest (4)."""
    cfg = _cfg()
    sizes = {h: 4 for h in cfg.heads}
    sizes[cfg.heads[0]] = 8  # one specialist with a larger backbone
    return cfg, sizes


def test_mismatched_hidden_sizes_common_dim_defaults_to_largest(mismatched_sizes):
    cfg, sizes = mismatched_sizes
    head = EnsembleHierarchicalHead(sizes, cfg)
    assert head.common_dim == 8, "common_dim must default to the largest per-head hidden_size"


def test_mismatched_hidden_sizes_builds_projection_only_for_smaller_heads(mismatched_sizes):
    cfg, sizes = mismatched_sizes
    head = EnsembleHierarchicalHead(sizes, cfg)
    violations: list[str] = []
    with checked(violations, f"no_projection/{cfg.heads[0]}"):
        if f"head__{cfg.heads[0]}" in head.projections:
            violations.append(
                f"no_projection/{cfg.heads[0]}: the head already at common_dim must not get a redundant projection"
            )
    for h in cfg.heads[1:]:
        with checked(violations, f"projection/{h}"):
            if f"head__{h}" not in head.projections:
                violations.append(f"projection/{h}: a head smaller than common_dim must get a projection layer")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleHierarchicalHead projections failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_mismatched_hidden_sizes_forward_produces_correct_shapes(mismatched_sizes):
    cfg, sizes = mismatched_sizes
    head = EnsembleHierarchicalHead(sizes, cfg)
    head.eval()
    out = head(_embeddings(sizes))
    violations: list[str] = []
    for h in cfg.heads:
        with checked(violations, h):
            if out[h].shape != (3, cfg.head_sizes[h]):
                violations.append(
                    f"{h}: logits must be (batch, configured class count) = {(3, cfg.head_sizes[h])}, "
                    f"got {tuple(out[h].shape)}"
                )
            if not torch.isfinite(out[h]).all():
                violations.append(f"{h}: logits must be finite after cross-size projection+fusion")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleHierarchicalHead.forward (mismatched sizes) failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


def test_mismatched_hidden_sizes_projection_receives_gradient(mismatched_sizes):
    cfg, sizes = mismatched_sizes
    head = EnsembleHierarchicalHead(sizes, cfg)
    out = head(_embeddings(sizes))
    sum(v.sum() for v in out.values()).backward()
    smaller_head = cfg.heads[1]
    proj = head.projections[f"head__{smaller_head}"]
    assert proj.weight.grad is not None, "a projection layer must receive gradient from the combiner's loss"


def test_explicit_common_dim_overrides_default():
    cfg = _cfg(common_dim=16)
    sizes = {h: 4 for h in cfg.heads}
    head = EnsembleHierarchicalHead(sizes, cfg)
    violations: list[str] = []
    with checked(violations, "common_dim"):
        if head.common_dim != 16:
            violations.append(
                f"common_dim: an explicit cfg.common_dim must override the max(hidden_sizes) default, "
                f"got {head.common_dim}"
            )
    for h in cfg.heads:
        with checked(violations, f"projection/{h}"):
            if f"head__{h}" not in head.projections:
                violations.append(
                    f"projection/{h}: every head must be projected up when common_dim exceeds all of them"
                )

    if violations:
        raise AssertionError(
            f"Validation def EnsembleHierarchicalHead (explicit common_dim) failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


def test_gated_combiner_arch_with_mismatched_hidden_sizes():
    """The 'gated' combiner_arch's per-head sigmoid gate must operate on the
    already-projected (common_dim-width) embedding, not the raw mismatched one."""
    cfg = _cfg(combiner_arch="gated")
    sizes = {h: 4 for h in cfg.heads}
    sizes[cfg.heads[0]] = 8
    head = EnsembleHierarchicalHead(sizes, cfg)
    head.eval()
    out = head(_embeddings(sizes))
    violations: list[str] = []
    for h in cfg.heads:
        with checked(violations, h):
            if not torch.isfinite(out[h]).all():
                violations.append(f"{h}: gated combiner logits must be finite with mismatched hidden sizes")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleHierarchicalHead.forward (gated) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── l1 -> flattened cascade edge ──


def test_cascade_includes_flattened_as_a_child_of_l1():
    """linux_bugs' CorpusSpec.cascade is now {"l2": "l1", "flattened": "l1"} --
    both are direct children of l1, not a 3-deep chain -- and EnsembleHeadConfig
    just copies CorpusSpec.cascade verbatim (src/schema/training.py)."""
    cfg = _cfg(cascade_mode="hard")
    assert cfg.cascade == {"l2": "l1", "flattened": "l1"}, (
        f"flattened must cascade from l1 alongside l2, got {cfg.cascade!r}"
    )


def test_flattened_child_input_dim_matches_l2s_under_non_independent_mode():
    """Both l2 and flattened are l1's children, so both must get the identical
    fused_dim + head_sizes['l1'] input width under a non-independent cascade_mode.
    combiner_arch='linear' (the default) makes nets[...] a plain nn.Linear."""
    violations: list[str] = []
    cfg = _cfg(cascade_mode="hard")
    sizes = {h: 4 for h in cfg.heads}
    head = EnsembleHierarchicalHead(sizes, cfg)
    fused_dim = head.common_dim * len(cfg.heads)
    expected_in = fused_dim + cfg.head_sizes["l1"]
    with checked(violations, "l2_input_include_parent_logits"):
        if not (head.nets["head__l2"].in_features == expected_in):
            violations.append(f"l2_input_include_parent_logits: l2's input must include its parent's logits, expected {expected_in}, got {head.nets['head__l2'].in_features}")
    with checked(violations, "flattened_sibling_l2_under_l1_take_l2"):
        if not (head.nets["head__flattened"].in_features == expected_in):
            violations.append(f"flattened_sibling_l2_under_l1_take_l2: flattened, a sibling of l2 under l1, must take l2's input width, expected {expected_in}, got {head.nets['head__flattened'].in_features}")

    if violations:
        raise AssertionError(
            f"Validation def flattened_child_input_dim_matches_l2s_under_non_independent_mode failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_flattened_independent_matches_fused_dim_only():
    """cascade_mode='independent' -- today's/ML-BERT's paper-comparable
    baseline (see prior session discussion) -- must leave flattened's input at
    plain fused_dim, no parent signal concatenated, same as every other head."""
    cfg = _cfg(cascade_mode="independent")
    sizes = {h: 4 for h in cfg.heads}
    head = EnsembleHierarchicalHead(sizes, cfg)
    fused_dim = head.common_dim * len(cfg.heads)
    assert head.nets["head__flattened"].in_features == fused_dim, (
        f"in independent mode flattened must read the fused dim only, expected {fused_dim}, got {head.nets['head__flattened'].in_features}"
    )


def test_flattened_conditioned_on_l1_under_soft():
    """Perturbing l1's fused contribution must change flattened's output under
    a non-independent cascade_mode -- the new l1->flattened edge is real, not
    just present in the config."""
    cfg = _cfg(cascade_mode="soft")
    sizes = {h: 4 for h in cfg.heads}
    torch.manual_seed(0)
    head = EnsembleHierarchicalHead(sizes, cfg)
    head.eval()
    embs = _embeddings(sizes)
    before = head(embs)["flattened"].clone()
    with torch.no_grad():
        head.nets["head__l1"].weight.mul_(5.0)
    after = head(embs)["flattened"]
    assert not torch.allclose(before, after), (
        "perturbing l1's head must change flattened's output under cascade_mode='soft'"
    )


def test_soft_child_loss_does_not_train_parent_head():
    """Soft conditioning detaches the parent logits (as model_helpers.build_cascade_signal
    does for the shared encoder): a loss on a child head alone must leave the parent
    head's gradient at zero, while hard-independent paths are unaffected. Before
    2026-10-17 the combiner did not detach, so the child loss trained the parent head."""
    violations: list[str] = []
    cfg = _cfg(cascade_mode="soft")
    sizes = {h: 4 for h in cfg.heads}
    torch.manual_seed(0)
    head = EnsembleHierarchicalHead(sizes, cfg)
    children = [h for h in cfg.heads if h in head.cascade]
    with checked(violations, "linux_bugs_declare_at_least_one_cascaded"):
        if not (children):
            violations.append("linux_bugs_declare_at_least_one_cascaded: linux_bugs must declare at least one cascaded child head")
    child = children[0]
    parent = head.cascade[child]
    out = head(_embeddings(sizes))
    out[child].sum().backward()
    parent_grad = head.nets[f"head__{parent}"].weight.grad
    with checked(violations, "loss_on"):
        if not (parent_grad is None or torch.count_nonzero(parent_grad) == 0):
            violations.append(f"loss_on: a loss on {child!r} alone must not reach the parent head {parent!r} under soft")
    child_grad = head.nets[f"head__{child}"].weight.grad
    with checked(violations, "child_head"):
        if not (child_grad is not None and torch.count_nonzero(child_grad) > 0):
            violations.append(f"child_head: the child head {child!r} itself must still receive gradient")

    if violations:
        raise AssertionError(
            f"Validation def soft_child_loss_does_not_train_parent_head failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
