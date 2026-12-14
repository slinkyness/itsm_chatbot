"""Tests for src/hpo/hpo_search_space.py: hyperparameter sampling and config
coercion shared by the transformer HPO stages (subword + ByT5 families).

Split out of the former tests/model/test_transformer_utils.py (1741 lines),
see tests/src/tracking/test_mlflow_logging.py,
tests/src/model/test_train_runtime.py,
tests/src/model/test_training_loop_helpers.py, and
tests/src/model/test_training_loop_family_adapter.py for the other pieces.

Rewritten 2026-09-06 against the HP_REGISTRY-driven API (3e639023,
"sampling logic and sample grids centralization", 2026-08-09) that replaced
the earlier per-stage fixed-dict tables (S1_FIXED/S2_SPACE/S3_SPACE/
BYT5_S1_FIXED/BYT5_S3_SPACE) and the standalone family_kind() function this
file used to import. See src/hpo/hpo_search_space.py's own module docstring
and _HyperparameterKeys' docstring for how the registry works.

Covers:
  - sample_param: list choice within range, log_uniform/uniform within bounds
  - sample_stage_hp: table-driven sh1/sh2/sh3 draws for subword + byt5 families
  - parse_fixed_params: bool/int/float/str coercion
  - parse_clip_ranges: preserves kind from base_space, skips non-continuous
  - _coerce_param: bool/int/float/str coercion

Also covers: constrained_points. param_kind_table / param_kind are tested with their module in
tests/src/hpo/test_hpo_param_contract.py.
"""

import math
from random import Random

import pytest
import torch

import src.hpo.hpo_search_space as hpo_search_space
from src.config.etl import CorpusSpec
from src.config.model import BYT5_FULL_UNFREEZE
from src.hpo.hpo_search_space import (
    HP_REGISTRY,
    _coerce_param,
    _parse_cli_dict_params,
    constrained_points,
    parse_clip_ranges,
    sample_param,
    sample_stage_hp,
    stage_space,
)
from tests.conftest import checked
from tests.src.hpo.conftest import build_sweep_args


# ── sampler and CLI override parsing ──────────────────────────────────────────────────────────


# ── sample_param ─────────────────────────────────────────────────────────────


def test_sample_param_list_returns_element():
    rng = Random(0)
    result = sample_param([1, 2, 3, 4], rng)
    assert result in [1, 2, 3, 4], "a list-kind param must sample one of its listed elements"


def test_sample_param_log_uniform_in_range():
    violations: list[str] = []
    rng = Random(42)
    for draw in range(20):
        with checked(violations, f"log_uniform_in_range[{draw}]"):
            v = sample_param(("log_uniform", 1e-5, 5e-4), rng)
            if not (1e-5 <= v <= 5e-4):
                violations.append(f"log_uniform_in_range[{draw}]: a log_uniform draw must stay within its bounds, got {v!r}")

    if violations:
        raise AssertionError(
            f"Validation def sample_param failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_sample_param_log_uniform_distribution():
    """log_uniform should produce values spread across multiple orders of magnitude."""
    rng = Random(7)
    vals = [sample_param(("log_uniform", 1e-5, 1e-1), rng) for _ in range(100)]
    logs = [math.log10(v) for v in vals]
    assert max(logs) - min(logs) > 1.0, "log_uniform sampling must span at least one order of magnitude"


def test_sample_param_uniform_kind_within_range():
    rng = Random(0)
    vals = [sample_param(("uniform", 0.1, 0.9), rng) for _ in range(50)]
    assert all(0.1 <= v <= 0.9 for v in vals), "a uniform-kind param must never sample outside its bounds"


# ── sample_stage_hp - sh1 subword ────────────────────────────────────────────


def test_sample_stage_hp_s1_subword_required_keys_present():
    """multi_lang is a flat corpus, so child_weight is popped entirely rather
    than sampled/defaulted (see _HyperparameterKeys' docstring on
    corpus_force=None): it is deliberately not in this list. cascade_mode
    stays present (forced to 'independent', a real architectural value)."""
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh1", "mbert", "multi_lang"), rng)
    for key in (
        "pooling",
        "input",
        "learning_rate",
        "dropout",
        "batch_size",
        "max_seq_length",
        "cascade_mode",
        "model_name",
    ):
        with checked(violations, f"missing_key[{key!r}]"):
            if not (key in hp):
                violations.append(f"missing_key[{key!r}]: Missing key: {key}")
    with checked(violations, "sample_stage_hp_echo_back_requested"):
        if not (hp["model_name"] == "mbert"):
            violations.append("sample_stage_hp_echo_back_requested: sample_stage_hp must echo back the requested model_name")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s1_subword_required_keys_present failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s1_subword_pooling_valid():
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh1", "mbert", "multi_lang"), rng)
    assert hp["pooling"] in ("cls", "mean", "max"), "sampled pooling must be one of the three valid strategies"


def test_sample_stage_hp_s1_subword_multi_lang_l2_fixed():
    """multi_lang (a flat corpus, no cascade edge) always gets cascade_mode
    forced to 'independent'; child_weight has no meaning without a hierarchy
    edge at all, so it's popped from the returned hp entirely rather than
    set to a placeholder (see _HyperparameterKeys' docstring)."""
    violations: list[str] = []
    rng = Random(1)
    hp = sample_stage_hp(build_sweep_args("sh1", "xlmr", "multi_lang"), rng)
    with checked(violations, "flat_corpus_force_cascade_mode"):
        if not (hp["cascade_mode"] == "independent"):
            violations.append("flat_corpus_force_cascade_mode: a flat corpus must force cascade_mode to 'independent'")
    with checked(violations, "flat_corpus_omit_child_weight_entirely"):
        if not ("child_weight" not in hp):
            violations.append("flat_corpus_omit_child_weight_entirely: a flat corpus must omit child_weight entirely, not set it to None")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s1_subword_multi_lang_l2_fixed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s1_subword_fixed_lr_matches_registry_fallback():
    """sh1 never opens learning_rate as an axis (no ('sh1', kind) entry in
    HP_REGISTRY['learning_rate'].space): every trial falls back to the
    registry's own default instead of sampling it."""
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh1", "mbert", "multi_lang"), rng)
    assert abs(hp["learning_rate"] - HP_REGISTRY["learning_rate"].fallback["subword"]) < 1e-12, (
        "sh1's learning_rate must come from the registry's fallback value, not be sampled"
    )


# ── sample_stage_hp - sh2 subword ────────────────────────────────────────────

_S2_BASE = {"pooling": "mean", "input": "full"}


def test_sample_stage_hp_s2_subword_required_keys_present():
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh2", "xlmr", "multi_lang"), rng, base_config=_S2_BASE)
    for key in (
        "learning_rate",
        "dropout",
        "batch_size",
        "max_seq_length",
        "pooling",
        "model_name",
    ):
        with checked(violations, f"missing_key[{key!r}]"):
            if not (key in hp):
                violations.append(f"missing_key[{key!r}]: Missing key: {key}")
    with checked(violations, "sample_stage_hp_echo_back_requested"):
        if not (hp["model_name"] == "xlmr"):
            violations.append("sample_stage_hp_echo_back_requested: sample_stage_hp must echo back the requested model_name")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_subword_required_keys_present failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s2_subword_pooling_fixed_from_s1():
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(
        build_sweep_args("sh2", "mbert", "multi_lang"),
        rng,
        base_config={"pooling": "cls", "input": "truncated"},
    )
    with checked(violations, "sh2_inherit_pooling_from_sh1_base_config"):
        if not (hp["pooling"] == "cls"):
            violations.append("sh2_inherit_pooling_from_sh1_base_config: sh2 must inherit pooling from the sh1 base_config, not re-sample it")
    with checked(violations, "sh2_inherit_input_from_sh1_base_config"):
        if not (hp["input"] == "truncated"):
            violations.append("sh2_inherit_input_from_sh1_base_config: sh2 must inherit input from the sh1 base_config, not re-sample it")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_subword_pooling_fixed_from_s1 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize("seq_len", [256, 128], ids=["seq256", "seq128"])
def test_sample_stage_hp_s2_subword_batch_size_not_clamped(seq_len):
    """As of 2026-09-13, sample_stage_hp no longer pre-clamps batch_size by
    max_seq_length/VRAM (see src/hpo/hpo_search_space.py's sample_stage_hp comment
    and src/model/transformer_worker.py's reactive OOM-halving) -- a sampled 64 at
    either formerly-clamped seq_len must survive un-shrunk; memory-fitness is
    discovered at train time, not guessed here. The static cap itself
    (effective_bs_cap) was removed at the same time."""
    rng = Random(0)
    hp = sample_stage_hp(
        build_sweep_args("sh2", "xlmr", "multi_lang"),
        rng,
        base_config=_S2_BASE,
        range_overrides={"max_seq_length": [seq_len], "batch_size": [64]},
    )
    assert hp["batch_size"] == 64, "sample_stage_hp must no longer clamp batch_size by max_seq_length"


# ── sample_stage_hp - sh2 byt5 ───────────────────────────────────────────────

_BYT5_S2_BASE = {"pooling": "eos", "input": "full"}


@pytest.mark.parametrize(
    "family, corpus, base_config",
    [("xlmr", "multi_lang", _S2_BASE), ("byt5", "linux_bugs", _BYT5_S2_BASE)],
    ids=["subword", "byt5"],
)
def test_sample_stage_hp_s2_range_overrides_applied(family, corpus, base_config):
    rng = Random(0)
    hp = sample_stage_hp(
        build_sweep_args("sh2", family, corpus),
        rng,
        base_config=base_config,
        range_overrides={"dropout": [0.5]},
    )
    assert hp["dropout"] == 0.5, "range_overrides must force dropout to the single overridden value"


def test_sample_stage_hp_s2_byt5_required_keys_present():
    """embedding_dim/parent_signal are retired -- byt5 no longer has a
    learned-bottleneck projection or a parent_signal choice; the parent
    signal is always concatenated raw now (see ByT5EncoderConfig's
    docstring, src/schema/training.py)."""
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh2", "byt5", "linux_bugs"), rng, base_config=_BYT5_S2_BASE)
    required = {
        "learning_rate",
        "dropout",
        "batch_size",
        "max_seq_length",
        "cascade_mode",
        "model_name",
        "pooling",
        "input",
        "unfrozen_layers",
    }
    assert required <= set(hp), "byt5 sh2 hp must contain every required key"


def test_sample_stage_hp_s2_byt5_batch_size_not_capped_by_seq_length():
    """As of 2026-09-13, byt5 sh2 batch_size is no longer pre-clamped by
    max_seq_length either -- see the subword not_clamped tests above for why."""
    rng = Random(0)
    hp = sample_stage_hp(
        build_sweep_args("sh2", "byt5", "linux_bugs"),
        rng,
        base_config=_BYT5_S2_BASE,
        range_overrides={"max_seq_length": [512], "batch_size": [16]},
    )
    assert hp["batch_size"] == 16, "sample_stage_hp must no longer clamp byt5 batch_size by max_seq_length"


def test_sample_stage_hp_s2_byt5_structural_inheritance():
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh2", "byt5", "linux_bugs"), rng, base_config=_BYT5_S2_BASE)
    with checked(violations, "structural_key_model_name_inherited_from"):
        if not (hp["model_name"] == "byt5"):
            violations.append("structural_key_model_name_inherited_from: structural key model_name must be inherited from base_config")
    with checked(violations, "structural_key_pooling_inherited_from"):
        if not (hp["pooling"] == "eos"):
            violations.append("structural_key_pooling_inherited_from: structural key pooling must be inherited from base_config")
    with checked(violations, "structural_key_input_inherited_from_base"):
        if not (hp["input"] == "full"):
            violations.append("structural_key_input_inherited_from_base: structural key input must be inherited from base_config")
    with checked(violations, "byt5_sh2_hardcode_frozen_encoder"):
        if not (hp["unfrozen_layers"] == 0):
            violations.append("byt5_sh2_hardcode_frozen_encoder: byt5 sh2 must hardcode a frozen encoder (unfrozen_layers=0)")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_byt5_structural_inheritance failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s2_byt5_defaults_when_base_config_sparse():
    """A sh1 best whose params didn't round-trip still yields a usable hp dict."""
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh2", "byt5", "linux_bugs"), rng, base_config={})
    assert hp["pooling"] == "eos", "a sparse base_config must still fall back to a usable pooling strategy"


def test_sample_stage_hp_s2_byt5_inherits_gradient_checkpointing():
    """gradient_checkpointing is not an HP_REGISTRY key at all (it's set at
    construction time, never sampled/registry-defaulted): sample_stage_hp
    must still carry it through unchanged from whatever base_config seeded,
    not drop it as 'unrecognized'."""
    rng = Random(0)
    base = {**_BYT5_S2_BASE, "gradient_checkpointing": False}
    hp = sample_stage_hp(build_sweep_args("sh2", "byt5", "linux_bugs"), rng, base_config=base)
    assert hp["gradient_checkpointing"] is False, (
        "sh2 must carry gradient_checkpointing forward from the base_config, "
        "not silently reset it to some default"
    )


# ── sample_stage_hp - sh3 (both families) ────────────────────────────────────


def test_sample_stage_hp_s3_subword_sweeps_its_declared_space():
    """linux_bugs (hierarchical) so that child_weight -- one of sh3's declared
    axes -- isn't popped by the flat-corpus override before this can check
    for it."""
    violations: list[str] = []
    rng = Random(0)
    base = {
        "learning_rate": 1e-4,
        "dropout": 0.1,
        "batch_size": 32,
        "max_seq_length": 128,
        "model_name": "xlmr",
        "pooling": "mean",
    }
    hp = sample_stage_hp(build_sweep_args("sh3", "xlmr", "linux_bugs"), rng, base_config=base)
    for key in stage_space("sh3", "subword"):
        with checked(violations, f"sh3_declared_key_missing[{key!r}]"):
            if not (key in hp):
                violations.append(f"sh3_declared_key_missing[{key!r}]: sh3-declared key missing: {key}")
    # fusion_point/cascade_mode are DERIVED from the fusion_mode draw (see
    # unfold_fusion_mode) rather than independently open axes, but sh3 must
    # still emit them.
    with checked(violations, "sh3_still_emit_cascade_mode_fusion_point"):
        if not ("cascade_mode" in hp and "fusion_point" in hp):
            violations.append("sh3_still_emit_cascade_mode_fusion_point: sh3 must still emit cascade_mode/fusion_point, derived from its fusion_mode draw")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s3_subword_sweeps_its_declared_space failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s3_subword_preserves_base_keys():
    """learning_rate is deliberately EXCLUDED from this check -- sh3 reopens it
    continuously (see HP_REGISTRY['learning_rate']'s comment), reusing sh2's
    range as the cold-start default rather than inheriting sh2's winning
    scalar. batch_size has no sh3 space entry, so it stays inherited."""
    violations: list[str] = []
    rng = Random(0)
    base = {
        "learning_rate": 2e-5,
        "dropout": 0.15,
        "batch_size": 16,
        "max_seq_length": 128,
        "model_name": "mbert",
        "pooling": "cls",
    }
    hp = sample_stage_hp(build_sweep_args("sh3", "mbert", "multi_lang"), rng, base_config=base)
    with checked(violations, "sh3_preserve_base_config_batch_size_not"):
        if not (hp["batch_size"] == base["batch_size"]):
            violations.append("sh3_preserve_base_config_batch_size_not: sh3 must preserve the base_config's batch_size (not its own axis)")
    with checked(violations, "sh3_preserve_base_config_model_name"):
        if not (hp["model_name"] == base["model_name"]):
            violations.append("sh3_preserve_base_config_model_name: sh3 must preserve the base_config's model_name")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s3_subword_preserves_base_keys failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s3_subword_cascade_mode_valid():
    """cascade_mode is derived from the fusion_mode draw (independent/soft/post
    -> cascade_mode independent/soft/independent): 'hard' is
    EXCLUDED_FROM_EVALUATION at sh3 (one-hot parent propagation was narrowed
    out of the search budget, see src/hpo/hpo_search_space.py's
    EXCLUDED_FROM_EVALUATION), so it can never appear here."""
    violations: list[str] = []
    rng = Random(1)
    base = {"learning_rate": 1e-4, "dropout": 0.1, "batch_size": 32, "max_seq_length": 64}
    hp = sample_stage_hp(build_sweep_args("sh3", "mbert", "multi_lang"), rng, base_config=base)
    with checked(violations, "sampled_cascade_mode_valid_non_excluded"):
        if not (hp["cascade_mode"] in ("independent", "soft")):
            violations.append("sampled_cascade_mode_valid_non_excluded: sampled cascade_mode must be a valid, non-excluded value ('hard' is excluded from evaluation at sh3)")
    with checked(violations, "sampled_unfrozen_layers_come_from_sh3"):
        if not (hp["unfrozen_layers"] in stage_space("sh3", "subword")["unfrozen_layers"]):
            violations.append("sampled_unfrozen_layers_come_from_sh3: sampled unfrozen_layers must come from sh3's declared grid")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s3_subword_cascade_mode_valid failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s3_flat_corpus_override_generalizes_beyond_multi_lang(monkeypatch):
    """The flat-corpus cascade_mode force / child_weight omission is driven by
    CorpusSpec.is_hierarchical, not a literal `corpus == "multi_lang"` check,
    a second flat corpus must get the same override without a new copy of the
    check. CORPUS_SPECS only has one flat entry today, so this proves the
    check actually generalizes rather than being accidentally string-shaped."""
    violations: list[str] = []
    monkeypatch.setitem(
        hpo_search_space.CORPUS_SPECS,
        "another_flat_corpus",
        CorpusSpec(type_col=None, hierarchical_cols=None),
    )
    rng = Random(0)
    base = {"learning_rate": 1e-4, "dropout": 0.1, "batch_size": 32, "max_seq_length": 64}
    hp = sample_stage_hp(build_sweep_args("sh3", "mbert", "another_flat_corpus"), rng, base_config=base)
    with checked(violations, "second_flat_corpus_also_force_cascade"):
        if not (hp["cascade_mode"] == "independent"):
            violations.append("second_flat_corpus_also_force_cascade: a second flat corpus must also force cascade_mode to 'independent'")
    with checked(violations, "second_flat_corpus_also_omit_child"):
        if not ("child_weight" not in hp):
            violations.append("second_flat_corpus_also_omit_child: a second flat corpus must also omit child_weight entirely")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s3_flat_corpus_override_generalizes_beyond_multi_lang failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s3_byt5_uses_deeper_freeze_grid():
    """byt5-base has 18 encoder blocks: its sh3 freeze grid goes up to 18 and
    (on a hierarchical corpus) samples child_weight directly, with
    cascade_mode still derived from fusion_mode."""
    violations: list[str] = []
    rng = Random(0)
    base = {
        "learning_rate": 1e-4,
        "dropout": 0.1,
        "batch_size": 8,
        "max_seq_length": 256,
        "model_name": "byt5",
        "pooling": "eos",
        "input": "full",
        "gradient_checkpointing": True,
    }
    byt5_s3_space = stage_space("sh3", "byt5")
    seen_freeze = set()
    for _ in range(60):
        hp = sample_stage_hp(build_sweep_args("sh3", "byt5", "linux_bugs"), rng, base_config=base)
        with checked(violations, f"sampled_unfrozen_layers_come_from_byt5[{_!r}]"):
            if not (hp["unfrozen_layers"] in byt5_s3_space["unfrozen_layers"]):
                violations.append(f"sampled_unfrozen_layers_come_from_byt5[{_!r}]: sampled unfrozen_layers must come from byt5's deeper sh3 freeze grid")
        with checked(violations, f"sampled_cascade_mode_valid_non_excluded[{_!r}]"):
            if not (hp["cascade_mode"] in ("independent", "soft")):
                violations.append(f"sampled_cascade_mode_valid_non_excluded[{_!r}]: sampled cascade_mode must be a valid, non-excluded value ('hard' is excluded from evaluation at sh3)")
        with checked(violations, f"sampled_child_weight_come_from_sh3[{_!r}]"):
            if not (hp["child_weight"] in byt5_s3_space["child_weight"]):
                violations.append(f"sampled_child_weight_come_from_sh3[{_!r}]: sampled child_weight must come from sh3's declared grid")
        with checked(violations, f"sh3_preserve_base_config_model_name[{_!r}]"):
            if not (hp["model_name"] == "byt5"):
                violations.append(f"sh3_preserve_base_config_model_name[{_!r}]: sh3 must preserve the base_config's model_name")
        seen_freeze.add(hp["unfrozen_layers"])
    with checked(violations, "deepest_freeze_value_byt5_full_unfreeze"):
        if not (BYT5_FULL_UNFREEZE in seen_freeze):
            violations.append("deepest_freeze_value_byt5_full_unfreeze: the deepest freeze value (BYT5_FULL_UNFREEZE) must actually be reachable by sampling")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s3_byt5_uses_deeper_freeze_grid failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── sample_stage_hp - sh1 byt5 ───────────────────────────────────────────────


def test_sample_stage_hp_s1_byt5_required_keys():
    """embedding_dim is retired -- byt5 no longer has a learned-bottleneck
    projection axis (see ByT5EncoderConfig's docstring, src/schema/training.py)."""
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh1", "byt5", "linux_bugs"), rng)
    for key in (
        "pooling",
        "input",
        "learning_rate",
        "dropout",
        "unfrozen_layers",
        "batch_size",
    ):
        with checked(violations, f"missing_key[{key!r}]"):
            if not (key in hp):
                violations.append(f"missing_key[{key!r}]: Missing BYT5 sh1 key: {key}")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s1_byt5_required_keys failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s1_byt5_pooling_excludes_cls():
    """ByT5 sh1 pooling must not include 'cls' (no trained CLS token)."""
    violations: list[str] = []
    rng = Random(0)
    for draw in range(50):
        with checked(violations, f"pooling_not_cls[{draw}]"):
            hp = sample_stage_hp(build_sweep_args("sh1", "byt5", "linux_bugs"), rng)
            if not (hp["pooling"] != "cls"):
                violations.append(f"pooling_not_cls[{draw}]: ByT5 has no trained CLS token, so 'cls' must never be sampled")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s1_byt5_pooling_excludes_cls failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s1_byt5_fixed_values():
    """byt5 sh1 never opens unfrozen_layers/cascade_mode as axes (no
    ('sh1', 'byt5') space entry for either), both come from the registry's
    own fallback."""
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh1", "byt5", "linux_bugs"), rng)
    with checked(violations, "byt5_sh1_hardcode_frozen_encoder"):
        if not (hp["unfrozen_layers"] == HP_REGISTRY["unfrozen_layers"].fallback["byt5"] == 0):
            violations.append("byt5_sh1_hardcode_frozen_encoder: byt5 sh1 must hardcode a frozen encoder (unfrozen_layers=0)")
    with checked(violations, "byt5_sh1_cascade_mode_come_from_registry"):
        if not (hp["cascade_mode"] == HP_REGISTRY["cascade_mode"].fallback["byt5"]):
            violations.append("byt5_sh1_cascade_mode_come_from_registry: byt5 sh1's cascade_mode must come from the registry's own fallback")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s1_byt5_fixed_values failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s1_byt5_multi_lang_l2_fixed():
    """multi_lang (a flat corpus, no cascade edge) forces cascade_mode to
    'independent' for byt5 sh1 too, matching subword sh1."""
    violations: list[str] = []
    rng = Random(1)
    hp = sample_stage_hp(build_sweep_args("sh1", "byt5", "multi_lang"), rng)
    with checked(violations, "flat_corpus_force_byt5_sh1_cascade_mode"):
        if not (hp["cascade_mode"] == "independent"):
            violations.append("flat_corpus_force_byt5_sh1_cascade_mode: a flat corpus must force byt5 sh1's cascade_mode to 'independent'")
    with checked(violations, "flat_corpus_omit_byt5_sh1_child_weight"):
        if not ("child_weight" not in hp):
            violations.append("flat_corpus_omit_byt5_sh1_child_weight: a flat corpus must omit byt5 sh1's child_weight entirely")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s1_byt5_multi_lang_l2_fixed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── parse_fixed_params ────────────────────────────────────────────────────────


def test_transformer_parse_fixed_bool_true():
    assert _parse_cli_dict_params(["pooling=mean", "freeze_encoder=true"]) == {
        "pooling": "mean",
        "freeze_encoder": True,
    }, "a string value must pass through and a 'true' value must coerce to the bool True"


def test_transformer_parse_fixed_int():
    violations: list[str] = []
    result = _parse_cli_dict_params(["batch_size=32"])
    with checked(violations, "32_parse_int_value_32"):
        if not (result["batch_size"] == 32):
            violations.append("32_parse_int_value_32: '32' must parse to the int value 32")
    with checked(violations, "32_coerce_type_int_not_stay_string"):
        if not (isinstance(result["batch_size"], int)):
            violations.append("32_coerce_type_int_not_stay_string: '32' must coerce to type int, not stay a string")

    if violations:
        raise AssertionError(
            f"Validation def transformer_parse_fixed_int failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_transformer_parse_fixed_float():
    result = _parse_cli_dict_params(["learning_rate=1e-4"])
    assert abs(result["learning_rate"] - 1e-4) < 1e-12, "'1e-4' must parse to the float value 1e-4"


def test_transformer_parse_fixed_string():
    result = _parse_cli_dict_params(["input=full"])
    assert result["input"] == "full", "a plain string value must pass through unchanged"


def test_transformer_parse_fixed_none():
    """`--fixed_params child_weight=None` must mean the real None the sampler
    uses for a corpus with no hierarchy edge, not the string 'None' (which the
    downstream float() would choke on)."""
    result = _parse_cli_dict_params(["child_weight=None"])
    assert result["child_weight"] is None, "'None' must coerce to a real None, not stay a string"


# ── parse_clip_ranges ──────────────────────────────────────────────────────────


def test_transformer_parse_clip_ranges_preserves_kind():
    """Clipping must preserve the 'log_uniform' kind from base_space."""
    violations: list[str] = []
    base = stage_space("sh2", "subword")  # has "learning_rate": ("log_uniform", 1e-5, 5e-4)
    result = parse_clip_ranges(["learning_rate=1e-5,1e-4"], base)
    with checked(violations, "clipped_continuous_param_appear_result"):
        if not ("learning_rate" in result):
            violations.append("clipped_continuous_param_appear_result: a clipped continuous param must appear in the result")
    kind, lo, hi = result["learning_rate"]
    with checked(violations, "clipping_preserve_base_space_log_uniform"):
        if not (kind == "log_uniform"):
            violations.append("clipping_preserve_base_space_log_uniform: clipping must preserve the base_space's 'log_uniform' kind")
    with checked(violations, "parsed_lower_clip_bound_match_requested"):
        if not (abs(lo - 1e-5) < 1e-12):
            violations.append("parsed_lower_clip_bound_match_requested: the parsed lower clip bound must match the requested value")
    with checked(violations, "parsed_upper_clip_bound_match_requested"):
        if not (abs(hi - 1e-4) < 1e-12):
            violations.append("parsed_upper_clip_bound_match_requested: the parsed upper clip bound must match the requested value")

    if violations:
        raise AssertionError(
            f"Validation def transformer_parse_clip_ranges_preserves_kind failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_transformer_parse_clip_ranges_skips_list_param():
    """A param whose spec is a list (not a tuple) must be silently skipped."""
    base = stage_space("sh2", "subword")  # "dropout" is a list
    result = parse_clip_ranges(["dropout=0.1,0.3"], base)
    assert "dropout" not in result, "a list-kind (non-continuous) param must be silently skipped, not clipped"


def test_transformer_parse_clip_ranges_empty_input():
    result = parse_clip_ranges([], stage_space("sh2", "subword"))
    assert result == {}, "no clip-range entries must yield an empty result dict"


# ── _coerce_param ─────────────────────────────────────────────────────────────


def test_coerce_param_true():
    assert _coerce_param("true") is True, "'true' must coerce to the bool True"


def test_coerce_param_false():
    assert _coerce_param("False") is False, "'False' must coerce to the bool False"


def test_coerce_param_int():
    violations: list[str] = []
    with checked(violations, "32_coerce_int_value_32"):
        if not (_coerce_param("32") == 32):
            violations.append("32_coerce_int_value_32: '32' must coerce to the int value 32")
    with checked(violations, "32_coerce_type_int_not_stay_string"):
        if not (isinstance(_coerce_param("32"), int)):
            violations.append("32_coerce_type_int_not_stay_string: '32' must coerce to type int, not stay a string")

    if violations:
        raise AssertionError(
            f"Validation def coerce_param_int failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_coerce_param_float():
    assert abs(_coerce_param("1e-4") - 1e-4) < 1e-12, "'1e-4' must coerce to the float value 1e-4"


def test_coerce_param_string():
    assert _coerce_param("mean") == "mean", "a non-numeric, non-bool string must pass through unchanged"


# ── constrained_points ─────────────────────────────────────────────────────────────────────


def test_constrained_points_collapses_last_layer_aggregation_at_sh1():
    violations: list[str] = []
    space = {"layer_aggregation": ["last", "mean"], "n_layers": [2, 3]}
    axes, points = constrained_points(space, "sh1", "linux_bugs")
    with checked(violations, "constrained_pair_reported"):
        if not (axes == ["layer_aggregation", "n_layers"]):
            violations.append(f"constrained_pair_reported: the constrained pair must be reported, got {axes!r}")
    with checked(violations, "last_collapse_layers_1_at_sh1"):
        if not (points == {("last", "1"), ("mean", "2"), ("mean", "3")}):
            violations.append(f"last_collapse_layers_1_at_sh1: 'last' must collapse to n_layers 1 at sh1, got {sorted(points)}")

    if violations:
        raise AssertionError(
            f"Validation def constrained_points_collapses_last_layer_aggregation_at_sh1 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
