"""
Tests for src/hpo/hpo_search_space.py's layer_aggregation/n_layers axis (after
Zangari et al., 2023), which hidden
layer(s) feed pooling, swept at sh1 and carried forward through sh2/sh3.

Kept apart from test_hpo_search_space.py because it follows one axis through every
stage that samples, inherits or pins it.

Rewritten 2026-09-07 for two API changes:

- sample_stage_hp's calling convention (an argparse.Namespace + range_overrides,
  not positional stage/family/corpus + space_overrides), see
  test_hpo_search_space.py's own rewrite note for the full history
  (3e639023, "sampling logic and sample grids centralization").
- The joint (layer_aggregation, n_layers) draw (0324191, "merge layer_agg and
  n_layer to give 1/7 chance of picking each config evenly") folded
  normalize_layer_agg's collapse INTO sample_stage_hp itself, applied
  unconditionally after --fixed_params, so there is no longer a separate
  normalize_layer_agg function for a caller to invoke: every test that used
  to call it now just reads the returned hp directly. missing_inherited_keys
  was removed by the earlier 3e639023 refactor; its diagnostic purpose was
  folded into log_swept_params' "At registry default" log line, which
  test_hpo_swept_params_log.py covers.
"""

from random import Random

import pytest

from src.hpo.hpo_search_space import HP_REGISTRY, sample_stage_hp
from tests.conftest import checked
from tests.src.hpo.conftest import build_sweep_args

# ── sh1 - sampling ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "family, corpus, message",
    [
        ("mbert", "multi_lang", "sampled layer_aggregation must be one of the three valid strategies"),
        ("byt5", "linux_bugs", "byt5's own search space must also sweep layer_aggregation, not just mbert/xlmr's"),
    ],
    ids=["subword", "byt5"],
)
def test_sample_stage_hp_s1_layer_aggregation_valid(family, corpus, message):
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh1", family, corpus), rng)
    assert hp["layer_aggregation"] in ("last", "avg_h", "concat_h"), message


@pytest.mark.parametrize(
    "family, corpus, message",
    [
        ("mbert", "multi_lang", "sampled n_layers must come from the grid (or be normalized to 1)"),
        ("byt5", "linux_bugs", "byt5's n_layers must come from the same grid as mbert/xlmr's"),
    ],
    ids=["subword", "byt5"],
)
def test_sample_stage_hp_s1_n_layers_valid(family, corpus, message):
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh1", family, corpus), rng)
    assert hp["n_layers"] in (1, 2, 3, 4), message


def test_sample_stage_hp_s1_last_normalizes_n_layers_to_one():
    """layer_aggregation='last' ignores n_layers architecturally -- pinning it
    via --fixed_params must still leave n_layers=1, since sample_stage_hp's own
    normalization (`if hp["layer_aggregation"] == "last": hp["n_layers"] = 1`)
    runs unconditionally, after --fixed_params is applied."""
    violations: list[str] = []
    for seed in range(20):
        hp = sample_stage_hp(
            build_sweep_args("sh1", "mbert", "multi_lang", fixed_params=["layer_aggregation=last"]),
            Random(seed),
        )
        with checked(violations, f"pinned_layer_aggregation_kept[{seed!r}]"):
            if not (hp["layer_aggregation"] == "last"):
                violations.append(f"pinned_layer_aggregation_kept[{seed!r}]: the pinned layer_aggregation must be kept, got {hp['layer_aggregation']!r}")
        with checked(violations, f"layer_aggregation_last_normalize_layers[{seed!r}]"):
            if not (hp["n_layers"] == 1):
                violations.append(f"layer_aggregation_last_normalize_layers[{seed!r}]: layer_aggregation='last' must normalize n_layers to 1")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s1_last_normalizes_n_layers_to_one failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s1_avg_h_or_concat_h_keeps_pinned_n_layers():
    violations: list[str] = []
    for seed in range(20):
        with checked(violations, f"pinned_n_layers_kept[{seed!r}]"):
            hp = sample_stage_hp(
                build_sweep_args(
                    "sh1", "mbert", "multi_lang",
                    fixed_params=["layer_aggregation=concat_h", "n_layers=3"],
                ),
                Random(seed),
            )
            if not (hp["n_layers"] == 3):
                violations.append(f"pinned_n_layers_kept[{seed!r}]: a non-'last' layer_aggregation must not have its pinned n_layers overwritten, got {hp['n_layers']!r}")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s1_avg_h_or_concat_h_keeps_pinned_n_layers failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_fixed_param_layer_aggregation_never_yields_degenerate_n_layers():
    """--fixed_params layer_aggregation=concat_h (with n_layers left open) must
    not leave a stale n_layers=1 behind from a draw that happened to land on
    'last' before the override applied.

    Regression (pre-0324191): the joint draw did not exist yet, and the
    collapse used to run INSIDE sample_stage_hp before the caller applied
    --fixed_params, so a 'last' draw's n_layers=1 could survive underneath a
    later layer_aggregation override. Today, pinning layer_aggregation via
    --fixed_params disables the joint draw entirely (see sample_stage_hp's
    joint_layer_agg_open guard) and n_layers is instead sampled independently
    from NLayersAggregation = [2, 3, 4] -- 1 is not a member of that grid, so
    it can only ever appear via the 'last' collapse, never as an independent
    draw for a pinned non-'last' aggregation.
    """
    violations: list[str] = []
    for seed in range(50):
        hp = sample_stage_hp(
            build_sweep_args("sh1", "mbert", "multi_lang", fixed_params=["layer_aggregation=concat_h"]),
            Random(seed),
        )
        with checked(violations, f"pinning_non_last_layer_aggregation_never[{seed!r}]"):
            if not (hp["n_layers"] != 1):
                violations.append(f"pinning_non_last_layer_aggregation_never[{seed!r}]: pinning a non-'last' layer_aggregation must never leave a degenerate n_layers=1")
        with checked(violations, f"layers_still_come_from_own_declared_grid[{seed!r}]"):
            if not (hp["n_layers"] in (2, 3, 4)):
                violations.append(f"layers_still_come_from_own_declared_grid[{seed!r}]: n_layers must still come from its own declared grid")

    if violations:
        raise AssertionError(
            f"Validation def fixed_param_layer_aggregation_never_yields_degenerate_n_layers failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_fixed_param_pins_both_layer_aggregation_and_degenerate_n_layers():
    """A caller may deliberately pin layer_aggregation=concat_h at n_layers=1
    (a legitimate point -- concat of one tensor is that tensor, see
    aggregate_hidden_layers) -- sample_stage_hp's 'last'-only collapse must not
    second-guess an explicit non-'last' pin just because n_layers=1."""
    hp = sample_stage_hp(
        build_sweep_args(
            "sh1", "mbert", "multi_lang",
            fixed_params=["layer_aggregation=concat_h", "n_layers=1"],
        ),
        Random(0),
    )
    assert hp["layer_aggregation"] == "concat_h" and hp["n_layers"] == 1, (
        "an explicitly pinned non-'last' aggregation at n_layers=1 must be left exactly as pinned"
    )


# ── sh2 - carry-forward from sh1's base_config ──────────────────────────────


@pytest.mark.parametrize(
    "family, corpus, base_config",
    [
        ("mbert", "multi_lang",
         {"pooling": "cls", "input": "full", "layer_aggregation": "concat_h", "n_layers": 3}),
        ("byt5", "linux_bugs",
         {"pooling": "eos", "input": "full", "layer_aggregation": "avg_h", "n_layers": 2}),
    ],
    ids=["subword", "byt5"],
)
def test_sample_stage_hp_s2_layer_aggregation_inherited(family, corpus, base_config):
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh2", family, corpus), rng, base_config=base_config)
    with checked(violations, f"{family}_sh2_inherit_layer_aggregation_from_sh1"):
        if not (hp["layer_aggregation"] == base_config["layer_aggregation"]):
            violations.append(f"{family}_sh2_inherit_layer_aggregation_from_sh1: {family} sh2 must inherit layer_aggregation from the sh1 base_config")
    with checked(violations, f"{family}_sh2_inherit_layers_from_sh1_base_config"):
        if not (hp["n_layers"] == base_config["n_layers"]):
            violations.append(f"{family}_sh2_inherit_layers_from_sh1_base_config: {family} sh2 must inherit n_layers from the sh1 base_config")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_layer_aggregation_inherited failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s2_subword_layer_aggregation_defaults_when_sparse():
    """A sh1 best whose params didn't round-trip must still fall back to
    'last'/1 (the registry's own fallback for these keys), not crash on a
    missing key."""
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh2", "mbert", "multi_lang"), rng, base_config={})
    with checked(violations, "sparse_base_config_fall_back_layer"):
        if not (hp["layer_aggregation"] == HP_REGISTRY["layer_aggregation"].fallback["subword"] == "last"):
            violations.append("sparse_base_config_fall_back_layer: a sparse base_config must fall back to layer_aggregation='last'")
    with checked(violations, "sparse_base_config_fall_back_layers_1"):
        if not (hp["n_layers"] == HP_REGISTRY["n_layers"].fallback["subword"] == 1):
            violations.append("sparse_base_config_fall_back_layers_1: a sparse base_config must fall back to n_layers=1")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_subword_layer_aggregation_defaults_when_sparse failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s2_byt5_layer_aggregation_defaults_when_sparse():
    violations: list[str] = []
    rng = Random(0)
    hp = sample_stage_hp(build_sweep_args("sh2", "byt5", "linux_bugs"), rng, base_config={})
    with checked(violations, "sparse_byt5_base_config_fall_back_layer"):
        if not (hp["layer_aggregation"] == "last"):
            violations.append("sparse_byt5_base_config_fall_back_layer: a sparse byt5 base_config must fall back to layer_aggregation='last'")
    with checked(violations, "sparse_byt5_base_config_fall_back_layers"):
        if not (hp["n_layers"] == 1):
            violations.append("sparse_byt5_base_config_fall_back_layers: a sparse byt5 base_config must fall back to n_layers=1")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_byt5_layer_aggregation_defaults_when_sparse failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── sh2 - an explicit override must beat plain inheritance ──────────────────
#
# layer_aggregation/n_layers have no sh2 space entry at all (only sh1) -- so at
# sh2 they are ALWAYS either inherited from base_config or --fixed_params-
# pinned, never natively resampled. --fixed_params is used here (not
# range_overrides) because it is the one override that is fully deterministic
# under the joint draw: range_overrides just adds a key back into
# effective_space, and the joint draw always keeps "last" reachable alongside
# it (see _layer_agg_n_layers_choices), so a single-choice range_overrides
# would only pin the outcome about half the time.


def test_sample_stage_hp_s2_byt5_fixed_params_beats_inherited_layer_agg():
    """Regression: byt5's sh2 branch used to be an unconditional hp.update from
    base_config, so an override was silently overwritten by the inherited
    value. The subword branch had the guard; byt5 never did. (The "Swept this
    stage" log line now measures the sampler instead of listing the search
    space, so it would catch this today -- see
    tests/src/hpo/test_hpo_swept_params_log.py -- but the sampler bug itself is
    what this test guards.)"""
    violations: list[str] = []
    base = {"pooling": "eos", "input": "full",
            "layer_aggregation": "avg_h", "n_layers": 2}
    for seed in range(20):
        hp = sample_stage_hp(
            build_sweep_args(
                "sh2", "byt5", "linux_bugs",
                fixed_params=["layer_aggregation=concat_h", "n_layers=4"],
            ),
            Random(seed),
            base_config=base,
        )
        with checked(violations, f"fixed_params_layer_aggregation_override[{seed!r}]"):
            if not (hp["layer_aggregation"] == "concat_h"):
                violations.append(f"fixed_params_layer_aggregation_override[{seed!r}]: --fixed_params layer_aggregation must override byt5's inherited sh1 value, not be clobbered by it")
        with checked(violations, f"fixed_params_layers_override_byt5[{seed!r}]"):
            if not (hp["n_layers"] == 4):
                violations.append(f"fixed_params_layers_override_byt5[{seed!r}]: --fixed_params n_layers must override byt5's inherited sh1 value, not be clobbered by it")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_byt5_fixed_params_beats_inherited_layer_agg failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s2_byt5_fixed_params_beats_other_inherited_axes():
    """Same clobber applied to every key in byt5's inherited block, not just the
    layer-aggregation pair -- pooling/input were equally affected."""
    violations: list[str] = []
    base = {"pooling": "eos", "input": "full",
            "layer_aggregation": "last", "n_layers": 1}
    hp = sample_stage_hp(
        build_sweep_args("sh2", "byt5", "linux_bugs", fixed_params=["pooling=mean", "input=truncated"]),
        Random(0),
        base_config=base,
    )
    with checked(violations, "fixed_params_pooling_override_byt5"):
        if not (hp["pooling"] == "mean"):
            violations.append("fixed_params_pooling_override_byt5: --fixed_params pooling must override byt5's inherited sh1 value")
    with checked(violations, "fixed_params_input_override_byt5"):
        if not (hp["input"] == "truncated"):
            violations.append("fixed_params_input_override_byt5: --fixed_params input must override byt5's inherited sh1 value")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_byt5_fixed_params_beats_other_inherited_axes failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sample_stage_hp_s2_subword_fixed_params_beats_inherited_layer_agg():
    """The subword side already behaved this way -- guard it against the same
    inheritance path byt5 shares."""
    violations: list[str] = []
    base = {"pooling": "cls", "input": "full", "layer_aggregation": "avg_h", "n_layers": 2}
    hp = sample_stage_hp(
        build_sweep_args(
            "sh2", "mbert", "multi_lang",
            fixed_params=["layer_aggregation=concat_h", "n_layers=3"],
        ),
        Random(0),
        base_config=base,
    )
    with checked(violations, "fixed_params_layer_aggregation_still"):
        if not (hp["layer_aggregation"] == "concat_h"):
            violations.append("fixed_params_layer_aggregation_still: --fixed_params layer_aggregation must still override the inherited sh1 value on subword")
    with checked(violations, "fixed_params_layers_still_override"):
        if not (hp["n_layers"] == 3):
            violations.append("fixed_params_layers_still_override: --fixed_params n_layers must still override the inherited sh1 value on subword")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s2_subword_fixed_params_beats_inherited_layer_agg failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── sh3 - preserved through from base_config (sh3's own space doesn't touch this axis) ──


def test_sample_stage_hp_s3_preserves_layer_aggregation_from_base_config():
    violations: list[str] = []
    rng = Random(0)
    base = {
        "learning_rate": 1e-4,
        "dropout": 0.1,
        "batch_size": 32,
        "max_seq_length": 128,
        "model_name": "xlmr",
        "pooling": "mean",
        "layer_aggregation": "concat_h",
        "n_layers": 4,
    }
    hp = sample_stage_hp(build_sweep_args("sh3", "xlmr", "multi_lang"), rng, base_config=base)
    with checked(violations, "sh3_preserve_layer_aggregation_from_sh2"):
        if not (hp["layer_aggregation"] == "concat_h"):
            violations.append("sh3_preserve_layer_aggregation_from_sh2: sh3 must preserve layer_aggregation from the sh2 base_config unchanged")
    with checked(violations, "sh3_preserve_layers_from_sh2_base_config"):
        if not (hp["n_layers"] == 4):
            violations.append("sh3_preserve_layers_from_sh2_base_config: sh3 must preserve n_layers from the sh2 base_config unchanged")

    if violations:
        raise AssertionError(
            f"Validation def sample_stage_hp_s3_preserves_layer_aggregation_from_base_config failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
