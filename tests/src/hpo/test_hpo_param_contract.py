"""Tests for src/hpo/hpo_param_contract.py: the param contract built on the search space.

- param_kind_table / param_kind: every swept axis gets its kind from the registries.
- required_child_params / required_parent_params: the required-param tables.
- probe_swept_keys: the measurement behind the "[sh2] Swept this stage: [...]" line.
  The line used to print sorted(effective_space), i.e. the DECLARED search space, which
  over-reports every axis something pins after the draw (--fixed_params, the multi_lang
  cascade forcing, normalize_layer_agg, a single-point --clip_ranges). These tests pin
  the contract: a key is reported iff two trials of that run can actually disagree on it.
  Every probe case runs sample_stage_hp itself (tests/src/hpo/conftest.py's
  sample_hp_for, the same callable the trial loop is handed) rather than a stand-in,
  since "can't drift from the sampler" is the whole point of the approach.
- log_swept_params' "At registry default" line.

The per-trial line and the per-stage fallback eligibility are in
tests/src/hpo/test_hpo_swept_params_log.py.
"""

import logging
from random import Random

from src.hpo.hpo_param_contract import (
    _C_PARAMS_HIERARCHICAL,
    _TFIDF_REQUIRED_PARAMS,
    log_swept_params,
    param_kind,
    param_kind_table,
    probe_swept_keys,
    required_child_params,
    required_parent_params,
)
from src.schema.hp_registry import HP_REGISTRY
from src.schema.mlflow_naming import NON_HP_PARAMS
from tests.conftest import checked
from tests.src.hpo.conftest import build_sweep_args, sample_hp_for

_SH2_OPTIMISATION_AXES = {"batch_size", "dropout", "learning_rate", "max_seq_length"}


def _swept(
    stage,
    family="mbert",
    corpus="multi_lang",
    base_config=None,
    space_overrides=None,
    fixed_overrides=None,
    seed=0,
):
    sample_hp = sample_hp_for(stage, family, corpus, base_config, space_overrides, fixed_overrides)
    return set(probe_swept_keys(sample_hp, seed))

# ── param_kind_table / param_kind ─────────────────────────────────────────────────────────────
#
# param_kind_table / param_kind: every swept axis gets its
# kind from the registries that define the sampler, not from a hand-kept table.


def test_every_swept_registry_key_is_classified():
    table = param_kind_table()
    missing = [e.stored_name for e in HP_REGISTRY.values() if e.space and e.stored_name not in table]
    assert not missing, f"swept keys with no kind: {sorted(missing)}"


def test_every_tfidf_param_is_classified():
    table = param_kind_table()
    missing = {k for keys in _TFIDF_REQUIRED_PARAMS.values() for k in keys if k not in NON_HP_PARAMS and k not in table}
    assert not missing, f"tf-idf params with no kind: {sorted(missing)}"


def test_kinds_follow_the_sampler():
    violations: list[str] = []
    table = param_kind_table()
    with checked(violations, "learning_rate_sampled_log_uniformly"):
        if not (table["model__lr"] == "log_uniform"):
            violations.append(f"learning_rate_sampled_log_uniformly: the learning rate is sampled log-uniformly, got {table['model__lr']!r}")
    with checked(violations, "batch_size_choice"):
        if not (table["model__bs"] == "choice"):
            violations.append(f"batch_size_choice: batch size is a choice, got {table['model__bs']!r}")
    # a five-level grid at tf1, drawn log-uniformly from tf2 on: continuous at some stage wins
    with checked(violations, "tfidf_max_df_sampled_log_uniformly"):
        if not (table["tfidf__max_df"] == "log_uniform"):
            violations.append(f"tfidf_max_df_sampled_log_uniformly: tfidf max_df is sampled log-uniformly, got {table['tfidf__max_df']!r}")
    with checked(violations, "tfidf_max_features_sampled_log_uniformly"):
        if not (table["tfidf__max_features"] == "log_uniform"):
            violations.append(f"tfidf_max_features_sampled_log_uniformly: tfidf max_features is sampled log-uniformly, got {table['tfidf__max_features']!r}")

    if violations:
        raise AssertionError(
            f"Validation def kinds_follow_the_sampler failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_param_kind_order_space_then_table_then_values():
    violations: list[str] = []
    with checked(violations, "param_prefixed_name_resolve_through"):
        if not (param_kind("param_model__lr") == "log_uniform"):
            violations.append("param_prefixed_name_resolve_through: a param_-prefixed name must resolve through the table")
    with checked(violations, "declared_space_win_over_table"):
        if not (param_kind("model__lr", space={"model__lr": "uniform"}) == "uniform"):
            violations.append("declared_space_win_over_table: a declared space must win over the table")
    with checked(violations, "unknown_axis_falls_back_choice"):
        if not (param_kind("param_unknown_axis") == "choice"):
            violations.append("unknown_axis_falls_back_choice: an unknown axis falls back to choice")

    if violations:
        raise AssertionError(
            f"Validation def param_kind_order_space_then_table_then_values failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── required_child_params / required_parent_params ────────────────────────────────────────────


def test_required_params_follow_the_family_and_stage():
    violations: list[str] = []
    with checked(violations, "tfidf_child_set_is_the_model_table"):
        got = required_child_params("tf2", "tfidf", "svm", True)
        if got != _TFIDF_REQUIRED_PARAMS["svm"]:
            violations.append(
                f"tfidf_child_set_is_the_model_table: a tfidf trial must owe its model's declared "
                f"params, got {sorted(got)}"
            )
    with checked(violations, "unknown_family_owes_nothing"):
        got = required_child_params("sh1", "not_a_family", "x", True)
        if got:
            violations.append(f"unknown_family_owes_nothing: an unknown family owes no params, got {sorted(got)}")
    with checked(violations, "flat_corpus_drops_hierarchical_params"):
        flat = required_child_params("sh3", "mbert", "mbert", False)
        deep = required_child_params("sh3", "mbert", "mbert", True)
        if not flat < deep or flat & set(_C_PARAMS_HIERARCHICAL):
            violations.append(
                f"flat_corpus_drops_hierarchical_params: a flat corpus must owe a strict subset "
                f"without the hierarchical-only params, got flat={sorted(flat)} deep={sorted(deep)}"
            )
    with checked(violations, "no_sample_stages_owe_no_parent_params"):
        for family, stage in (("mbert", "sh4"), ("mbert-ensemble", "uh2"), ("tfidf", "tf4")):
            if required_parent_params(family, stage):
                violations.append(
                    f"no_sample_stages_owe_no_parent_params: {family}/{stage} owes no parent params, "
                    f"got {sorted(required_parent_params(family, stage))}"
                )
    with checked(violations, "tf3_parent_drops_the_sample_keys"):
        tf2, tf3 = required_parent_params("tfidf", "tf2"), required_parent_params("tfidf", "tf3")
        if not tf3 < tf2:
            violations.append(
                f"tf3_parent_drops_the_sample_keys: tf3 trains on the full split and owes fewer "
                f"keys than tf2, got tf2={sorted(tf2)} tf3={sorted(tf3)}"
            )

    if violations:
        raise AssertionError(
            f"Validation def required_child_params/required_parent_params failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )

# ── what the space declares vs. what the run varies ──────────────────────────


def test_sh2_reports_only_the_optimisation_axes():
    """sh2's declared space is the four optimisation axes, but the sampled hp
    also carries the S1-inherited structural keys and SH2_HARDCODED_OVERRIDES'
    unfrozen_layers/cascade_mode/child_weight. None of those move between
    trials, so none of them may be reported as swept."""
    swept = _swept("sh2", base_config={"pooling": "cls", "input": "full"})
    assert swept == _SH2_OPTIMISATION_AXES, (
        "sh2 must report exactly the four axes it actually sweeps: the "
        f"hardcoded/inherited keys are constant all run, got {sorted(swept)}"
    )


def test_sh2_fixed_param_drops_the_pinned_axis():
    """--fixed_params dropout=0.2 makes every trial use 0.2; the old line still
    listed dropout because it only ever read the search space."""
    violations: list[str] = []
    swept = _swept("sh2", fixed_overrides={"dropout": 0.2})
    with checked(violations, "fixed_params_pinned_axis_not_being_swept"):
        if not ("dropout" not in swept):
            violations.append("fixed_params_pinned_axis_not_being_swept: a --fixed_params-pinned axis is not being swept")
    with checked(violations, "pinning_one_axis_not_disturb_other_three"):
        if not (swept == _SH2_OPTIMISATION_AXES - {"dropout"}):
            violations.append(f"pinning_one_axis_not_disturb_other_three: pinning one axis must not disturb the other three, got {sorted(swept)}")

    if violations:
        raise AssertionError(
            f"Validation def sh2_fixed_param_drops_the_pinned_axis failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sh2_single_point_space_override_drops_the_axis():
    """--clip_ranges/--sweep_params can narrow an axis to one value, which is a
    sweep of one point: i.e. not a sweep. No override rule catches this, only
    measurement does."""
    swept = _swept("sh2", space_overrides={"learning_rate": [3e-5]})
    assert "learning_rate" not in swept, (
        "an axis narrowed to a single value is constant across trials"
    )


def test_sh1_fixed_layer_aggregation_last_also_drops_n_layers():
    """normalize_layer_agg collapses n_layers to 1 whenever layer_aggregation
    is 'last', so pinning the one axis silently pins the other: a coupling no
    set-subtraction over the search space could see."""
    swept = _swept("sh1", fixed_overrides={"layer_aggregation": "last"})
    assert swept == {"pooling", "input"}, (
        "'last' collapses n_layers, so only the two remaining sh1 axes are "
        f"swept, got {sorted(swept)}"
    )


def test_sh3_flat_corpus_drops_the_forced_conditioning_axes():
    """A flat corpus forces fusion_mode to "independent" and omits child_weight, so
    sh3 there really only sweeps freeze depth and learning rate.

    The old expectation here was {"unfrozen_layers", "fusion_point"}, which was wrong
    even before fusion_mode existed: fusion_point carries corpus_force=None, so
    resolve_effective_space filters it out of the space AND sample_stage_hp pops it
    from the hp: it can never appear in a multi_lang draw at all.
    """
    swept = _swept("sh3", corpus="multi_lang")
    assert swept == {"unfrozen_layers", "learning_rate"}, (
        f"multi_lang's conditioning axes are forced, not swept, got {sorted(swept)}"
    )


def test_sh3_hierarchical_corpus_sweeps_one_conditioning_axis():
    """The mirror of the above: on a corpus with a real hierarchy edge, sh3 draws
    fusion_mode and child_weight.

    fusion_point/cascade_mode DO vary across draws: unfold_fusion_mode writes them,
    so probe_swept_keys reports them, correctly: it measures what moves. Calling them
    swept AXES is the caller's error to avoid, and log_swept_params is where that
    split is made (its "derived from fusion_mode, not searched" clause). This test
    pins the measurement; test_log_swept_params_* would pin the presentation.
    """
    violations: list[str] = []
    swept = _swept("sh3", corpus="linux_bugs")
    with checked(violations, "hierarchical_corpus_genuinely_sweeps"):
        if not ({"fusion_mode", "child_weight"} <= swept):
            violations.append("hierarchical_corpus_genuinely_sweeps: a hierarchical corpus genuinely sweeps the conditioning axes: dropping "
                f"them would under-report the run, got {sorted(swept)}")
    with checked(violations, "derived_pair_still_observed_move_they"):
        if not ("fusion_mode" in swept and {"fusion_point", "cascade_mode"} <= swept):
            violations.append("derived_pair_still_observed_move_they: the derived pair must still be observed to move: they are written from "
                f"the fusion_mode draw, got {sorted(swept)}")

    if violations:
        raise AssertionError(
            f"Validation def sh3_hierarchical_corpus_sweeps_one_conditioning_axis failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sh3_never_draws_the_excluded_one_hot_cascade_mode():
    """cascade_mode="hard" is EXCLUDED_FROM_EVALUATION, so no sh3 draw may produce it.

    Guards the exclusion at the only place that can enforce it: the sampler. The
    literal still declares "hard" and both head implementations still support it, so
    a regression here would be silent: trials would simply start spending budget on a
    level the thesis says was never evaluated.
    """
    violations: list[str] = []
    import random as _random

    sample_hp = sample_hp_for("sh3", "mbert", "linux_bugs")
    rng = _random.Random(0)
    drawn = {sample_hp(rng)["cascade_mode"] for _ in range(300)}
    with checked(violations, "one_hot_cascade_mode_not_drawn"):
        if not ("hard" not in drawn):
            violations.append(f"one_hot_cascade_mode_not_drawn: one-hot cascade_mode must not be drawn, got {drawn}")
    with checked(violations, "unexpected_cascade_mode_levels"):
        if not (drawn <= {"independent", "soft"}):
            violations.append(f"unexpected_cascade_mode_levels: unexpected cascade_mode levels: {drawn}")

    if violations:
        raise AssertionError(
            f"Validation def sh3_never_draws_the_excluded_one_hot_cascade_mode failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── the probe must not perturb the run it is describing ──────────────────────


def test_probe_is_deterministic_for_a_seed():
    assert _swept("sh2", seed=11) == _swept("sh2", seed=11), (
        "same seed must give the same answer: the line is read as a fact "
        "about the run, not a sample"
    )


def test_probe_does_not_consume_the_callers_rng():
    """The probe runs during setup, before the trial loop draws its seeds. If
    it pulled from a shared generator it would shift every trial in the run."""
    caller = Random(3)
    before = caller.random()
    _swept("sh2")
    after = caller.random()

    reference = Random(3)
    assert (before, after) == (reference.random(), reference.random()), (
        "probing must use its own Random instance"
    )


def test_probe_restores_the_logger_level():
    """It silences the sampler's per-call debug lines while drawing; a leaked
    level change would mute the rest of the run."""
    import utils.logging_setup as logging_setup

    log = logging_setup.model_logger
    before = log.level
    _swept("sh2")
    assert log.level == before, "logger level must be restored after probing"


# ── sh2 - silent-fallback detection (log_swept_params' "At registry default") ──
#
# missing_inherited_keys was removed in 3e639023; its per-key "is this
# structural axis silently defaulting" diagnostic was folded into
# log_swept_params' "At registry default" log line (src/hpo/hpo_param_contract.py),
# which reports every HP_REGISTRY key absent from BOTH base_config and
# effective_space (the same two seed sources sample_stage_hp itself reads).
# There is no longer a --fixed_params-shaped exclusion of its own: a pinned
# key is only excluded here if it also happens to be in base_config or
# effective_space, matching the real production calling convention in
# src/hpo/hpo_stage_transformer.py.


def _log_swept_params_at_default_text(caplog, monkeypatch, *, effective_space, args, **kwargs):
    # log_swept_params resolves effective_space internally via
    # resolve_effective_space(args, range_overrides) rather than taking it as a
    # kwarg (a8f7f05): stub the resolver so these tests can still drive the
    # exact effective_space shape they're targeting without having to construct
    # real CLI args that happen to produce it.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        "src.hpo.hpo_param_contract.resolve_effective_space", lambda *a, **k: effective_space
    )
    log_swept_params("sh2", "linux_bugs", lambda rng: {}, seed=0, args=args, **kwargs)
    return "\n".join(r.message for r in caplog.records if "At registry default" in r.message)


def test_log_swept_params_reports_absent_structural_axes(caplog, monkeypatch):
    """A winner predating the __-namespaced param convention carries lr/bs but no
    layer_aggregation/n_layers, so sh2 silently uses 'last'/1 for the whole
    sweep: this is the line that surfaces it. Checked via the quoted dict-repr
    key ("'n_layers'"), not a bare substring: "unfrozen_layers" also falls
    back here and would otherwise false-positive a bare "n_layers" search."""
    text = _log_swept_params_at_default_text(
        caplog,
        monkeypatch,
        effective_space={},
        args=build_sweep_args("sh2", "mbert", "linux_bugs"),
        base_config={"learning_rate": 2e-5, "batch_size": 16, "pooling": "cls", "input": "full"},
    )
    assert "'layer_aggregation'" in text and "'n_layers'" in text, (
        "a partially-populated winner must have its absent structural axes reported as at registry default"
    )


def test_log_swept_params_excludes_keys_already_inherited_or_swept(caplog, monkeypatch):
    """A key already present in base_config (inherited) or effective_space
    (swept this stage) must never be reported as silently defaulting."""
    violations: list[str] = []
    text = _log_swept_params_at_default_text(
        caplog,
        monkeypatch,
        effective_space={"n_layers": [2, 3, 4]},
        args=build_sweep_args("sh2", "mbert", "linux_bugs"),
        base_config={"pooling": "cls", "input": "full", "layer_aggregation": "concat_h"},
    )
    with checked(violations, "inherited_base_config_key_not_reported"):
        if not ("'layer_aggregation'" not in text):
            violations.append("inherited_base_config_key_not_reported: an inherited (base_config) key must not be reported as at registry default")
    with checked(violations, "swept_effective_space_key_not_reported"):
        if not ("'n_layers'" not in text):
            violations.append("swept_effective_space_key_not_reported: a swept (effective_space) key must not be reported as at registry default")

    if violations:
        raise AssertionError(
            f"Validation def log_swept_params_excludes_keys_already_inherited_or_swept failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_log_swept_params_reports_nothing_for_a_complete_config(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr("src.hpo.hpo_param_contract.resolve_effective_space", lambda *a, **k: {})
    log_swept_params(
        "sh2",
        "linux_bugs",
        lambda rng: {},
        seed=0,
        args=build_sweep_args("sh2", "byt5", "linux_bugs"),
        base_config={
            "pooling": "eos",
            "input": "full",
            "layer_aggregation": "concat_h",
            "n_layers": 3,
            "learning_rate": 2e-5,
            "dropout": 0.1,
            "batch_size": 8,
            "max_seq_length": 256,
            "unfrozen_layers": 0,
            "cascade_mode": "independent",
            "child_weight": 1.0,
            "fusion_point": "pre",
            "fusion_mode": "independent",
            "model_name": "byt5",
        },
    )
    assert not any("At registry default" in r.message for r in caplog.records), (
        "a winner carrying every registry key must report nothing as at registry default"
    )
