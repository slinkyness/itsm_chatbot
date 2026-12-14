"""
Tests for what a transformer HPO stage logs about its own sweep, beyond the measurement
itself (probe_swept_keys and log_swept_params are tested with their module in
tests/src/hpo/test_hpo_param_contract.py).

- The per-trial line (TransformerHPOStage._log_trial_line), fed the measured sweep.
- Which registry fallbacks may be reported at which stage (hpo_search_space's
  _fallback_eligible).

format_hp, the renderer both per-trial lines share, is tested with its module in
tests/src/tracking/test_hp_log_format.py.
"""

from src.hpo.hpo_param_contract import probe_swept_keys
from src.hpo.hpo_search_space import (
    _COMBINER_AXIS_ELIGIBLE_STAGE_KINDS,
    _COMBINER_AXIS_KEYS,
    _FUSION_MODE_ELIGIBLE_STAGES,
    _FUSION_MODE_KEYS,
    _TRANSFORMER_OPEN_HP_BY_STAGE_KIND,
    _fallback_eligible,
)
from src.hpo.hpo_stage_transformer import TransformerHPOStage
from src.schema.hp_registry import HP_REGISTRY
from tests.conftest import checked
from tests.src.conftest import TRANSFORMER_SEARCH_STAGES
from tests.src.hpo.conftest import sample_hp_for

# ── the per-trial line follows the same measured sweep ───────────────────────


def test_trial_line_splits_accuracy_from_swept_params(caplog):
    """One line of f1, one of the params that vary -- and the second must carry
    the sweep, not a per-stage field list.

    Both lines arrive in ONE log record, newline-separated: _log_trial_line does that
    deliberately, so another thread's line cannot land between the two halves. Split
    on the newline rather than counting records.

    sh3 on a hierarchical corpus is the case that used to get this wrong -- it printed
    four inherited constants and omitted the conditioning axis entirely.
    """
    violations: list[str] = []
    swept = set(probe_swept_keys(sample_hp_for("sh3", "mbert", "linux_bugs"), 0))
    hp = {"learning_rate": 3.2e-5, "dropout": 0.25, "batch_size": 16,
          "max_seq_length": 128, "unfrozen_layers": 6, "cascade_mode": "independent",
          "child_weight": 1.0, "fusion_point": "post", "fusion_mode": "post"}

    with caplog.at_level("INFO"):
        TransformerHPOStage._log_trial_line(
            6, "linux_bugs", hp, 0.41, "f1_l1=0.5", 12.3, "", swept
        )

    (record,) = caplog.records
    accuracy, params = record.getMessage().split("\n")
    with checked(violations, "accuracy_part_trial_line_carry_f1_values"):
        if not ("f1_mean=0.4100" in accuracy and "f1_l1=0.5" in accuracy):
            violations.append(f"accuracy_part_trial_line_carry_f1_values: the accuracy part of the trial line must carry the F1 values, got {accuracy!r}")
    with checked(violations, "swept_axes_appear_on_params_line"):
        if not ("unfrozen=6" in params and "fusion_mode=post" in params):
            violations.append(f"swept_axes_appear_on_params_line: the swept axes must appear on the params line, got {params!r}")
    # The derived pair is rendered too, and should be: unlike the stage HEADER (which
    # separates them out as "derived from fusion_mode, not searched"), the per-trial
    # line describes one trial's actual configuration, and fusion_point/cascade_mode
    # are what the model was built with.
    with checked(violations, "trial_line_should_show_config_model"):
        if not ("fusion=post" in params and "child_cond=independent" in params):
            violations.append(f"trial_line_should_show_config_model: the trial line should show the config the model actually used, got {params!r}")
    with checked(violations, "dropout_max_seq_length_inherited_from"):
        if not ("dr=" not in params and "seq=" not in params):
            violations.append("dropout_max_seq_length_inherited_from: dropout/max_seq_length are inherited from sh2 and constant all run -- "
                f"they belong on the stage header, got {params!r}")

    if violations:
        raise AssertionError(
            f"Validation def trial_line_splits_accuracy_from_swept_params failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_trial_line_omits_the_params_line_when_nothing_is_swept(caplog):
    with caplog.at_level("INFO"):
        TransformerHPOStage._log_trial_line(6, "multi_lang", {}, 0.41, "", 12.3, "", [])
    assert len(caplog.records) == 1, "a fully-pinned run has no second line to write"


# ── which registry fallbacks may be reported, per stage ───────────────────────
#
# combiner_arch/combiner_hidden_dim are fallback-eligible only at uh2/uh3 (the only
# stages that declare or inherit them), and fusion_mode/fusion_point only on the sh*
# line (the uh* head has no fusion point, and the unfold would otherwise overwrite
# uh2's cascade_mode draw). Every other HP_REGISTRY fallback key stays eligible at
# every stage. Tested on _fallback_eligible and the derived constants directly.

_KINDS = ("subword", "byt5")


def test_combiner_axis_keys_are_only_eligible_at_uh2_uh3():
    violations: list[str] = []
    for stage in TRANSFORMER_SEARCH_STAGES:
        for kind in _KINDS:
            for key in _COMBINER_AXIS_KEYS:
                eligible = _fallback_eligible(key, stage, kind)
                if stage in ("uh2", "uh3"):
                    with checked(violations, f"eligible[{stage, kind, key!r}]"):
                        if not (eligible):
                            violations.append(f"eligible[{stage, kind, key!r}]: {key} must stay fallback-eligible at {stage}/{kind}")
                else:
                    with checked(violations, f"eligible_2[{stage, kind, key!r}]"):
                        if not (not eligible):
                            violations.append(f"eligible_2[{stage, kind, key!r}]: {key} must NOT be fallback-eligible at {stage}/{kind} -- no combiner "
                                "module exists before uh2")

    if violations:
        raise AssertionError(
            f"Validation def combiner_axis_keys_are_only_eligible_at_uh2_uh3 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_combiner_axis_eligible_stage_kinds_matches_the_registry_derivation():
    """_COMBINER_AXIS_ELIGIBLE_STAGE_KINDS must be exactly the (stage, kind)
    pairs whose cumulative open-hp set actually contains a combiner axis key
    -- confirming it's derived from _TRANSFORMER_OPEN_HP_BY_STAGE_KIND (and
    therefore from HP_REGISTRY's own `space`), not hand-duplicated."""
    violations: list[str] = []
    expected = {
        stage_kind
        for stage_kind, keys in _TRANSFORMER_OPEN_HP_BY_STAGE_KIND.items()
        if keys & _COMBINER_AXIS_KEYS
    }
    with checked(violations, "eligible_stage_kinds_match_registry"):
        if not (_COMBINER_AXIS_ELIGIBLE_STAGE_KINDS == expected):
            violations.append("eligible_stage_kinds_match_registry: the eligible stage kinds must match the registry derivation, got "
                f"{_COMBINER_AXIS_ELIGIBLE_STAGE_KINDS!r}")
    with checked(violations, "sanity_check_on_today_registry_combiner"):
        if not (expected == {("uh2", "subword"), ("uh2", "byt5"), ("uh3", "subword"), ("uh3", "byt5")}):
            violations.append("sanity_check_on_today_registry_combiner: sanity check on today's registry: combiner_arch/combiner_hidden_dim's space is "
                "uh2-only, and uh3 inherits it via PRIOR_STAGE -- if this ever fails, the registry's "
                "own combiner_arch space changed, not this test's assumption")

    if violations:
        raise AssertionError(
            f"Validation def combiner_axis_eligible_stage_kinds_matches_the_registry_derivation failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_fusion_mode_keys_are_only_eligible_on_the_shared_encoder_line():
    """fusion_mode/fusion_point describe WHERE conditioning happens inside the
    shared-encoder head (HierarchicalHead vs PostClassifierHierarchicalHead).

    The uh* line builds EnsembleHierarchicalHead instead, which has no fusion point
    at all: it always concatenates into the combiner's child input and reads its
    conditioning straight from cascade_mode, which uh2 samples in its own right.
    Falling fusion_mode back to "independent" there would log a param describing
    nothing -- and worse, would let sample_stage_hp's unfold overwrite uh2's own
    cascade_mode draw, recording fusion_mode="independent" next to cascade_mode="soft".
    That is not merely useless, it is self-contradictory.

    Second deliberate stage-restriction after the combiner axes, from the
    fusion-axis narrowing decision.
    """
    violations: list[str] = []
    for stage in TRANSFORMER_SEARCH_STAGES:
        for kind in _KINDS:
            for key in _FUSION_MODE_KEYS:
                eligible = _fallback_eligible(key, stage, kind)
                if stage in _FUSION_MODE_ELIGIBLE_STAGES:
                    with checked(violations, f"eligible[{stage, kind, key!r}]"):
                        if not (eligible):
                            violations.append(f"eligible[{stage, kind, key!r}]: {key} must stay fallback-eligible at {stage}/{kind}")
                else:
                    with checked(violations, f"eligible_2[{stage, kind, key!r}]"):
                        if not (not eligible):
                            violations.append(f"eligible_2[{stage, kind, key!r}]: {key} must NOT be fallback-eligible at {stage}/{kind} -- the uh* "
                                "line has no fusion point, and the unfold would clobber uh2's own "
                                "cascade_mode draw")

    if violations:
        raise AssertionError(
            f"Validation def fusion_mode_keys_are_only_eligible_on_the_shared_encoder_line failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unrestricted_fallback_keys_are_unaffected_at_every_stage():
    """Every HP_REGISTRY key with a fallback entry that is NOT deliberately
    stage-restricted (dropout, batch_size, layer_aggregation, cascade_mode, ...) must
    stay eligible everywhere.

    The exclusion list is built from the restriction constants themselves rather than
    hardcoded, so adding a third restricted family means declaring it once -- and, more
    to the point, so that quietly restricting a key WITHOUT declaring it still fails
    here. The restriction constants are the contract; this test enforces that nothing
    else drifts into being restricted by accident.
    """
    violations: list[str] = []
    restricted = _COMBINER_AXIS_KEYS | _FUSION_MODE_KEYS
    non_combiner_fallback_keys = [
        key for key, entry in HP_REGISTRY.items() if key not in restricted and entry.fallback
    ]
    with checked(violations, "sanity_check_there_some_unrestricted"):
        if not (non_combiner_fallback_keys):
            violations.append("sanity_check_there_some_unrestricted: sanity check: there must be some unrestricted fallback key")
    for key in non_combiner_fallback_keys:
        for stage in TRANSFORMER_SEARCH_STAGES:
            for kind in _KINDS:
                with checked(violations, f"fallback_eligible_key[{key, stage, kind!r}]"):
                    if not (_fallback_eligible(key, stage, kind)):
                        violations.append(f"fallback_eligible_key[{key, stage, kind!r}]: {key} must remain unconditionally fallback-eligible at {stage}/{kind} -- "
                            "only the combiner axes and the fusion_mode pair are stage-restricted")

    if violations:
        raise AssertionError(
            f"Validation def unrestricted_fallback_keys_are_unaffected_at_every_stage failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
