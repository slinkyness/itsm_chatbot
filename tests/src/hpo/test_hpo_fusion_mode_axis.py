"""
Tests for the narrowed sh3 conditioning axis: `fusion_mode`.

Until 2026-09-04 sh3 drew `fusion_point` and `cascade_mode` independently and then
overwrote the invalid combinations, which spent half the stage budget on one cell and
left the two axes rank-deficient. It now draws one three-level axis and DERIVES the
pair.

What these pin, in order of how quietly each would break:

  1. `hard` is never drawn: the exclusion is only enforceable at the sampler, and a
     regression would silently spend budget on a level the thesis says was never
     evaluated.
  2. Every emitted (fusion_point, cascade_mode) pair is one the model config accepts.
  3. The unfold and the Reporter's fold are actual inverses, so pre- and post-cutover
     runs land on the same axis.
  4. A flat corpus keeps cascade_mode and drops fusion_point: the asymmetry
     _C_PARAMS_HIERARCHICAL encodes.
  5. Pinning fusion_mode on the CLI pins the derived pair with it. The model config
     consumes the pair, so a label-only pin silently trains a different architecture
     from the one MLflow records.
"""

import argparse
import random
from collections import Counter

import polars as pl
import pytest

from src.config.model import FAMILY_KIND, CascadeMode, FusionMode
from src.evaluation.hpo_report_prepare import _derive_fusion_mode
from src.hpo.hpo_search_space import sample_stage_hp, stage_space
from src.schema.hp_registry import EXCLUDED_FROM_EVALUATION, excluded_for, unfold_fusion_mode
from src.schema.training import TransformerEncoderConfig
from tests.conftest import checked


def _args(stage="sh3", family="xlmr", corpus="linux_bugs", fixed_params=None, drop_params=None):
    return argparse.Namespace(
        stage=stage, family=family, corpus=corpus,
        sweep_params=None, fixed_params=fixed_params, drop_params=drop_params, clip_ranges=None,
        # sample_stage_hp reads args.kind (resolved once by transformer_hpo.py's
        # resolve_training_envelope in real CLI runs) rather than re-deriving
        # FAMILY_KIND[args.family] itself.
        kind=FAMILY_KIND[family],
    )


def _draws(n=900, **kw):
    args = _args(**kw)
    rng = random.Random(0)
    return [sample_stage_hp(args, rng) for _ in range(n)]


# ── the draw itself ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("family", ["xlmr", "byt5"])
def test_fusion_mode_is_drawn_uniformly_over_three_levels(family):
    """The point of collapsing the two axes into one: each conditioning mechanism
    gets a third of the budget instead of 50/17/17/17."""
    violations: list[str] = []
    counts = Counter(hp["fusion_mode"] for hp in _draws(family=family))
    with checked(violations, "fusion_mode_drawn_over_exactly_three"):
        if not (set(counts) == set(("independent", "soft", "post"))):
            violations.append(f"fusion_mode_drawn_over_exactly_three: fusion_mode must be drawn over exactly its three levels, got {sorted(counts)}")
    for level, n in counts.items():
        with checked(violations, f"0_28[{(level, n)!r}]"):
            if not (0.28 < n / 900 < 0.39):
                violations.append(f"0_28[{(level, n)!r}]: {level} got {n / 900:.3f} of draws, expected ~1/3")

    if violations:
        raise AssertionError(
            f"Validation def fusion_mode_is_drawn_uniformly_over_three_levels failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize("family", ["xlmr", "byt5"])
def test_one_hot_cascade_mode_is_never_drawn(family):
    """`hard` is EXCLUDED_FROM_EVALUATION: supported in code, outside the sweep.

    The literal still declares it and both head implementations still branch on it, so
    a regression here produces no error anywhere: trials would simply start exploring
    a level the write-up states was never evaluated.
    """
    violations: list[str] = []
    with checked(violations, "literal_keep_hard_this_sweep_exclusion"):
        if not ("hard" in CascadeMode.__args__):
            violations.append("literal_keep_hard_this_sweep_exclusion: the literal must keep 'hard' — this is a sweep exclusion, not a removal")
    with checked(violations, "one_hot_hard_cascade_mode_never_drawable"):
        if not ("hard" not in FusionMode.__args__):
            violations.append("one_hot_hard_cascade_mode_never_drawable: the one-hot 'hard' cascade mode must never be a drawable fusion_mode")
    drawn = {hp["cascade_mode"] for hp in _draws(family=family)}
    with checked(violations, "drew_excluded_level"):
        if not (drawn <= {"independent", "soft"}):
            violations.append(f"drew_excluded_level: drew an excluded level: {drawn}")

    if violations:
        raise AssertionError(
            f"Validation def one_hot_cascade_mode_is_never_drawn failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize("family", ["xlmr", "byt5"])
def test_every_drawn_pair_is_accepted_by_the_model_config(family):
    """TransformerEncoderConfig rejects fusion_point="post" with a non-independent
    cascade_mode. Under the old collapse that was a real risk corrected after the
    fact; under the unfold it should be unreachable by construction. Assert it, since
    "unreachable" is exactly the kind of claim that rots."""
    for hp in _draws(family=family, corpus="linux_bugs"):
        # levels/cascade/num_classes are derived from `corpus` in __post_init__, and
        # model_name is the FAMILY key, not an HF checkpoint id - the same path
        # transformer_worker._build_family_config takes.
        TransformerEncoderConfig(
            corpus="linux_bugs",
            model_name="xlmr" if family == "xlmr" else "byt5",
            cascade_mode=hp["cascade_mode"],
            fusion_point=hp["fusion_point"],
        )


def test_flat_corpus_keeps_cascade_mode_and_drops_fusion_point():
    """The asymmetry _C_PARAMS_HIERARCHICAL encodes: "independent" is a true statement
    about a flat corpus's architecture and is logged; fusion_point has no referent
    without a second head and is omitted entirely, not defaulted."""
    violations: list[str] = []
    hp = _draws(n=1, corpus="multi_lang")[0]
    with checked(violations, "flat_corpus_force_fusion_mode"):
        if not (hp["fusion_mode"] == "independent"):
            violations.append(f"flat_corpus_force_fusion_mode: a flat corpus must force fusion_mode independent, got {hp['fusion_mode']!r}")
    with checked(violations, "flat_corpus_keep_cascade_mode"):
        if not (hp["cascade_mode"] == "independent"):
            violations.append(f"flat_corpus_keep_cascade_mode: a flat corpus must keep cascade_mode independent, got {hp['cascade_mode']!r}")
    for absent in ("fusion_point", "child_weight", "parent_signal"):
        with checked(violations, f"absent[{absent!r}]"):
            if not (absent not in hp):
                violations.append(f"absent[{absent!r}]: {absent} must be omitted on a flat corpus, not defaulted")

    if violations:
        raise AssertionError(
            f"Validation def flat_corpus_keeps_cascade_mode_and_drops_fusion_point failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── pinning fusion_mode from the CLI ─────────────────────────────────────────


@pytest.mark.parametrize("mode", ["independent", "soft", "post"])
def test_pinned_fusion_mode_pins_the_derived_pair_on_every_draw(mode):
    """`--fixed_params fusion_mode=X` is applied after the unfold, so it used to replace
    only the LABEL: ~2/3 of trials logged fusion_mode=X but trained whichever
    (fusion_point, cascade_mode) the discarded random draw had unfolded to. The model
    config reads the pair, never fusion_mode, so the run was mislabelled AND
    uncontrolled. Every draw must now carry the pair that belongs to the pinned level."""
    violations: list[str] = []
    expected = unfold_fusion_mode(mode)
    for hp in _draws(n=300, fixed_params=[f"fusion_mode={mode}"]):
        with checked(violations, f"pinned_fusion_mode_hold_on_every_draw[{hp!r}]"):
            if not (hp["fusion_mode"] == mode):
                violations.append(f"pinned_fusion_mode_hold_on_every_draw[{hp!r}]: a pinned fusion_mode must hold on every draw, got {hp['fusion_mode']!r}")
        with checked(violations, f"fusion_mode_pinned[{hp!r}]"):
            if not ({k: hp[k] for k in ("fusion_point", "cascade_mode")} == expected):
                violations.append(f"fusion_mode_pinned[{hp!r}]: fusion_mode pinned to {mode!r} but trained {hp['fusion_point']}/{hp['cascade_mode']}")

    if violations:
        raise AssertionError(
            f"Validation def pinned_fusion_mode_pins_the_derived_pair_on_every_draw failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_an_explicit_pair_pin_still_beats_the_pinned_fusion_mode():
    """The documented precedence: a pin on a derived key is the most explicit statement
    there is, so it overrides what the pinned fusion_mode unfolds to."""
    draws = _draws(
        n=50,
        fixed_params=["fusion_mode=independent", "fusion_point=post", "cascade_mode=independent"],
    )
    assert {(hp["fusion_point"], hp["cascade_mode"]) for hp in draws} == {("post", "independent")}, (
        "an explicit pin of the derived pair must beat the pinned fusion_mode"
    )


def test_pinned_unknown_fusion_mode_fails_loudly():
    """A typo (or the excluded `hard`) used to be silently logged as the label while a
    random draw trained. unfold_fusion_mode raising is the intended loud failure, and it
    happens during the launch-time probe draws, before any trial trains."""
    with pytest.raises(ValueError, match="Unknown fusion_mode"):
        _draws(n=1, fixed_params=["fusion_mode=hard"])


def test_drop_params_fusion_mode_follows_the_inherited_value():
    """--drop_params pins a key to its base_config value through the same fixed_overrides
    path, so the pair must follow that value too."""
    violations: list[str] = []
    args = _args(drop_params=["fusion_mode"])
    rng = random.Random(0)
    for _ in range(100):
        hp = sample_stage_hp(args, rng, base_config={"fusion_mode": "post"})
        with checked(violations, f"dropped_fusion_mode_follow_inherited[{_!r}]"):
            if not (hp["fusion_mode"] == "post"):
                violations.append(f"dropped_fusion_mode_follow_inherited[{_!r}]: a dropped fusion_mode must follow the inherited value, got {hp['fusion_mode']!r}")
        with checked(violations, f"derived_pair_follow_inherited_fusion[{_!r}]"):
            if not ((hp["fusion_point"], hp["cascade_mode"]) == ("post", "independent")):
                violations.append(f"derived_pair_follow_inherited_fusion[{_!r}]: the derived pair must follow the inherited fusion_mode, got {(hp['fusion_point'], hp['cascade_mode'])!r}")

    if violations:
        raise AssertionError(
            f"Validation def drop_params_fusion_mode_follows_the_inherited_value failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_pinning_fusion_mode_on_a_flat_corpus_keeps_the_corpus_force():
    """multi_lang has no hierarchy edge, so "independent" is what it architecturally is
    (corpus_force); a pin is not consulted for the unfold there. Behaviour is unchanged by
    the pinned-pair fix: cascade_mode stays independent and fusion_point stays omitted,
    whatever level is pinned."""
    violations: list[str] = []
    for mode in ("independent", "soft"):
        for hp in _draws(n=50, corpus="multi_lang", fixed_params=[f"fusion_mode={mode}"]):
            with checked(violations, f"flat_corpus_keep_cascade_mode[{mode, hp!r}]"):
                if not (hp["cascade_mode"] == "independent"):
                    violations.append(f"flat_corpus_keep_cascade_mode[{mode, hp!r}]: a flat corpus must keep cascade_mode independent, got {hp['cascade_mode']!r}")
            with checked(violations, f"flat_corpus_has_no_fusion_point[{mode, hp!r}]"):
                if not ("fusion_point" not in hp):
                    violations.append(f"flat_corpus_has_no_fusion_point[{mode, hp!r}]: a flat corpus has no fusion_point, got {hp!r}")

    if violations:
        raise AssertionError(
            f"Validation def pinning_fusion_mode_on_a_flat_corpus_keeps_the_corpus_force failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sh3_space_declares_fusion_mode_and_not_the_derived_pair():
    violations: list[str] = []
    for kind in ("subword", "byt5"):
        space = stage_space("sh3", kind)
        with checked(violations, f"sh3_declare_fusion_mode[{kind!r}]"):
            if not ("fusion_mode" in space):
                violations.append(f"sh3_declare_fusion_mode[{kind!r}]: sh3 must declare fusion_mode, got {sorted(space)}")
        with checked(violations, f"derived_pair_not_also_declared_as_axes[{kind!r}]"):
            if not ("fusion_point" not in space and "cascade_mode" not in space):
                violations.append(f"derived_pair_not_also_declared_as_axes[{kind!r}]: the derived pair must not also be declared as axes -- that is the "
                    f"rank-deficiency this change removes, got {sorted(space)}")

    if violations:
        raise AssertionError(
            f"Validation def sh3_space_declares_fusion_mode_and_not_the_derived_pair failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── unfold / fold are inverses ───────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["independent", "soft", "post"])
def test_fold_inverts_unfold(mode):
    """History logged before fusion_mode existed carries only the pair. If these two
    ever disagree, pre-cutover sh3 trials silently drop out of every report on the
    complete-case filter -- an empty stage, not an error."""
    pair = unfold_fusion_mode(mode)
    folded = _derive_fusion_mode(pl.DataFrame([{"run_id": "r1", **pair}]))
    assert folded["fusion_mode"].to_list() == [mode], (
        f"folding the unfolded pair must give back fusion_mode {mode!r}, got "
        f"{folded['fusion_mode'].to_list()}"
    )


def test_fold_reads_the_stored_param_names_too():
    """fusion_point/cascade_mode are no longer declared sh3 axes, so _prepare pivots
    them under their model__ names rather than the canonical ones."""
    folded = _derive_fusion_mode(
        pl.DataFrame([{"run_id": "r1", "model__fusion_point": "pre",
                       "model__cascade_mode": "soft"}])
    )
    assert folded["fusion_mode"].to_list() == ["soft"], (
        "fold must read the derived pair (incl. stored param names) and never overwrite a logged "
        f"fusion_mode, got {folded['fusion_mode'].to_list()}"
    )


def test_fold_preserves_historical_hard_as_a_fourth_level():
    """Those trials happened. Coercing them onto one of the three current levels
    would fabricate history rather than migrate it."""
    folded = _derive_fusion_mode(
        pl.DataFrame([{"run_id": "r1", "model__fusion_point": "pre",
                       "model__cascade_mode": "hard"}])
    )
    assert folded["fusion_mode"].to_list() == ["hard"], (
        "a historical hard cascade must fold to a fourth level 'hard', got "
        f"{folded['fusion_mode'].to_list()}"
    )


def test_fold_never_overwrites_a_logged_fusion_mode():
    """A run that logged the axis itself is authoritative over anything reconstructed
    from its own derived outputs."""
    folded = _derive_fusion_mode(
        pl.DataFrame([{"run_id": "r1", "fusion_mode": "soft",
                       "fusion_point": "post", "cascade_mode": "independent"}])
    )
    assert folded["fusion_mode"].to_list() == ["soft"], (
        "fold must read the derived pair (incl. stored param names) and never overwrite a logged "
        f"fusion_mode, got {folded['fusion_mode'].to_list()}"
    )


def test_unfold_rejects_an_unknown_level():
    """Can only come from a --fixed_params typo or Literal/registry drift. Both are
    better loud than defaulted."""
    with pytest.raises(ValueError, match="Unknown fusion_mode"):
        unfold_fusion_mode("hard")


# ── the exclusion register ───────────────────────────────────────────────────


def test_hard_exclusion_is_not_claimed_on_a_flat_corpus():
    """cascade_mode is structurally forced on multi_lang, so `hard` was never on the
    table there. Reporting the narrowing anyway would overstate what it cost."""
    violations: list[str] = []
    with checked(violations, "hard_exclusion_claimed_on_hierarchical"):
        if not ("cascade_mode=hard" in excluded_for("sh3", "linux_bugs")):
            violations.append("hard_exclusion_claimed_on_hierarchical: the hard exclusion must be claimed on a hierarchical corpus")
    with checked(violations, "hard_exclusion_not_claimed_on_flat"):
        if not ("cascade_mode=hard" not in excluded_for("sh3", "multi_lang")):
            violations.append("hard_exclusion_not_claimed_on_flat: the hard exclusion must not be claimed on a flat corpus")

    if violations:
        raise AssertionError(
            f"Validation def hard_exclusion_is_not_claimed_on_a_flat_corpus failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_cross_backbone_exclusion_is_corpus_independent():
    """Unlike the cascade one, it has nothing to do with a hierarchy edge."""
    violations: list[str] = []
    for corpus in ("linux_bugs", "multi_lang"):
        with checked(violations, f"cross_backbone_exclusion_apply[{corpus!r}]"):
            if not ("head_families=cross_backbone" in excluded_for("uh2", corpus)):
                violations.append(f"cross_backbone_exclusion_apply[{corpus!r}]: the cross-backbone exclusion must apply to {corpus}")
    with checked(violations, "sh1_has_no_exclusions"):
        if not (excluded_for("sh1", "linux_bugs") == []):
            violations.append("sh1_has_no_exclusions: sh1 has no exclusions")

    if violations:
        raise AssertionError(
            f"Validation def cross_backbone_exclusion_is_corpus_independent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_every_exclusion_states_how_to_re_enable_it():
    """The register exists so a narrowing stays visible and reversible; a row without
    a route back is just a deletion with extra steps."""
    violations: list[str] = []
    for key, entry in EXCLUDED_FROM_EVALUATION.items():
        with checked(violations, f"entry_reenable[{(key, entry)!r}]"):
            if not (entry.reenable and entry.doc and entry.scope):
                violations.append(f"entry_reenable[{(key, entry)!r}]: " + str(key))
        with checked(violations, f"entry_reason_has_narrowing[{(key, entry)!r}]"):
            if not ("narrowing" in entry.reason):
                violations.append(f"entry_reason_has_narrowing[{(key, entry)!r}]: {key}: the reason must record a scope decision, never a measured outcome")

    if violations:
        raise AssertionError(
            f"Validation def every_exclusion_states_how_to_re_enable_it failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
