"""Tests for src/evaluation/hpo_report_levels.py: axis-level winners and verdicts (Q5),
interactions and stability (Q6/Q7)."""

from __future__ import annotations

import polars as pl
import pytest

from src.config.model import SUBWORD_KIND
from src.evaluation.hpo_report import Reporter
from src.schema.hp_registry import canon_level
from src.schema.hpo_report import LevelVerdict, ReportOptions
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import (
    axis_verdict,
    fast_report_options,
    first_string_axis,
)


@pytest.fixture
def fast_opts() -> ReportOptions:
    """Small resample counts so the bootstrap/conformal paths run fast in CI."""
    return fast_report_options()


# ── Q5 axis levels: winner = max mean, numbers present ─────────────────────


def test_axis_winner_is_max_mean(make_trials, SPACES, fast_opts):
    violations: list[str] = []
    space = SPACES[("sh1", SUBWORD_KIND)]
    axis, levels = first_string_axis(space)
    trials = make_trials(
        reps=12, sigma=0.01, stage="sh1", family="mbert",
        effects={axis: {levels[0]: 0.20}},  # level 0 clearly best
    )
    rep = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=fast_opts)
    al = rep.axis_levels().filter(pl.col("axis") == axis)
    with checked(violations, "swept_axis_get_level_rows"):
        if not (not al.is_empty()):
            violations.append("swept_axis_get_level_rows: the swept axis must get level rows")
    winner = al.filter(pl.col("is_winner"))
    with checked(violations, "exactly_one_level_winner"):
        if not (winner.height == 1):
            violations.append(f"exactly_one_level_winner: exactly one level must be the winner, got {winner.height}")
    with checked(violations, "level_with_planted_0_20_effect_win"):
        if not (winner["level"][0] == canon_level(levels[0])):
            violations.append(f"level_with_planted_0_20_effect_win: the level with the planted +0.20 effect must win, got {winner['level'][0]!r}")
    # the numbers behind the verdict are populated, not just the verdict
    missing = [c for c in ("ls_mean", "diff_vs_winner", "tukey_ci_lo", "tukey_ci_hi", "dunnett_p") if c not in al.columns]
    with checked(violations, "numbers_behind_verdict_populated_missing"):
        if not (not missing):
            violations.append(f"numbers_behind_verdict_populated_missing: the numbers behind the verdict must be populated, missing columns {missing}")
    with checked(violations, "winner_level_with_largest_ls_mean"):
        if not (al["ls_mean"].max() == pytest.approx(winner["ls_mean"][0])):
            violations.append("winner_level_with_largest_ls_mean: the winner must be the level with the largest LS-mean")
    # a 0.20 F1 separation at sigma 0.01 should read DECISIVE
    with checked(violations, "0_20_f1_separation_at_sigma_0_01_read"):
        if not (winner["axis_verdict"][0] == LevelVerdict.DECISIVE.value):
            violations.append(f"0_20_f1_separation_at_sigma_0_01_read: a 0.20 F1 separation at sigma 0.01 must read DECISIVE, got {winner['axis_verdict'][0]!r}")

    if violations:
        raise AssertionError(
            f"Validation def axis_winner_is_max_mean failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_flat_vs_underswept(make_trials, SPACES, fast_opts):
    violations: list[str] = []
    space = SPACES[("sh1", SUBWORD_KIND)]
    axis, _ = first_string_axis(space)
    # no effect, many tight replicates → equivalence asserted → FLAT
    flat = make_trials(reps=40, sigma=0.005, stage="sh1", family="mbert")
    v_flat = axis_verdict(
        Reporter.build(flat, "sh1", "multi_lang", "mbert", options=fast_opts), axis
    )
    with checked(violations, "no_effect_with_many_tight_replicates"):
        if not (v_flat == LevelVerdict.FLAT.value):
            violations.append(f"no_effect_with_many_tight_replicates: no effect with many tight replicates must be judged FLAT, got {v_flat!r}")
    # no effect but few noisy replicates → interval wider than margin → UNDERSWEPT
    thin = make_trials(reps=3, sigma=0.06, stage="sh1", family="mbert")
    v_thin = axis_verdict(
        Reporter.build(thin, "sh1", "multi_lang", "mbert", options=fast_opts), axis
    )
    with checked(violations, "no_effect_with_few_noisy_replicates_not"):
        if not (v_thin in (LevelVerdict.UNDERSWEPT.value, LevelVerdict.INSUFFICIENT.value)):
            violations.append(f"no_effect_with_few_noisy_replicates_not: no effect with few noisy replicates must not be judged FLAT or DECISIVE, got {v_thin!r}")

    if violations:
        raise AssertionError(
            f"Validation def flat_vs_underswept failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── Q6/Q7 interactions and stability ─────────────────────


def test_interaction_flags_pair_and_destabilises_axis(make_trials, SPACES, fast_opts):
    violations: list[str] = []
    space = SPACES[("sh1", SUBWORD_KIND)]
    # two plain-string axes to cross
    string_axes = [
        k for k, v in space.items()
        if isinstance(v, list) and all(isinstance(x, str) for x in v) and len(v) >= 2
        and k not in ("layer_aggregation", "n_layers")
    ]
    if len(string_axes) < 2:
        pytest.skip("need two plain-string axes to test an interaction")
    a, b = string_axes[:2]
    la, lb = space[a][0], space[b][0]
    # strong interaction: a big bump only when a==la AND b==lb, no main effects
    trials = make_trials(
        reps=12, sigma=0.01, stage="sh1", family="mbert",
        interaction=(a, la, b, lb, 0.25),
    )
    rep = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=fast_opts)
    it = rep.interactions()
    pair = it.filter(
        ((pl.col("axis_a") == a) & (pl.col("axis_b") == b))
        | ((pl.col("axis_a") == b) & (pl.col("axis_b") == a))
    )
    with checked(violations, "crossed_axis_pair_get_exactly_one"):
        if not (pair.height == 1):
            violations.append(f"crossed_axis_pair_get_exactly_one: the crossed axis pair must get exactly one interaction row, got {pair.height}")
    with checked(violations, "planted_0_25_interaction_flagged"):
        if not (bool(pair["interacts"][0]) is True):
            violations.append("planted_0_25_interaction_flagged: a planted 0.25 interaction must be flagged")
    # the winner of at least one of the two axes flips across the partner → UNSTABLE somewhere
    sw = rep.stable_winners()
    with checked(violations, "stability_table_hold_rows"):
        if not (not sw.is_empty()):
            violations.append("stability_table_hold_rows: the stability table must hold rows")
    with checked(violations, "strong_interaction_make_some_axis_winner"):
        if not ((~sw["winner_holds"]).any()):
            violations.append("strong_interaction_make_some_axis_winner: a strong interaction must make some axis winner unstable across its partner")

    if violations:
        raise AssertionError(
            f"Validation def interaction_flags_pair_and_destabilises_axis failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
