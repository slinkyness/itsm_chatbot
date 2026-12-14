"""Tests for src/evaluation/hpo_report_ranges.py: continuous-range resolution (Q3), the
sample_abs checks and the vectorised span-ratio bootstrap CI."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from src.config.model import SUBWORD_KIND
from src.evaluation.hpo_report import Reporter
from src.evaluation.hpo_report_base import _TOP_PCT
from src.schema.hpo_report import RangeAction, ReportOptions, TrialFrames
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import fast_report_options


@pytest.fixture
def fast_opts() -> ReportOptions:
    """Small resample counts so the bootstrap/conformal paths run fast in CI."""
    return fast_report_options()


# ── Q3 continuous range (sh2) ─────────────────────


def test_range_resolution_sh2(make_trials, fast_opts):
    violations: list[str] = []
    trials = make_trials(
        reps=4, stage="sh2", family="mbert",
        continuous={"learning_rate": (1e-5, 5e-4)},
    )
    rep = Reporter.build(trials, "sh2", "multi_lang", "mbert", options=fast_opts)
    rr = rep.range_resolution()
    # sh2 has a continuous axis → at least the learning_rate row, with a valid action
    if not rr.is_empty():
        with checked(violations, "range_actions_come_from_rangeaction"):
            if not (set(rr["range_action"].unique()) <= {a.value for a in RangeAction}):
                violations.append(f"range_actions_come_from_rangeaction: range actions must come from RangeAction, got {sorted(rr['range_action'].unique())}")
        with checked(violations, "continuous_learning_rate_axis_get_range"):
            if not ("learning_rate" in rr["axis"].to_list()):
                violations.append("continuous_learning_rate_axis_get_range: the continuous learning_rate axis must get a range row")

    if violations:
        raise AssertionError(
            f"Validation def range_resolution_sh2 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_thin_continuous_axis_proposes_natural_units(make_trials, SPACES, fast_opts):
    """Fewer than 8 draws takes range_resolution's null-region path, which used to hand back the
    modelling-scale (log10) range as proposed_lo/hi while the selection code reads proposed_* in
    natural units (clf__C resolved to (-2.83, 1.14) on 2026-11-05). On every path proposed_* are
    natural units and effective_* modelling scale."""
    violations: list[str] = []
    axes = make_trials.axes("sh2")
    space = SPACES[("sh2", SUBWORD_KIND)]
    one_point = [tuple(space[a][0] if isinstance(space[a], list) else space[a] for a in axes)]
    trials = make_trials(
        reps=6, stage="sh2", family="mbert", points=one_point,
        continuous={"learning_rate": (1e-5, 5e-4)},
    )
    rep = Reporter.build(trials, "sh2", "multi_lang", "mbert", options=fast_opts)
    rr = rep.range_resolution().filter(pl.col("axis") == "learning_rate")
    row = rr.row(0, named=True) if rr.height == 1 else None
    with checked(violations, "thin_axis_gets_one_hold_row"):
        if row is None or row["range_action"] != RangeAction.HOLD.value or not row["reason"]:
            violations.append(
                "thin_axis_gets_one_hold_row: 6 draws must give one HOLD row with a reason, got "
                f"{rr.to_dicts()}"
            )
    if row is not None:
        with checked(violations, "proposed_bounds_in_natural_units"):
            if not (
                row["proposed_lo"] > 0
                and math.isclose(math.log10(row["proposed_lo"]), row["effective_lo"], abs_tol=1e-9)
                and math.isclose(math.log10(row["proposed_hi"]), row["effective_hi"], abs_tol=1e-9)
            ):
                violations.append(
                    "proposed_bounds_in_natural_units: proposed_* must be 10**effective_* on a log "
                    f"axis, got proposed=({row['proposed_lo']}, {row['proposed_hi']}) "
                    f"effective=({row['effective_lo']}, {row['effective_hi']})"
                )
        with checked(violations, "proposed_bounds_inside_sampled_range"):
            if not (1e-5 <= row["proposed_lo"] < row["proposed_hi"] <= 5e-4):
                violations.append(
                    "proposed_bounds_inside_sampled_range: the held range must be the sampled one, "
                    f"got ({row['proposed_lo']}, {row['proposed_hi']})"
                )

    if violations:
        raise AssertionError(
            f"Validation def thin_continuous_axis_proposes_natural_units failed with {len(violations)} "
            "error(s):\n" + "\n".join(violations)
        )


def test_sample_abs_covariate_and_pin(make_trials, fast_opts):
    violations: list[str] = []
    base = make_trials(reps=8, stage="sh1", family="mbert")
    runs = base.runs.with_columns(
        pl.when((pl.int_range(pl.len()) % 2) == 0).then(2000).otherwise(5000)
        .cast(pl.Float64).alias("sample_abs")
    )
    frames = TrialFrames(runs, base.metrics, base.params)
    rep = Reporter.build(frames, "sh1", "multi_lang", "mbert", options=fast_opts)
    with checked(violations, "fixture_sample_abs_vary"):
        if not (rep._prep.sample_abs_varies is True):
            violations.append("fixture_sample_abs_vary: the fixture's sample_abs must vary")
    with checked(violations, "varying_sample_abs_enter_as_covariate"):
        if not ("cov__sample_abs" in rep._prep.cov_cols):
            violations.append("varying_sample_abs_enter_as_covariate: a varying sample_abs must enter as a covariate")
    with checked(violations, "varying_sample_abs_handled_as_covariate"):
        if not (rep.confounds().filter(pl.col("column") == "sample_abs")["handling"][0] == "covary"):
            violations.append("varying_sample_abs_handled_as_covariate: a varying sample_abs must be handled as a covariate")
    # read-time pin: fewer trials, covariate gone, handling flips to "pin"
    pinned = rep.view(2000)
    with checked(violations, "pinning_sample_abs_drop_other_sizes_rows"):
        if not (pinned._prep.n < rep._prep.n):
            violations.append("pinning_sample_abs_drop_other_sizes_rows: pinning sample_abs must drop the other sizes' rows")
    with checked(violations, "pinned_sample_abs_not_covariate"):
        if not ("cov__sample_abs" not in pinned._prep.cov_cols):
            violations.append("pinned_sample_abs_not_covariate: a pinned sample_abs must not be a covariate")
    with checked(violations, "pinned_sample_abs_reported_as_pinned"):
        if not (pinned.confounds().filter(pl.col("column") == "sample_abs")["handling"][0] == "pin"):
            violations.append("pinned_sample_abs_reported_as_pinned: a pinned sample_abs must be reported as pinned")
    with checked(violations, "numerical_sample_abs_hold_rows_for_that"):
        if not (not rep.numerical(sample_abs=2000).is_empty()):
            violations.append("numerical_sample_abs_hold_rows_for_that: numerical(sample_abs=...) must hold rows for that size")

    if violations:
        raise AssertionError(
            f"Validation def sample_abs_covariate_and_pin failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── bootstrap vectorization equivalence ─────────────────────
#
# The span-ratio CI's original per-draw loop is pinned below as an independent oracle; the
# rationale is the same as for `_omega2_ci` in test_hpo_report_contrasts.py.


def _reference_span_ci(rep: Reporter, axis: str) -> tuple[float, float]:
    """The pre-vectorization `range_resolution` span-ratio bootstrap loop body, verbatim
    (only valid when `axis` is the only continuous axis on `rep`, since production shares one
    `rng` sequentially across every continuous axis in declaration order)."""
    opts = rep.options
    p = rep._prep
    rng = np.random.default_rng(opts.seed)
    y = p._y(adjusted=False)
    x = p.dm[f"cov__{axis}"].to_numpy()
    n_top = max(3, int(math.ceil(_TOP_PCT * len(x))))
    boots = np.empty(opts.n_boot)
    for i in range(opts.n_boot):
        bi = rng.integers(0, len(x), len(x))
        yt = y[bi]
        xt = x[bi]
        ti = np.argsort(yt)[-n_top:]
        tx = xt[ti]
        s = xt.max() - xt.min()
        boots[i] = (tx.max() - tx.min()) / s if s > 0 else float("nan")
    lo, hi = np.nanquantile(boots, [opts.alpha / 2, 1 - opts.alpha / 2])
    return float(lo), float(hi)


def test_range_resolution_span_ci_matches_reference_loop(make_trials):
    axis = "learning_rate"
    violations: list[str] = []
    for seed in (20260806, 7):
        with checked(violations, f"seed={seed}"):
            opts = ReportOptions(n_boot=250, seed=seed)
            trials = make_trials(
                reps=6, stage="sh2", family="mbert", continuous={axis: (1e-5, 5e-4)}, seed=1,
            )
            rep = Reporter.build(trials, "sh2", "multi_lang", "mbert", options=opts)
            # single continuous axis: rng usage lines up with the reference
            if rep._prep.continuous_axes != [axis]:
                violations.append(
                    f"seed={seed}: the fixture must have {axis} as its only continuous axis, "
                    f"got {rep._prep.continuous_axes!r}"
                )
                continue
            row = rep.range_resolution().filter(pl.col("axis") == axis).row(0, named=True)
            ref_lo, ref_hi = _reference_span_ci(rep, axis)
            for key, ref in (("span_ci_lo", ref_lo), ("span_ci_hi", ref_hi)):
                if row[key] != pytest.approx(ref, rel=1e-6, abs=1e-9, nan_ok=True):
                    violations.append(
                        f"seed={seed}: the vectorised {key} must match the reference loop, {row[key]} vs {ref}"
                    )

    if violations:
        raise AssertionError(
            f"Validation def Reporter.range_resolution (span CI) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
