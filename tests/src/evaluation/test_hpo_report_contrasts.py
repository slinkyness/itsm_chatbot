"""Tests for src/evaluation/hpo_report_contrasts.py: power (Q2), LS means against raw means,
and the vectorised omega squared bootstrap CI."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.config.model import SUBWORD_KIND
from src.evaluation.hpo_report import Reporter
from src.evaluation.hpo_report_design import _onehot, _rss, _stack
from src.evaluation.hpo_report_noise import _partial_omega2
from src.schema.hpo_report import ReportOptions
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import (
    build_frames,
    fast_report_options,
    first_string_axis,
)


@pytest.fixture
def fast_opts() -> ReportOptions:
    """Small resample counts so the bootstrap/conformal paths run fast in CI."""
    return fast_report_options()


# ── Q2 power ─────────────────────


def test_power_reports_effect_class_and_bool(make_trials, fast_opts):
    violations: list[str] = []
    trials = make_trials(reps=10, stage="sh1", family="mbert")
    pw = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=fast_opts).power_sufficiency()
    with checked(violations, "power_table_hold_rows"):
        if not (not pw.is_empty()):
            violations.append("power_table_hold_rows: the power table must hold rows")
    with checked(violations, "effect_classes_use_four_documented_names"):
        if not (set(pw["effect_class"].unique()) <= {"negligible", "small", "medium", "large"}):
            violations.append("effect_classes_use_four_documented_names: effect classes must use the four documented names, got "
                f"{sorted(pw['effect_class'].unique())}")
    with checked(violations, "powered_medium_boolean"):
        if not (pw["powered_medium"].dtype == pl.Boolean):
            violations.append(f"powered_medium_boolean: powered_medium must be a boolean, got {pw['powered_medium'].dtype}")
    with checked(violations, "power_probability_0_1"):
        if not (pw["power_medium"].is_between(0.0, 1.0).all()):
            violations.append("power_probability_0_1: power must be a probability in [0, 1]")

    if violations:
        raise AssertionError(
            f"Validation def power_reports_effect_class_and_bool failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ls_mean_differs_from_raw_on_unbalanced(fast_opts):
    # pooling x input, layer axes held constant; input has a real effect and the (mean,*) points
    # are unbalanced toward the good input → pooling=mean's raw marginal mean is inflated vs its
    # equal-weight LS-mean.
    violations: list[str] = []
    rng = np.random.default_rng(0)
    reps_map = {("mean", "full"): 14, ("mean", "truncated"): 3,
                ("cls", "full"): 7, ("cls", "truncated"): 7}
    rows = []
    for (pool, inp), k in reps_map.items():
        for r in range(k):
            f1 = 0.30 + (0.10 if inp == "full" else 0.0) + rng.normal(0, 0.01)
            rows.append(dict(
                run_id=f"{pool}-{inp}-{r}", model_family="mbert", model_name="mbert",
                corpus="multi_lang", stage="sh1",
                metrics={"f1__global__all__m": f1},
                params={"model__pool": pool, "model__input": inp,
                        "model__layer_agg": "last", "model__n_layers": "1"},
            ))
    rep = Reporter.build(build_frames(rows), "sh1", "multi_lang", "mbert", options=fast_opts)
    al = rep.axis_levels().filter((pl.col("axis") == "pooling") & (pl.col("level") == "mean"))
    with checked(violations, "level_get_one_row"):
        if not (al.height == 1):
            violations.append(f"level_get_one_row: the level must get one row, got {al.height}")
    row = al.row(0, named=True)
    # raw (frequency-weighted, dominated by the 14 good-input trials) sits clearly above the
    # equal-weight LS-mean
    with checked(violations, "on_unbalanced_data_raw_mean_sit_above"):
        if not (row["raw_mean"] - row["ls_mean"] > 0.01):
            violations.append("on_unbalanced_data_raw_mean_sit_above: on unbalanced data the raw mean must sit above the equal-weight LS-mean, got "
                f"{row['raw_mean']} vs {row['ls_mean']}")

    if violations:
        raise AssertionError(
            f"Validation def ls_mean_differs_from_raw_on_unbalanced failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── bootstrap vectorization equivalence ─────────────────────
#
# `_omega2_ci` and `range_resolution`'s span-ratio CI were rewritten from a per-draw Python
# loop (one `lstsq`/`matrix_rank` or resample+argsort per bootstrap iteration) to a batched
# numpy computation over all `n_boot` draws at once, for speed. These two tests pin the
# ORIGINAL loop bodies here as an independent oracle (not imported from production, so a
# future edit to the vectorized code can't silently drag the reference along with it) and
# assert the production methods still return the same numbers.


def _reference_omega2_ci(rep: Reporter, axis: str) -> tuple[float, float]:
    """The pre-vectorization `_omega2_ci` loop body, verbatim."""
    opts = rep.options
    p = rep._prep
    rng = np.random.default_rng(opts.seed)
    n = p.n
    y = p._y(adjusted=False)
    this = _onehot(p.dm[f"ax__{axis}"].to_numpy())
    base = _stack([np.ones((n, 1)), p._adjust_block(exclude_axis=axis)], n)
    full = np.column_stack([base, this])
    vals = np.empty(opts.n_boot)
    for i in range(opts.n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        rss_reduced = _rss(base[idx], yb)
        rss_full = _rss(full[idx], yb)
        ss = max(0.0, rss_reduced - rss_full)
        rank = int(np.linalg.matrix_rank(full[idx]))
        df_err = max(1, n - rank)
        ms = rss_full / df_err
        vals[i] = _partial_omega2(ss, this.shape[1], ms, n)
    lo, hi = np.quantile(vals, [opts.alpha / 2, 1 - opts.alpha / 2])
    return float(lo), float(hi)


def test_omega2_ci_matches_reference_loop(make_trials, SPACES, fast_opts):
    space = SPACES[("sh1", SUBWORD_KIND)]
    axis, levels = first_string_axis(space)
    trials = make_trials(
        reps=12, sigma=0.03, stage="sh1", family="mbert",
        effects={axis: {levels[0]: 0.10}},
    )
    violations: list[str] = []
    for seed in (20260806, 7):
        with checked(violations, f"seed={seed}"):
            opts = ReportOptions(n_boot=250, seed=seed)
            rep = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=opts)
            lo, hi = rep._omega2_ci(axis)
            ref_lo, ref_hi = _reference_omega2_ci(rep, axis)
            if lo != pytest.approx(ref_lo, rel=1e-6, abs=1e-9):
                violations.append(f"seed={seed}: the vectorised omega2 CI low must match the reference loop, {lo} vs {ref_lo}")
            if hi != pytest.approx(ref_hi, rel=1e-6, abs=1e-9):
                violations.append(f"seed={seed}: the vectorised omega2 CI high must match the reference loop, {hi} vs {ref_hi}")

    if violations:
        raise AssertionError(
            f"Validation def Reporter._omega2_ci failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
