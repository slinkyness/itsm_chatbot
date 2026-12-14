"""Tests for src/evaluation/stats_utils.py: the shared Holm-Bonferroni helper and the
studentized maximum modulus quantile."""

import math

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.evaluation.stats_utils import holm_correct, smm_quantile
from tests.conftest import checked


def test_smm_quantile_with_one_variate_is_the_t_quantile():
    violations: list[str] = []
    for df in (2.0, 4.7, 30.0):
        want = float(stats.t.ppf(0.975, df))
        got = smm_quantile(1, df)
        with checked(violations, f"k1_df{df}"):
            if got != want:
                violations.append(f"k1_df{df}: k=1 must be the two-sided t quantile {want}, got {got}")
    if violations:
        raise AssertionError(
            f"Validation def smm_quantile_with_one_variate_is_the_t_quantile failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_smm_quantile_approaches_the_normal_limit_at_large_df():
    """With S fixed at 1 the coverage is (2 Phi(c) - 1)^k, solvable in closed form."""
    violations: list[str] = []
    for k in (2, 3, 5):
        want = float(stats.norm.ppf((1 + 0.95 ** (1 / k)) / 2))
        got = smm_quantile(k, 1e6)
        with checked(violations, f"limit_k{k}"):
            if not math.isclose(got, want, abs_tol=1e-3):
                violations.append(f"limit_k{k}: expected about {want} at df 1e6, got {got}")
    if violations:
        raise AssertionError(
            f"Validation def smm_quantile_approaches_the_normal_limit_at_large_df failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_smm_quantile_coverage_by_monte_carlo():
    """Simulated max |Z_i| / S falls below the quantile in 95% of draws, at small and fractional df."""
    violations: list[str] = []
    rng = np.random.default_rng(20261128)
    draws = 400_000
    for k, df in ((2, 4.0), (3, 2.6), (4, 9.0)):
        c = smm_quantile(k, df)
        z = np.abs(rng.standard_normal((draws, k))).max(axis=1)
        s = np.sqrt(rng.chisquare(df, draws) / df)
        cover = float(np.mean(z <= c * s))
        se = math.sqrt(0.95 * 0.05 / draws)
        with checked(violations, f"coverage_k{k}_df{df}"):
            if abs(cover - 0.95) > 4 * se:
                violations.append(f"coverage_k{k}_df{df}: simulated coverage {cover:.5f} at c={c:.4f}, expected 0.95 within {4 * se:.5f}")
        with checked(violations, f"between_t_and_bonferroni_k{k}_df{df}"):
            lo, hi = stats.t.ppf(0.975, df), stats.t.ppf(1 - 0.025 / k, df)
            if not (lo < c < hi):
                violations.append(f"between_t_and_bonferroni_k{k}_df{df}: {c} must lie between t {lo} and Bonferroni {hi}")
    if violations:
        raise AssertionError(
            f"Validation def smm_quantile_coverage_by_monte_carlo failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_holm_correct_matches_statsmodels_for_three_known_pvalues():
    pvals = [0.001, 0.02, 0.04]
    expected = multipletests(pvals, alpha=0.05, method="holm")[1].tolist()
    got = holm_correct(pvals)
    assert got == expected, (
        f"Holm correction must match statsmodels' values, got {got!r}, want {expected!r}"
    )


def test_holm_correct_is_nan_safe_and_excludes_nan_from_correction():
    violations: list[str] = []
    pvals = [0.01, float("nan"), 0.02]
    finite = [p for p in pvals if not math.isnan(p)]
    finite_expected = multipletests(finite, alpha=0.05, method="holm")[1].tolist()
    got = holm_correct(pvals)
    with checked(violations, "nan_value_stay_nan"):
        if not (math.isnan(got[1])):
            violations.append(f"nan_value_stay_nan: a NaN p-value must stay NaN, got {got[1]!r}")
    with checked(violations, "nans_excluded_from_correction"):
        if not math.isclose(got[0], finite_expected[0]):
            violations.append(f"nans_excluded_from_correction: NaNs must be excluded from the correction, got {got[0]!r}, want {finite_expected[0]!r}")
    with checked(violations, "nans_excluded_from_correction_2"):
        if not math.isclose(got[2], finite_expected[1]):
            violations.append(f"nans_excluded_from_correction_2: NaNs must be excluded from the correction, got {got[2]!r}, want {finite_expected[1]!r}")

    if violations:
        raise AssertionError(
            f"Validation def holm_correct_is_nan_safe_and_excludes_nan_from_correction failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
