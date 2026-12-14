"""
stats_utils.py: small, import-light statistical helpers shared across the
evaluation package (model_significance.py, model_bootstrap.py, hpo_report.py, the agent KPI harness and the
System One benchmark) without either one depending on the other.
"""

import math
from typing import Optional, Sequence

import numpy as np
from scipy import integrate, optimize
from scipy.stats import chi2, norm
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests

from src.schema.display_names import ALPHA

# Mass of the scale variable S left outside the integration range on each side.
_SMM_TAIL = 1e-12


def smm_quantile(k: int, df: float, alpha: float = ALPHA) -> float:
    """Upper `alpha` point c of the studentized maximum modulus distribution with `k`
    variates and `df` degrees of freedom (df may be fractional): the c with
    P(max_i |Z_i| <= c * S) = 1 - alpha, Z_1..Z_k iid standard normal and independent of
    S = sqrt(chi2_df / df). That is
        integral over s of (2 * Phi(c * s) - 1)^k * f_S(s) ds = 1 - alpha,
    computed with quad and solved with brentq (scipy has no quantile for it). Dunnett's T3
    critical value for k comparisons at one comparison's Welch-Satterthwaite df. With k = 1
    it is the two-sided t quantile, returned directly."""
    if k < 1 or df <= 0:
        raise ValueError(f"smm_quantile needs k >= 1 and df > 0, got k={k}, df={df}")
    if k == 1:
        return float(t_dist.ppf(1 - alpha / 2, df))
    lo_s = math.sqrt(chi2.ppf(_SMM_TAIL, df) / df)
    hi_s = math.sqrt(chi2.ppf(1 - _SMM_TAIL, df) / df)

    def coverage(c: float) -> float:
        def integrand(s: float) -> float:
            return float((2 * norm.cdf(c * s) - 1) ** k * chi2.pdf(df * s * s, df) * 2 * df * s)

        return float(integrate.quad(integrand, lo_s, hi_s, points=[1.0], limit=200)[0])

    # Bracket: no wider than the t quantile, no wider than Bonferroni's (Sidak's inequality).
    lo_c = float(t_dist.ppf(1 - alpha / 2, df))
    hi_c = float(t_dist.ppf(1 - alpha / (2 * k), df)) * 1.01
    return float(optimize.brentq(lambda c: coverage(c) - (1 - alpha), lo_c, hi_c, xtol=1e-10))


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """The q-th percentile (0 <= q <= 100, numpy's default linear interpolation); None for an
    empty input rather than raising, since every caller's summary field is optional."""
    return float(np.percentile(values, q)) if len(values) else None


def boot_weights(rng: np.random.Generator, n_boot: int, n: int) -> np.ndarray:
    """`n_boot` bootstrap-resample row-weight vectors over `n` original rows, drawn from one
    `rng.integers` call so the underlying bit stream matches `n_boot` sequential single-draw
    calls (see `tests/src/evaluation/test_hpo_report.py`'s equivalence test). Built via
    `np.bincount` on a flattened (draw, row) index rather than `np.add.at`, which does an unbuffered
    element-by-element scatter-add and is known to scale badly: `bincount` is a single
    vectorized histogram pass and is dramatically faster at real trial-history sizes.
    Shared by hpo_report (omega-squared CIs) and significance (macro-F1 bootstrap)."""
    idx = rng.integers(0, n, size=(n_boot, n))
    rows: np.ndarray = np.repeat(np.arange(n_boot), n)
    flat = rows * n + idx.ravel()
    return np.bincount(flat, minlength=n_boot * n).astype(np.float64).reshape(n_boot, n)


def holm_correct(pvals: list[float], alpha: float = ALPHA) -> list[float]:
    """Holm-Bonferroni-corrected p-values for one family, NaN-safe: NaNs are
    excluded from the correction and passed through unchanged, never treated
    as p=0 or p=1, which would silently distort every OTHER p-value's Holm
    step over a comparison that was never really tested (e.g. a misaligned
    pair, or a single-level axis's undefined F-test)."""
    arr: np.ndarray = np.asarray(pvals, dtype=float)
    finite = np.isfinite(arr)
    out = arr.copy()
    if finite.sum() > 0:
        out[finite] = multipletests(arr[finite], alpha=alpha, method="holm")[1]
    return out.tolist()
