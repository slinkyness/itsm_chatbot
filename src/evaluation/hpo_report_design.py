"""src/evaluation/hpo_report_design.py: design-matrix primitives of the HPO Reporter.

Least-squares RSS, drop-first one-hot blocks, the covariate basis (centred cubic B-spline where
the data carry one, else the linear and quadratic pair), the axis x covariate heterogeneity
columns and their Holm-gated selection, and the covariate adjustment of a response. numpy in,
numpy out; `hpo_report_noise` and `hpo_report_prepare` build the noise floor and the prepared
design on top of them.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import f as f_dist
from sklearn.preprocessing import SplineTransformer

from src.evaluation.stats_utils import holm_correct
from src.schema.hp_registry import is_log_scale

# A design point needs at least this many replicates to contribute a within-point error term.
_MIN_REPS = 2


def _rss(design: np.ndarray, y: np.ndarray) -> float:
    """Residual sum of squares of the least-squares fit y ~ design (intercept assumed already
    columned in). rcond=None uses the stable default cutoff; a rank-deficient design still
    yields the correct minimum-norm RSS, which is what the Type-II full-vs-reduced difference
    needs (invariant to which collinear column is dropped)."""
    if design.shape[1] == 0:
        resid = y - y.mean()
        return float(resid @ resid)
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    return float(resid @ resid)


def _stack(blocks: list[np.ndarray], n: int) -> np.ndarray:
    """Column-stack the non-empty 2-D blocks, or an (n, 0) matrix when there are none."""
    kept = [b for b in blocks if b.ndim == 2 and b.shape[1] > 0]
    return np.column_stack(kept) if kept else np.empty((n, 0))


def _onehot(values: np.ndarray) -> np.ndarray:
    """Drop-first one-hot of a categorical vector. Empty (n,0) block for a single-level axis,
    it contributes no columns and no degrees of freedom, the honest encoding of "nothing to
    compare"."""
    cats = sorted({str(v) for v in values})
    if len(cats) <= 1:
        return np.empty((len(values), 0))
    cols = [(values.astype(str) == c).astype(float) for c in cats[1:]]
    return np.column_stack(cols)


# Covariate basis. A quadratic (the original adjustment) cannot follow a sigmoid response over
# several decades of C, nor an axis x covariate interaction: that misfit lands in the error term
# and inflated the noise floor 2.5-3.3x on synthetic tf1 cells with a known sigma
# (found in the HPO-engine contract repair). A cubic B-spline with up to _SPLINE_DF_MAX
# columns per covariate removes it; below _SPLINE_MIN_ROWS_PER_DF rows per column the data cannot
# support one and the (xc, xc^2) pair is used, exactly as before.
_SPLINE_DF_MAX = 6
_SPLINE_MIN_ROWS_PER_DF = 40
# Cap on the extra columns the selected axis x covariate terms may add, as a share of the rows.
_HET_MAX_COL_FRAC = 0.1


def _spline_df(x: np.ndarray) -> int:
    """Spline columns the data can carry for covariate `x`: 0 means "use the polynomial pair"."""
    df = min(_SPLINE_DF_MAX, len(x) // _SPLINE_MIN_ROWS_PER_DF, len(np.unique(x)) - 1)
    return df if df >= 3 else 0


def _poly_columns(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean()
    return np.column_stack([xc, xc**2])


def _fit_spline(x: np.ndarray, df: int) -> tuple[SplineTransformer, np.ndarray] | None:
    """A cubic B-spline basis of `df` columns at quantile knots, and the column means of that
    basis over `x` (subtracted so the intercept is the covariate-averaged level and the marginal
    of every column is 0). None when sklearn cannot place `df` distinct knots (heavily tied x).
    Returned as a pair so a caller can evaluate the SAME centred basis off the training rows."""
    try:
        st = SplineTransformer(
            n_knots=df - 1,
            degree=3,
            knots="quantile",
            include_bias=False,
            extrapolation="constant",
        ).fit(x.reshape(-1, 1))
        basis = st.transform(x.reshape(-1, 1))
    except ValueError:
        return None
    if basis.shape[1] != df or not np.isfinite(basis).all():
        return None
    return st, basis.mean(axis=0)


def _spline_columns(x: np.ndarray, df: int) -> np.ndarray | None:
    fit = _fit_spline(x, df)
    if fit is None:
        return None
    st, mean = fit
    return st.transform(x.reshape(-1, 1)) - mean


def _cov_columns(x: np.ndarray) -> np.ndarray:
    """Shared-curve columns for ONE covariate: a centred spline where the data supports one,
    else the centred (linear, quadratic) pair."""
    df = _spline_df(x)
    if df:
        spl = _spline_columns(x, df)
        if spl is not None:
            return spl
    return _poly_columns(x)


def _cov_block(covs: dict[str, np.ndarray], n: int, *, basis: str = "auto") -> np.ndarray:
    """Centered basis block per continuous covariate: the ANCOVA adjustment that keeps two
    trials at the same discrete point but different learning rates from being counted as
    replicates (the noise-floor decision). Flexible (spline) because F1-vs-log-C or
    -log-lr is single-peaked or sigmoid and a low-order polynomial leaves the shape in the error
    term. `basis="poly"` pins the (linear, quadratic) pair: used for the noise-floor-only
    covariates (decision A5), whose shape is not a modelling target."""
    cols = [(_poly_columns(x) if basis == "poly" else _cov_columns(x)) for x in covs.values()]
    return np.column_stack(cols) if cols else np.empty((n, 0))


def _het_block(dm: pl.DataFrame, het_pairs: tuple[tuple[str, str], ...]) -> np.ndarray:
    """Axis x covariate heterogeneity columns: for each (factor column, covariate column) the
    drop-first dummies of the factor crossed with that covariate's shared-curve columns, i.e. one
    covariate curve per factor level. Recomputed from `dm` on every call, so a sliced/pinned view
    recentres on its own rows and a factor that became single-level contributes nothing."""
    n = dm.height
    blocks: list[np.ndarray] = []
    for factor_col, cov_col in het_pairs:
        if factor_col not in dm.columns or cov_col not in dm.columns:
            continue
        dummies = _onehot(dm[factor_col].to_numpy())
        if dummies.shape[1] == 0:
            continue
        curve = _cov_columns(dm[cov_col].to_numpy())
        blocks.append(
            np.column_stack(
                [
                    dummies[:, i] * curve[:, j]
                    for i in range(dummies.shape[1])
                    for j in range(curve.shape[1])
                ]
            )
        )
    return np.column_stack(blocks) if blocks else np.empty((n, 0))


def _select_heterogeneity_impl(
    dm: pl.DataFrame,
    factor_cols: list[str],
    cov_cols: list[str],
    alpha: float,
) -> tuple[tuple[str, str], ...]:
    """Which (factor, covariate) pairs need their own covariate curve: the classical ANCOVA
    parallel-slopes check, generalised to a spline. For every pair whose covariate has a spline
    basis, the partial F of `factor x spline(covariate)` against the additive shared-curve
    model; pairs surviving Holm correction across the whole family are kept. A missed
    interaction inflates the error term (the defect this fixes); an unneeded one costs a few
    degrees of freedom, so selection is by the family-wise alpha alone, with no effect-size gate.

    Guards: every level of the factor needs more rows than the curve has columns, and the
    kept columns are capped at `_HET_MAX_COL_FRAC` of the rows (smallest p first). Cells too
    small for a spline are untouched (empty result)."""
    n = dm.height
    if n == 0 or not factor_cols or not cov_cols:
        return ()
    y = dm["y"].to_numpy()
    covs = {c: dm[c].to_numpy() for c in cov_cols}
    curves = {c: _cov_columns(x) for c, x in covs.items() if _spline_df(x)}
    if not curves:
        return ()
    dummies = {f: _onehot(dm[f].to_numpy()) for f in factor_cols}
    base = _stack(
        [np.ones((n, 1)), *dummies.values(), _cov_block({c: covs[c] for c in cov_cols}, n)], n
    )
    rss0 = _rss(base, y)
    rank0 = int(np.linalg.matrix_rank(base))

    tested: list[tuple[str, str, float, int]] = []
    for factor in factor_cols:
        d = dummies[factor]
        if d.shape[1] == 0:
            continue
        counts = np.unique(dm[factor].to_numpy(), return_counts=True)[1]
        for cov, curve in curves.items():
            if counts.min() <= curve.shape[1]:
                continue
            inter = np.column_stack(
                [d[:, i] * curve[:, j] for i in range(d.shape[1]) for j in range(curve.shape[1])]
            )
            full = np.column_stack([base, inter])
            rank1 = int(np.linalg.matrix_rank(full))
            df_num, df_den = rank1 - rank0, n - rank1
            if df_num <= 0 or df_den <= 0:
                continue
            rss1 = _rss(full, y)
            if rss1 <= 0:
                continue
            f_stat = ((rss0 - rss1) / df_num) / (rss1 / df_den)
            tested.append((factor, cov, float(f_dist.sf(f_stat, df_num, df_den)), inter.shape[1]))
    if not tested:
        return ()
    p_holm = holm_correct([t[2] for t in tested], alpha=alpha)
    keep = sorted(
        (t for t, ph in zip(tested, p_holm) if ph == ph and ph < alpha), key=lambda t: t[2]
    )
    chosen: list[tuple[str, str]] = []
    budget = int(_HET_MAX_COL_FRAC * n)
    for factor, cov, _p, n_cols in keep:
        if n_cols > budget:
            continue
        budget -= n_cols
        chosen.append((factor, cov))
    return tuple(chosen)


def _adjust_for_covariates(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Residualize y against the covariate block and add the grand mean back, so a level's
    displayed mean is covariate-adjusted before Tukey/Dunnett see it. Identity when there are
    no covariates (sh1), so the sh1 comparison is on raw F1 exactly as expected."""
    if cov.shape[1] == 0:
        return y
    design = np.column_stack([np.ones(len(y)), cov])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return y - cov @ beta[1:]


def _impute_mean(x: np.ndarray) -> np.ndarray:
    """Fill NaNs in a noise-only covariate (decision A5) with its own non-null mean. After
    centering (`_cov_block`/`_linear_block` subtract the mean), an imputed entry contributes
    exactly 0: neutral, not dropped. These covariates must never shrink `dm` via a null-drop
    the way a declared axis/covariate does, since many historical/tfidf trials predate the
    epochs_run/early_stopped metrics entirely."""
    x = x.astype(float)
    mask = np.isnan(x)
    if mask.any():
        fill = float(np.nanmean(x)) if not np.all(mask) else 0.0
        x = np.where(mask, fill, x)
    return x


def _linear_block(covs: dict[str, np.ndarray]) -> np.ndarray:
    """Centered linear-ONLY term per covariate: the counterpart to `_cov_block`'s
    linear+quadratic, for a covariate where a quadratic term would just be a collinear
    duplicate (a 0/1 indicator like `early_stopped`, whose square equals itself)."""
    if not covs:
        return np.empty((0, 0))
    n = len(next(iter(covs.values())))
    cols = [x - x.mean() for x in covs.values()]
    return np.column_stack(cols) if cols else np.empty((n, 0))


def _descale(kind: str, v: float) -> float:
    """A modelling-scale value back on its natural scale: 10**v for a log axis, else v."""
    return float(10**v) if is_log_scale(kind) else float(v)
