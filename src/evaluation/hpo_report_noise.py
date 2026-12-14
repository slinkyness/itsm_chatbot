"""src/evaluation/hpo_report_noise.py: the HPO Reporter's noise floor and bootstrap.

The pooled ANCOVA noise floor over point dummies, blocks and covariates (`_fit_noise`), the
bias-corrected partial omega^2, the batched weighted-least-squares bootstrap behind its interval,
and the single-threaded BLAS context those tall, thin fits run under (including the
heterogeneity selection of `hpo_report_design`).
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import polars as pl

from src.evaluation.hpo_report_design import (
    _adjust_for_covariates,
    _cov_block,
    _het_block,
    _impute_mean,
    _linear_block,
    _onehot,
    _rss,
    _select_heterogeneity_impl,
    _stack,
)
from src.evaluation.stats_utils import boot_weights as _boot_weights

try:  # threadpoolctl ships with scikit-learn; the guard is for stripped-down runtimes
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None


@contextmanager
def _single_threaded_blas():
    """The bootstrap decomposes thousands of tiny (p, p) matrices in one batched call. Threaded
    BLAS gains nothing on matrices that size, and on a host with other busy processes the thread
    synchronisation dominated: `numerical()` on a 1000-trial cell with p=56, n_boot=200 took 369 s
    threaded against 25 s single-threaded (same machine, same minute). The large matmul that builds
    the Gram stack stays outside this and keeps its threads."""
    limiter = None
    if threadpool_limits is not None:
        try:
            limiter = threadpool_limits(limits=1, user_api="blas")
        except Exception:  # pragma: no cover  # pylint: disable=broad-exception-caught
            limiter = None  # a platform where the BLAS cannot be introspected: run as before
    try:
        yield
    finally:
        if limiter is not None:
            limiter.restore_original_limits()


def _select_heterogeneity(
    dm: pl.DataFrame,
    factor_cols: list[str],
    cov_cols: list[str],
    alpha: float,
) -> tuple[tuple[str, str], ...]:
    """Which (factor, covariate) pairs need their own covariate curve, see
    `_select_heterogeneity_impl`. Run single-threaded: it is a few dozen least-squares fits on
    tall, thin matrices, which gain nothing from threaded BLAS and, on a host with other busy
    processes, took 30 s of a 40 s build (1.5 s single-threaded, same machine)."""
    with _single_threaded_blas():
        return _select_heterogeneity_impl(dm, factor_cols, cov_cols, alpha)


def _fit_noise(
    dm: pl.DataFrame,
    base_axes: list[str],
    cov_cols: list[str],
    *,
    noise_quad_cov_cols: tuple[str, ...] = (),
    noise_linear_cov_cols: tuple[str, ...] = (),
    het_pairs: tuple[tuple[str, str], ...] = (),
) -> tuple[float, int, float, np.ndarray]:
    """`_fit_noise_impl` under a single-threaded BLAS: a rank computation and a least-squares fit
    on a tall, thin point-dummy design, where threads only add synchronisation cost (9.6 s of a 40 s
    build on a busy host, against well under a second single-threaded)."""
    with _single_threaded_blas():
        return _fit_noise_impl(
            dm,
            base_axes,
            cov_cols,
            noise_quad_cov_cols=noise_quad_cov_cols,
            noise_linear_cov_cols=noise_linear_cov_cols,
            het_pairs=het_pairs,
        )


def _fit_noise_impl(
    dm: pl.DataFrame,
    base_axes: list[str],
    cov_cols: list[str],
    *,
    noise_quad_cov_cols: tuple[str, ...] = (),
    noise_linear_cov_cols: tuple[str, ...] = (),
    het_pairs: tuple[tuple[str, str], ...] = (),
) -> tuple[float, int, float, np.ndarray]:
    """Pooled ANCOVA noise floor over point dummies + base blocks + covariates. Returns
    (ms_error, df_error, sd_within, y_adj) where `y_adj` is y with the block+covariate
    contribution removed. Shared by `_prepare` and `_Prepared.pinned`/`.sliced`/`.partitions`
    so every derived view recomputes the floor on its subset the same way the full build does.

    `het_pairs` are the (factor, covariate) pairs that need their own covariate curve
    (`_select_heterogeneity`); they ride in the covariate block, so they widen both the
    noise-floor design and `y_adj`.

    `noise_quad_cov_cols`/`noise_linear_cov_cols` are noise-floor-ONLY covariates (decision
    A5, e.g. `cov__epochs_run`/`cov__early_stopped`): they widen the point-dummy-saturated
    `full` design that feeds `ms_error`/`df_error`/`sd_within`, but `y_adj` is deliberately
    built from `cov_cols` alone, UNCHANGED. This is the mediator-bias guard: within one fixed
    `point_id`, no axis effect is being estimated, so partialling out within-config epochs_run
    variation there is safe (a legitimate extra noise-floor covariate); letting it into
    `cov_cols`/`y_adj` would risk netting out part of a genuine axis effect that operates
    THROUGH training length (a mediator, e.g. learning_rate affecting how fast the loss
    plateaus), not an exogenous confounder like `sample_abs`."""
    y = dm["y"].to_numpy()
    n = len(y)
    cov = _stack(
        [_cov_block({c: dm[c].to_numpy() for c in cov_cols}, n), _het_block(dm, het_pairs)], n
    )
    block = _stack([_onehot(dm[f"blk__{b}"].to_numpy()) for b in base_axes], n)
    y_adj = _adjust_for_covariates(y, _stack([block, cov], n))
    point_dummies = _onehot(dm["point_id"].to_numpy())
    noise_quad = _cov_block(
        {c: _impute_mean(dm[c].to_numpy()) for c in noise_quad_cov_cols}, n, basis="poly"
    )
    noise_lin = _linear_block({c: _impute_mean(dm[c].to_numpy()) for c in noise_linear_cov_cols})
    full = np.column_stack(
        [
            b
            for b in [np.ones((n, 1)), point_dummies, block, cov, noise_quad, noise_lin]
            if b.shape[1] > 0
        ]
    )
    rss_full = _rss(full, y)
    rank_full = int(np.linalg.matrix_rank(full)) if full.shape[1] else 1
    df_error = max(0, n - rank_full)
    ms_error = rss_full / df_error if df_error > 0 else float("nan")
    sd_within = math.sqrt(ms_error) if df_error > 0 and ms_error == ms_error else float("nan")
    return ms_error, df_error, sd_within, y_adj


def _partial_omega2(ss_effect: float, df_effect: int, ms_error: float, n: int) -> float:
    """Bias-corrected partial omega^2 (Cohen's small/medium/large = .01/.06/.14). Clipped at 0:
    a negative estimate means the effect is smaller than sampling noise, reported as 0 rather
    than a negative variance share."""
    denom = ss_effect + (n - df_effect) * ms_error
    if denom <= 0:
        return 0.0
    return max(0.0, (ss_effect - df_effect * ms_error) / denom)


def _batched_rank(gram: np.ndarray, n_rows: int) -> np.ndarray:
    """Rank of each (p, p) Gram matrix `X^T W X` in a (B, p, p) stack, matching
    `np.linalg.matrix_rank(design)` for the implied (n_rows, p) weighted design: `gram`'s
    eigenvalues are the squared singular values of that design, so thresholding eigenvalues
    the way `matrix_rank` thresholds singular values: `tol = s_max * max(n_rows, p) * eps`,
    gives the identical rank."""
    p = gram.shape[-1]
    if p == 0:
        return np.zeros(gram.shape[0], dtype=int)
    with _single_threaded_blas():
        evals = np.linalg.eigvalsh(gram)  # ascending, >= 0 for a PSD Gram matrix
    evals = np.clip(evals, 0.0, None)
    sv = np.sqrt(evals)  # singular values of the implied design, ascending
    tol = sv[:, -1:] * max(n_rows, p) * np.finfo(sv.dtype).eps
    return (sv > tol).sum(axis=1)


def _boot_gram(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Batched `X^T diag(w) X` for every row of bootstrap weights `W` (shape (n_boot, n)).
    The per-row outer product `x_n x_n^T` doesn't depend on the draw, so it's built once and
    every draw's Gram matrix is a plain (BLAS-backed) `W @ ...` matmul rather than a
    3-operand einsum (which numpy cannot dispatch to a single GEMM call)."""
    n, p = X.shape
    x_outer = (X[:, :, None] * X[:, None, :]).reshape(n, p * p)
    return (W @ x_outer).reshape(W.shape[0], p, p)


def _boot_rss(
    W: np.ndarray, y: np.ndarray, X: np.ndarray, gram: np.ndarray | None = None
) -> np.ndarray:
    """Batched weighted-least-squares RSS of `y ~ X` under each row of bootstrap weights `W`
    - the vectorized equivalent of calling `_rss` once per resampled draw. A row of `W`
    counting how many times each original row was drawn makes the resampled normal equations
    `X^T W X`/`X^T W y` (weighted, not resampled) sufficient statistics, so every draw is
    solved by one batched (p, p) linear solve instead of a fresh `lstsq` on an explicitly
    duplicated-row design. `gram` lets a caller that also needs `X^T diag(w) X` for its own
    purposes (e.g. rank) pass it in rather than paying for it twice."""
    n_boot = W.shape[0]
    n, p = X.shape
    if p == 0:
        # no design columns: RSS is about the (weighted) mean, matching `_rss`'s empty-design path
        wy = W @ y
        wsum = W.sum(axis=1)
        mean = np.divide(wy, wsum, out=np.zeros(n_boot), where=wsum > 0)
        return W @ (y**2) - wsum * mean**2
    XtWX = gram if gram is not None else _boot_gram(W, X)
    XtWy = W @ (y[:, None] * X)
    yWy = W @ (y**2)
    # XtWX = X^T W X is always symmetric PSD (a Gram matrix), so hermitian=True routes pinv
    # through an eigendecomposition (LAPACK syevd) instead of general SVD (gesdd) - besides
    # being faster, syevd doesn't share gesdd's rare non-convergence failure on ill-conditioned
    # batched draws (surfaced as `numpy.linalg.LinAlgError: SVD did not converge`).
    with _single_threaded_blas():
        beta = np.linalg.pinv(XtWX, hermitian=True) @ XtWy[..., None]
    return yWy - np.einsum("bi,bi->b", XtWy, beta[..., 0])


def _boot_omega2_vals(
    rng: np.random.Generator,
    n_boot: int,
    n: int,
    y: np.ndarray,
    base: np.ndarray,
    full: np.ndarray,
    df_effect: int,
) -> np.ndarray:
    """Batched bootstrap replicate of `_omega2_ci`'s per-draw body: resample-weight RSS for the
    reduced (`base`) and full (`base` + this axis) designs, the Type-II SS gap, the rank of the
    resampled full design (for `df_error`), then `_partial_omega2`: all vectorized over the
    `n_boot` axis instead of looped."""
    W = _boot_weights(rng, n_boot, n)
    gram_full = _boot_gram(W, full)
    rss_reduced = _boot_rss(W, y, base)
    rss_full = _boot_rss(W, y, full, gram=gram_full)
    ss = np.maximum(0.0, rss_reduced - rss_full)
    rank = _batched_rank(gram_full, n)
    df_err = np.maximum(1, n - rank)
    ms = rss_full / df_err
    denom = ss + (n - df_effect) * ms
    omega2 = np.where(denom > 0, (ss - df_effect * ms) / np.maximum(denom, 1e-300), 0.0)
    return np.maximum(0.0, omega2)
