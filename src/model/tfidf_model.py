"""
src/model/tfidf_model.py
========================
TF-IDF baselines for ticket classification on the cleaned parquet splits produced
by src/etl/transform_cleaning.py (linux_bugs / helpdesk multi_lang datasets): one
independent sklearn Pipeline(tfidf -> clf) per target head.

Models (TFIDFModel registry, keyed by `name`)
------
  1. TF-IDF + LinearSVC (calibrated): mandatory baseline (Wahba 2020)
  2. TF-IDF + LogisticReg: reference (Liu 2023 / Revina 2020)
  3. TF-IDF + ComplementNB: imbalance-robust (Ticket-BERT / Liu 2023)

Also here: the search-space builders (`param_distributions`, `param_grid_narrow`,
`build_distributions`), the ConvergenceTracking wrapper and scorers that record whether an
iterative solver converged, and `run_phase`, one RandomizedSearchCV/GridSearchCV phase.

Notes on the input data
-----------------------
- Text is already cleaned by DataCleaner: URLs→[URL], stack frames→[STACK],
  addresses→[ADDR], etc. No further regex cleaning needed here.
- The `truncated` column is byte-trimmed to max_length - 1 (1023) bytes, the subject
  kept whole when it fits; `full` is the untrimmed text.
- Labels are the integer `*_encoded` columns of the heads the corpus declares;
  ABSENT_LABEL (-1) rows are dropped per head before fitting.

Usage (the stages that call into this module)
-----
  python -m src.hpo.tfidf_hpo --stage tf1 --corpus linux_bugs
  python -m src.hpo.tfidf_hpo --stage tf1 --corpus multi_lang
"""

import time
import warnings
from abc import ABC, abstractmethod
from math import prod
from typing import Any, ClassVar, Iterable, cast

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from src.schema import mlflow_naming as ms
from src.schema.training import (
    ComplementNBConfig,
    LogRegLBFGSConfig,
    LogRegSAGAConfig,
    SVMConfig,
    TFIDFModelConfig,
    TFIDFRunConfig,
    TFIDFRunResult,
)
from utils.logging_setup import model_logger as log
from utils.timing import time_elapsed_wrapper

# ── Helpers ──────────────────────────────────────────────────────────────────

# Hard upper/lower bounds for params that sklearn enforces - prevents the IQR
# scaling multipliers (×0.7 / ×1.3 / ×2.0) from producing invalid values.
_PARAM_FLOAT_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "tfidf__max_df": (None, 1.0),
    "tfidf__min_df": (0.0, 1.0),  # when used as float proportion
}


def _log10_neighbours(best_val: float, lo: float, hi: float, step: int) -> list[float]:
    """Return ``2*step + 1`` values spaced 0.5 apart on a log10 scale, clamped to [lo, hi]."""
    log_v = np.log10(best_val)
    return sorted([float(np.clip(10 ** (log_v + s * 0.5), lo, hi)) for s in range(-step, step + 1)])


# IQR-narrows every distinct hyperparameter's distribution type (categorical/
# int/float/log-float) against prior-phase candidates in one pass - the
# branches are per-param-kind logic, not incidental sprawl.
# pylint: disable-next=too-many-branches,too-many-statements
def build_distributions(
    candidates: list[dict],
    *,
    iqr: bool,
    fixed_params: dict[str, object] | None = None,
    drop_params: set[str] | None = None,
) -> tuple[dict, dict[str, str]]:
    """
    Build Phase 2 / Phase 3 search distributions from a ranked list of candidates.

    Each candidate is a dict with a ``params`` key (the sklearn pipeline param
    dict) and optionally a ``score`` key.  The list should already be sorted
    best-first; the function uses all entries to infer the promising region.

    ``iqr=True``  (Phase 2, narrower): floats use the top-k IQR (p25*0.7 → p75*1.3),
        ints use (p25-1 → p75+2), both falling back to the full [min*0.5, max*2] /
        [min-1, max+2] range when the IQR is degenerate (all top-k picked the same
        value). Also supports ``fixed_params`` (pin a param to a constant, single-
        element list) and ``drop_params`` (exclude entirely, pipeline default used).
    ``iqr=False`` (Phase 3, wider): floats use the full [min*0.5, max*2] span, ints
        use [min-1, max+2]: no percentile step, ``fixed_params``/``drop_params``
        unsupported (callers pass none).

    Categorical / tuple params → deduplicated list of observed values, both modes.

    Returns
    -------
    distributions : dict suitable for RandomizedSearchCV
    log_summary   : dict[param_name → human-readable description] for MLflow tags
    """
    fixed_params = dict(fixed_params or {})
    drop_params = set(drop_params or set())
    param_dicts = [c["params"] if "params" in c else c for c in candidates]
    # Only keep keys addressed to a Pipeline step (tfidf__*/clf__*). Anything else
    # that merely contains "__" - trial__seed, model__pool/model__input, the
    # "{key}__source" provenance markers db_migrate backfills - is bookkeeping, not an
    # estimator param, and Pipeline.set_params raises on it inside the joblib workers.
    all_keys = {k for k in set().union(*param_dicts) if ms.is_tfidf_pipeline_param(k)} - drop_params

    narrow: dict = {}
    log_summary: dict[str, str] = {}

    for key, val in fixed_params.items():
        narrow[key] = [val]
        log_summary[key] = f"fixed={val}"

    for key in all_keys:
        if key in fixed_params:
            continue
        vals = [p[key] for p in param_dicts if key in p]
        if not vals:
            continue
        first = vals[0]

        if isinstance(first, bool):
            unique = list(dict.fromkeys(vals))
            narrow[key] = unique
            log_summary[key] = f"categorical={unique}"

        elif isinstance(first, float):
            arr = np.array(vals, dtype=float)
            if iqr:
                p25, p75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
                lo = max(p25 * 0.7, 1e-6)
                hi = p75 * 1.3
                if lo >= hi:  # degenerate - all top-k picked same value
                    lo = max(float(arr.min()) * 0.5, 1e-6)
                    hi = float(arr.max()) * 2.0
                summary_suffix = f"  [iqr p25={p25:.3g} p75={p75:.3g}]"
            else:
                lo = max(float(arr.min()) * 0.5, 1e-6)
                hi = float(arr.max()) * 2.0
                summary_suffix = ""
            blo, bhi = _PARAM_FLOAT_BOUNDS.get(key, (None, None))
            if blo is not None:
                lo = max(lo, blo)
            if bhi is not None:
                hi = min(hi, bhi)
            narrow[key] = loguniform(lo, hi)
            log_summary[key] = f"loguniform({lo:.3g}, {hi:.3g}){summary_suffix}"

        elif isinstance(first, int) and key not in ("tfidf__ngram_range", "tfidf__sublinear_tf"):
            arr = np.array(vals, dtype=int)
            if iqr:
                p25i = int(np.percentile(arr, 25))
                p75i = int(np.percentile(arr, 75))
                lo = max(1, p25i - 1)
                hi = p75i + 2
                if lo >= hi:
                    lo = max(1, int(arr.min()) - 1)
                    hi = int(arr.max()) + 2
                summary_suffix = f"  [iqr p25={p25i} p75={p75i}]"
            else:
                lo = max(1, int(arr.min()) - 1)
                hi = int(arr.max()) + 2
                summary_suffix = ""
            narrow[key] = randint(lo, hi)
            log_summary[key] = f"randint({lo}, {hi}){summary_suffix}"

        else:
            hashable = [tuple(v) if isinstance(v, list) else v for v in vals]
            unique = list(dict.fromkeys(hashable))
            narrow[key] = unique
            log_summary[key] = f"categorical={unique}"

    for key in drop_params:
        log_summary[key] = "dropped (pipeline default)"

    return narrow, log_summary


def apply_fixed_params(distributions: dict, fixed_params: dict[str, object] | None) -> dict:
    """Override entries in a param_distributions dict with a single-value
    distribution for every key in fixed_params, leaving everything else
    untouched. Unlike build_distributions' fixed_params support (narrows from
    prior-phase candidates), this works directly on any base distributions
    dict, including a model's raw param_distributions defaults with no prior
    phase to narrow from (tf1) or a fallback with no prior-phase candidates at
    all: the case that matters for rerunning a historical trial's exact
    hyperparameters rather than just its seed."""
    if not fixed_params:
        return distributions
    out = dict(distributions)
    for key, val in fixed_params.items():
        out[key] = [val]
    return out


def resolve_distributions(
    model: "TFIDFModel",
    prior_candidates: list[dict] | None,
    top_k: int | None,
    *,
    iqr: bool = True,
    fixed_params: dict[str, object] | None = None,
    drop_params: set[str] | None = None,
    clip_ranges: dict[str, tuple[float, float]] | None = None,
    proposed_bounds: dict[str, tuple[float, float]] | None = None,
    discrete_overrides: dict[str, list] | None = None,
    fixed_continuous: dict[str, float] | None = None,
) -> tuple[dict, dict[str, str]]:
    """
    Resolve one (head, model)'s search-space distributions for a single
    RandomizedSearchCV call: the one function every tf-idf HPO stage narrows
    through, whether or not it has a prior phase to narrow from.

    ``prior_candidates=None`` (tf1's case: no prior phase exists yet) falls
    back to the model's own wide ``param_distributions``, with
    ``fixed_params`` pinned on top via ``apply_fixed_params``. Given real
    prior-phase candidates, narrows via ``build_distributions``: ``iqr=True``
    for phase-2-style IQR narrowing, ``iqr=False`` for phase-3-style
    min/max-span widening, which also applies ``fixed_params``/
    ``drop_params`` internally (both flags, not just the ``iqr=True`` case a
    fixed-narrow post-pass used to be needed for: build_distributions' own
    fixed_params handling runs unconditionally ahead of its per-param
    iqr/full-range branch, so a separate ``apply_fixed_params`` pass after it
    would just redo the same `{key: [val]}` pin a second time).

    ``clip_ranges``/``proposed_bounds`` then override specific params on top,
    proposed_bounds first and clip_ranges second: an explicit CLI range
    always wins over a bounds file. Both default to empty and are a no-op
    when not passed, so a caller with nothing to override (tf1) or a caller
    that historically had no clip/proposed_bounds support of its own (tf3)
    needs no special-casing here; every gate is on the arguments actually
    passed, not on which stage is calling.

    ``discrete_overrides``/``fixed_continuous`` (from
    ``src.hpo.hpo_config_selection.resolve_tfidf_overrides``: a Reporter
    DECISIVE/FLAT-settled discrete winner, or a FREEZE-collapsed continuous
    axis with no detectable effect, e.g. ``min_df``) apply last, but: like
    ``clip_ranges``/``proposed_bounds``, never override an explicit CLI
    ``fixed_params``/``drop_params`` pin for the same key: a human's explicit
    choice always wins over anything statistically computed. A FREEZE
    collapses to a single-element list (`[value]`, the same "pin to one
    value" shape ``build_distributions``' own ``fixed_params`` handling uses),
    removing that axis from the sampled distribution entirely rather than
    handing it a now-pointless narrow range.
    """
    fixed_params = fixed_params or {}
    drop_params = drop_params or set()
    clip_ranges = clip_ranges or {}
    proposed_bounds = proposed_bounds or {}
    discrete_overrides = discrete_overrides or {}
    fixed_continuous = fixed_continuous or {}

    if not prior_candidates:
        distributions = apply_fixed_params(model.param_distributions, fixed_params)
        dist_summary: dict[str, str] = {}
    else:
        distributions, dist_summary = build_distributions(
            prior_candidates[:top_k] if top_k is not None else prior_candidates,
            iqr=iqr,
            fixed_params=fixed_params,
            drop_params=drop_params,
        )

        # loguniform(a, b) takes the range's endpoints directly (scipy convention,
        # matching build_distributions' own loguniform(lo, hi) above) - NOT a
        # lower-bound-plus-width; a prior `loguniform(lo, hi - lo)` here silently
        # sampled the wrong range whenever clip_ranges/proposed_bounds applied.
        #
        # A (lo, hi) override is float-shaped by construction (Reporter's continuous_bounds
        # and CLI --clip_ranges both hand over plain numeric endpoints), but the axis it's
        # overriding may be integer-only (tfidf__min_df: randint(1, 20) - sklearn accepts
        # only a float proportion in [0, 1] or a whole-number int, never an arbitrary float).
        # build_distributions already classified every surviving key as int vs float (its own
        # isinstance(first, int/float) branches above) and recorded which in dist_summary's
        # "randint(...)"/"loguniform(...)" prefix - reusing that tag here instead of
        # re-deriving the type keeps one source of truth and routes int-valued axes to
        # randint instead of loguniform.
        overrides = {**proposed_bounds, **clip_ranges}
        for param, (lo, hi) in overrides.items():
            if param in fixed_params or param in drop_params or param not in distributions:
                continue
            was = dist_summary.get(param, "IQR-derived" if iqr else "range-derived")
            src = "proposed" if param in proposed_bounds and param not in clip_ranges else "clipped"
            if was.startswith("randint"):
                int_lo = max(1, int(round(lo)))
                int_hi = max(int(round(hi)), int_lo) + 1
                distributions[param] = randint(int_lo, int_hi)
                dist_summary[param] = f"{src} randint({int_lo}, {int_hi}) [was {was}]"
            else:
                distributions[param] = loguniform(lo, hi)
                dist_summary[param] = f"{src} loguniform({lo:.3g}, {hi:.3g}) [was {was}]"

    for param, levels in discrete_overrides.items():
        if param in fixed_params or param in drop_params or param not in distributions:
            continue
        was = dist_summary.get(param, "observed values")
        distributions[param] = levels
        dist_summary[param] = f"settled={levels} [was {was}]"

    for param, value in fixed_continuous.items():
        if param in fixed_params or param in drop_params or param not in distributions:
            continue
        was = dist_summary.get(param, "IQR/range-derived")
        distributions[param] = [value]
        dist_summary[param] = f"FREEZE-fixed={value:.3g} (no detectable effect) [was {was}]"

    return distributions, dist_summary


# ── Run and Search ──────────────────────────────────────────────


class TFIDFModel(ABC):
    """
    Base class for a TF-IDF pipeline + its hyperparameter search grid.

    Subclasses implement:
      - ``name``: registry key, used in logs and MLflow tags ("svm" | "logreg_saga" |
        "logreg_lbfgs" | "cnb")
      - ``build()``: returns a fresh sklearn Pipeline with steps "tfidf" ... "clf"
      - ``param_distributions``: the wide RandomizedSearchCV space (tf1)
      - ``param_grid_narrow()``: a GridSearchCV grid around one best point
    Defining a subclass with a ``name`` registers it (``_registry``).
    """

    name: str
    _registry: dict[str, type["TFIDFModel"]] = {}
    config_class: ClassVar[type[TFIDFModelConfig]] = TFIDFModelConfig

    def __init__(self, config: TFIDFModelConfig) -> None:
        self.config = config

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "name"):
            TFIDFModel._registry[cls.name] = cls

    @classmethod
    def make_models(cls, tfidf_cfg: TFIDFModelConfig) -> list["TFIDFModel"]:
        """One instance of every registered model, each built from its own config class
        with `tfidf_cfg`'s min_df and max_features shared across them."""
        shared = {"min_df": tfidf_cfg.min_df, "max_features": tfidf_cfg.max_features}
        return [
            subcls(subcls.config_class(**shared))  # type: ignore[arg-type]
            for subcls in cls._registry.values()
        ]

    @classmethod
    def make_models_filtered(
        cls,
        tfidf_cfg: TFIDFModelConfig,
        drop: list[str] | None = None,
    ) -> list["TFIDFModel"]:
        """Like make_models but skips any model whose name appears in ``drop``."""
        drop_set = set(drop or [])
        return [m for m in cls.make_models(tfidf_cfg) if m.name not in drop_set]

    @abstractmethod
    def build(self) -> Pipeline:
        """Return a fresh, unfitted sklearn Pipeline."""

    def pipeline_defaults(self, keys: Iterable[str]) -> dict[str, str]:
        """Stored-form (``str``) value this model's built pipeline uses for each of ``keys``.

        What a trial actually ran with for an axis that was left out of the search
        distributions (``--drop_params``): the sampled params in ``cv_results_`` never
        carry it, so without this the trial record has no value for it. Read from the
        built pipeline rather than the config because a model can pin an axis in
        ``build()`` itself (ComplementNB forces ``sublinear_tf=False``). Keys the
        pipeline does not have are omitted."""
        built = self.build().get_params()
        return {k: str(built[k]) for k in keys if k in built}

    @property
    @abstractmethod
    def param_distributions(self) -> dict:
        """
        Wide parameter distributions for RandomizedSearchCV (Phase 1 & 2).
        Keys use the sklearn pipeline double-underscore convention,
        e.g. ``tfidf__ngram_range``, ``clf__C``.
        Values are scipy distributions or lists.
        """

    @abstractmethod
    def param_grid_narrow(self, best_params: dict, step: int = 1) -> dict:
        """
        Tight grid around ``best_params``, clamped to each param's narrowing-clamp
        range (e.g. ``_log10_neighbours``' ``lo``/``hi`` args below). Continuous
        params get log-scale neighbours; categoricals are fixed.

        Not Phase-3-only: ``build_distributions`` (above) drives Phase 2's IQR-
        narrowed sampling from Phase 1 candidates AND Phase 3's wider min/max-span
        sampling from Phase 2 candidates, both ahead of this method ever running.
        This method's own ``step``-sized grid is a separate, later narrowing pass
        around one already-chosen ``best_params`` point (see its call sites for
        which phase actually invokes it).
        """

    def _tfidf(self, **overrides: Any) -> TfidfVectorizer:
        """Construct a TfidfVectorizer from config, allowing per-model overrides."""
        cfg = self.config
        return TfidfVectorizer(
            ngram_range=overrides.get("ngram_range", cfg.ngram_range),
            max_features=overrides.get("max_features", cfg.max_features),
            sublinear_tf=overrides.get("sublinear_tf", cfg.sublinear_tf),
            min_df=overrides.get("min_df", cfg.min_df),
            max_df=overrides.get("max_df", cfg.max_df),
            analyzer="word",
            strip_accents="unicode",
        )

    def _base_tfidf_distributions(self) -> dict:
        """Vectorizer part of the wide space: ngram_range (5 options), max_features (60
        log-spaced ints in 5k-500k), sublinear_tf, min_df ~ randint(1, 20) (document
        counts), max_df in {0.70, ..., 1.0}."""
        return {
            "tfidf__ngram_range": [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3)],
            "tfidf__max_features": [
                int(v)
                for v in np.unique(
                    np.round(np.logspace(np.log10(5_000), np.log10(500_000), 60)).astype(int)
                )
            ],
            "tfidf__sublinear_tf": [True, False],
            "tfidf__min_df": randint(1, 20),
            "tfidf__max_df": [0.70, 0.80, 0.90, 0.95, 1.0],
        }

    def _base_tfidf_grid_narrow(self, best_params: dict, step: int) -> dict:
        """
        Narrow TF-IDF grid for Phase 3.

        - ngram_range, sublinear_tf: categorical: fixed to best value
        - max_features, min_df: integer: ``step`` neighbours each side on
          a log2 scale so steps feel proportional across the range
        """
        grid: dict = {
            "tfidf__ngram_range": [best_params["tfidf__ngram_range"]],
            "tfidf__sublinear_tf": [best_params["tfidf__sublinear_tf"]],
        }
        best_mf = best_params["tfidf__max_features"]
        log2_mf = np.log2(best_mf)
        grid["tfidf__max_features"] = sorted(
            {int(np.clip(2 ** (log2_mf + s), 1_000, 500_000)) for s in range(-step, step + 1)}
        )
        best_mdf = best_params["tfidf__min_df"]
        grid["tfidf__min_df"] = sorted(
            {int(np.clip(best_mdf + s, 1, 20)) for s in range(-step, step + 1)}
        )
        return grid


class SVMModel(TFIDFModel):
    """TF-IDF + LinearSVM wrapped in CalibratedClassifierCV (for predict_proba)."""

    name = "svm"
    config_class = SVMConfig

    def build(self) -> Pipeline:
        """tfidf -> ConvergenceTracking(CalibratedClassifierCV(LinearSVC, balanced weights))."""
        cfg = cast(SVMConfig, self.config)
        return Pipeline(
            [
                ("tfidf", self._tfidf()),
                (
                    "clf",
                    ConvergenceTracking(
                        CalibratedClassifierCV(
                            LinearSVC(
                                C=cfg.C,
                                max_iter=cfg.max_iter,
                                dual="auto",
                                tol=cfg.tol,
                                class_weight="balanced",
                            ),
                            cv=cfg.calib_cv,
                            method=cfg.calib_method,
                        )
                    ),
                ),
            ]
        )

    @property
    def param_distributions(self) -> dict:
        """Vectorizer space plus C ~ loguniform(1e-4, 1e3)."""
        return {**self._base_tfidf_distributions(), "clf__estimator__C": loguniform(1e-4, 1e3)}

    def param_grid_narrow(self, best_params: dict, step: int = 1) -> dict:
        """`best_params`: {pipeline param path: value}; C gets log10 neighbours in [1e-3, 1e2]."""
        grid = self._base_tfidf_grid_narrow(best_params, step)
        grid["clf__estimator__C"] = _log10_neighbours(
            best_params["clf__estimator__C"], 1e-3, 1e2, step
        )
        return grid


class LogRegModel(TFIDFModel):
    """
    TF-IDF + MaxAbsScaler + LogisticRegression.

    The solver is determined by the config class supplied at construction:
    ``LogRegSAGAConfig`` → saga,  ``LogRegLBFGSConfig`` → lbfgs.
    """

    def build(self) -> Pipeline:
        """tfidf -> MaxAbsScaler -> ConvergenceTracking(LogisticRegression, balanced)."""
        cfg = cast(LogRegSAGAConfig, self.config)
        return Pipeline(
            [
                ("tfidf", self._tfidf()),
                ("scaler", MaxAbsScaler()),
                (
                    "clf",
                    ConvergenceTracking(
                        LogisticRegression(
                            C=cfg.C,
                            max_iter=cfg.max_iter,
                            solver=cfg.solver,
                            tol=cfg.tol,
                            class_weight="balanced",
                        )
                    ),
                ),
            ]
        )

    @property
    def param_distributions(self) -> dict:
        """Vectorizer space plus C ~ loguniform(1e-4, 1e3)."""
        return {**self._base_tfidf_distributions(), "clf__C": loguniform(1e-4, 1e3)}

    def param_grid_narrow(self, best_params: dict, step: int = 1) -> dict:
        """`best_params`: {pipeline param path: value}; C gets log10 neighbours in [1e-5, 1e2]."""
        grid = self._base_tfidf_grid_narrow(best_params, step)
        grid["clf__C"] = _log10_neighbours(best_params["clf__C"], 1e-5, 1e2, step)
        return grid


class LogRegModelSAGA(LogRegModel):
    """LogRegModel configured with the saga solver."""

    name = "logreg_saga"
    config_class = LogRegSAGAConfig


class LogRegModelLBFGS(LogRegModel):
    """LogRegModel configured with the lbfgs solver."""

    name = "logreg_lbfgs"
    config_class = LogRegLBFGSConfig


class ComplementNBModel(TFIDFModel):
    """
    TF-IDF + ComplementNB.
    sublinear_tf is locked to False (CNB expects non-log-scaled counts).
    """

    name = "cnb"
    config_class = ComplementNBConfig

    def build(self) -> Pipeline:
        """tfidf (sublinear_tf=False) -> ComplementNB, unwrapped (closed-form fit)."""
        cfg = cast(ComplementNBConfig, self.config)
        return Pipeline(
            [
                ("tfidf", self._tfidf(sublinear_tf=False)),
                # Deliberately NOT wrapped in ConvergenceTracking: ComplementNB is
                # closed-form (alpha is smoothing only), so it cannot fail to
                # converge and never raises ConvergenceWarning. converged_scorer
                # reports 1.0 for an unwrapped estimator, which is the right
                # answer here.
                ("clf", ComplementNB(alpha=cfg.alpha)),
            ]
        )

    @property
    def param_distributions(self) -> dict:
        """Vectorizer space with sublinear_tf pinned False, plus alpha ~ loguniform(1e-5, 1e2)."""
        base = self._base_tfidf_distributions()
        base["tfidf__sublinear_tf"] = [False]
        return {**base, "clf__alpha": loguniform(1e-5, 1e2)}

    def param_grid_narrow(self, best_params: dict, step: int = 1) -> dict:
        """`best_params`: {pipeline param path: value}; alpha gets log10 neighbours in
        [1e-4, 1e1]."""
        grid = self._base_tfidf_grid_narrow(best_params, step)
        # sublinear_tf locked to False regardless of best_params
        grid["tfidf__sublinear_tf"] = [False]
        grid["clf__alpha"] = _log10_neighbours(best_params["clf__alpha"], 1e-4, 1e1, step)
        return grid


# Stability-adjustment constant for candidate/family selection (selecting on a
# stability-adjusted score, not the raw mean). A high-variance candidate
# whose mean is only marginally better than a consistent one's is not a real winner;
# ranking by mean - k*std demotes it. k=1 is the suggested starting point.
STABILITY_K = 1.0

# ---------------------------------------------------------------------------
# Multi-metric CV scoring
# ---------------------------------------------------------------------------
#
# The search used to run `scoring="f1_macro"`, so a TF-IDF trial could only ever
# log f1 - while the trial loader's _expected_metrics (src/tracking/trial_frames.py) already DECLARED
# {f1, accuracy, recall} for the tfidf family, and every transformer trial logs
# all three (src/model/training_loop.py's _compute_head_metrics). That asymmetry made
# any cross-architecture comparison f1-only by construction.
#
# Multi-metric scoring closes it for the price of one extra predict+score per
# fold per candidate - NO extra fits, which is where the cost actually is.
PRIMARY_SCORER = "f1_macro"


class ConvergenceTracking(BaseEstimator, ClassifierMixin, MetaEstimatorMixin):
    """Transparent wrapper that records whether the wrapped estimator converged.

    Why a wrapper and not attribute archaeology: reading ``n_iter_`` back off a
    fitted estimator means knowing each solver's own shape (a scalar on
    LinearSVC, an array on LogisticRegression, absent on ComplementNB, and one
    level deeper inside every ``CalibratedClassifierCV.calibrated_classifiers_``
    entry). That is brittle in the exact way that matters: it silently reports
    "converged" for any estimator whose internals it fails to recognise, so a
    future solver is wrong by default. Here the answer comes from sklearn's own
    ConvergenceWarning, which every iterative estimator raises and no
    closed-form one does, at whatever nesting depth it occurs.

    Why it can catch that warning at all: ``fit`` runs inside the joblib worker,
    which is precisely where the warning is raised and where the parent
    process's ``warnings.catch_warnings`` cannot see it. Catching it here: in
    the worker, around this candidate's own fit: is what makes the result
    reliable at ``n_jobs > 1``.

    TRANSPARENT ON PURPOSE: ``get_params``/``set_params`` delegate straight to
    the wrapped estimator, so a pipeline step named ``clf`` keeps addressing
    ``clf__C`` / ``clf__estimator__C`` exactly as before. Without that, wrapping
    would rename every hyperparameter path, invalidating both the declared
    search spaces (src/hpo/hpo_search_space.py) and every param already logged in
    MLflow.
    """

    # The constructor arg is `wrapped`, NOT `estimator`: CalibratedClassifierCV
    # (the svm pipeline's clf) has its own `estimator` param, and a same-named
    # one here would collide inside the flattened deep-param dict - `clone()`
    # would then rebuild this wrapper around LinearSVC instead of around the
    # calibrator. With `wrapped`, the delegated deep params stay exactly the
    # historical paths: clf__estimator__C for svm, clf__C for logreg.
    def __init__(self, wrapped=None):
        self.wrapped = wrapped
        self.wrapped_ = None
        self.converged_ = False
        self.classes_ = None

    # -- transparency ------------------------------------------------------
    def get_params(self, deep: bool = True) -> dict:
        """{"wrapped": estimator} plus, when deep, the wrapped estimator's own deep params."""
        params: dict = {"wrapped": self.wrapped}
        if deep and self.wrapped is not None:
            params.update(self.wrapped.get_params(deep=True))
        return params

    def set_params(self, **params):
        """Set "wrapped" here, forward every other param path to the wrapped estimator."""
        if "wrapped" in params:
            self.wrapped = params.pop("wrapped")
        if params:
            self.wrapped.set_params(**params)
        return self

    # -- estimator API -----------------------------------------------------
    # pylint: disable-next=invalid-name
    def fit(self, X, y=None, **fit_params):
        """Fit a clone of the wrapped estimator on X (the TF-IDF sparse matrix, n x vocab) and
        y (int class ids, n), setting `converged_` from any ConvergenceWarning raised."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.wrapped_ = clone(self.wrapped).fit(X, y, **fit_params)
        self.converged_ = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        # Re-emit so the text log keeps its "sklearn warning: ..." line, which
        # db_migrate's historical log scan already reads.
        for w in caught:
            warnings.warn(w.message, w.category)
        self.classes_ = getattr(self.wrapped_, "classes_", None)
        return self

    # pylint: disable-next=invalid-name
    def predict(self, X):
        """Class ids (n,) from the fitted wrapped estimator."""
        return self.wrapped_.predict(X)

    # pylint: disable-next=invalid-name
    def predict_proba(self, X):
        """Class probabilities (n, K) from the fitted wrapped estimator."""
        return self.wrapped_.predict_proba(X)

    # pylint: disable-next=invalid-name
    def decision_function(self, X):
        """Decision scores from the fitted wrapped estimator (where it has them)."""
        return self.wrapped_.decision_function(X)

    def __sklearn_tags__(self):
        # Defer every capability question to the wrapped estimator, so sklearn's
        # own checks (multiclass support, pairwise, ...) see the real thing.
        return self.wrapped.__sklearn_tags__()


def converged_scorer(estimator: Pipeline, _x: Any, _y: Any) -> float:
    """1.0 if this fold's classifier converged, 0.0 otherwise.

    Reads the single boolean ConvergenceTracking recorded during ``fit``: no
    per-solver attribute knowledge, so a solver this code has never seen is
    handled correctly rather than optimistically. An unwrapped estimator (no
    ``converged_``) reports 1.0: ComplementNB is closed-form and cannot fail to
    converge. `_x`/`_y` are the fold's validation data, unused (sklearn scorer signature).

    Still needed even though the wrapper already stores the flag, because the
    wrapper stores it on the FITTED estimator and sklearn keeps almost none of
    those: at ``refit=False`` (tf1/tf2) no fitted estimator survives the search
    at all, and at ``refit=True`` (tf3) only the single winner does. The scorer
    is the transport: it is the one hook called with each fold's fitted
    estimator, and its return value is what sklearn aggregates into
    ``cv_results_["mean_test_converged"]``, giving a per-candidate convergence
    RATE across folds. That per-candidate view is the whole point: it is what
    lets region_resolution bin an axis and find where in the space the solver
    stops converging. Reading ``converged_`` off the refitted best estimator
    would answer only "did the winner converge".

    So the split is: the wrapper makes the signal RELIABLE (caught in the worker,
    at any nesting depth, from sklearn's own warning), the scorer makes it
    AVAILABLE (per candidate, per fold, through cv_results_).
    """
    clf = estimator.named_steps.get("clf") if hasattr(estimator, "named_steps") else estimator
    return float(getattr(clf, "converged_", True))


# Scorer name -> canonical MLflow metric base (src/schema/mlflow_naming.py). Every
# entry is logged; none is privileged. The ONLY thing that singles f1_macro out
# is REFIT_SCORER below, which is what `refit=` maximises - and that is a
# property of the search, not of the metric set.
TFIDF_SCORERS: dict[str, str] = {
    "f1_macro": "f1",
    "accuracy": ms.METRIC_BASES[1],
    "recall_macro": "recall",
    ms.METRIC_CONVERGED: ms.METRIC_CONVERGED,
}

# The scorer set every TF-IDF phase search runs.
TFIDF_SCORING: dict[str, Any] = {
    "f1_macro": "f1_macro",
    "accuracy": "accuracy",
    "recall_macro": "recall_macro",
    ms.METRIC_CONVERGED: converged_scorer,
}

# What `refit=`/candidate selection maximises. Not a "primary metric" in any
# reporting sense - every scorer above is logged identically - just the axis the
# search is asked to optimise.
REFIT_SCORER = "f1_macro"


def score_arrays(
    cv_results_: dict, scorer: str = REFIT_SCORER
) -> tuple[np.ndarray, np.ndarray | None]:
    """(means, stds) arrays for `scorer` out of ``cv_results_``.

    Multi-metric scoring names these ``mean_test_{scorer}``/``std_test_{scorer}``;
    single-metric scoring names them ``mean_test_score``/``std_test_score``. Both
    shapes are accepted so a plain-string `scoring` (and every historical
    cv_results_ dict) still works.
    """
    mean_key = f"mean_test_{scorer}" if f"mean_test_{scorer}" in cv_results_ else "mean_test_score"
    std_key = "std_test_score" if mean_key == "mean_test_score" else f"std_test_{scorer}"
    stds = cv_results_.get(std_key)
    return (
        np.asarray(cv_results_[mean_key], dtype=float),
        None if stds is None else np.asarray(stds, dtype=float),
    )


def select_best_index(cv_results_: dict, k: float = STABILITY_K, scorer: str = REFIT_SCORER) -> int:
    """
    Index of the "best" RandomizedSearchCV candidate, stability-adjusted.

    Ranks by ``mean - k*std`` of `scorer` when a std is available (``n_splits>1``,
    true for every phase since the CV rewrite), so a lucky high-variance candidate
    stops outranking a consistently-good one on noise. Falls back to plain
    ``argmax(mean)`` when no std exists.

    Used as RandomizedSearchCV's own ``refit`` callable, which is why it takes a
    bare ``cv_results_`` dict and returns an int index.
    """
    means, stds = score_arrays(cv_results_, scorer)
    if stds is None:
        return int(np.argmax(means))
    return int(np.argmax(means - k * stds))


@time_elapsed_wrapper
def run_phase(
    texts: list[str],
    labels: np.ndarray,
    phase_cfg: TFIDFRunConfig,
) -> TFIDFRunResult:
    """
    Fit one search phase on (texts, labels) and summarise its winning candidate.
    Accepts either a RandomizedSearchCV (phases 1 & 2) or a GridSearchCV (phase 3).

    texts are one head's training texts (ABSENT_LABEL rows already removed), labels the
    matching int class ids, shape (n,). The winner is the refit index when the search
    refits, else select_best_index (mean - STABILITY_K * std of macro-F1). Logs every sklearn
    warning and a convergence summary.

    Because of @time_elapsed_wrapper the call returns a tuple
    (TFIDFRunResult, elapsed_seconds), not the bare TFIDFRunResult the annotation names.
    """
    search = phase_cfg.search
    n_splits = search.cv.get_n_splits() if hasattr(search.cv, "get_n_splits") else 1
    n_candidates = getattr(search, "n_iter", None) or prod(
        len(v) for v in search.param_grid.values()
    )
    log.info("[%s] starting %d fits", phase_cfg.tag, n_candidates * n_splits)

    t0 = time.time()
    # Kept even though `converged_scorer` is now the authoritative convergence
    # channel: this still surfaces every OTHER sklearn warning raised in the
    # parent process, and the "max_iter was reached" lines it has already written
    # to logs/model_pipeline.log are historical evidence.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(texts, labels)
    for w in caught:
        log.warning("[%s] sklearn warning: %s", phase_cfg.tag, w.message)

    cv = search.cv_results_
    means, stds = score_arrays(cv)

    # `refit` is select_best_index (a callable) under multi-metric scoring, and
    # sklearn does not set `best_score_` for a callable refit - only best_index_ /
    # best_params_. Read the score off cv_results_ at the chosen index either way.
    if search.refit:
        best_idx = int(search.best_index_)
        best_params = search.best_params_
        log.info("[%s] best params: %s", phase_cfg.tag, best_params)
    else:
        best_idx = select_best_index(cv)
        best_params = cv["params"][best_idx]
    best_score = float(means[best_idx])
    best_std = float(stds[best_idx]) if stds is not None else 0.0

    fit_seconds = float(cv["mean_fit_time"][best_idx]) if "mean_fit_time" in cv else 0.0
    fit_seconds_std = float(cv["std_fit_time"][best_idx]) if "std_fit_time" in cv else 0.0

    elapsed = time.time() - t0
    log.info(
        "[%s] done in %.1fs  val macro-F1=%.4f  std=%.4f  fit=%.2fs/candidate",
        phase_cfg.tag,
        elapsed,
        best_score,
        best_std,
        fit_seconds,
    )
    # The winning candidate's full metric set, all scorers alike - no metric is
    # privileged here; REFIT_SCORER only says which one the SEARCH maximised.
    best_scores = {
        base: float(cv[f"mean_test_{scorer}"][best_idx])
        for scorer, base in TFIDF_SCORERS.items()
        if f"mean_test_{scorer}" in cv
    }
    if best_scores:
        log.info(
            "[%s] best candidate  %s",
            phase_cfg.tag,
            "  ".join(f"{b}={v:.4f}" for b, v in sorted(best_scores.items())),
        )
    # Convergence is a decision-relevant fact about the whole pass, not a
    # footnote: a solver that converged on a third of its fits is not comparable
    # to one that converged on all of them, and that difference used to be
    # invisible in both the log and MLflow.
    conv_key = f"mean_test_{ms.METRIC_CONVERGED}"
    if conv_key in cv:
        conv = np.asarray(cv[conv_key], dtype=float)
        n_partial = int((conv < 1.0).sum())
        if n_partial:
            log.warning(
                "[%s] %d/%d candidates did not fully converge (mean converged fraction %.2f) "
                "— their scores are real but solver-limited, see converged__* metrics",
                phase_cfg.tag,
                n_partial,
                conv.size,
                float(np.mean(conv)),
            )

    return TFIDFRunResult(
        phase=phase_cfg.phase,
        best_score=best_score,
        best_params=best_params,
        best_std=best_std,
        seed=phase_cfg.seed,
        elapsed_s=elapsed,
        search=search,
        best_index=best_idx,
        best_scores=best_scores,
        fit_seconds=fit_seconds,
        fit_seconds_std=fit_seconds_std,
    )
