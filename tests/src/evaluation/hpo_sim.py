"""Synthetic tf1 cells with KNOWN ground truth, for the HPO stats-engine contract tests.

`make_tf1_cell` emits the real three-frame `TrialFrames` shape (`runs`/`metrics`/`params`,
long `metric`/`param` columns: the same shape `tests/src/conftest.py::make_trials` and the
production loader produce) for one tf1 / svm / l1 cell, so `Reporter.build` and
`BayesEvaluator.build` parse it through their real code path. The axes and their declared
ranges are read from `tfidf_stage_space`, never restated here.

Because the generating process is ours, every test can compare an engine against the truth:
`Truth.response` is the noise-free mean F1 as a function of log10(C), and `Truth.near_optimal`
derives the epsilon-optimal region from it numerically.

Response shapes (all in log10 C, reference ngram level):
  "sigmoid"  rises steeply then declines slowly. Mimics the measured per-decade means of the
             real tf1/svm/l1 cell (log10 C = -4..2 -> 0.07 0.22 0.30 0.33 0.31 0.30 0.29).
  "bump"     a single Gaussian peak at `peak` (0.05 floor, 0.30 height, width 0.7 decades).
  "rising"   monotone increasing: the shape of an optimum beyond the sampled edge.
  "flat"     no optimum at all.

`interaction=True` makes the ngram_range levels differ in BOTH level offset and where their
sigmoid rises (an axis x covariate interaction), which is what `Reporter` only logs as a
`[caution]`. Settings that reproduced the real-data failures on the pre-rewrite engines:
  * null-axis equivalence lost:   n_per_point=20, sigma=0.01, interaction=True
    (Reporter's noise floor comes out ~0.045 against a true 0.01; the real cell's was 0.047)
  * GP optimum collapses:         response="bump", sigma >= 0.05
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np
import polars as pl

from src.config.model import SUBWORD_KIND
from src.evaluation.hpo_report import Reporter
from src.hpo.hpo_search_space import stage_space, tfidf_stage_space
from src.schema.hp_registry import is_log_scale
from src.schema.hpo_report import LevelVerdict, ReportOptions, TrialFrames
from src.schema.mlflow_naming import _TRIAL_PARAM_RENAME

STAGE, CORPUS, MODEL, HEAD = "tf1", "linux_bugs", "svm", "l1"
TARGET = f"f1__{HEAD}__all__m"
AXIS_C = "clf__estimator__C"
AXIS_MAX_DF = "tfidf__max_df"
AXIS_NGRAM = "tfidf__ngram_range"
AXIS_SUBLINEAR = "tfidf__sublinear_tf"
_NUISANCE_COVARIATES = ("tfidf__max_features", "tfidf__min_df")

# Per-ngram-level (index order) midpoint of the sigmoid rise and level offset, used only
# when interaction=True; non-interacting cells share the first level's values.
_SHIFT = (-3.2, -2.6, -2.0, -2.9, -1.8)
_OFFSET = (0.0, -0.05, -0.10, -0.15, -0.20)

_RUN_SCHEMA = {
    "run_id": pl.Utf8, "parent_run_id": pl.Utf8, "status": pl.Utf8, "start_time": pl.Int64,
    "source_name": pl.Utf8, "corpus": pl.Utf8, "model_family": pl.Utf8, "model_name": pl.Utf8,
    "stage": pl.Utf8,
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def declared_log_range(axis: str = AXIS_C) -> tuple[float, float]:
    """The production-declared sampling range of a log-scale axis, in log10 units."""
    kind, lo, hi = tfidf_stage_space(STAGE, MODEL)[axis]
    assert is_log_scale(kind), f"{axis} is expected to be a log-scale axis, got {kind!r}"
    return float(np.log10(lo)), float(np.log10(hi))


@dataclass(frozen=True)
class Truth:
    """Ground truth of one synthetic cell. `response` is the reference ngram level's noise-free
    mean F1 vs log10(C); `support` is where trials were actually drawn."""

    response: Callable[[np.ndarray], np.ndarray]
    declared: tuple[float, float]
    support: tuple[float, float]
    sigma: float
    n_rows: int
    n_per_max_df_level: int

    def _grid(self) -> np.ndarray:
        return np.linspace(*self.support, 3501)

    def argmax(self) -> float:
        g = self._grid()
        return float(g[np.argmax(self.response(g))])

    def near_optimal(self, within: float) -> tuple[float, float]:
        """Hull (log10 C) of {c : response(c) >= max response - within} over the sampled support
        - the epsilon-optimal set for epsilon = `within`."""
        g, f = self._grid(), self.response(self._grid())
        keep = g[f >= f.max() - within]
        return float(keep.min()), float(keep.max())


def make_tf1_cell(
    *,
    n_per_point: int = 30,
    sigma: float = 0.01,
    response: str = "sigmoid",
    peak: float = -0.5,
    interaction: bool = False,
    max_df_effects: dict[float, float] | None = None,
    singleton_max_df: int = 0,
    support: tuple[float, float] | None = None,
    metric_scale: float = 1.0,
    metric_offset: float = 0.0,
    seed: int = 0,
) -> tuple[TrialFrames, Truth]:
    """One tf1/svm/l1 cell: every combination of the declared discrete axes replicated
    `n_per_point` times, C drawn log-uniformly over `support` (default: the declared range).

    `max_df_effects` maps a max_df level to a true additive F1 effect (default none: null axis).
    `singleton_max_df` appends that many extra trials with an off-grid max_df value each
    (the near-continuous historical values real tf1 data contains), one trial per value.
    `metric_scale`/`metric_offset` apply the affine map y -> scale*y + offset to the logged
    metric, signal and noise alike, to test unit invariance."""
    space = tfidf_stage_space(STAGE, MODEL)
    declared = declared_log_range()
    support = support or declared
    rng = np.random.default_rng(seed)
    ngrams, max_dfs, sublinears = space[AXIS_NGRAM], space[AXIS_MAX_DF], space[AXIS_SUBLINEAR]
    max_df_effects = max_df_effects or {}

    def level_response(c: np.ndarray, k: int) -> np.ndarray:
        if response == "sigmoid":
            shift = _SHIFT[k % len(_SHIFT)] if interaction else _SHIFT[0]
            offset = _OFFSET[k % len(_OFFSET)] if interaction else 0.0
            return 0.33 * _sigmoid((c - shift) / 0.5) - 0.01 * np.maximum(c + 1, 0) + offset
        if response == "bump":
            return 0.05 + 0.30 * np.exp(-((c - peak) ** 2) / (2 * 0.7**2))
        if response == "rising":
            return 0.10 + 0.10 * (c - support[0])
        if response == "flat":
            return np.full_like(c, 0.30, dtype=float)
        raise ValueError(f"unknown response shape {response!r}")

    def draw_nuisance() -> dict[str, float]:
        out = {}
        for axis in _NUISANCE_COVARIATES:
            kind, lo, hi = space[axis]
            out[axis] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi))) if is_log_scale(kind) \
                else float(rng.uniform(lo, hi))
        return out

    rows = [
        (k, ng, md, sl, str(md), 1)
        for (k, ng), md, sl in itertools.product(enumerate(ngrams), max_dfs, sublinears)
        for _ in range(n_per_point)
    ]
    # Singletons: reference ngram level, sublinear on, one distinct off-grid max_df each.
    lo_md, hi_md = min(max_dfs), max(max_dfs)
    rows += [
        (0, ngrams[0], md, sublinears[0], f"{md:.6f}", 0)
        for md in rng.uniform(lo_md, hi_md, singleton_max_df)
    ]

    runs, metrics, params = [], [], []
    for i, (k, ng, md, sl, md_str, on_grid) in enumerate(rows):
        c = float(rng.uniform(*support))
        mean = float(level_response(np.array([c]), k)[0]) + max_df_effects.get(md, 0.0) * on_grid
        y = metric_scale * (mean + rng.normal(0, sigma)) + metric_offset
        run_id = f"r{i}"
        runs.append({
            "run_id": run_id, "parent_run_id": "p0", "status": "FINISHED",
            "start_time": 1_700_000_000_000 + i, "source_name": "/repo/src/hpo/tfidf_hpo.py",
            "corpus": CORPUS, "model_family": "tfidf", "model_name": MODEL, "stage": STAGE,
        })
        metrics.append({"run_id": run_id, "metric": TARGET, "value": float(y)})
        stored = {AXIS_MAX_DF: md_str, AXIS_NGRAM: str(ng), AXIS_SUBLINEAR: str(sl),
                  AXIS_C: str(10**c), **{a: str(v) for a, v in draw_nuisance().items()}}
        params += [{"run_id": run_id, "param": a, "value": v} for a, v in stored.items()]

    frames = TrialFrames(
        runs=pl.DataFrame(runs, schema=_RUN_SCHEMA),
        metrics=pl.DataFrame(metrics, schema={"run_id": pl.Utf8, "metric": pl.Utf8, "value": pl.Float64}),
        params=pl.DataFrame(params, schema={"run_id": pl.Utf8, "param": pl.Utf8, "value": pl.Utf8}),
    )
    truth = Truth(
        response=lambda c: level_response(np.asarray(c, dtype=float), 0),
        declared=declared, support=support, sigma=sigma, n_rows=len(rows),
        n_per_max_df_level=n_per_point * len(ngrams) * len(sublinears),
    )
    return frames, truth


# ───────────────────────── run-condition (regime) cells: sh3 under the LR scheduler ──────────────────

REGIME_STAGE, REGIME_FAMILY, REGIME_CORPUS = "sh3", "mbert", "multi_lang"
REGIME_TARGET = "f1__global__all__m"
AXIS_UNFROZEN, AXIS_CHILD_WEIGHT, AXIS_FUSION = "unfrozen_layers", "child_weight", "fusion_mode"
AXIS_LR = "learning_rate"


@dataclass(frozen=True)
class RegimeTruth:
    """Ground truth of a `make_regime_cell`. Scheduler-OFF trials train at their sampled learning
    rate, so their F1 follows a Gaussian bump in log10(lr) peaking at `lr_peak`; scheduler-ON trials
    train at the one applied `on_peak` whatever lr was sampled, so their F1 does not depend on the
    sampled value at all. `declared` is the registry's learning-rate range in log10 units."""

    lr_peak: float
    lr_height: float
    lr_width: float
    on_peak: float
    declared: tuple[float, float]
    n_off: int
    n_on: int

    def off_response(self, log_lr: np.ndarray) -> np.ndarray:
        return self.lr_height * np.exp(-((log_lr - np.log10(self.lr_peak)) ** 2) / (2 * self.lr_width**2))

    def near_optimal(self, within: float) -> tuple[float, float]:
        """Hull (log10 lr) of {x : off_response(x) >= max - within} over the declared range."""
        g = np.linspace(*self.declared, 3501)
        f = self.off_response(g)
        keep = g[f >= f.max() - within]
        return float(keep.min()), float(keep.max())

    @property
    def argmax(self) -> float:
        return float(np.log10(self.lr_peak))


def make_regime_cell(
    *,
    n_off: int = 300,
    n_on: int = 300,
    sigma: float = 0.01,
    lr_peak: float = 3e-5,
    lr_height: float = 0.15,
    lr_width: float = 0.35,
    on_peak: float = 4e-5,
    on_peaks: tuple[float, ...] | None = None,
    on_offset: float = -0.03,
    unfrozen_effects: dict[int, float] | None = None,
    on_unfrozen_effects: dict[int, float] | None = None,
    peak_in_param: bool = True,
    seed: int = 0,
) -> tuple[TrialFrames, RegimeTruth]:
    """An sh3-shaped cell (stage space read from the registry: unfrozen_layers, child_weight,
    fusion_mode, learning_rate) holding two run-condition regimes:

      scheduler OFF  `train__lr_sched='off'`; F1 = 0.30 + unfrozen effect + LR bump at the sampled lr
      scheduler ON   `train__lr_sched='on'`, `train__lr_sched_peak=on_peak`; the sampled lr is logged
                     (`model__lr`) but inert, F1 = 0.30 + unfrozen effect + the bump AT `on_peak`
                     + `on_offset` (+ `on_unfrozen_effects`, a regime x axis interaction)

    `on_peaks`, when given, makes the applied peak vary across scheduler-ON trials (drawn from the
    tuple, as it does across families, heads and calibration eras in the real history), so that cohort
    carries real information about the learning-rate response through the APPLIED value.
    `unfrozen_effects` (default {9: +0.04}) is the one real discrete effect; child_weight and
    fusion_mode are null axes. `peak_in_param=False` leaves the peak out of the params and supplies it
    as the `lr_peak_history` runs column instead: what the SQL gate gives for trials that never logged it.
    """
    space = stage_space(REGIME_STAGE, SUBWORD_KIND)
    kind, lo, hi = space[AXIS_LR]
    assert is_log_scale(kind), f"{AXIS_LR} is expected to be a log-scale axis, got {kind!r}"
    declared = (float(np.log10(lo)), float(np.log10(hi)))
    unfrozen_effects = {9: 0.04} if unfrozen_effects is None else unfrozen_effects
    on_unfrozen_effects = on_unfrozen_effects or {}
    rng = np.random.default_rng(seed)
    truth = RegimeTruth(lr_peak, lr_height, lr_width, on_peak, declared, n_off, n_on)

    runs, metrics, params = [], [], []
    for i, regime in enumerate(["off"] * n_off + ["on"] * n_on):
        levels = {a: space[a][int(rng.integers(len(space[a])))] for a in (AXIS_UNFROZEN, AXIS_CHILD_WEIGHT, AXIS_FUSION)}
        log_lr = float(rng.uniform(*declared))
        mean = 0.30 + unfrozen_effects.get(levels[AXIS_UNFROZEN], 0.0)
        applied = float(on_peaks[int(rng.integers(len(on_peaks)))]) if (regime == "on" and on_peaks) else on_peak
        if regime == "off":
            mean += float(truth.off_response(np.array([log_lr]))[0])
        else:
            mean += float(truth.off_response(np.array([np.log10(applied)]))[0]) + on_offset
            mean += on_unfrozen_effects.get(levels[AXIS_UNFROZEN], 0.0)
        run_id = f"c{i}"
        runs.append({
            "run_id": run_id, "parent_run_id": "p0", "status": "FINISHED", "start_time": 1_700_000_000_000 + i,
            "source_name": "/repo/src/hpo/transformer_hpo.py", "corpus": REGIME_CORPUS,
            "model_family": REGIME_FAMILY, "model_name": REGIME_FAMILY, "stage": REGIME_STAGE,
            "lr_peak_history": (applied if (regime == "on" and not peak_in_param) else None),
        })
        metrics.append({"run_id": run_id, "metric": REGIME_TARGET, "value": float(mean + rng.normal(0, sigma))})
        stored = {_TRIAL_PARAM_RENAME[a]: str(v) for a, v in levels.items()}
        stored[_TRIAL_PARAM_RENAME[AXIS_LR]] = str(10**log_lr)
        stored["train__lr_sched"] = regime
        if regime == "on" and peak_in_param:
            stored["train__lr_sched_peak"] = repr(applied)
        params += [{"run_id": run_id, "param": k, "value": v} for k, v in stored.items()]

    run_schema = {**_RUN_SCHEMA, "lr_peak_history": pl.Float64}
    frames = TrialFrames(
        runs=pl.DataFrame(runs, schema=run_schema),
        metrics=pl.DataFrame(metrics, schema={"run_id": pl.Utf8, "metric": pl.Utf8, "value": pl.Float64}),
        params=pl.DataFrame(params, schema={"run_id": pl.Utf8, "param": pl.Utf8, "value": pl.Utf8}),
    )
    return frames, truth


# ── generic Reporter fixtures shared by the test_hpo_report*.py files ─────────────────────



def fast_report_options() -> ReportOptions:
    """Small resample counts so the bootstrap/conformal paths run fast in CI."""
    return ReportOptions(n_boot=60, n_mc=60, seed=20260806)


def first_string_axis(space: dict) -> tuple[str, list]:
    """A discrete axis whose levels are plain strings and which is NOT the
    layer_aggregation/n_layers aliased pair, so a level effect is unambiguous."""
    for k, v in space.items():
        if isinstance(v, list) and len(v) >= 2 and k not in ("layer_aggregation", "n_layers"):
            if all(isinstance(x, str) for x in v):
                return k, v
    raise AssertionError("no plain-string discrete axis in space")


def build_frames(rows: list[dict]) -> TrialFrames:
    """Flexible three-frame builder. Each row: {run_id, model_family, model_name, corpus, stage,
    metrics: {name: value}, params: {name: value}, optional sample_abs}."""
    runs, mets, pars = [], [], []
    for r in rows:
        run = {
            "run_id": r["run_id"], "parent_run_id": "p", "status": "FINISHED", "start_time": 0,
            "source_name": "x", "corpus": r["corpus"], "model_family": r["model_family"],
            "model_name": r["model_name"], "stage": r["stage"],
        }
        if "sample_abs" in r:
            run["sample_abs"] = float(r["sample_abs"])
        runs.append(run)
        for m, v in r["metrics"].items():
            mets.append({"run_id": r["run_id"], "metric": m, "value": float(v)})
        for pk, pv in r["params"].items():
            pars.append({"run_id": r["run_id"], "param": pk, "value": str(pv)})
    return TrialFrames(pl.DataFrame(runs), pl.DataFrame(mets), pl.DataFrame(pars))


def sh2_rows(pools, rng, reps=6, base_f1=0.30):
    """sh2-shaped trials: this stage sweeps batch_size (+ constant dropout/seq_len) and
    learning_rate; `pools` are the inherited sh1 `pooling` base values pooled into the cell."""
    rows = []
    for pool in pools:
        for bs in ("16", "32"):
            for r in range(reps):
                lr = float(np.exp(rng.uniform(np.log(1e-5), np.log(5e-4))))
                rows.append(dict(
                    run_id=f"{pool}-{bs}-{r}", model_family="mbert", model_name="mbert",
                    corpus="multi_lang", stage="sh2",
                    metrics={"f1__global__all__m": base_f1 + rng.normal(0, 0.02)},
                    params={"model__pool": pool, "model__bs": bs, "model__dropout": "0.1",
                            "model__seq_len": "128", "model__lr": str(lr)},
                ))
    return rows


def axis_verdict(rep: Reporter, axis: str) -> str:
    """The axis_levels verdict of `axis`, INSUFFICIENT when the axis has no row."""
    al = rep.axis_levels().filter(pl.col("axis") == axis)
    return al["axis_verdict"][0] if not al.is_empty() else LevelVerdict.INSUFFICIENT.value
