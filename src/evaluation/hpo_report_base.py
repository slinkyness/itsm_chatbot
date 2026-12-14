"""src/evaluation/hpo_report_base.py: the fields, construction and views of the HPO Reporter.

`_ReporterBase` is the bottom of `Reporter`'s mixin chain (see `hpo_report`): the frozen
fields, `build`/`build_partitioned`/`heads`, the read-time views, the cell-key stamp, Q1
(`coverage`) and the equal-grounds audit (`confounds`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Self, TypedDict

import numpy as np
import polars as pl

from src.evaluation.hpo_report_build import (
    _RUNTIME_CONFOUNDS,
    _family_of,
    _heads_from_metrics,
    _prepare,
    _resolve_target,
)
from src.evaluation.hpo_report_design import _descale
from src.evaluation.hpo_report_prepare import _SHOWN_LEVELS, _Prepared
from src.schema.cohort import REGIME_PARAMS
from src.schema.hpo_report import ConfoundAction, ReportOptions, TrialFrames, records_frame
from src.schema.hpo_report_rows import ConfoundRow, CoverageRow
from src.schema.mlflow_naming import HEAD_GLOBAL, metric_key

# Top fraction of trials that define the "good region" a continuous-range proposal is built
# from, never fewer than _MIN_TOP_TRIALS, and only on a covariate with _MIN_REGION_DRAWS draws.
_TOP_PCT = 0.25
_MIN_TOP_TRIALS = 3
_MIN_REGION_DRAWS = 8


class _RowKeys(TypedDict):
    """The (stage, corpus, model_name, head) prefix every report row starts with."""

    stage: str
    corpus: str
    model_name: str
    head: str


@dataclass(frozen=True)
class _ReporterBase:
    """The fields of one HPO cell's `Reporter` and what every question reads them through:
    construction (`build`, `build_partitioned`, `heads`), the read-time views (`view`, `sliced`,
    `in_region`), the cell-key stamp every result row starts with, and the two whole-cell
    questions that need no model fit (Q1 `coverage` and the equal-grounds audit `confounds`).
    The question mixins of the sibling `hpo_report_*` modules build on it in one chain."""

    stage: str
    corpus: str
    model_name: str
    head: str
    options: ReportOptions
    _prep: _Prepared
    pinned_sample_abs: float | None = None  # set by view(); records a read-time sample_abs pin

    @classmethod
    def build(
        cls,
        frames: TrialFrames,
        stage: str,
        corpus: str,
        model_name: str,
        *,
        head: str | None = None,
        metric: str = "f1",
        options: ReportOptions | None = None,
    ) -> Self:
        """The Reporter for one cell.

        Args:
            frames: load_trial_pair_raw's TrialFrames (may hold several stages and cells).
            stage / corpus / model_name: the cell; runs are filtered to it, FAILED runs out.
            head: None for the global (mean-over-heads) target, else one head; tfidf has no
                global target, so a tfidf cell needs an explicit head (ValueError otherwise).
            metric: metric base of the target ("f1" | "accuracy" | "recall"), the
                `{metric}__{head}__all__m` key.
            options: ReportOptions (alpha, power, cohort policy, seeds, ...); default
                ReportOptions().

        A target that cannot be resolved on thin input yields an empty design, so every
        question still returns a correctly-typed (zero-row) result.
        """
        options = options or ReportOptions()
        runs = frames.runs
        scoped_runs = (
            runs.filter(
                (pl.col("stage") == stage)
                & (pl.col("corpus") == corpus)
                & (pl.col("model_name") == model_name)
                & (pl.col("status") != "FAILED")
            )
            if not runs.is_empty()
            else runs
        )
        family = _family_of(model_name, scoped_runs)

        # target
        metric_names = (
            set(frames.metrics["metric"].unique().to_list())
            if not frames.metrics.is_empty()
            else set()
        )
        target = _resolve_target(metric_names, head, metric)
        if target is None:
            if family == "tfidf" and head is None:
                raise ValueError(
                    "tfidf logs no global head and trains one independent pipeline per head, so "
                    "no single config spans heads — pass an explicit `head=` (see "
                    "Reporter.heads(frames)) instead of the default global target."
                )
            # Unresolvable target on real-but-thin input degrades to an empty design.
            target = metric_key(metric, head or HEAD_GLOBAL)

        prep = _prepare(
            frames,
            scoped_runs,
            stage,
            corpus,
            family,
            model_name,
            target,
            combine_layer_spec=options.combine_layer_spec,
            adjust_noise_for_epochs=options.adjust_noise_for_epochs,
            model_heterogeneity=options.model_heterogeneity,
            het_alpha=options.alpha,
            cohort=options.cohort,
            effective_lr=options.effective_lr,
            is_global_target=head is None,
            metric=metric,
            drop_off_space=options.drop_off_space,
        )
        resolved_head = head if head is not None else "global"
        return cls(stage, corpus, model_name, resolved_head, options, prep)

    @classmethod
    def build_partitioned(
        cls,
        frames: TrialFrames,
        stage: str,
        corpus: str,
        model_name: str,
        *,
        head: str | None = None,
        metric: str = "f1",
        options: ReportOptions | None = None,
    ) -> dict[str, Self]:
        """One Reporter per distinct inherited base config: the equal-grounds entry point
        whenever a cell may pool launches (a stage seeds from one prior winner, so mixed bases mean
        pooled launches). `base_key` is the sorted `name=value` tuple of the whole inherited config
        across the prior-stage chain; `{"" : Reporter}` for a single-launch / sh1 / tfidf cell."""
        rep = cls.build(
            frames, stage, corpus, model_name, head=head, metric=metric, options=options
        )
        return {bk: replace(rep, _prep=pp) for bk, pp in rep._prep.partitions().items()}

    @staticmethod
    def heads(frames: TrialFrames, metric: str = "f1") -> list[str]:
        """The per-head targets present in `frames` (excluding the synthetic `global`): the
        list a tfidf caller iterates to build one Reporter per head."""
        return _heads_from_metrics(frames.metrics, metric)

    def _keys(self) -> _RowKeys:
        return {
            "stage": self.stage,
            "corpus": self.corpus,
            "model_name": self.model_name,
            "head": self.head,
        }

    def view(self, sample_abs: float | None = None) -> Self:
        """A Reporter restricted to one `sample_abs` value for visualization: build once over all
        sizes (covariate-adjusted), then slice to a single training size at read time without
        rebuilding. Returns self when `sample_abs` is None or the size doesn't vary."""
        if sample_abs is None:
            return self
        return replace(self, _prep=self._prep.pinned(sample_abs), pinned_sample_abs=sample_abs)

    def sliced(self, axis: str, level: str) -> Self:
        """A Reporter restricted to one level of one discrete axis: conditions any accessor
        (most usefully `range_resolution()`, to check whether a continuous axis's proposed
        range should differ by this level rather than reading one marginal range across all of
        them, see `interactions()`'s axis×covariate rows) on that slice, without rebuilding
        from `TrialFrames`. Raises `ValueError` if `axis` isn't a discrete or base axis here."""
        return replace(self, _prep=self._prep.sliced(axis, level))

    def near_optimal_region(self, covariate: str) -> tuple[float, float] | None:
        """Where the good trials sit on one continuous covariate: the hull (modelling scale) of
        the covariate values of the top `_TOP_PCT` of trials by raw F1, the same "good region"
        `range_resolution()` builds its proposals from. None when the covariate is absent or has
        too few draws to define one (fewer than `_MIN_REGION_DRAWS`, or no spread). The window
        `hpo_config_selection` conditions a discrete winner on when that axis interacts with the
        covariate (`interactions()`'s axis x covariate rows)."""
        p = self._prep
        col = f"cov__{covariate}"
        if col not in p.dm.columns or p.n < _MIN_REGION_DRAWS:
            return None
        x = p.dm[col].to_numpy()
        if not np.isfinite(x).all() or float(np.ptp(x)) <= 0:
            return None
        y = p._y(adjusted=False)
        n_top = max(_MIN_TOP_TRIALS, int(math.ceil(_TOP_PCT * len(x))))
        top_x = x[np.argsort(y)[-n_top:]]
        return float(top_x.min()), float(top_x.max())

    def in_region(self, bounds: dict[str, tuple[float, float]]) -> Self:
        """A Reporter restricted to trials whose continuous covariates lie inside `bounds`
        ({covariate: (lo, hi)}, modelling scale as `near_optimal_region` returns it), noise floor
        refit on the subset. Conditions a discrete axis's verdict on the region of a covariate it
        interacts with, the continuous counterpart of `view(sample_abs=...)`. Raises `ValueError`
        for a name that is not a continuous covariate here."""
        return replace(self, _prep=self._prep.windowed(bounds))

    def descale(self, covariate: str, value: float) -> float:
        """A modelling-scale value of a declared continuous axis back on its natural scale (10**v
        for a log axis), for messages and tags. Identity for any other covariate."""
        spec = self._prep.cont_specs.get(covariate)
        return _descale(spec[0], value) if spec else value

    @property
    def prepared(self) -> _Prepared:
        """The resolved design (`_Prepared`) this Reporter was built from: a documented,
        sanctioned accessor for `src/evaluation/hpo_bayes.py`'s `BayesEvaluator`, which reuses the same
        design matrix/axis-resolution/complete-case logic instead of re-deriving it. Purely
        additive: does not change any existing behavior."""
        return self._prep

    def confounds(self) -> pl.DataFrame:
        """One row per non-swept factor that could confound the comparison: the inherited
        base-config axes, `sample_abs`, and the runtime confounds: with whether it varied across
        the cell and how the Reporter handled it (`ConfoundAction`). The transparency layer that
        makes otherwise-silent pooling of different bases/sizes visible."""
        p = self._prep
        rows: list[ConfoundRow] = []

        def _vals(col: str) -> list[str]:
            if col not in p.dm.columns:
                return []
            return [str(v) for v in p.dm[col].drop_nulls().unique().sort().to_list()]

        for b in p.base_axes:
            if b in p.regime_axes:  # run conditions are reported from `cohort_notes` below
                continue
            vals = _vals(f"blk__{b}")
            nd = len(vals)
            rows.append(
                ConfoundRow(
                    **self._keys(),
                    column=b,
                    kind="base",
                    n_distinct=nd,
                    values=vals[:_SHOWN_LEVELS],
                    homogeneous=nd <= 1,
                    handling=(ConfoundAction.PARTITION if nd > 1 else ConfoundAction.NONE).value,
                )
            )
        if "sample_abs" in p.dm.columns:
            vals = _vals("sample_abs")
            nd = len(vals)
            if self.pinned_sample_abs is not None:
                handling = ConfoundAction.PIN
            elif p.sample_abs_varies:
                handling = ConfoundAction.COVARY
            else:
                handling = ConfoundAction.NONE
            rows.append(
                ConfoundRow(
                    **self._keys(),
                    column="sample_abs",
                    kind="sample_abs",
                    n_distinct=nd,
                    values=vals[:_SHOWN_LEVELS],
                    homogeneous=nd <= 1,
                    handling=handling.value,
                )
            )
        for c in _RUNTIME_CONFOUNDS:
            if c in REGIME_PARAMS:  # now a run condition: reported (and adjusted) from cohort_notes
                continue
            vals = _vals(c)
            if not vals:
                continue
            nd = len(vals)
            rows.append(
                ConfoundRow(
                    **self._keys(),
                    column=c,
                    kind="runtime",
                    n_distinct=nd,
                    values=vals[:_SHOWN_LEVELS],
                    homogeneous=nd <= 1,
                    handling=ConfoundAction.REPORT.value,
                )
            )
        for note in p.cohort_notes:
            rows.append(
                ConfoundRow(
                    **self._keys(),
                    column=note.column,
                    kind=note.kind,
                    n_distinct=note.n_levels,
                    values=list(note.values)[:_SHOWN_LEVELS],
                    homogeneous=note.n_levels <= 1,
                    handling=note.handling.value,
                )
            )
        if p.head_set_n_distinct > 0:
            # decision A2 - a corpus gaining/losing a head mid-sweep silently redefines the
            # global (mean-over-heads) target; nothing corrects for it yet, so REPORT only.
            rows.append(
                ConfoundRow(
                    **self._keys(),
                    column="head_set",
                    kind="head_set",
                    n_distinct=p.head_set_n_distinct,
                    values=p.head_set_values,
                    homogeneous=p.head_set_n_distinct <= 1,
                    handling=ConfoundAction.REPORT.value,
                )
            )
        return records_frame(rows, ConfoundRow)

    def base_homogeneous(self) -> bool:
        """True when every inherited base-config axis is constant across the cell (one launch /
        one frozen base). False means the cell pools multiple bases: use `build_partitioned`."""
        p = self._prep
        return all(p.dm[f"blk__{b}"].n_unique() <= 1 for b in p.base_axes if b not in p.regime_axes)

    def coverage(self) -> CoverageRow:
        """Q1: how much of the reachable discrete grid the cell visited (see CoverageRow),
        measured over the axes the cell actually logged."""
        p = self._prep
        # Project the reachable grid onto the axes ACTUALLY logged: when a declared axis was
        # never logged (the sh1 layer_aggregation/n_layers "axis added late" case,
        # the within-stage narrowing decision), dm's point_id spans fewer axes than the
        # full declared grid, and comparing the two directly would read 0% for a fully-swept
        # sub-grid. Projecting dedups the reachable points onto the present axes, so coverage is
        # measured over the sub-grid this cell actually swept.
        present = p.discrete_axes
        if present and present == p.reachable_axes:
            reachable = {"|".join(pt) for pt in p.reachable_points}
        elif present and all(a in p.reachable_axes for a in present):
            idx = [p.reachable_axes.index(a) for a in present]
            reachable = {"|".join(pt[i] for i in idx) for pt in p.reachable_points}
        else:
            reachable = {"|".join(pt) for pt in p.reachable_points}
        if not reachable:
            return CoverageRow(
                **self._keys(),
                n_reachable=0,
                n_visited=0,
                coverage_frac=float("nan"),
                n_unvisited=0,
                unvisited_points=[],
            )
        visited = (
            set(p.dm["point_id"].unique().to_list())
            if p.dm.height and "point_id" in p.dm.columns
            else set()
        )
        visited &= reachable
        unvisited = sorted(reachable - visited)
        return CoverageRow(
            **self._keys(),
            n_reachable=len(reachable),
            n_visited=len(visited),
            coverage_frac=len(visited) / len(reachable),
            n_unvisited=len(unvisited),
            unvisited_points=unvisited,
        )
