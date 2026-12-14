"""src/evaluation/hpo_report.py: a single-responsibility HPO reporting class.

`Reporter` takes one `(stage, corpus, model_name[, head])` cell plus the `TrialFrames` that
`src.tracking.trial_frames.load_trial_pair_raw` returns (three polars frames: `runs` wide, `metrics`
long, `params` long), decides which discrete LEVEL and which slice of a continuous RANGE is
best for that model, and answers seven questions about it with statistical certainty. It emits
both a numerical frame (`.numerical()`, to visualize) and a human-readable interpretation
(`.report()`). A cross-model comparison at `(stage, corpus)`: "which model_name/family wins"
- is `Reporter.compare_models(...)`.

`Reporter` is the sole statistics engine of the project: src/hpo/hpo_config_selection.py
builds one per cell to choose the next stage's configuration (selection_options), and the
eda/ notebooks and reports read the same frames. The statistics follow the project's HPO
methodology (sweep power analysis, ablation and uncertainty quantification per stage).
Results are typed records from src/schema/hpo_report.py: Q1 (`coverage`) and Q4
(`config_winner`) return one record, the other questions a polars frame of records with a
fixed schema, zero rows when the input is too thin to answer.

The seven questions (`docs`-backed instruments in parens):
  1. coverage: every reachable design point visited? (constrained grid vs observed)
  2. power: powered for a medium effect? (partial omega^2 + noncentral-F power)
  3. range_resolution: clip a continuous range? (span-ratio CI + boundary hug + flatness)
  4. config_winner: is the winning config settled? (Tukey/Dunnett + conformal + power)
  5. axis_levels: clear winner level on an axis? (LS-means + Tukey CIs + Dunnett + TOST)
  6. interactions, which axes interact? (pairwise interaction F + partial omega^2)
  7. stable_winners: is the winner clear GIVEN interactions? (conditional level means)

Design contract: polars in / polars out, no `marimo` import. It uses scipy, crepes,
scikit-learn (random forest, splines), numpy and polars directly; its project imports
(src.schema.*, src.hpo.hpo_search_space, src.evaluation.hpo_probe / stats_utils, and
src.evaluation.model_significance lazily for McNemar at eval stages) are torch-free, so none pulls
in the training stack.

Layout. `Reporter` is one class assembled from a single chain of mixins in flat sibling modules,
each adding a group of questions on top of the ones below it, so every group sees the fields and
every method beneath it:
  hpo_report_base       fields, construction, read-time views, Q1 coverage, the confound audit
  hpo_report_contrasts  Q2 power, per-axis F tests, LS means, Tukey/Dunnett groupings
  hpo_report_levels     Q5 axis levels, Q6 interactions, Q7 stable winners
  hpo_report_conformal  Q4 config winner (Dunnett winner set + crepes OOB conformal)
  hpo_report_ranges     Q3 range resolution, lack of fit, the sample_abs checks
  hpo_report_tables     `bundle`, `numerical`, `report` and their formatting
  hpo_report            `Reporter` itself: the cross-cell comparisons (models, heads, solvers)
The numeric helpers they share live in `hpo_report_design` (design matrices, splines,
heterogeneity), `hpo_report_noise` (noise floor, partial omega^2, bootstrap, BLAS threads),
`hpo_report_prepare` (`_Prepared` and the frame transforms) and `hpo_report_build` (the one-pass
design build `Reporter.build` runs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import tukey_hsd

from src.evaluation import hpo_probe
from src.evaluation.hpo_probe import ProbeSpec
from src.evaluation.hpo_report_build import _family_of, _heads_from_metrics, _resolve_target
from src.evaluation.hpo_report_design import _MIN_REPS
from src.evaluation.hpo_report_tables import _ReportOutputMixin
from src.schema.hpo_report import (
    ReportOptions,
    SolverAction,
    TrialFrames,
    empty_records_frame,
    records_frame,
)
from src.schema.hpo_report_rows import HeadConfigRow, ModelComparisonRow, SolverSelectionRow
from src.schema.mlflow_naming import HEAD_GLOBAL, metric_key

_EVAL_STAGES = frozenset({"tf4", "sh4", "uh4"})


@dataclass(frozen=True)
class Reporter(_ReportOutputMixin):
    """One HPO cell's report. Build with `Reporter.build(frames, stage, corpus, model_name,
    head=...)`; read `.numerical()` for the frames to visualize and `.report()` for the
    narrative. Frozen: every evaluation reads the prepared design off `self._prep` rather than
    re-deriving it, and no evaluation mutates state.

    The per-cell questions come from the mixin chain (see the module docstring); this class adds
    the cross-cell entry points: `compare_models`, `probe`, `build_all`,
    `head_config_agreement` and `solver_selection`."""

    @classmethod
    def compare_models(
        cls,
        frames: TrialFrames,
        stage: str,
        corpus: str,
        *,
        head: str | None = None,
        metric: str = "f1",
        options: ReportOptions | None = None,
        client: Any = None,
    ) -> pl.DataFrame:
        """Which model_name/family wins at this (stage, corpus[, head]). Dispatches by stage:
        eval stages use McNemar on the logged prediction artifacts (needs an mlflow `client`);
        sweep stages compare best-achievable-score distributions with Tukey-HSD/Dunnett."""
        options = options or ReportOptions()
        if stage in _EVAL_STAGES:
            return cls._compare_mcnemar(frames, stage, corpus, head, client)
        return cls._compare_distribution(frames, stage, corpus, head, metric, options)

    @staticmethod
    def probe(frames: TrialFrames, spec: "ProbeSpec") -> pl.DataFrame:
        """Planned-contrast read-out for few-trial stages (sh3/uh1/sh4 replicates): each arm
        against a named reference, one regime only, Dunnett's T3 interval over the spec's
        arms, ADOPT / WORSE / EQUIVALENT /
        NOT_SHOWN / MIXED. The factorial machinery above needs replicated levels these stages
        never have; see src/evaluation/hpo_probe.py."""
        return hpo_probe.probe(frames, spec)

    @staticmethod
    def _compare_mcnemar(frames, stage, corpus, head, client) -> pl.DataFrame:
        schema_rows: list[ModelComparisonRow] = []
        if client is None:
            return empty_records_frame(ModelComparisonRow)
        # reuse src/evaluation/model_significance.py, mapping its output to ModelComparisonRow
        from src.evaluation import model_significance
        from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY

        exp_ids = list({v for v in EXPERIMENT_BY_FAMILY.values()})
        exp_lookup = {}
        try:
            for name in exp_ids:
                exp = client.get_experiment_by_name(name)
                if exp is not None:
                    exp_lookup[name] = exp.experiment_id
            # a diagnostic view: an unsynced artifact drops that run (warned) rather than
            # blanking the whole comparison through the except below
            df = model_significance.compare_all(
                client, list(exp_lookup.values()), corpus, head=head, exact=True,
                allow_reduced=True,
            )
        except Exception:
            return empty_records_frame(ModelComparisonRow)

        def _num(v):
            return float("nan") if v is None else v

        for r in df.iter_rows(named=True):
            # label_a/label_b/winner are compare_all's (arch, family, stage) display
            # labels; p_value is the raw per-pair p, while significant/winner are
            # Holm-corrected. A misaligned row carries None scores, rendered as NaN.
            schema_rows.append(
                ModelComparisonRow(
                    stage=stage,
                    corpus=corpus,
                    head=r.get("head") or (head or "global"),
                    method="mcnemar",
                    model_a=r["label_a"],
                    model_b=r["label_b"],
                    score_a=_num(r["macro_f1_a"]),
                    score_b=_num(r["macro_f1_b"]),
                    statistic=_num(r["statistic"]),
                    p_value=_num(r["p_raw"]),
                    significant=bool(r["significant"]),
                    winner=r["winner"] or "",
                    winner_metric=r["winner_metric"] or "",
                    accuracy_a=_num(r["acc_a"]),
                    accuracy_b=_num(r["acc_b"]),
                    misaligned=bool(r["misaligned"]),
                )
            )
        return records_frame(schema_rows, ModelComparisonRow)

    @staticmethod
    def _compare_distribution(frames, stage, corpus, head, metric, options) -> pl.DataFrame:
        runs = frames.runs
        if runs.is_empty():
            return empty_records_frame(ModelComparisonRow)
        scoped = runs.filter(
            (pl.col("stage") == stage)
            & (pl.col("corpus") == corpus)
            & (pl.col("status") != "FAILED")
        )
        model_names = (
            sorted(scoped["model_name"].unique().to_list()) if not scoped.is_empty() else []
        )
        metric_names = (
            set(frames.metrics["metric"].unique().to_list())
            if not frames.metrics.is_empty()
            else set()
        )
        target = _resolve_target(metric_names, head, metric)
        if target is None or len(model_names) < 2:
            return empty_records_frame(ModelComparisonRow)
        y_long = frames.metrics.filter(pl.col("metric") == target).select("run_id", "value")
        samples: dict[str, np.ndarray] = {}
        for m in model_names:
            ids = scoped.filter(pl.col("model_name") == m)["run_id"].to_list()
            vals = y_long.filter(pl.col("run_id").is_in(ids))["value"].drop_nulls().to_numpy()
            if len(vals) >= _MIN_REPS:
                samples[m] = vals
        names = list(samples)
        if len(names) < 2:
            return empty_records_frame(ModelComparisonRow)
        tk = tukey_hsd(*[samples[m] for m in names])
        means = {m: float(np.mean(samples[m])) for m in names}
        rows: list[ModelComparisonRow] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                pv = float(tk.pvalue[i, j])
                sig = pv < options.alpha
                winner = "" if not sig else (a if means[a] > means[b] else b)
                rows.append(
                    ModelComparisonRow(
                        stage=stage,
                        corpus=corpus,
                        head=head or "global",
                        method="distribution",
                        model_a=a,
                        model_b=b,
                        score_a=means[a],
                        score_b=means[b],
                        statistic=float(tk.statistic[i, j]),
                        p_value=pv,
                        significant=sig,
                        winner=winner,
                    )
                )
        return records_frame(rows, ModelComparisonRow)

    @classmethod
    def build_all(
        cls,
        frames: TrialFrames,
        stage: str,
        corpus: str,
        model_name: str,
        *,
        metric: str = "f1",
        include_global: bool | None = None,
        options: ReportOptions | None = None,
    ) -> dict[str, "Reporter"]:
        """One Reporter per head for `model_name`, keyed by head name. For a tfidf solver this is
        the whole per-head fan-out (tfidf logs one independent pipeline per head, no global); for
        a transformer family it adds `"global"` (its real logged mean-over-heads target) alongside
        each per-head target, so a caller iterates one dict instead of hand-looping heads.
        `include_global` defaults to True for transformers and False for tfidf."""
        runs = frames.runs
        scoped = (
            runs.filter(
                (pl.col("stage") == stage)
                & (pl.col("corpus") == corpus)
                & (pl.col("model_name") == model_name)
                & (pl.col("status") != "FAILED")
            )
            if not runs.is_empty()
            else runs
        )
        family = _family_of(model_name, scoped)
        if include_global is None:
            include_global = family != "tfidf"
        # heads this model_name actually logged
        ids = scoped["run_id"].to_list() if not scoped.is_empty() else []
        sub_metrics = (
            frames.metrics.filter(pl.col("run_id").is_in(ids))
            if ids and not frames.metrics.is_empty()
            else frames.metrics
        )
        heads = _heads_from_metrics(sub_metrics, metric)
        out: dict[str, Reporter] = {}
        if include_global:
            out["global"] = cls.build(
                frames, stage, corpus, model_name, head=None, metric=metric, options=options
            )
        for h in heads:
            out[h] = cls.build(
                frames, stage, corpus, model_name, head=h, metric=metric, options=options
            )
        return out

    @classmethod
    def head_config_agreement(
        cls,
        frames: TrialFrames,
        stage: str,
        corpus: str,
        model_name: str,
        *,
        metric: str = "f1",
        options: ReportOptions | None = None,
        reporters: dict[str, "Reporter"] | None = None,
    ) -> pl.DataFrame:
        """Transformer head-agreement: does the globally-winning config also win each head. One
        row per head with the global winner's point_id, that head's own best point_id, whether
        they agree, and the score gap (`head_best_mean` - `global_best_mean_at_head`). Empty for
        tfidf (no global target to agree against: use `solver_selection` there).

        Pass `reporters` (a `build_all(...)` result, which must include the `"global"` key) to
        reuse already-built instances instead of rebuilding them here."""
        if reporters is None:
            reporters = cls.build_all(
                frames,
                stage,
                corpus,
                model_name,
                metric=metric,
                include_global=True,
                options=options,
            )
        if "global" not in reporters:
            return empty_records_frame(HeadConfigRow)
        global_best = reporters["global"].config_winner().best_point_id
        rows: list[HeadConfigRow] = []
        for head, rep in reporters.items():
            if head == "global":
                continue
            means = rep.point_means()
            if not means:
                rows.append(
                    HeadConfigRow(
                        stage=stage,
                        corpus=corpus,
                        model_name=model_name,
                        head=head,
                        global_best_point_id=global_best,
                        head_best_point_id="",
                        agree=False,
                        head_best_mean=float("nan"),
                        global_best_mean_at_head=float("nan"),
                        delta=float("nan"),
                    )
                )
                continue
            head_best = max(means, key=lambda k: means[k])
            head_best_mean = means[head_best]
            global_at_head = means.get(global_best, float("nan"))
            rows.append(
                HeadConfigRow(
                    stage=stage,
                    corpus=corpus,
                    model_name=model_name,
                    head=head,
                    global_best_point_id=global_best,
                    head_best_point_id=head_best,
                    agree=bool(head_best == global_best),
                    head_best_mean=head_best_mean,
                    global_best_mean_at_head=global_at_head,
                    delta=(
                        float(head_best_mean - global_at_head)
                        if global_at_head == global_at_head
                        else float("nan")
                    ),
                )
            )
        return records_frame(rows, HeadConfigRow)

    @classmethod
    def solver_selection(
        cls,
        frames: TrialFrames,
        stage: str,
        corpus: str,
        *,
        metric: str = "f1",
        options: ReportOptions | None = None,
    ) -> pl.DataFrame:
        """Which solver (model_name) works best at this (stage, corpus), and which can be dropped
        for future runs. tfidf has no global head, so solvers are compared per head
        (Tukey-HSD/Dunnett over each head's best-achievable-score distributions) and rolled up:
        one row per solver with how many heads it wins / is competitive in / is dominated in, and
        a BEST/KEEP/DROP recommendation. DROP = significantly beaten by the head winner in EVERY
        head: safe to drop. Works for transformer families too (there each is its own solver and
        heads collapse to `global`)."""
        options = options or ReportOptions()
        runs = frames.runs
        scoped = (
            runs.filter(
                (pl.col("stage") == stage)
                & (pl.col("corpus") == corpus)
                & (pl.col("status") != "FAILED")
            )
            if not runs.is_empty()
            else runs
        )
        solvers = sorted(scoped["model_name"].unique().to_list()) if not scoped.is_empty() else []
        if len(solvers) < 2:
            return empty_records_frame(SolverSelectionRow)
        heads = _heads_from_metrics(frames.metrics, metric)
        if not heads:
            heads = ["global"]
        # per-solver tallies across heads
        won = {s: 0 for s in solvers}
        in_set = {s: 0 for s in solvers}
        dominated = {s: 0 for s in solvers}
        present = {s: 0 for s in solvers}
        score_sum = {s: 0.0 for s in solvers}
        score_n = {s: 0 for s in solvers}
        for head in heads:
            stats = cls._solver_head_stats(scoped, frames.metrics, head, metric, options)
            for s, st in stats.items():
                present[s] += 1
                score_sum[s] += st["mean"]
                score_n[s] += 1
                if st["is_winner"]:
                    won[s] += 1
                if st["in_winner_set"]:
                    in_set[s] += 1
                if st["dominated"]:
                    dominated[s] += 1
        # BEST = most heads won (tie-break: most heads in a winner set)
        ranked = sorted(solvers, key=lambda s: (won[s], in_set[s]), reverse=True)
        best = ranked[0] if ranked and present[ranked[0]] > 0 else None
        rows: list[SolverSelectionRow] = []
        for s in solvers:
            n_present = present[s]
            # A solver that never crossed _MIN_REPS in ANY head is unmeasured, not competitive,
            # falling into the old catch-all `else: KEEP` branch silently claimed it "held its
            # own" when it was simply never compared, which also made it render as an invisible
            # zero-width bar in solver_selection_chart (n_heads_segment all-zero) - visually
            # indistinguishable from there being only one solver at all.
            if n_present == 0:
                rec = SolverAction.INSUFFICIENT
            elif s == best:
                rec = SolverAction.BEST
            elif dominated[s] == n_present:
                rec = SolverAction.DROP
            else:
                rec = SolverAction.KEEP
            rows.append(
                SolverSelectionRow(
                    stage=stage,
                    corpus=corpus,
                    solver=s,
                    n_heads=n_present,
                    n_heads_won=won[s],
                    n_heads_in_winner_set=in_set[s],
                    n_heads_dominated=dominated[s],
                    mean_score=score_sum[s] / score_n[s] if score_n[s] else float("nan"),
                    recommendation=rec.value,
                )
            )
        return records_frame(rows, SolverSelectionRow)

    @staticmethod
    def _solver_head_stats(scoped_runs, metrics, head, metric, options) -> dict[str, dict]:
        """Per-solver stats for one head: mean best-achievable score, whether it is the argmax,
        in the Tukey/Dunnett winner set (not significantly below the argmax), or dominated
        (significantly below). The unit compared is one solver's trial-score distribution: an
        argmax is not a mean, so this is a distribution comparison, not an MCB over configs."""
        target = metric_key(metric, head) if head != HEAD_GLOBAL else None
        if target is None:
            # transformer global fallback
            mnames = set(metrics["metric"].unique().to_list()) if not metrics.is_empty() else set()
            target = _resolve_target(mnames, None, metric)
        if target is None or metrics.is_empty():
            return {}
        y_long = metrics.filter(pl.col("metric") == target).select("run_id", "value")
        samples: dict[str, np.ndarray] = {}
        for s in sorted(scoped_runs["model_name"].unique().to_list()):
            ids = scoped_runs.filter(pl.col("model_name") == s)["run_id"].to_list()
            vals = y_long.filter(pl.col("run_id").is_in(ids))["value"].drop_nulls().to_numpy()
            if len(vals) >= _MIN_REPS:
                samples[s] = vals
        names = list(samples)
        if len(names) < 2:
            # a single (or zero) solver present for this head: it "wins" by default, none dominated
            return {
                s: {
                    "mean": float(np.mean(v)),
                    "is_winner": True,
                    "in_winner_set": True,
                    "dominated": False,
                }
                for s, v in samples.items()
            }
        tk = tukey_hsd(*[samples[s] for s in names])
        means = {s: float(np.mean(samples[s])) for s in names}
        winner = max(means, key=lambda k: means[k])
        wi = names.index(winner)
        out: dict[str, dict] = {}
        for i, s in enumerate(names):
            p_vs_winner = float(tk.pvalue[i, wi]) if i != wi else 1.0
            out[s] = {
                "mean": means[s],
                "is_winner": s == winner,
                "in_winner_set": (s == winner) or (p_vs_winner >= options.alpha),
                "dominated": (s != winner)
                and (p_vs_winner < options.alpha)
                and (means[s] < means[winner]),
            }
        return out
