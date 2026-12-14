"""Tests for src/evaluation/hpo_report.py's Reporter: construction, rendering, cross-model and
cross-head comparisons and solver selection.

Reuses tests/src/conftest.py's `make_trials` factory (the one place the real three-frame
`runs`/`metrics`/`params` shape lives) and `SPACES` (the real declared search space), so a
registry drift surfaces here instead of silently testing a stale space.

The load-bearing property this suite guards is the module's own contract: every evaluation
returns a correctly-typed frame with a STABLE schema: the happy path and the thin/degenerate
path have the same columns, never a bare `pl.DataFrame()` (the failure mode
behind every bug found in the earlier HPO-statistics cleanup). On top of that:
winner = highest adjusted mean, FLAT vs UNDERSWEPT separate correctly, the conformal winner set
is never smaller than the parametric one, and an injected interaction downgrades an axis to
UNSTABLE.

The per-question tests live beside the module that answers each question:
test_hpo_report_base.py (coverage, partitions), test_hpo_report_contrasts.py (power, LS means,
omega squared), test_hpo_report_levels.py (axis levels, interactions),
test_hpo_report_conformal.py (config winner) and test_hpo_report_ranges.py (continuous ranges).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import polars as pl
import pytest

from src.evaluation.hpo_report import Reporter
from src.schema.hpo_report import ReportOptions, TrialFrames
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import build_frames, fast_report_options


@pytest.fixture
def fast_opts() -> ReportOptions:
    """Small resample counts so the bootstrap/conformal paths run fast in CI."""
    return fast_report_options()


# ── construction / smoke ─────────────────────


def test_build_and_report_smoke(make_trials, fast_opts):
    violations: list[str] = []
    trials = make_trials(reps=6, stage="sh1", family="mbert")
    rep = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=fast_opts)
    text = rep.report()
    with checked(violations, "report_render_titled_text_with_q1"):
        if not (isinstance(text, str) and "HPO report" in text and "[Q1 coverage]" in text):
            violations.append("report_render_titled_text_with_q1: report() must render the titled text with its Q1 coverage section")
    num = rep.numerical()
    # stable tidy schema, always these columns
    with checked(violations, "numerical_keep_stable_tidy_schema"):
        if not (num.columns == [
                "stage", "corpus", "model_name", "head", "question", "scope", "axis", "level",
                "partner", "stat", "value", "ci_lo", "ci_hi", "verdict",
            ]):
            violations.append(f"numerical_keep_stable_tidy_schema: numerical() must keep its stable tidy schema, got {num.columns}")
    with checked(violations, "numerical_hold_rows_for_populated_cell"):
        if not (not num.is_empty()):
            violations.append("numerical_hold_rows_for_populated_cell: numerical() must hold rows for a populated cell")
    with checked(violations, "numerical_cover_at_least_coverage_level"):
        if not (set(num["question"].unique()) >= {"1_coverage", "5_levels"}):
            violations.append("numerical_cover_at_least_coverage_level: numerical() must cover at least the coverage and level questions, got "
                f"{sorted(num['question'].unique())}")

    if violations:
        raise AssertionError(
            f"Validation def build_and_report_smoke failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_empty_frames_degrade_typed(fast_opts):
    violations: list[str] = []
    empty = TrialFrames(pl.DataFrame(), pl.DataFrame(), pl.DataFrame())
    rep = Reporter.build(empty, "sh1", "multi_lang", "mbert", options=fast_opts)
    # every evaluation returns a typed frame with its full schema, no raise
    with checked(violations, "empty_frames_give_typed_empty_power"):
        if not (rep.power_sufficiency().columns and rep.power_sufficiency().is_empty()):
            violations.append("empty_frames_give_typed_empty_power: empty frames must give a typed, empty power table")
    with checked(violations, "empty_frames_give_empty_axis_level_table"):
        if not (rep.axis_levels().is_empty()):
            violations.append("empty_frames_give_empty_axis_level_table: empty frames must give an empty axis-level table")
    with checked(violations, "empty_frames_give_empty_interaction"):
        if not (rep.interactions().is_empty()):
            violations.append("empty_frames_give_empty_interaction: empty frames must give an empty interaction table")
    with checked(violations, "empty_frames_give_empty_range_table"):
        if not (rep.range_resolution().is_empty()):
            violations.append("empty_frames_give_empty_range_table: empty frames must give an empty range table")
    with checked(violations, "empty_frames_give_empty_stability_table"):
        if not (rep.stable_winners().is_empty()):
            violations.append("empty_frames_give_empty_stability_table: empty frames must give an empty stability table")
    cov = rep.coverage()
    with checked(violations, "empty_frames_visit_no_points"):
        if not (cov.n_visited == 0):
            violations.append(f"empty_frames_visit_no_points: empty frames visit no points, got {cov.n_visited}")
    cw = rep.config_winner()
    with checked(violations, "empty_frames_never_settle_winner"):
        if not (cw.settle is False):
            violations.append("empty_frames_never_settle_winner: empty frames must never settle a winner")
    with checked(violations, "report_still_render_text_for_empty"):
        if not (isinstance(rep.report(), str)):
            violations.append("report_still_render_text_for_empty: report() must still render text for empty frames")

    if violations:
        raise AssertionError(
            f"Validation def empty_frames_degrade_typed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── cross-model (sweep stage distribution) ─────────────────────


def _prefix_ids(tf: TrialFrames, prefix: str) -> TrialFrames:
    """make_trials reuses the same grid → identical run_ids across families; real mlflow ids
    are globally unique, so namespace them per model before merging."""
    return TrialFrames(
        runs=tf.runs.with_columns((pl.lit(prefix) + pl.col("run_id")).alias("run_id")),
        metrics=tf.metrics.with_columns((pl.lit(prefix) + pl.col("run_id")).alias("run_id")),
        params=tf.params.with_columns((pl.lit(prefix) + pl.col("run_id")).alias("run_id")),
    )


def test_compare_models_distribution(make_trials, fast_opts):
    violations: list[str] = []
    a = _prefix_ids(make_trials(reps=6, stage="sh1", family="mbert", model_name="mbert", base=0.30), "m-")
    b = _prefix_ids(make_trials(reps=6, stage="sh1", family="xlmr", model_name="xlmr", base=0.45), "x-")
    merged = TrialFrames(
        runs=pl.concat([a.runs, b.runs]),
        metrics=pl.concat([a.metrics, b.metrics]),
        params=pl.concat([a.params, b.params]),
    )
    cmp = Reporter.compare_models(merged, "sh1", "multi_lang", options=fast_opts)
    with checked(violations, "comparing_two_models_produce_row"):
        if not (not cmp.is_empty()):
            violations.append("comparing_two_models_produce_row: comparing two models must produce a row")
    with checked(violations, "non_eval_stage_compared_by_distribution"):
        if not (set(cmp["method"].unique()) == {"distribution"}):
            violations.append(f"non_eval_stage_compared_by_distribution: a non-eval stage must be compared by distribution, got {sorted(cmp['method'].unique())}")
    row = cmp.row(0, named=True)
    # xlmr (base 0.45) should beat mbert (base 0.30)
    with checked(violations, "model_with_higher_base_f1_win"):
        if not (row["winner"] == "xlmr"):
            violations.append(f"model_with_higher_base_f1_win: the model with the higher base F1 must win, got {row['winner']!r}")

    if violations:
        raise AssertionError(
            f"Validation def compare_models_distribution failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compare_models_mcnemar_reaches_significance_and_disambiguates_labels(tmp_path):
    """B3: an eval-stage (tf4/sh4/uh4) call must reach the McNemar path without
    raising on import: it previously imported the long-gone `model.significance`/
    `model.mlflow_logging`, which crashed before any comparison ran (zero test
    coverage caught this, since test_compare_models_distribution above only
    exercises a non-eval stage). B4: a same-family sh4-vs-uh4 pair must come back
    with (arch, family, stage) labels, not indistinguishable "mbert"/"mbert"."""
    violations: list[str] = []
    from src.evaluation.model_predictions import save_predictions_artifact

    y_true = np.zeros(30, dtype=int)
    preds_sh4 = {"priority": {"y_true": y_true, "y_pred": np.zeros(30, dtype=int)}}  # always correct
    preds_uh4 = {"priority": {"y_true": y_true, "y_pred": np.ones(30, dtype=int)}}  # always wrong
    save_predictions_artifact(preds_sh4, tmp_path / "run-sh4" / "predictions.npz")
    save_predictions_artifact(preds_uh4, tmp_path / "run-uh4" / "predictions.npz")

    def _run_mock(run_id, stage, arch):
        run = MagicMock()
        run.info.run_id = run_id
        run.data.tags = {"stage": stage, "model_name": "mbert", "arch": arch}
        return run

    def _get_experiment(name):
        if name != "ticket_cls_mbert":
            return None
        exp = MagicMock()
        exp.experiment_id = "exp-mbert"
        return exp

    client = MagicMock()
    client.get_experiment_by_name.side_effect = _get_experiment
    client.search_runs.return_value = [
        _run_mock("run-sh4", "sh4", "shared"),
        _run_mock("run-uh4", "uh4", "independent"),
    ]
    client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)

    empty = TrialFrames(runs=pl.DataFrame(), metrics=pl.DataFrame(), params=pl.DataFrame())
    cmp = Reporter.compare_models(empty, "sh4", "multi_lang", client=client)

    with checked(violations, "mcnemar_path_produce_row_not_silently_no"):
        if not (not cmp.is_empty()):
            violations.append("mcnemar_path_produce_row_not_silently_no: the McNemar path must produce a row, not silently no-op")
    row = cmp.row(0, named=True)
    with checked(violations, "eval_stage_compared_with_mcnemar"):
        if not (row["method"] == "mcnemar"):
            violations.append(f"eval_stage_compared_with_mcnemar: an eval stage must be compared with McNemar, got {row['method']!r}")
    labels = {row["model_a"], row["model_b"]}
    with checked(violations, "same_family_sh4_vs_uh4_pair_labeled_by"):
        if not (labels == {"shared/mbert@sh4", "independent/mbert@uh4"}):
            violations.append(f"same_family_sh4_vs_uh4_pair_labeled_by: a same-family sh4-vs-uh4 pair must be labeled by (arch, family, stage), not "
                f"collapse to identical family names, got {labels!r}")
    with checked(violations, "mcnemar_test_accuracy"):
        if not (row["winner_metric"] == "accuracy"):
            violations.append("mcnemar_test_accuracy: McNemar is a test of accuracy")
    with checked(violations, "always_correct_run_win_named_by_label"):
        if not (row["winner"] == "shared/mbert@sh4"):
            violations.append(f"always_correct_run_win_named_by_label: the always-correct run must win, named by its label, got {row['winner']!r}")

    if violations:
        raise AssertionError(
            f"Validation def compare_models_mcnemar_reaches_significance_and_disambiguates_labels failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── tfidf requires an explicit head ─────────────────────


def test_tfidf_requires_head(make_trials, fast_opts):
    # a tfidf-shaped frame: model_family=tfidf, a solver model_name, a per-head target only
    trials = make_trials(
        reps=6, stage="sh1", family="mbert", target="f1__priority__all__m",
    )
    # rebuild the runs with tfidf identity so build() sees family=tfidf
    runs = trials.runs.with_columns(
        pl.lit("tfidf").alias("model_family"), pl.lit("svm").alias("model_name")
    )
    tf = TrialFrames(runs=runs, metrics=trials.metrics, params=trials.params)
    with pytest.raises(ValueError, match="explicit `head=`"):
        Reporter.build(tf, "sh1", "multi_lang", "svm", options=fast_opts)


def test_build_all_transformer_has_global(make_trials, fast_opts):
    violations: list[str] = []
    trials = make_trials(reps=4, stage="sh1", family="mbert")  # logs only the global target
    reporters = Reporter.build_all(trials, "sh1", "multi_lang", "mbert", options=fast_opts)
    with checked(violations, "transformer_cell_get_global_reporter"):
        if not ("global" in reporters):
            violations.append(f"transformer_cell_get_global_reporter: a transformer cell must get a global reporter, got {sorted(reporters)}")
    with checked(violations, "build_all_return_reporters_only"):
        if not (all(isinstance(r, Reporter) for r in reporters.values())):
            violations.append("build_all_return_reporters_only: build_all must return Reporters only")

    if violations:
        raise AssertionError(
            f"Validation def build_all_transformer_has_global failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_head_config_agreement_detects_disagreement(fast_opts):
    # transformer cell over a 2x2 pooling x input grid; global best is one point, the priority
    # head's best is a DIFFERENT point → head_config_agreement flags the disagreement.
    violations: list[str] = []
    from src.schema.mlflow_naming import _TRIAL_PARAM_RENAME
    ren = _TRIAL_PARAM_RENAME
    pools, inputs = ["mean", "cls"], ["full", "truncated"]
    rng = np.random.default_rng(0)
    rows = []
    for pi, pool in enumerate(pools):
        for ii, inp in enumerate(inputs):
            for r in range(12):
                g = 0.30 + (0.25 if (pool, inp) == ("mean", "truncated") else 0.0)
                pr = 0.30 + (0.25 if (pool, inp) == ("cls", "full") else 0.0)
                rows.append({
                    "run_id": f"{pool}-{inp}-{r}", "model_family": "mbert", "model_name": "mbert",
                    "corpus": "multi_lang", "stage": "sh1",
                    "metrics": {
                        "f1__global__all__m": g + rng.normal(0, 0.01),
                        "f1__priority__all__m": pr + rng.normal(0, 0.01),
                    },
                    "params": {ren.get("pooling", "pooling"): pool, ren.get("input", "input"): inp},
                })
    frames = build_frames(rows)
    agree = Reporter.head_config_agreement(frames, "sh1", "multi_lang", "mbert", options=fast_opts)
    with checked(violations, "head_agreement_hold_rows"):
        if not (not agree.is_empty()):
            violations.append("head_agreement_hold_rows: head agreement must hold rows")
    prio = agree.filter(pl.col("head") == "priority")
    with checked(violations, "priority_head_get_one_agreement_row"):
        if not (prio.height == 1):
            violations.append(f"priority_head_get_one_agreement_row: the priority head must get one agreement row, got {prio.height}")
    # global winner = (mean, truncated); priority winner = (cls, full) → disagree
    with checked(violations, "head_whose_best_point_differs_from"):
        if not (prio["agree"][0] is False):
            violations.append("head_whose_best_point_differs_from: a head whose best point differs from the global best must disagree")
    with checked(violations, "disagreeing_points_both_reported"):
        if not (prio["global_best_point_id"][0] != prio["head_best_point_id"][0]):
            violations.append("disagreeing_points_both_reported: the disagreeing points must both be reported")

    if violations:
        raise AssertionError(
            f"Validation def head_config_agreement_detects_disagreement failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_solver_selection_flags_drop_and_best(fast_opts):
    # two tfidf solvers over two heads; svm dominates cnb in both heads → svm BEST, cnb DROP.
    violations: list[str] = []
    rng = np.random.default_rng(1)
    rows = []
    for solver, bump in (("svm", 0.20), ("cnb", 0.0)):
        for head_val, head in ((0.40, "priority"), (0.35, "type")):
            for r in range(15):
                score = head_val + bump + rng.normal(0, 0.01)
                rows.append({
                    "run_id": f"{solver}-{head}-{r}", "model_family": "tfidf",
                    "model_name": solver, "corpus": "multi_lang", "stage": "tf1",
                    "metrics": {f"f1__{head}__all__m": score},
                    "params": {"clf__C": 1.0},
                })
    frames = build_frames(rows)
    sel = Reporter.solver_selection(frames, "tf1", "multi_lang", options=fast_opts)
    with checked(violations, "every_solver_get_row"):
        if not (set(sel["solver"]) == {"svm", "cnb"}):
            violations.append(f"every_solver_get_row: every solver must get a row, got {sorted(sel['solver'])}")
    recs = {r["solver"]: r["recommendation"] for r in sel.iter_rows(named=True)}
    with checked(violations, "solver_that_wins_every_head_best"):
        if not (recs["svm"] == "BEST"):
            violations.append(f"solver_that_wins_every_head_best: the solver that wins every head must be BEST, got {recs['svm']!r}")
    with checked(violations, "dominated_solver_drop"):
        if not (recs["cnb"] == "DROP"):
            violations.append(f"dominated_solver_drop: a dominated solver must be DROP, got {recs['cnb']!r}")
    svm = sel.filter(pl.col("solver") == "svm").row(0, named=True)
    # wins both heads
    with checked(violations, "svm_wins_both_heads"):
        if not (svm["n_heads_won"] == 2):
            violations.append(f"svm_wins_both_heads: svm wins both heads, got {svm['n_heads_won']}")

    if violations:
        raise AssertionError(
            f"Validation def solver_selection_flags_drop_and_best failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_solver_selection_flags_insufficient_not_keep(fast_opts):
    # A solver that never reaches _MIN_REPS (2) completed trials in ANY head was never
    # actually compared - it must not be silently labelled KEEP (which asserts it WAS
    # measured and held its own): that mislabeling is also what made it render as an
    # invisible zero-width bar in solver_selection_chart, visually indistinguishable from
    # there being only one solver at all.
    violations: list[str] = []
    rng = np.random.default_rng(2)
    rows = []
    for solver, bump, reps in (("svm", 0.20, 15), ("cnb", 0.0, 15), ("logreg_saga", 0.10, 1)):
        for head_val, head in ((0.40, "priority"), (0.35, "type")):
            for r in range(reps):
                score = head_val + bump + rng.normal(0, 0.01)
                rows.append({
                    "run_id": f"{solver}-{head}-{r}", "model_family": "tfidf",
                    "model_name": solver, "corpus": "multi_lang", "stage": "tf1",
                    "metrics": {f"f1__{head}__all__m": score},
                    "params": {"clf__C": 1.0},
                })
    frames = build_frames(rows)
    sel = Reporter.solver_selection(frames, "tf1", "multi_lang", options=fast_opts)
    with checked(violations, "every_solver_get_row"):
        if not (set(sel["solver"]) == {"svm", "cnb", "logreg_saga"}):
            violations.append(f"every_solver_get_row: every solver must get a row, got {sorted(sel['solver'])}")
    row = sel.filter(pl.col("solver") == "logreg_saga").row(0, named=True)
    with checked(violations, "solver_never_compared_insufficient_not"):
        if not (row["recommendation"] == "INSUFFICIENT"):
            violations.append(f"solver_never_compared_insufficient_not: a solver never compared must be INSUFFICIENT, not KEEP, got {row['recommendation']!r}")
    with checked(violations, "solver_below_minimum_replicates_compared"):
        if not (row["n_heads"] == 0):
            violations.append(f"solver_below_minimum_replicates_compared: a solver below the minimum replicates is compared on no head, got {row['n_heads']}")

    if violations:
        raise AssertionError(
            f"Validation def solver_selection_flags_insufficient_not_keep failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_layer_spec_fold(make_trials, fast_opts):
    # sh1 declares the aliased layer_aggregation x n_layers pair; the Reporter should fold them
    # into one `layer_spec` axis (last@1 as a single level), not evaluate them separately.
    violations: list[str] = []
    trials = make_trials(reps=4, stage="sh1", family="mbert")
    rep = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=fast_opts)
    axes = set(rep._prep.discrete_axes)
    with checked(violations, "layer_aggregation_layers_fold_into_layer"):
        if not ("layer_spec" in axes):
            violations.append(f"layer_aggregation_layers_fold_into_layer: layer_aggregation and n_layers must fold into layer_spec, got {sorted(axes)}")
    with checked(violations, "folded_axes_not_also_evaluated"):
        if not ("layer_aggregation" not in axes and "n_layers" not in axes):
            violations.append(f"folded_axes_not_also_evaluated: the folded axes must not also be evaluated separately, got {sorted(axes)}")
    levels = set(rep.axis_levels().filter(pl.col("axis") == "layer_spec")["level"].to_list())
    with checked(violations, "last_1_single_layer_spec_level"):
        if not ("last@1" in levels):
            violations.append(f"last_1_single_layer_spec_level: last@1 must be a single layer_spec level, got {sorted(levels)}")
    # every level is the combined "agg@n" shape (or last@1)
    with checked(violations, "every_layer_spec_level_agg"):
        if not (all("@" in lv for lv in levels)):
            violations.append(f"every_layer_spec_level_agg: every layer_spec level must be agg@n, got {sorted(levels)}")
    # the fold must NOT produce a spurious layer_aggregation x n_layers interaction pair
    it = rep.interactions()
    pair = it.filter(
        (pl.col("axis_a").is_in(["layer_aggregation", "n_layers"]))
        | (pl.col("axis_b").is_in(["layer_aggregation", "n_layers"]))
    )
    with checked(violations, "fold_not_produce_layer_aggregation"):
        if not (pair.is_empty()):
            violations.append("fold_not_produce_layer_aggregation: the fold must not produce a layer_aggregation x n_layers interaction")

    # opting out keeps them separate
    opts_split = ReportOptions(n_boot=60, n_mc=60, combine_layer_spec=False)
    rep2 = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=opts_split)
    axes2 = set(rep2._prep.discrete_axes)
    with checked(violations, "combine_layer_spec_false_keep_axes"):
        if not ("layer_aggregation" in axes2 and "n_layers" in axes2 and "layer_spec" not in axes2):
            violations.append(f"combine_layer_spec_false_keep_axes: combine_layer_spec=False must keep the axes separate, got {sorted(axes2)}")

    if violations:
        raise AssertionError(
            f"Validation def layer_spec_fold failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
