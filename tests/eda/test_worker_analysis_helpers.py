"""Guards for eda/_worker_analysis_helpers.py, the derived tables worker_analysis.py's
sections share and the charts drawn from them.

`phase_summary` (the notebook's one table) is checked on small synthetic TrialFrames: which
trial wins per target, what counts as swept, what the next phase carried, and the cost. The
charts are checked to build (and compile, where vl_convert is installed) from a small summary,
in the family colours, with the per-category cap on the trials drawn.
"""

from __future__ import annotations

import importlib.util
import json

import polars as pl

import _worker_analysis_helpers as wc
from src.schema.display_names import FAMILY_COLOURS, FAMILY_LABELS
from tests.conftest import checked

HAS_VEGA_COMPILER = importlib.util.find_spec("vl_convert") is not None

# --------------------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------------------


def _summary() -> pl.DataFrame:
    rows = [
        {"stage": s, "model_family": f, "corpus": c, "target": t, "selected_by": "global" if s.startswith("sh") else t,
         "n_trials": 4, "best_f1": 0.5 + 0.01 * i, "compute_hours": 2.0 + i}
        for i, (s, f, c, t) in enumerate([
            ("tf1", "tfidf", "multi_lang", "type"), ("sh2", "xlmr", "multi_lang", "global"),
            ("sh2", "xlmr", "multi_lang", "type"), ("sh2", "mbert", "linux_bugs", "global"),
        ])
    ]
    frame = pl.DataFrame(rows).cast({"compute_hours": pl.Float64})
    return frame.with_columns((pl.col("stage") + " · " + pl.col("model_family").replace_strict(FAMILY_LABELS)).alias("phase_family"))


def _compiles(chart) -> None:
    if HAS_VEGA_COMPILER:
        # Vega-Lite's own compiler: a spec Altair accepts can still fail in the browser.
        import vl_convert  # pylint: disable=import-outside-toplevel

        vl_convert.vegalite_to_vega(json.dumps(chart.to_dict()))


def test_charts_build_in_family_colours():
    violations: list[str] = []
    summary = _summary()
    per_family, cap = {"xlmr": 30, "mbert": 5}, 10
    families = [f for f, n in per_family.items() for _ in range(n)]
    scores = pl.DataFrame({"model_family": families, "corpus": ["multi_lang"] * len(families),
                           "target": ["global"] * len(families), "value": [i / 40 for i in range(len(families))]})
    charts = {
        "overview": wc.overview_chart(summary, "multi_lang", ["global", "type"], dark=False),
        "cost": wc.cost_chart(summary, dark=True),
        "trials": wc.trial_distribution_chart(scores, dark=False, max_points=cap),
    }
    for name, chart in charts.items():
        with checked(violations, f"{name}_builds"):
            if chart is None:
                violations.append(f"{name}_builds: no chart")
                continue
            _compiles(chart)
    with checked(violations, "cost_bars_in_family_colours"):
        spec = json.dumps(charts["cost"].to_dict())
        missing = [f for f in ("tfidf", "xlmr", "mbert") if FAMILY_COLOURS[f] not in spec]
        if missing:
            violations.append(f"cost_bars_in_family_colours: no bar in the colour of {missing}")
    with checked(violations, "trials_drawn_up_to_the_cap"):
        datasets = charts["trials"].to_dict()["datasets"].values()
        ticks = max((len(d) for d in datasets if d and "value" in d[0] and "colour" in d[0]), default=0)
        expected = sum(min(n, cap) for n in per_family.values())
        if ticks != expected:
            violations.append(f"trials_drawn_up_to_the_cap: expected {expected} ticks at a cap of {cap}, got {ticks}")
    with checked(violations, "nothing_to_draw_gives_none"):
        if wc.cost_chart(summary.clear()) is not None or wc.trial_distribution_chart(scores.clear()) is not None:
            violations.append("nothing_to_draw_gives_none: a chart for an empty table")

    if violations:
        raise AssertionError(
            f"Validation def charts_build_in_family_colours failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# --------------------------------------------------------------------------------------
# phase summary
# --------------------------------------------------------------------------------------


def _frames(runs: list[dict], metrics: dict[str, dict[str, float]], params: dict[str, dict[str, str]]):
    """TrialFrames from {run_id: {metric: value}} / {run_id: {param: value}}, the shape
    load_trial_pair_raw returns."""
    from src.schema.hpo_report import TrialFrames

    base = {"model_name": "", "source_name": "/home/x/repo/src/hpo/transformer_hpo.py"}
    return TrialFrames(
        runs=pl.DataFrame([{**base, "start_time": i, **r} for i, r in enumerate(runs)]),
        metrics=pl.DataFrame(
            [{"run_id": r, "metric": k, "value": v} for r, kv in metrics.items() for k, v in kv.items()],
            schema={"run_id": pl.Utf8, "metric": pl.Utf8, "value": pl.Float64},
        ),
        params=pl.DataFrame(
            [{"run_id": r, "param": k, "value": v} for r, kv in params.items() for k, v in kv.items()],
            schema={"run_id": pl.Utf8, "param": pl.Utf8, "value": pl.Utf8},
        ),
    )


def _run(run_id: str, stage: str, head: str = "all", family: str = "xlmr", parent: str = "p1") -> dict:
    return {"run_id": run_id, "stage": stage, "model_family": family, "corpus": "multi_lang",
            "head": head, "parent_run_id": parent}


def _row(df: pl.DataFrame, target: str) -> dict:
    return df.filter(pl.col("target") == target).row(0, named=True)


def test_shared_stage_selects_on_global_f1_and_reports_that_trials_head_scores():
    """sh rows: the winner has the best global F1; a head row reports the head score of the
    best global trial among those that logged the head (an older trial with global F1 only
    must not leave the head cell empty)."""
    violations: list[str] = []
    frames = _frames(
        [_run("r1", "sh2"), _run("r2", "sh2"), _run("r3", "sh2")],
        {
            "r1": {"f1__global__all__m": 0.5, "f1__type__all__m": 0.70, "elapsed_seconds": 3600.0},
            "r2": {"f1__global__all__m": 0.6, "f1__type__all__m": 0.65, "elapsed_seconds": 3600.0},
            "r3": {"f1__global__all__m": 0.9, "elapsed_seconds": 7200.0},
        },
        {
            "r1": {"model__lr": "1e-05", "model__dropout": "0.1", "trial__seed": "1"},
            "r2": {"model__lr": "2e-05", "model__dropout": "0.1", "trial__seed": "2"},
            "r3": {"model__lr": "3e-05", "model__dropout": "0.1", "trial__seed": "3"},
        },
    )
    out = wc.phase_summary(frames)
    with checked(violations, "global_row_is_the_best_global_trial"):
        g = _row(out, "global")
        if not (g["best_run_id"] == "r3" and g["best_f1"] == 0.9 and g["n_trials"] == 3):
            violations.append(f"global_row_is_the_best_global_trial: got {g['best_run_id']}, {g['best_f1']}, n={g['n_trials']}")
    with checked(violations, "head_row_uses_best_global_among_trials_with_the_head"):
        t = _row(out, "type")
        if not (t["best_run_id"] == "r2" and t["best_f1"] == 0.65 and t["selected_by"] == "global"):
            violations.append(
                "head_row_uses_best_global_among_trials_with_the_head: "
                f"got {t['best_run_id']}, {t['best_f1']}, {t['selected_by']}"
            )
    with checked(violations, "swept_has_varying_hyperparameters_only"):
        swept = _row(out, "global")["swept"]
        if not ("(3)" in swept and "seed" not in swept and "dr" not in swept and "dropout" not in swept):
            violations.append(f"swept_has_varying_hyperparameters_only: seed is bookkeeping and dropout never varied, got {swept!r}")
    with checked(violations, "best_trial_config_shows_the_best_trials_value"):
        if "3.00e-05" not in _row(out, "global")["best_trial_config"]:
            violations.append(
                f"best_trial_config_shows_the_best_trials_value: got {_row(out, 'global')['best_trial_config']!r}"
            )
    with checked(violations, "cost_sums_trial_time"):
        g = _row(out, "global")
        if not (g["compute_hours"] == 4.0 and g["cost_source"] == "trials"):
            violations.append(f"cost_sums_trial_time: expected 4.0 h from trials, got {g['compute_hours']} from {g['cost_source']!r}")

    if violations:
        raise AssertionError(
            f"Validation def shared_stage_selects_on_global_f1_and_reports_that_trials_head_scores failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_per_head_stages_select_each_head_on_its_own_score():
    """uh/tf rows: one cell per head tag, chosen on that head's own F1, and no global row."""
    violations: list[str] = []
    frames = _frames(
        [_run("a1", "uh1", "type"), _run("a2", "uh1", "type"), _run("b1", "uh1", "queue")],
        {"a1": {"f1__type__all__m": 0.8}, "a2": {"f1__type__all__m": 0.7}, "b1": {"f1__queue__all__m": 0.4}},
        {"a1": {"model__lr": "1e-05"}, "a2": {"model__lr": "2e-05"}, "b1": {"model__lr": "1e-05"}},
    )
    out = wc.phase_summary(frames)
    with checked(violations, "one_row_per_head_and_no_global"):
        if not (sorted(out["target"].to_list()) == ["queue", "type"]):
            violations.append(f"one_row_per_head_and_no_global: got {out['target'].to_list()}")
    with checked(violations, "type_head_winner"):
        t = _row(out, "type")
        if not (t["best_run_id"] == "a1" and t["selected_by"] == "type" and t["n_trials"] == 2):
            violations.append(f"type_head_winner: got {t['best_run_id']}, {t['selected_by']}, n={t['n_trials']}")
    with checked(violations, "single_trial_head_sweeps_nothing"):
        if _row(out, "queue")["swept"] != "":
            violations.append(f"single_trial_head_sweeps_nothing: got {_row(out, 'queue')['swept']!r}")

    with checked(violations, "combiner_stage_selects_on_global"):
        combiner = wc.phase_summary(_frames(
            [_run("c1", "uh3"), _run("c2", "uh3")],
            {"c1": {"f1__global__all__m": 0.6, "f1__type__all__m": 0.8}, "c2": {"f1__global__all__m": 0.7, "f1__type__all__m": 0.75}},
            {"c1": {"model__lr": "1e-05"}, "c2": {"model__lr": "2e-05"}},
        ))
        g = _row(combiner, "global") if "global" in combiner["target"].to_list() else None
        if g is None or g["best_run_id"] != "c2" or g["selected_by"] != "global":
            violations.append(f"combiner_stage_selects_on_global: a uh3 stage with head 'all' must give a global row "
                              f"won by c2, got {combiner.select('target', 'best_run_id').to_dicts()}")

    if violations:
        raise AssertionError(
            f"Validation def per_head_stages_select_each_head_on_its_own_score failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_selected_config_is_what_the_next_phase_ran_not_the_best_trial():
    """The selected config is read from the next phase's matching cell: the values it
    held fixed and the ranges it swept again, with how many fixed values the best single trial
    shares, and the most common inheritance reason among its parent runs. A stage without a
    next-phase cell selects nothing."""
    violations: list[str] = []
    frames = _frames(
        [_run("r1", "sh2"), _run("r2", "sh2")],
        {"r1": {"f1__global__all__m": 0.5}, "r2": {"f1__global__all__m": 0.6}},
        {
            "r1": {"model__lr": "1e-05", "model__dropout": "0.1", "model__bs": "8"},
            "r2": {"model__lr": "5e-05", "model__dropout": "0.3", "model__bs": "16"},
        },
    )
    nxt = _frames(
        [_run("n1", "sh3", parent="q1"), _run("n2", "sh3", parent="q1"), _run("n3", "sh3", parent="q2")],
        {},
        {
            "n1": {"model__lr": "2e-05", "model__dropout": "0.3", "model__bs": "8"},
            "n2": {"model__lr": "4e-05", "model__dropout": "0.3", "model__bs": "8"},
            "n3": {"model__lr": "3e-05", "model__dropout": "0.3", "model__bs": "8"},
        },
    )
    reasons = pl.DataFrame(
        {"parent_run_id": ["q1", "q2", "other"], wc.INHERITED_REASON: ["pooled cleanly", "pooled cleanly", "elsewhere"]}
    )
    row = _row(wc.phase_summary(frames, nxt, reasons), "global")
    with checked(violations, "fixed_values_come_from_the_next_phase"):
        if not ("dr=0.3" in row["selected_config"] and "bs=8" in row["selected_config"]):
            violations.append(f"fixed_values_come_from_the_next_phase: got {row['selected_config']!r}")
    with checked(violations, "re_swept_range_is_named"):
        if "lr re-swept 2.00e-05..4.00e-05" not in row["selected_config"]:
            violations.append(f"re_swept_range_is_named: got {row['selected_config']!r}")
    with checked(violations, "best_trial_agreement_counts_fixed_values"):
        # best trial r2 has dropout 0.3 (selected) and bs 16 (selected 8): 1 of 2.
        if row["best_matches"] != "1 of 2":
            violations.append(f"best_trial_agreement_counts_fixed_values: got {row['best_matches']!r}")
    with checked(violations, "read_from_names_the_next_phase"):
        if row["selected_from"] != "sh3":
            violations.append(f"read_from_names_the_next_phase: got {row['selected_from']!r}")
    with checked(violations, "reason_from_the_next_phases_parents"):
        if row["next_reason"] != "pooled cleanly":
            violations.append(f"reason_from_the_next_phases_parents: got {row['next_reason']!r}")
    with checked(violations, "no_next_phase_selects_nothing"):
        alone = _row(wc.phase_summary(frames), "global")
        if not (alone["selected_config"] == "" and alone["best_matches"] == "" and alone["selected_from"] == ""):
            violations.append(f"no_next_phase_selects_nothing: got {alone['selected_config']!r}, {alone['best_matches']!r}")

    if violations:
        raise AssertionError(
            f"Validation def selected_config_is_what_the_next_phase_ran_not_the_best_trial failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_combiner_runs_are_read_under_their_base_family():
    """uh2/uh3 runs log model_family "<family>-ensemble" with head "all": the summary and the
    trial scores show them under the family, uh2 selects from uh3, and uh1 (whose settings the
    combiner inherits none of) selects nothing."""
    violations: list[str] = []
    combiner = _frames(
        [_run("c1", "uh2", family="mbert-ensemble"), _run("c2", "uh2", family="mbert-ensemble")],
        {"c1": {"f1__global__all__m": 0.6, "f1__type__all__m": 0.8},
         "c2": {"f1__global__all__m": 0.7, "f1__type__all__m": 0.75}},
        {"c1": {"model__lr": "1e-03", "model__dropout": "0.1"}, "c2": {"model__lr": "1e-03", "model__dropout": "0.3"}},
    )
    narrowed = _frames(
        [_run("n1", "uh3", family="mbert-ensemble", parent="q1")], {}, {"n1": {"model__dropout": "0.3"}}
    )

    with checked(violations, "summary_family_has_no_suffix"):
        families = wc.phase_summary(combiner)["model_family"].unique().to_list()
        if families != ["mbert"]:
            violations.append(f"summary_family_has_no_suffix: got {families}")
    with checked(violations, "uh2_selects_from_uh3"):
        row = _row(wc.phase_summary(combiner, narrowed), "global")
        if not (row["selected_config"] == "dr=0.3" and row["selected_from"] == "uh3"):
            violations.append(f"uh2_selects_from_uh3: got {row['selected_config']!r} from {row['selected_from']!r}")
    with checked(violations, "combiner_scores_are_global_under_the_family"):
        scores = wc.selection_scores(combiner)
        got = sorted(scores.select("model_family", "target", "value").rows())
        if got != [("mbert", "global", 0.6), ("mbert", "global", 0.7)]:
            violations.append(f"combiner_scores_are_global_under_the_family: got {got}")
    with checked(violations, "specialist_scores_are_each_heads_own"):
        specialists = _frames(
            [_run("a1", "uh1", "type"), _run("b1", "uh1", "queue")],
            {"a1": {"f1__type__all__m": 0.8, "f1__queue__all__m": 0.1}, "b1": {"f1__queue__all__m": 0.4}},
            {},
        )
        got = sorted(wc.selection_scores(specialists).select("target", "value").rows())
        if got != [("queue", 0.4), ("type", 0.8)]:
            violations.append(f"specialist_scores_are_each_heads_own: got {got}")
    with checked(violations, "uh1_selects_nothing_from_the_combiner"):
        if wc.next_phase("uh1") is not None or wc.next_phase("uh2") != "uh3":
            violations.append(
                f"uh1_selects_nothing_from_the_combiner: got {wc.next_phase('uh1')!r}, {wc.next_phase('uh2')!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def combiner_runs_are_read_under_their_base_family failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_phase_summary_edges_sweep_time_empty_input_and_phase_order():
    """TF-IDF logs time per sweep, not per trial; an empty stage gives the typed empty frame;
    next_phase stops after phase 3."""
    violations: list[str] = []
    frames = _frames(
        [_run("t1", "tf2", "type", "tfidf", "p1"), _run("t2", "tf2", "type", "tfidf", "p2")],
        {"t1": {"f1__type__all__m": 0.8}, "t2": {"f1__type__all__m": 0.7}},
        {},
    )
    parent_elapsed = pl.DataFrame({"parent_run_id": ["p1", "p2", "p9"], "elapsed_seconds": [1800.0, 1800.0, 99999.0]})
    with checked(violations, "sweep_time_fallback"):
        row = _row(wc.phase_summary(frames, parent_elapsed=parent_elapsed), "type")
        if not (row["compute_hours"] == 1.0 and row["cost_source"] == "sweeps"):
            violations.append(
                "sweep_time_fallback: expected 1.0 h from this cell's own sweeps, "
                f"got {row['compute_hours']} from {row['cost_source']!r}"
            )
    with checked(violations, "empty_stage_gives_typed_empty_frame"):
        from src.schema.hpo_report import TrialFrames

        empty = wc.phase_summary(TrialFrames(pl.DataFrame(), pl.DataFrame(), pl.DataFrame()))
        if not (empty.is_empty() and list(empty.columns) == list(wc.PHASE_SUMMARY_SCHEMA)):
            violations.append(f"empty_stage_gives_typed_empty_frame: got columns {empty.columns}")
    with checked(violations, "next_phase_within_lineage"):
        got = [wc.next_phase(s) for s in ("tf1", "sh2", "uh3", "sh4")]
        if got != ["tf2", "sh3", None, None]:
            violations.append(f"next_phase_within_lineage: got {got}")

    if violations:
        raise AssertionError(
            f"Validation def phase_summary_edges_sweep_time_empty_input_and_phase_order failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
