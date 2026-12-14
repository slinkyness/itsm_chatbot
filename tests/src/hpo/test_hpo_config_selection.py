"""Tests for src/hpo/hpo_config_selection.py: statistically-grounded config selection
for HPO stage-transitions.

`resolve_stage_config`/`resolve_tfidf_overrides` both fetch their own trial history from
Postgres (`_load_frames` -> `load_trial_pair_raw`) and are out of scope for a DB-free unit
test; `resolve_sweep_config`'s short-circuit branches (no prior stage, fully-fixed fast
path, LR-schedule forcing) are tested here by monkeypatching `resolve_stage_config` itself
and asserting whether it was reached, so a DB round trip is never attempted. Everything
downstream of a `TrialFrames` object (`_resolve_cell` and its pure helpers) is tested
directly against `make_trials`/`SPACES` (tests/src/conftest.py): the same real
registry-backed fixtures test_hpo_report.py uses.

Also covers: head-disagreement log order. Checkpoint-pool promotion is
tests/src/hpo/test_checkpoint_pool.py.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import polars as pl
import pytest

from src.config.etl import CORPUS_SPECS
from src.hpo import hpo_config_selection as hcs
from src.hpo.hpo_config_selection import (
    _ResolvedCell,
    _axis_kind,
    _midpoint,
    _provenance,
    _recover_level,
    _resolve_cell,
    _unfold_layer_spec,
    _winner_summary,
    resolve_sweep_config,
)
from src.schema.hpo_report import (
    PoolingResolution,
    ReportOptions,
    TrialFrames,
    skipped_stage_config,
)
from tests.conftest import checked


# ── config selection ──────────────────────────────────────────────────────────────────────────


@pytest.fixture
def fast_opts() -> ReportOptions:
    return ReportOptions(n_boot=60, n_mc=60, seed=20260806)


# ── _recover_level ────────────────────────────────────────────────────────────


def test_recover_level():
    violations: list[str] = []
    cases = [
        ("matches_canon_of_value_directly", ["cls", "mean", "max"], "mean", "mean", str),
        # canon_level(True) == "1" (float(True) branch) -- the docstring's gap 1.
        ("bool_from_numeric_canon_form", [True, False], "1", True, bool),
        # canon_level(str(True)) == "True" -- the second, string-form match this closes.
        ("bool_from_string_canon_form", [True, False], "True", True, bool),
        # empty/non-matching space_values -- falls through to the explicit "True"/"False" check.
        ("bool_shortcut_true", [], "True", True, bool),
        ("bool_shortcut_false", [], "False", False, bool),
        ("int_fallback", [], "3", 3, int),
        ("float_fallback", [], "3.5", 3.5, float),
        ("raw_string_fallback", [], "concat_h", "concat_h", str),
    ]
    for label, space_values, level, want, want_type in cases:
        with checked(violations, label):
            got = _recover_level(space_values, level)
            if got != want or type(got) is not want_type:
                violations.append(
                    f"{label}: _recover_level({space_values!r}, {level!r}) must give {want!r} "
                    f"({want_type.__name__}), got {got!r} ({type(got).__name__})"
                )

    if violations:
        raise AssertionError(
            f"Validation def _recover_level failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _unfold_layer_spec ────────────────────────────────────────────────────────


def test_unfold_layer_spec():
    violations: list[str] = []
    cases = [
        ("splits_agg_and_n_layers", {"layer_aggregation": ["concat_h", "last"]}, "concat_h@3",
         {"layer_aggregation": "concat_h", "n_layers": 3}),
        ("recovers_declared_agg_value", {"layer_aggregation": ["last"]}, "last@1",
         {"layer_aggregation": "last", "n_layers": 1}),
    ]
    for label, space, spec, want in cases:
        with checked(violations, label):
            got = _unfold_layer_spec(space, spec)
            if got != want:
                violations.append(f"{label}: {spec!r} must unfold to {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _unfold_layer_spec failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _axis_kind / _midpoint ─────────────────────────────────────────────────────


def test_axis_kind():
    violations: list[str] = []
    cases = [
        ("declared_log_uniform", {"learning_rate": ("log_uniform", 1e-5, 5e-4)}, "learning_rate", "log_uniform"),
        ("discrete_axis_falls_back_to_uniform", {"pooling": ["cls", "mean"]}, "pooling", "uniform"),
        ("absent_axis_falls_back_to_uniform", {}, "learning_rate", "uniform"),
    ]
    for label, space, axis, want in cases:
        with checked(violations, label):
            got = _axis_kind(space, axis)
            if got != want:
                violations.append(f"{label}: expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _axis_kind failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_midpoint():
    violations: list[str] = []
    cases = [
        ("uniform_is_arithmetic_mean", "uniform", 0.1, 0.3, 0.2),
        ("log_uniform_is_geometric_mean", "log_uniform", 1e-5, 1e-3, (1e-5 * 1e-3) ** 0.5),
    ]
    for label, kind, lo, hi, want in cases:
        with checked(violations, label):
            got = _midpoint(kind, lo, hi)
            if got != pytest.approx(want):
                violations.append(f"{label}: midpoint of [{lo}, {hi}] must be {want}, got {got}")

    if violations:
        raise AssertionError(
            f"Validation def _midpoint failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _winner_summary ────────────────────────────────────────────────────────────


def test_winner_summary():
    import polars as pl

    violations: list[str] = []
    with checked(violations, "empty_frame_summarise_as_no_data"):
        got = _winner_summary(pl.DataFrame({"axis": [], "level": [], "is_winner": []}))
        if got != "(no data)":
            violations.append(f"empty_frame_summarise_as_no_data: an empty frame must summarise as '(no data)', got {got!r}")

    with checked(violations, "only_winning_levels_may_listed"):
        df = pl.DataFrame(
            {
                "axis": ["pooling", "pooling", "input"],
                "level": ["cls", "mean", "full"],
                "is_winner": [False, True, True],
            }
        )
        got = _winner_summary(df)
        if got != "pooling=mean, input=full":
            violations.append(f"only_winning_levels_may_listed: only winning levels may be listed, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _winner_summary failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _provenance ────────────────────────────────────────────────────────────────


def _resolved_cell(**overrides) -> _ResolvedCell:
    fields = dict(
        rep=None,
        pooling=PoolingResolution(),
        discrete_values={},
        continuous_axes=[],
        continuous_view=None,
        unresolved_axes={},
        empty=False,
    )
    fields.update(overrides)
    return _ResolvedCell(**fields)


def test_provenance():
    violations: list[str] = []

    with checked(violations, "empty_cell_not_settled"):
        tags, params, _ = _provenance("sh1", _resolved_cell(empty=True), settled=False)
        if tags["inherited_config_settled"] != "false":
            violations.append(f"empty_cell_not_settled: an empty cell is not settled, got {tags['inherited_config_settled']!r}")
        if params["inherited_config_reason"] != "no trial data for this cell":
            violations.append(f"empty_cell_reason: the reason must say there is no data, got {params['inherited_config_reason']!r}")

    with checked(violations, "got"):
        _, params, metrics = _provenance("sh1", _resolved_cell(pooling=PoolingResolution()), settled=True)
        if params["inherited_config_reason"] != "pooled cleanly, no interaction flagged":
            violations.append(f"got: got {params['inherited_config_reason']!r}")
        if metrics["inherited_config_n_flagged"] != 0.0:
            violations.append(f"pooled_cleanly_reason: no axis may be flagged, got {metrics['inherited_config_n_flagged']}")

    with checked(violations, "fallback_needed_lists_flagged_axes"):
        pooling = PoolingResolution(flagged={"dropout": ["sample_abs"]})
        _, params, metrics = _provenance("sh1", _resolved_cell(pooling=pooling), settled=False)
        if "dropout" not in params["inherited_config_reason"]:
            violations.append(
                f"fallback_needed_lists_flagged_axes: the reason must name the flagged axis, "
                f"got {params['inherited_config_reason']!r}"
            )
        if metrics["inherited_config_n_flagged"] != 1.0:
            violations.append(
                f"fallback_needed_lists_flagged_axes: one flagged axis expected, got {metrics['inherited_config_n_flagged']}"
            )

    with checked(violations, "tied_set_size_tagged"):
        tags, _, _ = _provenance("sh1", _resolved_cell(tied_set_size=3, n_head_disagree=2), settled=True)
        if tags["winner_tied_set_size"] != "3":
            violations.append(f"tied_set_size_tagged: tied set size must be tagged, got {tags['winner_tied_set_size']!r}")
        if tags["inherited_config_head_disagreement"] != "2":
            violations.append(
                f"tied_set_and_head_disagreement_tags: head disagreement must be tagged, "
                f"got {tags['inherited_config_head_disagreement']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _provenance failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _resolve_cell ──────────────────────────────────────────────────────────────


def test_resolve_cell_empty_frames_is_marked_empty(SPACES):
    violations: list[str] = []
    import polars as pl

    empty = TrialFrames(
        runs=pl.DataFrame(
            schema={
                "run_id": pl.Utf8, "parent_run_id": pl.Utf8, "status": pl.Utf8,
                "start_time": pl.Int64, "source_name": pl.Utf8, "corpus": pl.Utf8,
                "model_family": pl.Utf8, "model_name": pl.Utf8, "stage": pl.Utf8,
            }
        ),
        metrics=pl.DataFrame(schema={"run_id": pl.Utf8, "metric": pl.Utf8, "value": pl.Float64}),
        params=pl.DataFrame(schema={"run_id": pl.Utf8, "param": pl.Utf8, "value": pl.Utf8}),
    )
    resolved = _resolve_cell(empty, "sh1", "multi_lang", "mbert", SPACES[("sh1", "subword")], None, None)
    with checked(violations, "frames_with_no_trials_resolve_as_empty"):
        if not (resolved.empty is True):
            violations.append("frames_with_no_trials_resolve_as_empty: frames with no trials must resolve as an empty cell")
    with checked(violations, "empty_cell_carries_no_discrete_values"):
        if not (resolved.discrete_values == {}):
            violations.append(f"empty_cell_carries_no_discrete_values: an empty cell carries no discrete values, got {resolved.discrete_values!r}")
    with checked(violations, "empty_cell_carries_no_continuous_axes"):
        if not (resolved.continuous_axes == []):
            violations.append(f"empty_cell_carries_no_continuous_axes: an empty cell carries no continuous axes, got {resolved.continuous_axes!r}")

    if violations:
        raise AssertionError(
            f"Validation def resolve_cell_empty_frames_is_marked_empty failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_cell_recovers_decisive_discrete_winner(make_trials, SPACES, fast_opts):
    violations: list[str] = []
    axis, levels = "pooling", list(SPACES[("sh1", "subword")]["pooling"])
    winner = levels[0]
    trials = make_trials(
        effects={axis: {winner: 0.25}}, reps=20, sigma=0.01, stage="sh1", family="mbert"
    )
    resolved = _resolve_cell(
        trials, "sh1", "multi_lang", "mbert", SPACES[("sh1", "subword")], None, fast_opts
    )
    with checked(violations, "cell_with_trials_not_marked_empty"):
        if not (resolved.empty is False):
            violations.append("cell_with_trials_not_marked_empty: a cell with trials must not be marked empty")
    with checked(violations, "clearly_decisive_winner_large_effect"):
        if not (resolved.discrete_values.get(axis) == winner):
            violations.append("clearly_decisive_winner_large_effect: a clearly-decisive winner (large effect, many reps) must be recovered as the "
                "correctly-typed original value, not left unresolved")
    with checked(violations, "decisive_winner_not_also_reported"):
        if not (axis not in resolved.unresolved_axes):
            violations.append(f"decisive_winner_not_also_reported: a decisive winner must not also be reported unresolved, got {resolved.unresolved_axes!r}")

    if violations:
        raise AssertionError(
            f"Validation def resolve_cell_recovers_decisive_discrete_winner failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_cell_flags_unsettled_axis_when_data_is_sparse(make_trials, SPACES):
    violations: list[str] = []
    space = SPACES[("sh1", "subword")]
    axes = sorted(k for k, v in space.items() if isinstance(v, list))
    one_point = [tuple(space[a][0] for a in axes)]
    trials = make_trials(points=one_point, reps=2, stage="sh1", family="mbert")
    resolved = _resolve_cell(trials, "sh1", "multi_lang", "mbert", space, None, None)
    with checked(violations, "cell_with_trials_not_marked_empty"):
        if not (resolved.empty is False):
            violations.append("cell_with_trials_not_marked_empty: a cell with trials must not be marked empty")
    with checked(violations, "single_sampled_point_no_contrast_at_all"):
        if not (resolved.unresolved_axes):
            violations.append("single_sampled_point_no_contrast_at_all: a single sampled point (no contrast at all between levels) must leave every "
                "discrete axis unresolved, never silently 'settled'")

    if violations:
        raise AssertionError(
            f"Validation def resolve_cell_flags_unsettled_axis_when_data_is_sparse failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── region conditioning: a discrete axis x continuous covariate interaction ──────


def _bs_lr_cell(make_trials, effect, seed=0):
    """sh2 cell: batch_size 8 vs 16 (dropout/seq fixed), learning_rate drawn per trial, and
    `effect(z)` added to batch 8's mean, z = log-lr position in [0, 1]."""
    import math

    lo, hi = 1e-5, 5e-4
    axes = make_trials.axes("sh2")
    fixed = {"dropout": 0.1, "max_seq_length": 256}
    points = [tuple(bs if a == "batch_size" else fixed[a] for a in axes) for bs in (8, 16)]

    def response(levels, cont):
        z = (math.log(cont["learning_rate"]) - math.log(lo)) / (math.log(hi) - math.log(lo))
        return effect(z) if levels["batch_size"] == 8 else 0.0

    return make_trials(
        points=points, reps=60, sigma=0.01, seed=seed, stage="sh2", family="mbert",
        continuous={"learning_rate": (lo, hi)}, response=response,
    )


def test_region_fallback_settles_an_interaction_that_only_changes_the_gap(make_trials, SPACES, fast_opts):
    """Batch 8 leads at every learning rate, by .03 at the low end and .13 at the high end: the
    interaction is real (the interaction test flags it) but cannot change the carried level, so
    the near-optimal-region view settles it instead of leaving it unresolved."""
    violations: list[str] = []
    from src.hpo.hpo_config_selection import selection_options

    trials = _bs_lr_cell(make_trials, lambda z: 0.03 + 0.10 * z)
    resolved = _resolve_cell(
        trials, "sh2", "multi_lang", "mbert", SPACES[("sh2", "subword")], None,
        selection_options("sh2", fast_opts),
    )
    with checked(violations, "batch_size_learning_rate_interaction"):
        if not ("learning_rate" in resolved.pooling.flagged.get("batch_size", [])):
            violations.append("batch_size_learning_rate_interaction: the batch_size x learning_rate interaction must be flagged, got "
                f"{resolved.pooling.flagged!r}")
    with checked(violations, "near_optimal_region_view_settle_flagged"):
        if not (resolved.pooling.fallback_used["batch_size"].startswith("region:learning_rate=")):
            violations.append("near_optimal_region_view_settle_flagged: the near-optimal-region view must settle the flagged axis, got "
                f"{resolved.pooling.fallback_used!r}")
    with checked(violations, "batch_8_leads_everywhere_carried"):
        if not (resolved.discrete_values["batch_size"] == 8):
            violations.append("batch_8_leads_everywhere_carried: batch 8 leads everywhere, so it must be carried, got "
                f"{resolved.discrete_values.get('batch_size')!r}")
    with checked(violations, "gap_only_interaction_not_leave_axis"):
        if not ("batch_size" not in resolved.unresolved_axes):
            violations.append("gap_only_interaction_not_leave_axis: a gap-only interaction must not leave the axis unresolved, got "
                f"{resolved.unresolved_axes!r}")

    if violations:
        raise AssertionError(
            f"Validation def region_fallback_settles_an_interaction_that_only_changes_the_gap failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_region_fallback_keeps_a_flip_inside_the_region_unresolved(make_trials, SPACES, fast_opts):
    """Batch 8 wins at low learning rates and loses at high ones (a crossing by +-.06), with no
    learning-rate main effect, so the good trials span the whole range and the winner changes
    inside it: the axis must stay unresolved, naming the sub-window where it flips."""
    violations: list[str] = []
    from src.hpo.hpo_config_selection import selection_options

    trials = _bs_lr_cell(make_trials, lambda z: 0.12 * (0.5 - z))
    resolved = _resolve_cell(
        trials, "sh2", "multi_lang", "mbert", SPACES[("sh2", "subword")], None,
        selection_options("sh2", fast_opts),
    )
    with checked(violations, "batch_size_learning_rate_interaction"):
        if not ("learning_rate" in resolved.pooling.flagged.get("batch_size", [])):
            violations.append("batch_size_learning_rate_interaction: the batch_size x learning_rate interaction must be flagged, got "
                f"{resolved.pooling.flagged!r}")
    reason = resolved.unresolved_axes.get("batch_size", "")
    with checked(violations, "winner_that_flips_inside_region_stay"):
        if not ("does not hold inside their near-optimal region" in reason):
            violations.append("winner_that_flips_inside_region_stay: a winner that flips inside the region must stay unresolved with that reason, got "
                f"{reason!r}")

    if violations:
        raise AssertionError(
            f"Validation def region_fallback_keeps_a_flip_inside_the_region_unresolved failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_in_region_restricts_trials_and_refits_noise(make_trials, fast_opts):
    violations: list[str] = []
    from src.evaluation.hpo_report import Reporter

    trials = _bs_lr_cell(make_trials, lambda z: 0.05)
    rep = Reporter.build(trials, "sh2", "multi_lang", "mbert", options=fast_opts)
    lo, hi = rep.near_optimal_region("learning_rate")
    x = rep.prepared.dm["cov__learning_rate"].to_numpy()
    with checked(violations, "region_lie_inside_sampled_range"):
        if not (x.min() <= lo <= hi <= x.max()):
            violations.append(f"region_lie_inside_sampled_range: the region must lie inside the sampled range, got [{lo}, {hi}]")
    sub = rep.in_region({"learning_rate": (lo, hi)})
    xs = sub.prepared.dm["cov__learning_rate"].to_numpy()
    with checked(violations, "region_view_keep_some_but_not_all_trials"):
        if not (0 < sub.prepared.n < rep.prepared.n):
            violations.append(f"region_view_keep_some_but_not_all_trials: the region view must keep some but not all trials, got {sub.prepared.n} of "
                f"{rep.prepared.n}")
    with checked(violations, "every_kept_trial_lie_inside_region"):
        if not (xs.min() >= lo - 1e-9 and xs.max() <= hi + 1e-9):
            violations.append(f"every_kept_trial_lie_inside_region: every kept trial must lie inside the region [{lo}, {hi}]")
    # refit, not NaN
    with checked(violations, "region_view_refit_noise_estimate"):
        if not (sub.prepared.sd_within == sub.prepared.sd_within):
            violations.append("region_view_refit_noise_estimate: the region view must refit its noise estimate, got NaN")
    with checked(violations, "raises_valueerror"):
        try:
            rep.in_region({"not_a_covariate": (0.0, 1.0)})
        except ValueError as raised:
            pass
        else:
            violations.append("raises_valueerror: must raise ValueError, returned normally")

    if violations:
        raise AssertionError(
            f"Validation def in_region_restricts_trials_and_refits_noise failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── resolve_sweep_config short-circuits (no DB call in either branch) ─────────


def test_resolve_sweep_config_no_prior_stage_skips_settled(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("resolve_stage_config must not be called when a stage has no PRIOR_STAGE entry")

    monkeypatch.setattr("src.hpo.hpo_config_selection.resolve_stage_config", _boom)
    out = resolve_sweep_config(
        "multi_lang", "mbert", "sh1", "subword",
        fixed_params_raw=[], lr_sched=False, lr_sched_peak=2e-5,
    )
    assert out == skipped_stage_config(settled=True), (
        f"with no prior stage the sweep config must be skipped as settled, got {out!r}"
    )


def test_resolve_sweep_config_fully_fixed_params_skips_without_resolving(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("resolve_stage_config must not be called when --fixed_params covers every axis")

    monkeypatch.setattr("src.hpo.hpo_config_selection.resolve_stage_config", _boom)
    fixed = ["pooling=mean", "input=full", "layer_aggregation=last", "n_layers=1"]
    out = resolve_sweep_config(
        "multi_lang", "mbert", "sh2", "subword",
        fixed_params_raw=fixed, lr_sched=False, lr_sched_peak=2e-5,
    )
    assert out == skipped_stage_config(), (
        f"fully fixed params must skip without resolving, got {out!r}"
    )


def test_resolve_sweep_config_lr_sched_force_completes_the_fully_fixed_set(monkeypatch):
    """sh3's prior (sh2) space is {learning_rate, dropout, batch_size, max_seq_length}.
    Covering every axis EXCEPT learning_rate must still reach resolve_stage_config
    (learning_rate stays open) UNLESS lr_sched=True forces it in -- proving the force
    actually participates in the fully-fixed check, not just that a fully-fixed set
    skips."""
    violations: list[str] = []
    calls = []
    monkeypatch.setattr(
        "src.hpo.hpo_config_selection.resolve_stage_config", lambda *a, **k: calls.append((a, k))
    )
    fixed = ["dropout=0.1", "batch_size=16", "max_seq_length=128"]

    out_no_force = resolve_sweep_config(
        "multi_lang", "mbert", "sh3", "subword",
        fixed_params_raw=fixed, lr_sched=False, lr_sched_peak=2e-5,
    )
    with checked(violations, "without_lr_force_learning_rate_stays"):
        if not (len(calls) == 1):
            violations.append("without_lr_force_learning_rate_stays: without the LR force, learning_rate stays open and resolve_stage_config must run")
    # the lambda stub returns None; only reachability is under test here
    with checked(violations, "without_lr_schedule_force_resolver"):
        if not (out_no_force is None):
            violations.append("without_lr_schedule_force_resolver: without the LR-schedule force the resolver must be reached (the stub returns None)")

    calls.clear()
    out_forced = resolve_sweep_config(
        "multi_lang", "mbert", "sh3", "subword",
        fixed_params_raw=fixed, lr_sched=True, lr_sched_peak=2e-5,
    )
    with checked(violations, "with_lr_sched_true_learning_rate_force"):
        if not (calls == []):
            violations.append("with_lr_sched_true_learning_rate_force: with lr_sched=True, learning_rate must be force-filled, completing the fully-fixed set")
    with checked(violations, "lr_schedule_force_complete_fully_fixed"):
        if not (out_forced == skipped_stage_config()):
            violations.append(f"lr_schedule_force_complete_fully_fixed: the LR-schedule force must complete the fully fixed set and skip, got {out_forced!r}")

    if violations:
        raise AssertionError(
            f"Validation def resolve_sweep_config_lr_sched_force_completes_the_fully_fixed_set failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── head-disagreement log order ───────────────────────────────────────────────────────────────
#
# Tests for per-head config-disagreement reporting order.
#
# The shared encoder gets ONE config for all heads, so the pooled winner is an average
# over heads of very different difficulty and nothing stops an easy head outvoting a hard
# one. The report now surfaces that, hardest head first.
#
# "Hardest" is read off `CorpusSpec.head_classes` - the corpus's own {head: num_classes}
# map - and NOT from a hardcoded list of head names, which would be wrong in a way that is
# easy to get confidently backwards: on multi_lang the hard head is `queue` (10 classes)
# and the easy one is `priority` (3), the reverse of linux_bugs' ordering where `flattened`
# (83) and `l2` (73) dominate `priority` (5). Class count is a proxy, not a measurement,
# which is why the count is printed alongside each head.


def test_head_difficulty_ordering_differs_between_corpora():
    """The reason this must be data-driven. A single hardcoded ordering cannot be right
    for both corpora."""
    violations: list[str] = []
    ml = CORPUS_SPECS["multi_lang"].head_classes
    lb = CORPUS_SPECS["linux_bugs"].head_classes

    with checked(violations, "multi_lang_heads_ordered_by_class_count"):
        if not (sorted(ml, key=ml.get, reverse=True) == ["queue", "type", "priority"]):
            violations.append(f"multi_lang_heads_ordered_by_class_count: multi_lang's heads ordered by class count must be queue, type, priority, got {ml!r}")
    with checked(violations, "linux_bugs_heads_ordered_by_class_count"):
        if not (sorted(lb, key=lb.get, reverse=True) == ["flattened", "l2", "l1", "priority"]):
            violations.append(f"linux_bugs_heads_ordered_by_class_count: linux_bugs' heads ordered by class count must be flattened, l2, l1, priority, got {lb!r}")

    with checked(violations, "on_multi_lang_queue_hard_head_priority"):
        if not (ml["queue"] > ml["priority"]):
            violations.append("on_multi_lang_queue_hard_head_priority: on multi_lang, queue is the HARD head and priority the easy one")
    with checked(violations, "on_linux_bugs_priority_among_easier"):
        if not (lb["priority"] < lb["l2"]):
            violations.append("on_linux_bugs_priority_among_easier: on linux_bugs, priority is among the easier heads")

    if violations:
        raise AssertionError(
            f"Validation def head_difficulty_ordering_differs_between_corpora failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _fmt(call):
    """Render one mock log.info(...) call's args the way logging's own %-style
    lazy formatting would -- _log_head_disagreement's calls are all
    log.info(msg, *args), never pre-formatted strings."""
    args = call.args
    return args[0] % args[1:] if len(args) > 1 else args[0]


def test_log_head_disagreement(monkeypatch):
    """Pins _log_head_disagreement across two independent scenarios: the disagreement
    block is ordered hardest-head-first with each disagreement's cost shown, and a
    Reporter failure never breaks the resolution it decorates.

    utils.logging_setup loggers have propagate=False, so both cases patch the module's
    `log` reference directly rather than relying on caplog -- same pattern as
    test_hpo_stage_tfidf_search.py::test_tf2stage_logs_fixed_drop_and_clip_params_when_present.
    """

    violations: list[str] = []

    with checked(violations, "ordered_hardest_head_first"):
        # The ordering is the whole point: a reader scanning the first line must see
        # the head whose disagreement matters most, not whichever head sorts first
        # alphabetically or happened to come back first from the Reporter.
        rows = pl.DataFrame([
            {"head": "priority", "agree": True, "delta": 0.0,
             "global_best_point_id": "G", "head_best_point_id": "G"},
            {"head": "queue", "agree": False, "delta": 0.021,
             "global_best_point_id": "G", "head_best_point_id": "H"},
            {"head": "type", "agree": True, "delta": 0.0,
             "global_best_point_id": "G", "head_best_point_id": "G"},
        ])
        monkeypatch.setattr(
            hcs.Reporter, "head_config_agreement",
            classmethod(lambda cls, *a, **k: rows),
        )
        mock_log = MagicMock()
        monkeypatch.setattr(hcs, "log", mock_log)
        n = hcs._log_head_disagreement(None, "sh1", "multi_lang", "xlmr", None)

        log_lines = [_fmt(c) for c in mock_log.info.call_args_list]
        if n != 1:
            violations.append(f"ordered_hardest_head_first: disagreement count must be 1, got {n!r}")
        heads_in_order = [
            l.split()[1] for l in log_lines if l.startswith("[head-disagreement]   ")
        ]
        if heads_in_order != ["queue", "type", "priority"]:
            violations.append(
                f"ordered_hardest_head_first: hardest head (queue, 10 classes) must lead, "
                f"got {heads_in_order!r}"
            )
        if "(10 classes)" not in log_lines[1]:
            violations.append(
                f"ordered_hardest_head_first: each head must be labelled with its class "
                f"count so the ordering is self-evidencing, got {log_lines[1]!r}"
            )
        if not any("0.0210" in l or "+0.0210" in l for l in log_lines):
            violations.append(
                f"ordered_hardest_head_first: a disagreement's COST must be shown, not "
                f"just its existence, got {log_lines!r}"
            )

    with checked(violations, "reporting_failure_never_breaks_a_resolution"):
        # This is a reporting extra bolted onto config inheritance. If it raises, the
        # resolution it decorates must still succeed -- losing a log line is
        # acceptable, losing the stage's inherited config is not.
        def _boom(cls, *a, **k):
            raise RuntimeError("reporter exploded")

        monkeypatch.setattr(hcs.Reporter, "head_config_agreement", classmethod(_boom))
        mock_log = MagicMock()
        monkeypatch.setattr(hcs, "log", mock_log)
        result = hcs._log_head_disagreement(None, "sh1", "multi_lang", "xlmr", None)
        if result != 0:
            violations.append(
                f"reporting_failure_never_breaks_a_resolution: a Reporter exception must "
                f"still return 0 disagreements, got {result!r}"
            )
        if not any("skipped" in _fmt(c) for c in mock_log.info.call_args_list):
            violations.append(
                "reporting_failure_never_breaks_a_resolution: a swallowed Reporter "
                "exception must still log that reporting was skipped"
            )

    if violations:
        raise AssertionError(
            f"Validation def _log_head_disagreement failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_degenerate_proposed_range_keeps_the_prior_range(monkeypatch):
    """2026-10-21: tf2 proposed clf__C loguniform(1.14e-4, 1.14e-4) for multi_lang/type/saga; scipy
    refused it and every tf3 launch of the cell died. An empty range must not reach the sampler."""
    rr = pl.DataFrame(
        {
            "axis": ["clf__C", "tfidf__max_df"],
            "range_action": ["SHIFT", "NARROW"],
            "proposed_lo": [1.14e-4, 0.425],
            "proposed_hi": [1.14e-4, 1.0],
            "reason": ["", ""],
        }
    )
    resolved = MagicMock(
        empty=False,
        discrete_values={},
        continuous_axes=["clf__C", "tfidf__max_df"],
        unresolved_axes={},
        pooling="pooled",
    )
    resolved.continuous_view.range_resolution.return_value = rr
    monkeypatch.setattr(hcs, "_resolve_cell", lambda *a, **k: resolved)
    monkeypatch.setattr(hcs, "tfidf_stage_space", lambda *a, **k: {})
    monkeypatch.setattr(hcs, "_axis_kind", lambda *a, **k: "loguniform")
    monkeypatch.setattr(hcs, "_provenance", lambda *a, **k: ({}, {}, {}))

    got = hcs.resolve_tfidf_overrides(MagicMock(), "tf2", "multi_lang", "type", "logreg_saga")
    problems = [
        msg
        for ok, msg in (
            ("clf__C" not in got.continuous_bounds, f"degenerate C range reached the sampler: {got.continuous_bounds}"),
            ("clf__C" in got.unresolved_axes, "the degenerate axis must be reported unresolved"),
            (got.continuous_bounds.get("tfidf__max_df") == (0.425, 1.0), "a valid range must still pass through"),
            (got.settled is False, "a cell with a degenerate axis is not settled"),
        )
        if not ok
    ]
    assert not problems, "; ".join(problems)


def test_stage_config_keeps_the_prior_range_for_a_degenerate_reopened_axis(monkeypatch):
    """The transformer side had no empty-range guard: on 2026-09-07 sh2->sh3 linux_bugs/xlmr
    resolved learning_rate to a zero-width log_uniform. A reopened axis with lo >= hi must keep the
    prior space; an axis the next stage does not reopen still collapses to its midpoint."""
    violations: list[str] = []
    rr = pl.DataFrame(
        {
            "axis": ["learning_rate", "dropout", "warmup"],
            "range_action": ["HOLD", "CLIP", "HOLD"],
            "proposed_lo": [2.48e-5, 0.15, 0.05],
            "proposed_hi": [2.48e-5, 0.35, 0.05],
            "reason": ["too few/degenerate draws", "", "too few/degenerate draws"],
        }
    )
    resolved = MagicMock(
        empty=False,
        discrete_values={},
        continuous_axes=["learning_rate", "dropout", "warmup"],
        unresolved_axes={},
        pooling="pooled",
    )
    resolved.continuous_view.range_resolution.return_value = rr
    prior = {
        "learning_rate": ("log_uniform", 1e-5, 1e-4),
        "dropout": ("uniform", 0.1, 0.5),
        "warmup": ("uniform", 0.0, 0.2),
    }
    reopened = {k: v for k, v in prior.items() if k != "warmup"}
    monkeypatch.setattr(hcs, "_load_frames", lambda *a, **k: None)
    monkeypatch.setattr(hcs, "_resolve_cell", lambda *a, **k: resolved)
    monkeypatch.setattr(hcs, "stage_space", lambda stage, kind: prior if stage == "sh2" else reopened)
    monkeypatch.setattr(hcs, "_provenance", lambda *a, **k: ({}, {}, {}))

    got = hcs.resolve_stage_config("linux_bugs", "xlmr", "sh2", "sh3")

    with checked(violations, "degenerate_override_dropped"):
        if "learning_rate" in got.range_overrides:
            violations.append(
                "degenerate_override_dropped: a zero-width learning_rate range must not reach the "
                f"sampler, got {got.range_overrides['learning_rate']}"
            )
    with checked(violations, "degenerate_axis_unresolved"):
        if "prior range kept" not in got.unresolved_axes.get("learning_rate", ""):
            violations.append(
                "degenerate_axis_unresolved: the degenerate axis must be reported unresolved with "
                f"the prior range kept, got {got.unresolved_axes.get('learning_rate')!r}"
            )
    with checked(violations, "valid_range_passes_through"):
        if got.range_overrides.get("dropout") != ("uniform", 0.15, 0.35):
            violations.append(
                "valid_range_passes_through: a valid reopened range must still pass through, got "
                f"{got.range_overrides.get('dropout')}"
            )
    with checked(violations, "not_reopened_axis_midpoint"):
        if got.base_config.get("warmup") != 0.05:
            violations.append(
                "not_reopened_axis_midpoint: an axis the next stage does not reopen must still "
                f"collapse to its midpoint, got {got.base_config.get('warmup')}"
            )
    with checked(violations, "cell_not_settled"):
        if got.settled is not False:
            violations.append("cell_not_settled: a cell with a degenerate axis is not settled")

    if violations:
        raise AssertionError(
            "Validation def stage_config_keeps_the_prior_range_for_a_degenerate_reopened_axis "
            f"failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
