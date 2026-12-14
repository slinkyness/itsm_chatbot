"""eda/_hpo_charts.py's charts over raw trials: the axis strip, the learning-rate buckets, the GP
optimum, the exploration matrix, stage progression and the loss curves (all on the shared forms
of eda/_chart_forms.py)."""

import json
import math

import polars as pl

from _chart_helpers import BACKGROUND
from _hpo_charts import (
    AXIS_BINS,
    axis_effect_panel,
    axis_effect_strip,
    batch_loss_lr_chart,
    continuous_optimum_chart,
    exploration_chart,
    loss_trajectory_chart,
    lr_bucket_chart,
    plot_progression,
)
from src.schema.display_names import FAMILY_COLOURS
from tests.conftest import checked


def _spec(chart) -> str:
    return json.dumps(chart.to_dict())


def _datasets(chart) -> list[dict]:
    """Every row of every inline dataset of a chart."""
    return [row for rows in chart.to_dict().get("datasets", {}).values() for row in rows]


def _continuous_frame():
    xs = [10 ** (-5 + 2 * i / 39) for i in range(40)]
    return pl.DataFrame({"param_model__lr": xs, "f1": [0.6 + 0.001 * i for i in range(40)]})


def _choice_frame():
    return pl.DataFrame({
        "param_model__pool": ["cls", "cls", "mean", "mean", "mean"],
        "f1": [0.60, 0.62, 0.70, 0.72, 0.71],
    })


# ── axis strip ────────────────────────────────────────────────────────────────────────────────


def test_choice_axis_means_are_computed_from_every_trial_and_printed():
    violations: list[str] = []
    rows = _datasets(axis_effect_strip(_choice_frame(), "model__pool", "f1"))
    means = {r["category"]: r for r in rows if "mean" in r and "kept" in r}
    with checked(violations, "one_mean_per_level"):
        if set(means) != {"cls", "mean"}:
            violations.append(f"one_mean_per_level: expected cls and mean, got {sorted(means)}")
    with checked(violations, "cls_mean"):
        if not math.isclose(means["cls"]["mean"], 0.61):
            violations.append(f"cls_mean: expected 0.61, got {means['cls']['mean']}")
    with checked(violations, "mean_printed_with_count"):
        if means["mean"]["text"] != "mean 0.710\nn 3":
            violations.append(f"mean_printed_with_count: got {means['mean']['text']!r}")

    if violations:
        raise AssertionError(
            f"Validation def choice_axis_means_are_computed_from_every_trial_and_printed failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_continuous_axis_is_cut_into_joined_bins():
    violations: list[str] = []
    panel = axis_effect_panel(_continuous_frame(), "model__lr", "f1")
    spec = panel.to_dict()
    categories = spec["layer"][0]["encoding"]["x"]["scale"]["domain"]
    with checked(violations, "bin_count"):
        if len(categories) != AXIS_BINS:
            violations.append(f"bin_count: expected {AXIS_BINS} bins, got {len(categories)}")
    with checked(violations, "means_joined"):
        if spec["layer"][0]["mark"]["type"] != "line":
            violations.append("means_joined: a continuous axis must join its bin means with a line")
    with checked(violations, "log_bins_labelled"):
        if not categories[0].startswith("1e-5"):
            violations.append(f"log_bins_labelled: the first bin must start at 1e-5, got {categories[0]!r}")

    if violations:
        raise AssertionError(
            f"Validation def continuous_axis_is_cut_into_joined_bins failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_kind_override_bins_an_uncatalogued_axis():
    df = pl.DataFrame({"param_some_new_axis": [1e-5, 3e-5, 1e-4], "f1": [0.5, 0.6, 0.7]})
    spec = axis_effect_panel(df, "some_new_axis", "f1", kind="log_uniform").to_dict()
    assert spec["layer"][0]["mark"]["type"] == "line", "a log-uniform override must draw the binned, joined strip"


def test_missing_or_empty_axis_returns_none():
    violations: list[str] = []
    with checked(violations, "missing_column"):
        if axis_effect_strip(_choice_frame(), "not_a_swept_axis", "f1") is not None:
            violations.append("missing_column: an absent column must give None")
    with checked(violations, "empty_frame"):
        if axis_effect_strip(pl.DataFrame({"param_model__lr": [], "f1": []}), "model__lr", "f1") is not None:
            violations.append("empty_frame: an empty frame must give None")

    if violations:
        raise AssertionError(
            f"Validation def missing_or_empty_axis_returns_none failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_dark_mode_sets_the_dark_background():
    spec = axis_effect_strip(_choice_frame(), "model__pool", "f1", dark=True).to_dict()
    assert spec["background"] == BACKGROUND[True], "a dark chart must carry the dark background"


# ── learning-rate buckets ─────────────────────────────────────────────────────────────────────


def _buckets():
    return pl.DataFrame({"bucket_lo": [1e-5, 2e-5], "bucket_hi": [2e-5, 4e-5], "n": [5, 6],
                         "mean_f1": [0.80, 0.82], "mean_early_stopped": [0.1, None]})


def test_lr_bucket_bars_start_at_zero_and_mark_the_suggested_peak():
    violations: list[str] = []
    chart = lr_bucket_chart(_buckets(), 4e-5, "xlmr / multi_lang", family="xlmr")
    spec = chart.to_dict()
    domains = [layer["encoding"]["x"]["scale"]["domain"] for panel in spec["concat"] for layer in panel["layer"]]
    with checked(violations, "bars_from_zero"):
        if any(d[0] != 0 for d in domains):
            violations.append(f"bars_from_zero: every bar axis must start at zero, got {domains}")
    rows = _datasets(chart)
    with checked(violations, "peak_marked"):
        if not any("suggested peak" in r.get("text", "") and r["row"].endswith("4.0e-05") for r in rows):
            violations.append("peak_marked: the bucket ending at the suggested peak must say so")
    with checked(violations, "family_colour"):
        if FAMILY_COLOURS["xlmr"] not in _spec(chart):
            violations.append("family_colour: the F1 bars must be in the family's colour")
    with checked(violations, "missing_share_named"):
        if not any(r.get("text") == "not logged" for r in rows):
            violations.append("missing_share_named: a null early-stop share must read 'not logged'")

    if violations:
        raise AssertionError(
            f"Validation def lr_bucket_bars_start_at_zero_and_mark_the_suggested_peak failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_empty_buckets_give_none():
    assert lr_bucket_chart(pl.DataFrame(), None, "x / y") is None, "no buckets must give None"


# ── GP optimum, exploration, progression ──────────────────────────────────────────────────────


def _optimum(argmax_x: float, proposed=None):
    points = pl.DataFrame({"x": [1e-5, 1e-4, 4e-4], "y": [0.7, 0.8, 0.75]})
    curve = pl.DataFrame({"x": [1e-5, 1e-4, 4e-4], "mean": [0.7, 0.8, 0.75], "std": [0.01, 0.01, 0.01]})
    return continuous_optimum_chart(points, curve, argmax_x, 0.8, (1e-5, 5e-4), proposed, "learning_rate", "f1")


def test_optimum_is_tagged_only_when_identified():
    violations: list[str] = []
    with checked(violations, "identified_tagged"):
        if "optimum 1.00e-04" not in _spec(_optimum(1e-4)):
            violations.append("identified_tagged: an identified optimum must be tagged with its location")
    with checked(violations, "unidentified_untagged"):
        if "optimum " in _spec(_optimum(float("nan"))).replace("optimum not identified", ""):
            violations.append("unidentified_untagged: a NaN optimum must not be tagged")
    with checked(violations, "proposed_range_shaded"):
        if "proposed range" not in _spec(_optimum(1e-4, (5e-5, 2e-4))):
            violations.append("proposed_range_shaded: a proposed range must be drawn and named")

    if violations:
        raise AssertionError(
            f"Validation def optimum_is_tagged_only_when_identified failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_exploration_matrix_greys_under_explored_cells():
    df = pl.DataFrame({"param_a": ["x", "x", "x", "y"], "param_b": ["p", "p", "p", "q"], "f1": [0.5, 0.6, 0.7, 0.8]})
    rows = [r for r in _datasets(exploration_chart(df, "param_a", "param_b", "f1")) if "faint" in r]
    faint = {(r["x"], r["y"]): r["faint"] for r in rows}
    assert faint[("x", "p")] is False and faint[("y", "q")] is True, (
        f"a cell under three trials must be faint and one with three must not, got {faint}"
    )


def test_progression_continues_an_ensemble_family_on_one_series():
    df = pl.DataFrame({"model_family": ["byt5", "byt5-ensemble"], "phase": [1, 2], "corpus": ["c", "c"],
                       "best_f1": [0.7, 0.75], "p25_f1": [0.6, 0.65], "p75_f1": [0.68, 0.7], "n_trials": [3, 4]})
    series = {r["series"] for r in _datasets(plot_progression(df, "model_family", "corpus")) if "series" in r}
    assert series == {"ByT5"}, f"byt5 and byt5-ensemble must be one series, got {series}"


# ── loss curves ───────────────────────────────────────────────────────────────────────────────


def _loss():
    rows = []
    for run, shift in (("a", 0.0), ("b", 0.2), ("c", 0.4)):
        rows += [(run, "loss__train_loss", e, 1.0 / e + shift) for e in (1, 2, 3)]
        rows += [(run, "loss__batch_train_loss", s, 1.0 + shift) for s in range(0, 40, 4)]
        rows += [(run, "loss__batch_lr", s, s * 1e-6) for s in range(0, 40, 4)]
    return pl.DataFrame(rows, schema=["run_id", "key", "step", "value"], orient="row")


def test_loss_curve_is_the_median_over_runs():
    rows = _datasets(loss_trajectory_chart(_loss(), {"a": "xlmr", "b": "xlmr", "c": "xlmr"}))
    first = next(r for r in rows if r.get("series") == "train" and r.get("x") == 1 and "runs" in r)
    assert math.isclose(first["y"], 1.2) and first["runs"] == 3, (
        f"epoch 1 must be the median of 1.0, 1.2 and 1.4 over three runs, got {first}"
    )


def test_batch_loss_sits_above_the_learning_rate_on_one_step_axis():
    violations: list[str] = []
    chart = batch_loss_lr_chart(_loss(), ["a", "missing"])
    spec = chart.to_dict()
    with checked(violations, "two_panels"):
        if len(spec["concat"]) != 2:
            violations.append(f"two_panels: one run with an LR series gives two panels, got {len(spec['concat'])}")
    with checked(violations, "shared_x_domain"):
        domains = {json.dumps(p["layer"][0]["encoding"]["x"]["scale"]["domain"]) for p in spec["concat"]}
        if len(domains) != 1:
            violations.append(f"shared_x_domain: both panels must share the step domain, got {domains}")
    with checked(violations, "no_run_none"):
        if batch_loss_lr_chart(_loss(), ["missing"]) is not None:
            violations.append("no_run_none: no picked run with data must give None")

    if violations:
        raise AssertionError(
            f"Validation def batch_loss_sits_above_the_learning_rate_on_one_step_axis failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )
