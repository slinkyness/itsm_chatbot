"""eda/_hpo_charts.py's selection-engine charts: config ties, head agreement, interaction matrix,
parameter correlation, solver selection, stable winners and declared-space coverage. Each is only
ever returned, never saved, so the assertions read the chart spec and its inline rows.
"""

import json

import polars as pl
import pytest

from _chart_helpers import DARK_PALETTE, LIGHT_PALETTE
from _hpo_charts import (
    SOLVER_SEGMENTS,
    config_tie_chart,
    coverage_chart,
    head_agreement_chart,
    interaction_matrix_chart,
    param_importance_chart,
    solver_selection_chart,
    stable_winner_chart,
)
from src.schema.hpo_report_rows import (
    ConfigWinnerRow,
    HeadConfigRow,
    InteractionRow,
    SolverSelectionRow,
    StableWinnerRow,
)
from tests.conftest import checked


def _spec(chart) -> str:
    return json.dumps(chart.to_dict())


def _rows(chart) -> list[dict]:
    return [row for rows in chart.to_dict().get("datasets", {}).values() for row in rows]


@pytest.mark.parametrize("render", [config_tie_chart, head_agreement_chart, interaction_matrix_chart,
                                    param_importance_chart, solver_selection_chart, stable_winner_chart])
def test_empty_frame_raises_rather_than_rendering_blank(render):
    with pytest.raises(ValueError, match="empty frame"):
        render(pl.DataFrame())


# ── config_tie_chart ──────────────────────────────────────────────────────────────────────────


def _row(head: str, settle: bool, tied: bool, winner_set_size: int = 1, **kw) -> dict:
    base = dict(
        stage="sh2", corpus="multi_lang", model_name="xlmr", head=head,
        best_point_id="a|b|c", best_mean=0.81, runner_up_point_id="a|b|d",
        runner_up_mean=0.805, winner_set_size=winner_set_size,
        winner_set="|".join(["a|b|c"] * winner_set_size), conformal_set_size=winner_set_size,
        conformal_width=0.004, settle=settle, tied=tied,
        reason="settled" if settle else ("tied" if tied else "underpowered"),
    )
    base.update(kw)
    return ConfigWinnerRow(**base).as_row()


def test_state_colour_follows_the_palette_in_both_modes():
    violations: list[str] = []
    df = pl.DataFrame([_row("global", True, False), _row("priority", False, True, 3), _row("type", False, False)])
    for dark, pal in ((False, LIGHT_PALETTE), (True, DARK_PALETTE)):
        colours = {r["state"]: r["colour"] for r in _rows(config_tie_chart(df, dark=dark))}
        expected = {"SETTLE": pal.status_colors["ok"], "TIED": pal.status_colors["warn"],
                    "UNRESOLVED": pal.status_colors["danger"]}
        with checked(violations, f"state_colours[{dark}]"):
            if colours != expected:
                violations.append(f"state_colours[{dark}]: expected {expected}, got {colours}")

    if violations:
        raise AssertionError(
            f"Validation def state_colour_follows_the_palette_in_both_modes failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_state_and_tie_size_are_printed():
    violations: list[str] = []
    texts = {r["row"]: r["text"] for r in _rows(config_tie_chart(pl.DataFrame(
        [_row("global", True, False), _row("priority", False, True, 3)])))}
    with checked(violations, "settled_printed"):
        if not texts["global"].startswith("SETTLED") or "tied" in texts["global"]:
            violations.append(f"settled_printed: got {texts['global']!r}")
    with checked(violations, "tie_size_printed"):
        if "3 tied" not in texts["priority"]:
            violations.append(f"tie_size_printed: a 3-member winner set must print its size, got {texts['priority']!r}")

    if violations:
        raise AssertionError(
            f"Validation def state_and_tie_size_are_printed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_nan_runner_up_mean_does_not_crash_serialization():
    """A cell with one config point has no runner-up: a real NaN, which is not valid JSON."""
    json.dumps(config_tie_chart(pl.DataFrame([_row("global", True, False, runner_up_mean=float("nan"))])).to_dict())


# ── head_agreement_chart ──────────────────────────────────────────────────────────────────────


def _agree_row(head: str, agree: bool, delta: float) -> dict:
    return HeadConfigRow(
        stage="sh2", corpus="multi_lang", model_name="xlmr", head=head, global_best_point_id="a|b|c",
        head_best_point_id="a|b|c" if agree else "a|b|d", agree=agree, head_best_mean=0.81 + delta,
        global_best_mean_at_head=0.81, delta=delta,
    ).as_row()


def _states(chart) -> dict[str, str]:
    return {r["row"]: r["state"] for r in _rows(chart) if "state" in r}


def test_margin_reclassifies_a_small_disagreement_as_tied():
    violations: list[str] = []
    row = pl.DataFrame([_agree_row("priority", False, -0.004)])
    with checked(violations, "no_margin"):
        if _states(head_agreement_chart(row, margin=None)) != {"priority": "disagrees"}:
            violations.append("no_margin: without a margin any disagreement stays a disagreement")
    with checked(violations, "with_margin"):
        if _states(head_agreement_chart(row, margin=0.01)) != {"priority": "tied_with_global"}:
            violations.append("with_margin: a disagreement inside the margin must read as tied")
    with checked(violations, "large_gap"):
        if _states(head_agreement_chart(pl.DataFrame([_agree_row("type", False, -0.05)]), margin=0.01)) != {"type": "disagrees"}:
            violations.append("large_gap: a disagreement beyond the margin must stay a disagreement")

    if violations:
        raise AssertionError(
            f"Validation def margin_reclassifies_a_small_disagreement_as_tied failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_agreement_is_a_hollow_dot_with_zero_and_margin_rules():
    violations: list[str] = []
    chart = head_agreement_chart(pl.DataFrame([_agree_row("type", True, 0.0), _agree_row("queue", False, 0.002)]),
                                 margin=0.01)
    rows = [r for r in _rows(chart) if "state" in r]
    with checked(violations, "no_interval"):
        if any(r["lo"] is not None or r["hi"] is not None for r in rows):
            violations.append("no_interval: a difference with no interval must be drawn hollow (lo/hi null)")
    rule_x = {r["x"] for r in _rows(chart) if set(r) <= {"x", "label"} and "x" in r}
    with checked(violations, "rules"):
        if not {0.0, 0.01, -0.01} <= rule_x:
            violations.append(f"rules: zero and both margin rules must be drawn, got {rule_x}")

    if violations:
        raise AssertionError(
            f"Validation def agreement_is_a_hollow_dot_with_zero_and_margin_rules failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_nan_delta_does_not_crash_serialization():
    json.dumps(head_agreement_chart(pl.DataFrame([_agree_row("type", False, float("nan"))]), margin=0.01).to_dict())


# ── interaction_matrix_chart ──────────────────────────────────────────────────────────────────


def _matrix_row(axis_a: str, axis_b: str, partner_kind: str, omega2: float, interacts: bool) -> dict:
    return InteractionRow(
        stage="sh2", corpus="multi_lang", model_name="xlmr", head="global", axis_a=axis_a, axis_b=axis_b,
        partner_kind=partner_kind, f=4.2, p=0.01, omega2_partial=omega2, interacts=interacts,
    ).as_row()


def test_no_axis_axis_pairs_raises_rather_than_an_empty_matrix():
    with pytest.raises(ValueError, match="no axis-axis pairs"):
        interaction_matrix_chart(pl.DataFrame([_matrix_row("learning_rate", "sample_abs", "covariate", 0.03, True)]))


def test_matrix_cells_are_axis_pairs_with_printed_strength():
    violations: list[str] = []
    df = pl.DataFrame([
        _matrix_row("pooling", "n_layers", "axis", 0.03, True),
        _matrix_row("learning_rate", "sample_abs", "covariate", 0.05, True),
        _matrix_row("dropout", "n_layers", "axis", 0.02, False),
    ])
    cells = {(r["y"], r["x"]): r["text"] for r in _rows(interaction_matrix_chart(df)) if "text" in r}
    with checked(violations, "covariates_filtered"):
        if any("sample_abs" in key for key in cells):
            violations.append("covariates_filtered: covariate partners must be filtered out")
    with checked(violations, "interacts_printed"):
        if cells.get(("pooling", "n_layers")) != "0.03\ninteracts":
            violations.append(f"interacts_printed: got {cells.get(('pooling', 'n_layers'))!r}")
    with checked(violations, "plain_value"):
        if cells.get(("dropout", "n_layers")) != "0.02":
            violations.append(f"plain_value: got {cells.get(('dropout', 'n_layers'))!r}")

    if violations:
        raise AssertionError(
            f"Validation def matrix_cells_are_axis_pairs_with_printed_strength failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── param_importance_chart ────────────────────────────────────────────────────────────────────


def test_correlation_panels_rank_params_and_print_stars():
    violations: list[str] = []
    df = pl.DataFrame({"param": ["lr", "pool", "bs"], "target": ["m | global"] * 3,
                       "rho": [0.2, -0.6, 0.05], "p": [0.04, 0.001, 0.5]})
    # The value column re-lists the rows with its own x; keep the first listing of each param.
    seen: set[str] = set()
    rows = [r for r in _rows(param_importance_chart(df)) if "p" in r and not (r["row"] in seen or seen.add(r["row"]))]
    with checked(violations, "ranked_by_size"):
        if [r["row"] for r in rows] != ["pool", "lr", "bs"]:
            violations.append(f"ranked_by_size: params must be ranked by |rho|, got {[r['row'] for r in rows]}")
    with checked(violations, "stars"):
        if not rows[0]["label"].startswith("−0.60**") or not rows[1]["label"].startswith("+0.20*"):
            violations.append(f"stars: got {[r['label'] for r in rows]}")

    if violations:
        raise AssertionError(
            f"Validation def correlation_panels_rank_params_and_print_stars failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── solver_selection_chart ────────────────────────────────────────────────────────────────────


def _solver_row(solver: str, n_heads: int, won: int, in_winner_set: int, dominated: int, recommendation: str) -> dict:
    return SolverSelectionRow(
        stage="tf2", corpus="multi_lang", solver=solver, n_heads=n_heads, n_heads_won=won,
        n_heads_in_winner_set=in_winner_set, n_heads_dominated=dominated, mean_score=0.75,
        recommendation=recommendation,
    ).as_row()


def test_segment_domain_is_fixed_and_shares_partition_the_heads():
    violations: list[str] = []
    full = pl.DataFrame([_solver_row("svm", 4, 2, 3, 1, "BEST"), _solver_row("cnb", 4, 0, 0, 4, "DROP")])
    subset = pl.DataFrame([_solver_row("svm", 4, 4, 4, 0, "BEST")])
    for name, df in (("full", full), ("subset", subset)):
        with checked(violations, f"segment_domain_fixed[{name}]"):
            if json.dumps(list(SOLVER_SEGMENTS)) not in _spec(solver_selection_chart(df)):
                violations.append(f"segment_domain_fixed[{name}]: the segment colour domain must stay fixed")
    shares = [r for r in _rows(solver_selection_chart(full)) if r.get("row") == "svm" and "share" in r and "ink" not in r]
    with checked(violations, "shares_partition"):
        if [s["share"] for s in shares] != [0.5, 0.25, 0.25]:
            violations.append(f"shares_partition: won / tied / dominated must partition n_heads, got {shares}")
    with checked(violations, "recommendation_printed"):
        notes = [r["text"] for r in _rows(solver_selection_chart(full)) if "text" in r and "mean" in r["text"]]
        if not any(n.startswith("BEST · mean") for n in notes) or not any(n.startswith("DROP · mean") for n in notes):
            violations.append(f"recommendation_printed: got {notes}")
    with checked(violations, "dark_fills"):
        dark = _spec(solver_selection_chart(full, dark=True))
        if DARK_PALETTE.status_colors["ok"] not in dark or LIGHT_PALETTE.status_colors["ok"] in dark:
            violations.append("dark_fills: dark mode must use the dark ok colour only")

    if violations:
        raise AssertionError(
            f"Validation def segment_domain_is_fixed_and_shares_partition_the_heads failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── stable_winner_chart ───────────────────────────────────────────────────────────────────────


def _stable_row(axis: str, partner: str, partner_level: str, winner_holds: bool) -> dict:
    return StableWinnerRow(
        stage="sh2", corpus="multi_lang", model_name="xlmr", head="global", axis=axis, partner=partner,
        partner_level=partner_level, global_winner="1e-4", local_winner="1e-4" if winner_holds else "5e-4",
        winner_holds=winner_holds, local_best_mean=0.81, global_winner_mean_here=0.805,
    ).as_row()


def test_one_panel_per_pair_coloured_by_whether_the_winner_holds():
    violations: list[str] = []
    df = pl.DataFrame([_stable_row("lr", "pool", "mean", True), _stable_row("lr", "pool", "max", False),
                       _stable_row("dropout", "n_layers", "3", True)])
    chart = stable_winner_chart(df)
    with checked(violations, "panel_per_pair"):
        if len(chart.to_dict()["concat"]) != 2:
            violations.append("panel_per_pair: two (axis, partner) pairs must give two panels")
    colours = {r["row"]: r["colour"] for r in _rows(chart) if "winner_holds" in r}
    with checked(violations, "holds_ok_flips_danger"):
        if colours.get("mean") != LIGHT_PALETTE.status_colors["ok"] or colours.get("max") != LIGHT_PALETTE.status_colors["danger"]:
            violations.append(f"holds_ok_flips_danger: got {colours}")
    with checked(violations, "single_pair_ok"):
        stable_winner_chart(pl.DataFrame([_stable_row("lr", "pool", "mean", True)])).to_dict()

    if violations:
        raise AssertionError(
            f"Validation def one_panel_per_pair_coloured_by_whether_the_winner_holds failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── coverage_chart ────────────────────────────────────────────────────────────────────────────


def test_coverage_matrix_fills_by_share_and_leaves_not_applicable_uninterpreted():
    violations: list[str] = []
    df = pl.DataFrame({"axis": ["pooling", "child_weight", "lr"], "coverage": ["50%", "0%", "12 distinct"],
                       "status": ["PARTIAL", "N/A", "ok"], "declared": [4, None, None], "observed": [2, 0, 12],
                       "off_space": ["", "", ""], "family": ["xlmr"] * 3, "stage": ["sh2"] * 3,
                       "corpus": ["multi_lang"] * 3})
    cells = {r["y"]: r for r in _rows(coverage_chart(df)) if "faint" in r}
    with checked(violations, "continuous_left_out"):
        if "lr" in cells:
            violations.append("continuous_left_out: a continuous axis has no share and stays out of the matrix")
    with checked(violations, "share_and_status"):
        if cells["pooling"]["value"] != 0.5 or cells["pooling"]["text"] != "50%\nPARTIAL":
            violations.append(f"share_and_status: got {cells['pooling']}")
    with checked(violations, "not_applicable_faint"):
        if not cells["child_weight"]["faint"]:
            violations.append("not_applicable_faint: an N/A axis must be drawn faint")
    with checked(violations, "continuous_only_raises"):
        with pytest.raises(ValueError):
            coverage_chart(df.filter(pl.col("axis") == "lr"))

    if violations:
        raise AssertionError(
            f"Validation def coverage_matrix_fills_by_share_and_leaves_not_applicable_uninterpreted failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )
