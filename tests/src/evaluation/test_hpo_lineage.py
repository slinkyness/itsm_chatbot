"""src/evaluation/hpo_lineage.py and the stored-param formatting its settings use."""

from __future__ import annotations

import types

import polars as pl
import pytest

from src.evaluation import findings_phase4 as fd
from src.evaluation import hpo_lineage as rl
from src.schema.cohort import LR_NOMINAL_PARAM, LR_SCHED_ON, LR_SCHED_PARAM, LR_SCHED_PEAK_PARAM
from src.schema.hp_registry import HP_REGISTRY
from src.tracking.hp_log_format import format_stored
from tests.conftest import checked


class _Client:
    def __init__(self, params):
        self._params = params

    def get_run(self, _run_id):
        return types.SimpleNamespace(data=types.SimpleNamespace(params=self._params, tags={"stage": "sh3"}))


def test_phase4_settings_show_stored_params_with_the_applied_learning_rate():
    violations: list[str] = []
    sampled, peak = "1e-05", "4e-05"
    params = {LR_NOMINAL_PARAM: sampled, LR_SCHED_PARAM: LR_SCHED_ON, LR_SCHED_PEAK_PARAM: peak,
              "not_a_hyperparameter": "x"}
    run = types.SimpleNamespace(run_id="r", corpus="multi_lang", family="mbert", stage="sh4", is_voting=False,
                                tags={"source_run_id": "s"})
    rows = fd.phase4_settings_rows(_Client(params), [run])
    settings = rows[0]["settings"]
    stored = {entry.stored_name or key for key, entry in HP_REGISTRY.items()}

    with checked(violations, "a_stored_learning_rate_is_registered"):
        if LR_NOMINAL_PARAM not in stored:
            violations.append("a_stored_learning_rate_is_registered: model__lr is not a stored name")
    with checked(violations, "peak_replaces_the_draw"):
        if format_stored({LR_NOMINAL_PARAM: peak}) not in settings:
            violations.append(f"peak_replaces_the_draw: {settings!r}")
        if format_stored({LR_NOMINAL_PARAM: sampled}) in settings:
            violations.append(f"peak_replaces_the_draw: the sampled draw is shown: {settings!r}")
    with checked(violations, "unregistered_params_stay_out"):
        if "not_a_hyperparameter" in settings:
            violations.append(f"unregistered_params_stay_out: {settings!r}")

    if violations:
        pytest.fail("\n".join(violations))


def _summary():
    rows = [
        {"corpus": "multi_lang", "model_family": "mbert", "stage": stage, "target": "global",
         "selected_config": f"carried after {stage}"}
        for stage in ("sh1", "sh2", "uh2")
    ]
    return pl.DataFrame(rows)


def _cells(stage):
    return pl.DataFrame([{
        "corpus": "multi_lang", "head": "type", "family": "mbert", "stage": stage, "measure": "f1",
        "mean": 0.5, "ci_low": 0.4, "ci_high": 0.6, "n_copies": 3,
    }])


def test_lineage_rows_join_phases_recipe_and_test_score():
    violations: list[str] = []
    settings = pl.DataFrame([
        {"corpus": "multi_lang", "family": "mbert", "stage": "sh4", "settings": s} for s in ("", "a=1", "a=1")
    ])
    recipes = {("multi_lang", "mbert", "shared", "global"): ("lr=4e-05", 4, 0.7)}
    cells = pl.concat([_cells("sh4"), _cells("uh4")])
    rows = {r["design"]: r for r in rl.lineage_rows(_summary(), cells, settings, recipes, {})}

    with checked(violations, "one_row_per_scored_design_and_target"):
        if sorted(rows) != ["independent", "shared"]:
            violations.append(f"one_row_per_scored_design_and_target: {sorted(rows)}")
    with checked(violations, "shared_reads_the_global_rows"):
        got = rows["shared"]
        if (got["phase1"], got["phase2"], got["recipe"], got["recipe_runs"]) != (
                "carried after sh1", "carried after sh2", "lr=4e-05", 4):
            violations.append(f"shared_reads_the_global_rows: {got}")
    with checked(violations, "settings_listed_once_without_blanks"):
        if rows["shared"]["scored_settings"] != "a=1":
            violations.append(f"settings_listed_once_without_blanks: {rows['shared']['scored_settings']!r}")
    with checked(violations, "specialists_second_phase_is_the_combiner"):
        got = rows["independent"]
        if (got["phase1"], got["phase2"], got["recipe"]) != ("", "carried after uh2", ""):
            violations.append(f"specialists_second_phase_is_the_combiner: {got}")
    with checked(violations, "columns_are_the_staged_ones"):
        if set(rows["shared"]) != set(rl.LINEAGE_SCHEMA):
            violations.append(f"columns_are_the_staged_ones: {sorted(set(rows['shared']) ^ set(rl.LINEAGE_SCHEMA))}")

    if violations:
        pytest.fail("\n".join(violations))


def test_recipe_summary_names_ties_without_a_count():
    violations: list[str] = []
    key = "model__train_layers"

    def table(layers):
        return pl.DataFrame({LR_SCHED_PARAM: [LR_SCHED_ON] * len(layers), key: layers,
                             "y": [0.5] * len(layers), "run_id": [str(i) for i in range(len(layers))]})

    with checked(violations, "most_replicated_cell"):
        text, runs, mean = rl.recipe_summary(table(["3", "3", "6"]))
        if text != format_stored({key: "3"}) or runs != 2 or mean != 0.5:
            violations.append(f"most_replicated_cell: {(text, runs, mean)}")
    with checked(violations, "axis_the_design_lacks"):
        lacking = table(["3", "3"]).with_columns(pl.lit(None, dtype=pl.Utf8).alias("model__fusion_mode"))
        text, runs, _ = rl.recipe_summary(lacking)
        if text != format_stored({key: "3"}) or runs != 2:
            violations.append(f"axis_the_design_lacks: {(text, runs)}")
    with checked(violations, "tie"):
        text, runs, mean = rl.recipe_summary(table(["3", "6"]))
        if not text.startswith("tied between") or runs is not None or mean is not None:
            violations.append(f"tie: {(text, runs, mean)}")

    if violations:
        pytest.fail("\n".join(violations))
