"""eda/_hpo_helpers.py's session loading (concat_trial_frames, combine_tables) and the exploration
bins (coverage_cells / coverage_grid)."""

import polars as pl

from _hpo_helpers import CombinedTables, TrialFrames, TrialTables, combine_tables, concat_trial_frames, coverage_cells, coverage_grid
from tests.conftest import checked


def _frames(run_ids: list[str], starts: list[int]) -> TrialFrames:
    return TrialFrames(
        runs=pl.DataFrame({"run_id": run_ids, "start_time": starts}),
        metrics=pl.DataFrame({"run_id": run_ids, "metric": ["f1"] * len(run_ids), "value": [0.5] * len(run_ids)}),
        params=pl.DataFrame({"run_id": run_ids, "param": ["lr"] * len(run_ids), "value": ["1e-4"] * len(run_ids)}),
    )


def test_concat_trial_frames_stacks_partitions_in_start_order():
    violations: list[str] = []
    out = concat_trial_frames([_frames(["b"], [20]), TrialFrames(pl.DataFrame(), pl.DataFrame(), pl.DataFrame()),
                               _frames(["a"], [10])])
    with checked(violations, "start_order"):
        if out.runs["run_id"].to_list() != ["a", "b"]:
            violations.append(f"start_order: runs must be re-sorted by start time, got {out.runs['run_id'].to_list()}")
    with checked(violations, "metrics_and_params"):
        if out.metrics.height != 2 or out.params.height != 2:
            violations.append("metrics_and_params: every partition's metrics and params must be kept")
    with checked(violations, "all_empty"):
        if not concat_trial_frames([]).runs.is_empty():
            violations.append("all_empty: no partition must give empty frames")

    if violations:
        raise AssertionError(
            f"Validation def concat_trial_frames_stacks_partitions_in_start_order failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def _tables(child: str, history_value: float) -> TrialTables:
    """One experiment-and-stage mirror: its own child run plus the experiment's shared parent."""
    t = TrialTables(
        experiments=pl.DataFrame({"experiment_id": ["1"], "name": ["exp"]}),
        runs=pl.DataFrame({"run_uuid": ["parent", child]}),
        tags=pl.DataFrame({"run_uuid": ["parent", child], "key": ["corpus", "stage"], "value": ["c", "s"]}),
        params=pl.DataFrame({"run_uuid": ["parent"], "key": ["sample_abs"], "value": ["100"]}),
        latest_metrics=pl.DataFrame({"run_uuid": [child], "key": ["f1"], "value": [0.5]}),
    )
    t.metrics = pl.DataFrame({"run_uuid": [child], "key": ["loss__train_loss"], "step": [1], "value": [history_value]})
    return t


def test_combine_tables_deduplicates_the_shared_parent_and_reuses_each_history():
    violations: list[str] = []
    a, b = _tables("a", 1.0), _tables("b", 2.0)
    combined = combine_tables([a, b])
    with checked(violations, "combined_type"):
        if not isinstance(combined, CombinedTables):
            violations.append("combined_type: several parts must combine into a CombinedTables")
    with checked(violations, "parent_once"):
        if combined.runs["run_uuid"].to_list().count("parent") != 1:
            violations.append("parent_once: the shared parent run must appear once")
    with checked(violations, "experiment_once"):
        if combined.experiments.height != 1:
            violations.append("experiment_once: the shared experiment must appear once")
    with checked(violations, "history_from_parts"):
        if sorted(combined.history()["value"].to_list()) != [1.0, 2.0]:
            violations.append("history_from_parts: the history must be the parts' own, already read")
    with checked(violations, "single_part_unchanged"):
        if combine_tables([a]) is not a:
            violations.append("single_part_unchanged: one part must be returned as it is")

    if violations:
        raise AssertionError(
            f"Validation def combine_tables_deduplicates_the_shared_parent_and_reuses_each_history failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_coverage_cells_give_the_grid_rows_with_axis_ordered_labels():
    violations: list[str] = []
    df = pl.DataFrame({"param_a": ["y", "x", "x"], "param_b": ["q", "p", "p"], "f1": [0.5, 0.6, 0.7]})
    cells, x_order, y_order = coverage_cells(df, "param_a", "param_b", "f1")
    with checked(violations, "orders"):
        if x_order != ["x", "y"] or y_order != ["p", "q"]:
            violations.append(f"orders: labels must follow the axis values, got {x_order} / {y_order}")
    grid = coverage_grid(df, "param_a", "param_b", "f1")
    with checked(violations, "same_cells_as_grid"):
        if grid.height != len(cells) or sorted(grid["n_trials"].to_list()) != sorted(c["n_trials"] for c in cells):
            violations.append("same_cells_as_grid: the matrix cells must be the grid table's cells")
    with checked(violations, "empty"):
        if coverage_cells(df.clear(), "param_a", "param_b", "f1") != ([], [], []):
            violations.append("empty: nothing to bin must give empty lists")

    if violations:
        raise AssertionError(
            f"Validation def coverage_cells_give_the_grid_rows_with_axis_ordered_labels failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )
