"""src/evaluation/model_peak_vram.py: the summary's peak VRAM is the carried recipe cell's, not a sweep max."""

import polars as pl

from src.evaluation.model_peak_vram import AMBIGUOUS, NO_VRAM, NOT_RUN, OK, recipe_vram_row
from tests.conftest import checked


def _trial(run_id, L, vram, seq="256", bs="16", eff=None, sched="on", reserved=None):
    return {
        "run_id": run_id, "stage": "sh3", "model__train_layers": L, "model__lr": "4e-05",
        "train__n_epochs_max": "12", "train__lr_sched_plateau_patience": "1", "train__lr_sched": sched,
        "model__fusion_mode": "concat_h", "model__bs": bs, "model__seq_len": seq, "model__precision": "bf16",
        "y": 100.0, "peak_vram_mb": vram, "peak_vram_reserved_mb": reserved if reserved is not None else vram,
        "batch_size_effective": eff,
    }


def _table(rows):
    return pl.DataFrame(rows, infer_schema_length=None)


def test_recipe_row_reports_the_recipe_cell_with_its_device_not_the_sweep_max():
    violations: list[str] = []
    recipe = [_trial(f"r{i}", "15", 18000.0 + i) for i in range(3)] + [_trial("r_old", "15", None)]
    arm = [_trial(f"a{i}", "18", 32000.0) for i in range(2)]
    # same recipe axes, but a sequence-length probe: not the recipe's own setting
    seq_arm = [_trial(f"s{i}", "15", 32097.0, seq="512") for i in range(2)]
    off = [_trial(f"o{i}", "6", 40000.0, sched="off") for i in range(9)]
    devices = {f"r{i}": "NVIDIA A100-SXM4-80GB" for i in range(3)}
    row = recipe_vram_row(_table(recipe + seq_arm + arm + off), devices)

    with checked(violations, "status_ok"):
        if row["status"] != OK:
            violations.append(f"status_ok: expected {OK}, got {row['status']!r}")
    with checked(violations, "peak_from_recipe_only"):
        if row["peak_vram_mb"] != 18002.0:
            violations.append(f"peak_from_recipe_only: expected 18002.0 (seq-512/depth/constant-LR arms excluded), got {row['peak_vram_mb']!r}")
    with checked(violations, "trial_counts"):
        if (row["n_recipe_trials"], row["n_vram"]) != (4, 3):
            violations.append(f"trial_counts: expected (4 recipe, 3 with VRAM), got {(row['n_recipe_trials'], row['n_vram'])}")
    with checked(violations, "device_recorded"):
        if row["device"] != "NVIDIA A100-SXM4-80GB:3":
            violations.append(f"device_recorded: got {row['device']!r}")
    with checked(violations, "context_recorded"):
        if (row["seq_len"], row["batch_size"], row["precision"]) != ("256:3", "16:3", "bf16:3"):
            violations.append(f"context_recorded: got {(row['seq_len'], row['batch_size'], row['precision'])}")

    if violations:
        raise AssertionError(
            f"Validation def recipe_vram_row failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_cells_tied_only_on_lr_share_one_footprint():
    violations: list[str] = []
    tied = [{**_trial(f"a{i}", "3", 1618.0), "model__lr": "2e-05"} for i in range(3)]
    tied += [{**_trial(f"b{i}", "3", 1618.5), "model__lr": "7e-05"} for i in range(3)]
    row = recipe_vram_row(_table(tied), {})
    with checked(violations, "status_ok"):
        if row["status"] != OK:
            violations.append(f"status_ok: expected {OK} for an LR-only tie, got {row['status']!r}")
    with checked(violations, "both_cells_pooled"):
        if (row["n_recipe_trials"], row["peak_vram_mb"]) != (6, 1618.5):
            violations.append(f"both_cells_pooled: expected (6, 1618.5), got {(row['n_recipe_trials'], row['peak_vram_mb'])}")
    with checked(violations, "tie_named"):
        if " | " not in (row["recipe"] or ""):
            violations.append(f"tie_named: both tied cells should be listed, got {row['recipe']!r}")

    if violations:
        raise AssertionError(
            f"Validation def recipe_vram_row failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_oom_halved_trial_reports_the_batch_size_it_trained_at():
    trials = [_trial(f"r{i}", "15", 1.0, bs="32") for i in range(2)] + [_trial("r2", "15", 2.0, bs="32", eff=16.0)]
    row = recipe_vram_row(_table(trials), {})
    assert row["batch_size"] == "32:2, 32->16:1", row["batch_size"]


def test_missing_or_ambiguous_recipe_is_flagged_not_filled():
    violations: list[str] = []
    with checked(violations, "no_vram"):
        row = recipe_vram_row(_table([_trial(f"r{i}", "3", None) for i in range(3)]), {})
        if row["status"] != NO_VRAM or row["peak_vram_mb"] is not None:
            violations.append(f"no_vram: expected {NO_VRAM} with no peak, got {row['status']!r}/{row['peak_vram_mb']!r}")
    with checked(violations, "ambiguous"):
        tied = [_trial(f"a{i}", "3", 1.0) for i in range(2)] + [_trial(f"b{i}", "6", 2.0) for i in range(2)]
        row = recipe_vram_row(_table(tied), {})
        if row["status"] != AMBIGUOUS or row["peak_vram_mb"] is not None:
            violations.append(f"ambiguous: expected {AMBIGUOUS} with no peak, got {row['status']!r}/{row['peak_vram_mb']!r}")
    with checked(violations, "not_run"):
        row = recipe_vram_row(_table([_trial(f"o{i}", "3", 1.0, sched="off") for i in range(3)]), {})
        if row["status"] != NOT_RUN or row["peak_vram_mb"] is not None:
            violations.append(f"not_run: expected {NOT_RUN} without scheduler-on trials, got {row['status']!r}/{row['peak_vram_mb']!r}")

    if violations:
        raise AssertionError(
            f"Validation def recipe_vram_row failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
