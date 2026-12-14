"""
model_peak_vram.py: peak training VRAM of each family's carried recipe, for eda/cost_report.py's
summary (SQ5) and its browser export (scripts/precompute_hpo_cache.py --only cost_report).

Why not the max over every trial. A sweep's max is whichever arm was most expensive (ByT5's
seq-512 arm on an 80 GB card read 32 GB against 18 GB for the recipe), so it describes the search,
not the model. The row here is the recipe cell of the stage that pins the recipe (sh3 for the
shared encoder, uh1 for the specialists), taken with `hpo_probe.recipe_cell` exactly as
the GPU-hour investment report reads it: the most-replicated scheduler-on `RECIPE_KEYS`
combination.
uh1 pools its heads (`RECIPE_KEYS` carries no head; a specialist's footprint does not depend on
which label it predicts).

`peak_vram_mb` is `torch.cuda.max_memory_allocated` over one trial's fit + evaluate
(src/model/transformer_worker.py); the row reports the max and median over the recipe cell's
trials, with the device, batch size, sequence length and precision those trials ran on, since the
number means nothing without them. Status: OK; AMBIGUOUS when the most-replicated cells differ in
depth, or the recipe's batch size / sequence length / precision is tied; NO_VRAM when the recipe's
trials all predate the metric (logged since 2026-09-28); NOT_RUN without scheduler-on trials.
"""

from __future__ import annotations

from typing import Any, Callable

import polars as pl

from src.config.model import ALL_CORPORA, SUPPORTED_BACKBONES
from src.evaluation import hpo_probe
from src.schema.hpo_report import TrialFrames
from src.schema.mlflow_naming import arch_of_stage
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from src.tracking.trial_frames import load_trial_pair_raw

VRAM_METRIC = "peak_vram_mb"
VRAM_RESERVED_METRIC = "peak_vram_reserved_mb"
DEVICE_TAG = "device_name"
# The stage whose recipe each architecture carries into phase four.
RECIPE_STAGES = ("sh3", "uh1")
FAMILIES = tuple(SUPPORTED_BACKBONES)
OK, AMBIGUOUS, NO_VRAM, NOT_RUN = "OK", "AMBIGUOUS", "NO_VRAM", "NOT_RUN"
# What the footprint depends on besides the recipe axes, reported as value counts per row.
_CONTEXT = {"batch_size": "model__bs", "seq_len": "model__seq_len", "precision": "model__precision"}


def _value_counts(values: list[Any]) -> str | None:
    counts: dict[str, int] = {}
    for v in values:
        if v is not None:
            counts[str(v)] = counts.get(str(v), 0) + 1
    return ", ".join(f"{k}:{n}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1])) or None


def _label(cell: dict[str, str]) -> str:
    return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in cell.items())


def recipe_vram_row(table: pl.DataFrame, devices: dict[str, str]) -> dict[str, Any]:
    """One (family, stage, corpus) cell. `table` = `hpo_probe.trial_table` of that cell plus the
    `peak_vram_mb` / `peak_vram_reserved_mb` / `batch_size_effective` columns (null where not
    logged); `devices` = run_id -> device_name tag.

    Of the recipe axes only the depth (`model__train_layers`) changes the footprint, so cells tied
    on replicate count but agreeing on depth still name one footprint (their LR / epochs / patience
    differ, e.g. mbert multi_lang's three L=3 LR arms); the row lists every tied cell. Inside the
    recipe, the most-replicated batch size x sequence length x precision is the recipe's own
    setting; a probe arm on those (ByT5's seq-512 and batch-8 arms) is left out."""
    cells = hpo_probe.recipe_cells(table)
    row: dict[str, Any] = {
        "recipe": None,
        "status": NOT_RUN,
        "n_recipe_trials": 0,
        "n_vram": 0,
        VRAM_METRIC: None,
        "peak_vram_median_mb": None,
        VRAM_RESERVED_METRIC: None,
        "device": None,
        **{k: None for k in _CONTEXT},
    }
    if not cells:
        return row
    row["recipe"] = " | ".join(_label(c) for c in cells)
    if len({c.get("model__train_layers") for c in cells}) > 1:
        row["status"] = AMBIGUOUS
        return row
    on = hpo_probe.scheduler_on(table)
    trials = pl.concat([hpo_probe.match_rows(on, c) for c in cells], how="diagonal_relaxed").unique(
        "run_id"
    )
    context = [p for p in _CONTEXT.values() if p in trials.columns]
    if context and not trials.is_empty():
        # (an empty cell would compare with a None max: a polars UserWarning, and no top row)
        counts = trials.group_by(context).len()
        top = counts.filter(pl.col("len") == counts["len"].max())
        if top.height > 1:
            row["status"] = AMBIGUOUS
            return row
        trials = trials.join(top.drop("len"), on=context, how="semi")
    row["n_recipe_trials"] = trials.height
    logged = (
        trials.filter(pl.col(VRAM_METRIC).is_not_null())
        if VRAM_METRIC in trials.columns
        else trials.head(0)
    )
    row["n_vram"] = logged.height
    if logged.is_empty():
        row["status"] = NO_VRAM
        return row
    row["status"] = OK
    row[VRAM_METRIC] = logged[VRAM_METRIC].max()
    row["peak_vram_median_mb"] = logged[VRAM_METRIC].median()
    if VRAM_RESERVED_METRIC in logged.columns:
        row[VRAM_RESERVED_METRIC] = logged[VRAM_RESERVED_METRIC].max()
    row["device"] = _value_counts([devices.get(r) for r in logged["run_id"].to_list()])
    for out, param in _CONTEXT.items():
        if param not in logged.columns:
            continue
        values = logged[param].to_list()
        if out == "batch_size" and "batch_size_effective" in logged.columns:
            # an OOM-halved trial trained at the smaller size: report what it ran, not what it asked for
            eff = logged["batch_size_effective"].to_list()
            values = [f"{v}->{int(e)}" if e is not None else v for v, e in zip(values, eff)]
        row[out] = _value_counts(values)
    return row


def recipe_peak_vram(get_pg_connection: Callable[[], Any]) -> pl.DataFrame:
    """Every (family, recipe stage, corpus) cell with trials, read-only against MLflow."""
    # One loader call per family (every recipe stage and corpus, the device tag as a column),
    # split into cells here.
    cells = []
    devices: dict[str, str] = {}
    for family in FAMILIES:
        frames = load_trial_pair_raw(
            get_pg_connection,
            EXPERIMENT_BY_FAMILY[family],
            {"stage": list(RECIPE_STAGES), "corpus": list(ALL_CORPORA)},
            extra_tags=[DEVICE_TAG],
        )
        if frames.runs.is_empty():
            continue
        named = frames.runs.filter(pl.col(DEVICE_TAG).is_not_null())
        devices.update(zip(named["run_id"].to_list(), named[DEVICE_TAG].to_list()))
        for stage in RECIPE_STAGES:
            for corpus in ALL_CORPORA:
                cell = _cell_frames(frames, stage, corpus)
                if cell.runs.is_empty():
                    continue
                cells.append((family, stage, corpus, _vram_table(cell)))
    rows = [
        {
            "model_family": family,
            "arch": arch_of_stage(stage),
            "stage": stage,
            "corpus": corpus,
            **recipe_vram_row(table, devices),
        }
        for family, stage, corpus, table in cells
    ]
    return pl.DataFrame(rows, infer_schema_length=None)


def _cell_frames(frames: TrialFrames, stage: str, corpus: str) -> TrialFrames:
    """The (stage, corpus) cell of a multi-cell `load_trial_pair_raw` result."""
    runs = frames.runs.filter((pl.col("stage") == stage) & (pl.col("corpus") == corpus))
    ids = runs["run_id"]
    return TrialFrames(
        runs=runs,
        metrics=frames.metrics.filter(pl.col("run_id").is_in(ids)),
        params=frames.params.filter(pl.col("run_id").is_in(ids)),
    )


def _vram_table(frames: TrialFrames) -> pl.DataFrame:
    """`hpo_probe.trial_table` of one cell plus its VRAM and effective batch size columns."""
    # trial_table keeps rows with a target; val_loss is logged by every transformer trial
    # (transformer_worker), so the recipe is counted over all of them, not only those
    # that logged VRAM.
    table = hpo_probe.trial_table(frames, "val_loss")
    extra = frames.metrics.filter(
        pl.col("metric").is_in([VRAM_METRIC, VRAM_RESERVED_METRIC, "batch_size_effective"])
    )
    if extra.is_empty():
        return table
    return table.drop("batch_size_effective", strict=False).join(
        extra.pivot(on="metric", index="run_id", values="value", aggregate_function="first"),
        on="run_id",
        how="left",
    )
