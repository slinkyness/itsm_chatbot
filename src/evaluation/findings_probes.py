"""
findings_probes.py: the validation probes behind two sections of the findings notebook
(eda/findings.py), staged beside the phase-four tables of findings_phase4.

    conditioning   Table 7 (SQ3): soft conditioning (H2) and blending (H3) against independent
                   heads, shared encoder, bug-report corpus, stage sh3, global validation macro F1
    depth          Table A8: the XLM-R specialists on the helpdesk corpus (stage uh1), each target's
                   own validation macro F1 at each number of trainable blocks against the 3 kept

Both are planned contrasts read by hpo_probe (Dunnett's T3 95 % interval over the arms of one
reference, margin 0.02, scheduler-on trials only), with the reference cells the thesis fixed: nothing is selected here. Two parquet files:

    design_probes   one row per arm: n, means, difference, interval, trials needed, verdict
    design_trials   one row per trial of a reference or an arm: its validation score and device,
                    so the notebook can draw every trial beside the interval

Validation trials only; no test prediction is read. Read-only on MLflow.
Run through scripts/precompute_hpo_cache.py: `--only findings`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import polars as pl

from src.evaluation import hpo_probe
from src.schema.mlflow_naming import metric_key
from src.schema.staged_columns import check_columns, gpu_label

CONDITIONING_CORPUS = "linux_bugs"
CONDITIONING_STAGE = "sh3"
# Trainable blocks of each backbone's sh3 recipe; every other recipe axis is constant in the cell.
CONDITIONING_LAYERS = {"mbert": "3", "xlmr": "3", "byt5": "15"}
CONDITIONING_REFERENCE = {"model__fusion_mode": "independent", "model__cascade_weight": "1.0"}
CONDITIONING_ARMS = {"H2 soft": {"model__fusion_mode": "soft"}, "H3 blending": {"model__fusion_mode": "post"}}
# The fusion mode sets these two; they follow the arm and are not a second factor.
CONDITIONING_ALLOW = ("model__fusion_point", "model__cascade_mode")
# Backbones whose Table 7 rows the thesis reports; any other is staged as provisional.
CONDITIONING_IN_THESIS = ("mbert", "xlmr", "byt5")

DEPTH_FAMILY = "xlmr"
DEPTH_CORPUS = "multi_lang"
DEPTH_STAGE = "uh1"
DEPTH_KEPT = "3"
# Per target: the peak learning rate of the kept cell and the depths compared with it.
DEPTH_ARMS = {"type": ("3e-05", ("0", "1", "2")), "priority": ("5e-05", ("1", "2", "6")), "queue": ("3e-05", ("1", "2", "6"))}
# The depth curve ran on one fixed split, at dropout 0.25 and 10 epochs (a later dropout arm is
# a different recipe and stays out).
DEPTH_RECIPE = {"train__n_epochs_max": "10", "model__dropout": "0.25", "train__data_seed": "20261015"}

REFERENCE_ARM = "reference"


def _labelled(frame: pl.DataFrame, labels: Mapping[str, Any]) -> pl.DataFrame:
    return frame.with_columns([pl.lit(v).alias(k) for k, v in labels.items()])


def probe_rows(table: pl.DataFrame, spec: hpo_probe.ProbeSpec, labels: Mapping[str, Any]) -> pl.DataFrame:
    """hpo_probe.probe_table on `table`, one row per arm, with the section labels added."""
    out = hpo_probe.probe_table(table, spec)
    return _labelled(out, labels) if not out.is_empty() else out


def trial_rows(
    table: pl.DataFrame, spec: hpo_probe.ProbeSpec, labels: Mapping[str, Any], device: Optional[pl.DataFrame] = None
) -> pl.DataFrame:
    """The trials each side of `spec` matches (reference first), as (arm, run_id, y[, device])."""
    parts = [hpo_probe.match_rows(table, spec.reference).select("run_id", "y").with_columns(pl.lit(REFERENCE_ARM).alias("arm"))]
    for name, overrides in spec.arms.items():
        rows = hpo_probe.match_rows(table, {**spec.reference, **overrides})
        parts.append(rows.select("run_id", "y").with_columns(pl.lit(name).alias("arm")))
    out = pl.concat(parts)
    if device is not None:
        out = out.join(device, on="run_id", how="left")
    return _labelled(out, labels)


def conditioning_frames(load: Callable[[str, str, str], Any]) -> tuple[list[pl.DataFrame], list[pl.DataFrame]]:
    """Table 7 per backbone. `load(family, stage, corpus)` returns that cell's TrialFrames."""
    probes, trials = [], []
    for family, layers in CONDITIONING_LAYERS.items():
        frames = load(family, CONDITIONING_STAGE, CONDITIONING_CORPUS)
        table = hpo_probe.scheduler_on(hpo_probe.trial_table(frames, hpo_probe.GLOBAL_F1))
        if table.is_empty():
            continue
        spec = hpo_probe.ProbeSpec(
            reference={"model__train_layers": layers, **CONDITIONING_REFERENCE},
            arms=CONDITIONING_ARMS,
            target="y",
            allow_differ=CONDITIONING_ALLOW,
        )
        labels = {"section": "conditioning", "corpus": CONDITIONING_CORPUS, "family": family, "head": "global",
                  "reference_value": CONDITIONING_REFERENCE["model__fusion_mode"],
                  "in_thesis": family in CONDITIONING_IN_THESIS}
        probes.append(probe_rows(table, spec, labels))
        trials.append(trial_rows(table, spec, labels, _devices(frames)))
    return probes, trials


def depth_frames(load: Callable[[str, str, str], Any]) -> tuple[list[pl.DataFrame], list[pl.DataFrame]]:
    """Table A8 per target: each depth against the kept 3 blocks."""
    frames = load(DEPTH_FAMILY, DEPTH_STAGE, DEPTH_CORPUS)
    probes, trials = [], []
    for head, (peak, depths) in DEPTH_ARMS.items():
        table = hpo_probe.scheduler_on(hpo_probe.trial_table(frames, metric_key("f1", head)))
        if table.is_empty() or "head" not in table.columns:
            continue
        table = table.filter(pl.col("head") == head)
        spec = hpo_probe.ProbeSpec(
            reference={"model__train_layers": DEPTH_KEPT, "model__lr": peak, **DEPTH_RECIPE},
            arms={d: {"model__train_layers": d} for d in depths},
            target="y",
        )
        labels = {"section": "depth", "corpus": DEPTH_CORPUS, "family": DEPTH_FAMILY, "head": head,
                  "peak_lr": peak, "reference_value": DEPTH_KEPT, "in_thesis": True}
        probes.append(probe_rows(table, spec, labels))
        trials.append(trial_rows(table, spec, labels, _devices(frames)))
    return probes, trials


def _devices(frames) -> Optional[pl.DataFrame]:
    from src.evaluation.model_peak_vram import DEVICE_TAG  # pylint: disable=import-outside-toplevel

    runs = frames.runs
    if DEVICE_TAG not in runs.columns:
        return None
    return runs.select("run_id", pl.col(DEVICE_TAG).alias("device"))


def stage_design_probes(out_dir: Path, source: Optional[Callable[[], Any]] = None) -> dict[str, int]:
    """Writes design_probes.parquet and design_trials.parquet under out_dir; returns row counts.
    `source` is the DB connection factory (default: the MLflow Postgres)."""
    # pylint: disable=import-outside-toplevel  # lazy: DB access stays out of the notebook's imports
    from src.evaluation.model_peak_vram import DEVICE_TAG
    from src.tracking.mlflow_db import get_pg_connection
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
    from src.tracking.trial_frames import load_trial_pair_raw

    def load(family: str, stage: str, corpus: str):
        return load_trial_pair_raw(
            source or get_pg_connection, EXPERIMENT_BY_FAMILY[family], {"stage": stage, "corpus": corpus},
            extra_tags=[DEVICE_TAG],
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    probes, trials = conditioning_frames(load)
    more_probes, more_trials = depth_frames(load)
    probe_frame = pl.concat(probes + more_probes, how="diagonal_relaxed") if probes or more_probes else pl.DataFrame()
    trial_frame = pl.concat(trials + more_trials, how="diagonal_relaxed") if trials or more_trials else pl.DataFrame()
    if "run_id" in trial_frame.columns:
        trial_frame = trial_frame.drop("run_id")
    if "device" in trial_frame.columns:
        trial_frame = trial_frame.with_columns(pl.col("device").map_elements(gpu_label, return_dtype=pl.Utf8))
    for name, frame in (("design_probes", probe_frame), ("design_trials", trial_frame)):
        check_columns(name, frame.columns)  # an export ships the file
        frame.write_parquet(out_dir / f"{name}.parquet")
    return {"design_probes": probe_frame.height, "design_trials": trial_frame.height}
