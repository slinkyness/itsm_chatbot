"""
staged_columns.py: what the staged result tables the notebooks export may hold.

An export ships every file under eda/public/precomputed/, so each writer checks its file against
this list before writing: a new column or file has to be added here on purpose. Run ids, local
folders and raw device strings stay out; the notebook does not read them.

Standard library only, so the notebook can import it in the browser.
"""

from __future__ import annotations

import re
from typing import Iterable

_SCORE = ("corpus", "head", "family", "stage", "measure")
_CELL = (*_SCORE, "mean", "ci_low", "ci_high", "n_copies")
_COPY = (*_SCORE, "copy", "value")
_PAIR = ("corpus", "head", "design_a", "design_b", "diff", "mean_a", "mean_b", "ci_low", "ci_high",
         "lower_one_sided", "upper_one_sided", "p_noninf", "p_two_sided", "noninferior", "n_copies_a", "n_copies_b", "n_boot",
         "margin", "p_holm")
_NONINF = ("corpus", "head", "arch", "subword", "diff", "mean_a", "mean_b", "ci_low", "ci_high",
           "lower_one_sided", "upper_one_sided", "p_noninf", "p_two_sided", "noninferior", "n_copies_a", "n_copies_b", "n_boot",
           "margin", "p_holm", "noninferior_holm", "stage", "margin_grid", "p_at_margin", "p_holm_at_margin")
_DESIGN = ("corpus", "head", "family", "stage", "n_copies")
_PROBE_LABELS = ("section", "corpus", "family", "head", "reference_value", "in_thesis", "peak_lr")

PARQUET_COLUMNS: dict[str, tuple[str, ...]] = {
    "cells": _CELL,
    "copies": _COPY,
    "raw": _CELL,
    "raw_copies": _COPY,
    "shared_cells": _CELL,
    "shared_copies": _COPY,
    "pairs": _PAIR,
    "context_pairs": _PAIR,
    "noninferiority": _NONINF,
    "context_noninferiority": (*_NONINF, "design"),
    "shared_pairs": ("corpus", "head", "design_a", "design_b", "f1_a", "f1_b", "acc_a", "acc_b", "f1_diff",
                     "ci_low", "ci_high", "p_boot", "acc_diff", "n_discordant", "mcnemar_exact", "p_mcnemar",
                     "p_boot_holm", "p_mcnemar_holm"),
    "mcnemar": ("acc_a", "acc_b", "n_discordant", "exact", "statistic", "p_raw", "misaligned", "corpus", "head",
                "replicate", "replicate_idx", "design_a", "design_b", "label_a", "label_b", "single_a",
                "single_b", "p_holm", "significant"),
    "phase4_settings": ("corpus", "family", "stage", "source_stage", "settings"),
    "languages": (*_DESIGN, "basis", "group", "n", "f1", "accuracy", "acc_low", "acc_high", "f1_low", "f1_high",
                  "partner_share"),
    "per_class": (*_DESIGN, "class", "precision", "recall", "f1", "support", "predicted"),
    "per_class_language": (*_DESIGN, "basis", "language", "n", "class", "precision", "recall", "f1", "support"),
    "confusion": (*_DESIGN, "true", "pred", "count"),
    "confusion_language": (*_DESIGN, "basis", "language", "n", "true", "pred", "count"),
    "design_probes": ("arm", "n", "mean", "sd", "ref_n", "ref_mean", "ref_sd", "diff", "ci_lo", "ci_hi",
                      "n_needed", "cost_ratio", "paired_split", "verdict", "note", *_PROBE_LABELS),
    "design_trials": ("y", "arm", "device", *_PROBE_LABELS),
    "kpi_backends": ("backend", "level", "n", "completed", "manual", "precision_type", "precision_priority",
                     "precision_queue", "accuracy_type", "accuracy_priority", "accuracy_queue", "all_correct",
                     "threshold_entropy_threshold", "threshold_margin_threshold", "threshold_priority",
                     "threshold_queue", "threshold_type"),
    "kpi_outcomes": ("level", "variant", "n", "completed_unasked", "completed_asked", "manual", "targets_asked",
                     "completed_low", "completed_high"),
    "kpi_labels": ("level", "variant", "head", "macro_precision", "accuracy", "precision_low", "precision_high",
                   "accuracy_low", "accuracy_high"),
    "kpi_coverage": ("level", "variant", "head", "asked", "confirmed"),
    "kpi_turns": ("level", "variant", "asked", "turns", "n"),
    "threshold_curves": ("head", "threshold", "share_accepted", "macro_precision", "accuracy"),
    "cost": ("corpus", "family", "stage", "n_trials", "n_unconverted", "training_home_h", "training_a100_h",
             "latency_device", "latency_1_p50_ms", "latency_1_p95_ms", "latency_32_p50_ms", "latency_32_p95_ms",
             "params_m", "memory_gb", "file_mb", "training_driver_gap", "training_cpu_h", "training_cpu_logged_h",
             "training_devices", "training_source_date"),
    "cost_ratios": ("family", "home_precision", "ratio"),
    "inventory": ("experiment", "stage", "corpus", "family", "target", "n_finished", "n_failed", "n_other",
                  "n_snapshot", "newest"),
    "lineage": ("corpus", "family", "design", "target", "phase1", "phase2", "recipe", "recipe_runs",
                "recipe_mean", "scored_settings", "test_f1", "test_low", "test_high", "n_copies"),
}

# Top-level keys of the staged JSON files; threshold_rows is a list of {gold, pred} rows.
JSON_KEYS: dict[str, tuple[str, ...]] = {
    "phase4_source": ("staged_on", "n_boot", "seed", "margin", "alpha", "context_experiment", "context_runs", "rows"),
    "breakdowns_source": ("staged_on", "n_boot", "seed", "rows"),
    "assistant_source": ("staged_on", "kpi_run", "thresholds", "rows"),
}


def check_columns(name: str, columns: Iterable[str], allowed: dict[str, tuple[str, ...]] = PARQUET_COLUMNS) -> None:
    """Raise ValueError unless `name` is a listed staged file and every column (or JSON key) of
    it is allowed. `name` is the file name without its suffix."""
    if name not in allowed:
        raise ValueError(f"{name}: not a listed staged file (add it to src/schema/staged_columns.py)")
    extra = sorted(set(columns) - set(allowed[name]))
    if extra:
        raise ValueError(f"{name}: columns not on the allowed list {extra} (src/schema/staged_columns.py)")


def gpu_label(name: str | None) -> str:
    """'NVIDIA GeForce GTX 1660 Ti' -> 'GTX 1660 Ti', 'NVIDIA A100-SXM4-40GB' -> 'A100'."""
    if not name:
        return "unknown"
    short = re.sub(r"^NVIDIA (GeForce )?", "", name)
    return re.sub(r"-SXM.*$|-PCIE.*$", "", short)
