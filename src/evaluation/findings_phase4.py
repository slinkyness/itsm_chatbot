"""
findings_phase4.py: the staged data of the findings notebook (eda/findings.py), the page that lets
a reader check the thesis's results against the numbers behind them.

Every number here comes from the code that answers the research questions: model_cells (the
phase-four cells, the thesis figures' numbers), model_significance (two-level bootstrap, McNemar,
Holm) and model_runs (the one finder of phase-four runs). Nothing is re-derived. The notebook
only filters and draws these tables; the interactive parts recompute a verdict from numbers
staged for that purpose (the margin grid of the non-inferiority test), never from predictions.

    stage_phase4(out_dir)   one parquet per table and corpus under out_dir:
        cells            each design's seed copies and the 95 % two-level interval of their mean,
                         per target and measure (macro F1, accuracy)
        pairs            every two designs per target: macro-F1 difference (A - B), its 95 %
                         interval and two-sided bootstrap p, Holm-corrected per (corpus, target)
        noninferiority   MQ3: ByT5 against the better subword encoder per design and target, the
                         thesis verdict at the 0.02 margin, and P(d <= -m) on a margin grid, so a
                         reader can move the margin and see how the verdict would change
        mcnemar          replicate k of every design against replicate k of every other, on
                         accuracy (exact test), Holm-corrected within each replicate index

    stage_phase4_settings(out_dir)   the configuration each promoted transformer design scored

    stage_shared_tfidf(out_dir)   the shared TF-IDF arm (one vectorizer for every target): its
                                  scores shaped as cells, and its paired tests against tf4

The robustness and error tables are findings_breakdowns.py's, the assistant's (MQ1) are
findings_assistant.py's; both write through this module's _write and _write_source.

Read-only: run search and artifact download (the predictions under docs/artifacts).
Run through scripts/precompute_hpo_cache.py: `--only findings`.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import polars as pl

from src.config.model import SUBWORD_FAMILIES
from src.evaluation.model_cells import (
    BOOT_SEED,
    CORPUS_HEADS,
    N_BOOT,
    Cell,
    available_predictions,
    indexed_copies,
    load_phase4_inputs,
    score_cells,
    with_unit_copies,
)
from src.evaluation.model_runs import experiment_ids, fetch_eval_runs
from src.schema.display_names import ALPHA, MARGIN
from src.schema.mlflow_naming import ARCH_PREFIX, BYT5_CONTEXT_EXPERIMENT, HEAD_GLOBAL, metric_key
from src.schema.staged_columns import JSON_KEYS, check_columns
from src.tracking.mlflow_db import build_pg_uri
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
# The thesis's non-inferiority margin (Section 5.6) and the grid a reader can move it over.
MARGIN_GRID = tuple(round(0.0025 * i, 4) for i in range(21))  # 0.000 .. 0.050


def stage_of_arch(arch: str) -> str:
    """The phase-four stage a design is scored at: tf4, sh4 or uh4."""
    return f"{ARCH_PREFIX[arch]}4"


def cell_rows(cells: dict[Any, Cell]) -> tuple[list[dict], list[dict]]:
    """(one row per cell, one row per seed copy) of model_cells.score_cells' result."""
    summary, copies = [], []
    for cell in cells.values():
        summary.append(
            {
                "corpus": cell.corpus,
                "head": cell.head,
                "family": cell.family,
                "stage": cell.stage,
                "measure": cell.measure,
                "mean": cell.value,
                "ci_low": cell.ci[0] if cell.ci else None,
                "ci_high": cell.ci[1] if cell.ci else None,
                "n_copies": len(cell.copies),
            }
        )
        copies += [
            {
                "corpus": cell.corpus,
                "head": cell.head,
                "family": cell.family,
                "stage": cell.stage,
                "measure": cell.measure,
                "copy": i,
                "value": v,
            }
            for i, v in enumerate(cell.copies)
        ]
    return summary, copies


def margin_curve(diffs: np.ndarray, grid: tuple[float, ...] = MARGIN_GRID) -> list[float]:
    """Bootstrap p of "A is worse than B by m or more" at each margin m, as
    model_bootstrap.bootstrap_macro_f1 computes p_noninf: (#{d <= -m} + 1) / (n + 1)."""
    return [float((np.sum(diffs <= -m) + 1) / (len(diffs) + 1)) for m in grid]


def _head_preds(copies: dict, design: tuple[str, str], head: str) -> tuple[np.ndarray, list[np.ndarray]]:
    runs = [c[head] for c in copies[design] if head in c]
    return np.asarray(runs[0]["y_true"]), [np.asarray(r["y_pred"]) for r in runs]


def holm_at_margins(rows: list[dict]) -> list[dict]:
    """Each row with `p_holm_at_margin`: its margin curve Holm-corrected at every grid point
    within its (corpus, head), as noninferiority_byt5 corrects p_noninf at the thesis margin.
    Staged so the notebook can show the verdict at any margin without statistics code."""
    # Lazy: statsmodels, only needed when staging.
    from src.evaluation.stats_utils import holm_correct  # pylint: disable=import-outside-toplevel

    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["corpus"], row["head"]), []).append(row)
    out = []
    for group in groups.values():
        corrected = [holm_correct([r["p_at_margin"][i] for r in group]) for i in range(len(MARGIN_GRID))]
        out += [{**r, "p_holm_at_margin": [float(c[k]) for c in corrected]} for k, r in enumerate(group)]
    return out


def noninferiority_rows(copies: dict, corpus: str, n_boot: int = N_BOOT) -> list[dict]:
    """model_bootstrap.noninferiority_byt5's rows (the thesis verdict), each with the margin curve
    from the same bootstrap draws (same seed and rounds, so p_noninf at the thesis margin is the
    curve's value there) and that curve Holm-corrected per grid point (holm_at_margins)."""
    # Lazy: significance imports mlflow, scipy and sklearn at load.
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_bootstrap import bootstrap_rounds, noninferiority_byt5

    table = noninferiority_byt5(copies, corpus, list(CORPUS_HEADS[corpus]), margin=MARGIN, n_boot=n_boot, seed=BOOT_SEED)
    rows = []
    for row in table.iter_rows(named=True):
        y, preds_a = _head_preds(copies, (row["arch"], "byt5"), row["head"])
        _, preds_b = _head_preds(copies, (row["arch"], row["subword"]), row["head"])
        draws = bootstrap_rounds(y, [preds_a, preds_b], n_boot=n_boot, seed=BOOT_SEED).f1
        rows.append(
            {
                **row,
                "stage": stage_of_arch(row["arch"]),
                "margin_grid": list(MARGIN_GRID),
                "p_at_margin": margin_curve(draws),
            }
        )
    return holm_at_margins(rows)


# The equal-context ablation: ByT5 trained and scored at 1,024 bytes, logged in its own experiment
# so that no reader keyed on EXPERIMENT_BY_FAMILY (and so no main table or Holm family) sees it.
CONTEXT_EXPERIMENT = BYT5_CONTEXT_EXPERIMENT
CONTEXT_KEY = ("shared", "byt5_1024")


CONTEXT_SELECTION_METRIC = metric_key("f1", HEAD_GLOBAL)


def pick_context_run(candidates: list[dict]) -> Optional[dict]:
    """The 1,024-byte run the thesis reports among one corpus's sh4 scorings: the one whose source
    trial has the highest validation macro-F1 (`val_f1`), the selection rule of the ablation, never
    the newest scoring. A candidate without a source trial or a validation score is not eligible;
    a tie keeps the earlier scoring. Each candidate is {run_id, start_time, source_run_id, val_f1}."""
    eligible = [c for c in candidates if c.get("source_run_id") and c.get("val_f1") is not None]
    if not eligible:
        return None
    return max(eligible, key=lambda c: (c["val_f1"], -c["start_time"]))


def _context_candidates(client, experiment_id: str, corpus: str) -> list[dict]:
    """Every FINISHED shared ByT5 sh4 scoring of `corpus` in the ablation experiment, with its source
    trial's validation macro-F1 (read-only)."""
    out = []
    for run in fetch_eval_runs(client, [experiment_id]):
        if run.corpus != corpus or run.stage != "sh4" or (run.arch, run.family) != ("shared", "byt5"):
            continue
        source = run.tags.get("source_run_id")
        val = None
        if source:
            val = client.get_run(source).data.metrics.get(CONTEXT_SELECTION_METRIC)
        out.append({"run_id": run.run_id, "start_time": run.start_time, "source_run_id": source, "val_f1": val})
    return out


def context_ablation_rows(client, copies: dict, corpus: str, experiment: str = CONTEXT_EXPERIMENT,
                          n_boot: int = N_BOOT) -> tuple[list[dict], list[dict], list[dict]]:
    """The ablation's test comparisons for one corpus, with the engines and settings of the main
    tables but in families of their own: macro-F1 of the 1,024-byte shared ByT5 against ByT5 at
    256 bytes (compare_macro_f1, the one pair declared), and its non-inferiority against the
    better subword encoder (noninferiority_rows, with the 1,024 copies in ByT5's place).
    `copies` are the main table's copies of this corpus. Returns (pairs, non-inferiority rows,
    the 1,024 runs read); all empty when the experiment or its copies are absent, so the main
    stage never fails on the ablation."""
    # pylint: disable=import-outside-toplevel
    from src.evaluation.model_bootstrap import compare_macro_f1
    from src.evaluation.model_predictions import _fetch_predictions

    exp = client.get_experiment_by_name(experiment)
    shared_256 = ("shared", "byt5")
    if exp is None or shared_256 not in copies:
        return [], [], []
    # The run is chosen by its source trial's validation score, not by recency: collect_copies'
    # newest-first rule picked the last of three scorings once more than one was logged (25 Nov 2026).
    try:
        chosen = pick_context_run(_context_candidates(client, exp.experiment_id, corpus))
        ctx = [_fetch_predictions(client, chosen["run_id"])] if chosen else []
    except Exception:  # noqa: BLE001 - an unreadable ablation leaves its block "not staged"
        return [], [], []
    if not ctx or chosen is None:
        return [], [], []
    heads = list(CORPUS_HEADS[corpus])
    vs_256 = compare_macro_f1({CONTEXT_KEY: ctx, shared_256: copies[shared_256]}, corpus, heads, margin=MARGIN,
                              n_boot=n_boot, seed=BOOT_SEED, family=[(CONTEXT_KEY, shared_256)])
    subwords = {k: v for k, v in copies.items() if k[0] == "shared" and k[1] in SUBWORD_FAMILIES}
    noninf = noninferiority_rows({shared_256: ctx, **subwords}, corpus, n_boot=n_boot)
    runs = [{"corpus": corpus, "n_copies": len(ctx), "run_id": chosen["run_id"],
             "source_run_id": chosen["source_run_id"], "val_f1": chosen["val_f1"]}]
    return vs_256.to_dicts(), [{**r, "design": "byt5_1024"} for r in noninf], runs


def _phase4_client():
    import mlflow  # pylint: disable=import-outside-toplevel  # lazy: mlflow is heavy

    return mlflow.MlflowClient(tracking_uri=build_pg_uri())


def _family_experiment_ids(client) -> list[str]:
    return experiment_ids(client, sorted(set(EXPERIMENT_BY_FAMILY.values())))


def _write(rows: list[dict], path: Path, schema: Optional[dict] = None) -> int:
    frame = pl.DataFrame(rows, schema=schema, infer_schema_length=None) if rows else pl.DataFrame(schema=schema)
    check_columns(path.stem, frame.columns)  # an export ships the file
    frame.write_parquet(path)
    return frame.height


def _write_source(record: dict, path: Path, indent: Optional[int] = 2) -> None:
    check_columns(path.stem, record, JSON_KEYS)  # an export ships the file
    path.write_text(json.dumps(record, indent=indent), encoding="utf-8")


def phase4_settings_rows(client, eval_runs: Sequence[Any]) -> list[dict]:
    """The configuration each promoted transformer design scored in phase four: per sh4/uh4 eval
    run (no voting runs, no seed replicates), the hyperparameters of the run named by its
    source_run_id tag (the phase-3 run, sh3 or uh3, whose checkpoint it scored), formatted as the
    phase summary formats them (hp_log_format.format_stored over the registered hyperparameters).
    With the learning-rate scheduler on, the rate shown is the peak it applied, not the sampled
    draw. TF-IDF's phase four refits each target's phase-3 best and logs no source; it has no row
    here."""
    # pylint: disable=import-outside-toplevel
    from src.schema.cohort import LR_NOMINAL_PARAM, LR_SCHED_ON, LR_SCHED_PARAM, LR_SCHED_PEAK_PARAM
    from src.schema.hp_registry import HP_REGISTRY
    from src.tracking.hp_log_format import format_stored

    stored = {entry.stored_name or key for key, entry in HP_REGISTRY.items()}
    rows = []
    for run in eval_runs:
        source = run.tags.get("source_run_id")
        if run.stage not in ("sh4", "uh4") or run.is_voting or not source:
            continue
        src = client.get_run(source)
        params = {k: v for k, v in src.data.params.items() if k in stored}
        if src.data.params.get(LR_SCHED_PARAM) == LR_SCHED_ON and src.data.params.get(LR_SCHED_PEAK_PARAM):
            params[LR_NOMINAL_PARAM] = src.data.params[LR_SCHED_PEAK_PARAM]
        rows.append({
            "corpus": run.corpus, "family": run.family, "stage": run.stage, "run_id": run.run_id,
            "source_run_id": source, "source_stage": src.data.tags.get("stage", ""),
            "settings": format_stored(params),
        })
    return rows


def stage_phase4_settings(out_dir: Path) -> dict[str, int]:
    """Write phase4_settings.parquet (phase4_settings_rows over the promoted eval runs)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    client = _phase4_client()
    eval_runs = fetch_eval_runs(client, _family_experiment_ids(client))
    rows = [{k: v for k, v in r.items() if k not in ("run_id", "source_run_id")}
            for r in phase4_settings_rows(client, eval_runs)]
    return {"phase4_settings": _write(rows, out_dir / "phase4_settings.parquet")}


def stage_phase4(
    out_dir: Path, corpora: tuple[str, ...] = tuple(CORPUS_HEADS), n_boot: int = N_BOOT, allow_reduced: bool = False,
) -> dict[str, int]:
    """Write the phase-four tables of every corpus to `out_dir`; returns rows per table. A seed copy
    whose predictions cannot be read (not synced yet) raises, unless `allow_reduced`, which leaves
    it out with a warning, as the thesis tables' --allow-reduced does."""
    # Lazy: significance imports mlflow, scipy and sklearn at load.
    # pylint: disable=import-outside-toplevel
    from src.evaluation.model_bootstrap import collect_copies, compare_macro_f1
    from src.evaluation.model_significance import compare_replicates

    out_dir.mkdir(parents=True, exist_ok=True)
    evals, _raws, fetch = load_phase4_inputs()
    client = _phase4_client()
    ids = _family_experiment_ids(client)
    # The copies as the thesis tables compare them: collect_copies, completed from each design's
    # whole run unit where it has no seed replicates (tf4 logs one target per child run).
    eval_runs = fetch_eval_runs(client, ids)
    replicates = fetch_eval_runs(client, ids, replicates=True)
    available = available_predictions(client, [*eval_runs, *replicates])

    cells, copies_rows, pairs, noninf, mcnemar = [], [], [], [], []
    context_pairs: list[dict] = []
    context_noninf: list[dict] = []
    context_runs: list[dict] = []
    for corpus in corpora:
        summary, copy_rows = cell_rows(score_cells(evals, corpus, fetch, n_boot=n_boot))
        cells += summary
        copies_rows += copy_rows
        copies = with_unit_copies(
            client, collect_copies(client, ids, corpus, allow_reduced=allow_reduced), eval_runs, replicates, corpus,
            available,
        )
        if not copies:
            continue
        compared = compare_macro_f1(copies, corpus, list(CORPUS_HEADS[corpus]), margin=MARGIN, n_boot=n_boot, seed=BOOT_SEED)
        pairs += compared.to_dicts()
        noninf += noninferiority_rows(copies, corpus, n_boot=n_boot)
        # the copies by index as the thesis's McNemar rows build them (one-copy designs included)
        indexed = indexed_copies(client, eval_runs, replicates, corpus, available, allow_reduced=allow_reduced)
        for head in CORPUS_HEADS[corpus]:
            mcnemar += compare_replicates(
                client, ids, corpus, head, exact=True, indexed=indexed
            ).to_dicts()
        ctx_pairs, ctx_noninf, ctx_runs = context_ablation_rows(client, copies, corpus, n_boot=n_boot)
        context_pairs += ctx_pairs
        context_noninf += ctx_noninf
        context_runs += [{k: v for k, v in r.items() if k not in ("run_id", "source_run_id")} for r in ctx_runs]

    counts = {
        "cells": _write(cells, out_dir / "cells.parquet"),
        "copies": _write(copies_rows, out_dir / "copies.parquet"),
        "pairs": _write(pairs, out_dir / "pairs.parquet"),
        "noninferiority": _write(noninf, out_dir / "noninferiority.parquet"),
        "mcnemar": _write(mcnemar, out_dir / "mcnemar.parquet"),
        "context_pairs": _write(context_pairs, out_dir / "context_pairs.parquet"),
        "context_noninferiority": _write(context_noninf, out_dir / "context_noninferiority.parquet"),
    }
    _write_source(
        {
            "staged_on": date.today().isoformat(),
            "n_boot": n_boot,
            "seed": BOOT_SEED,
            "margin": MARGIN,
            "alpha": ALPHA,
            "context_experiment": CONTEXT_EXPERIMENT,
            "context_runs": context_runs,
            "rows": counts,
        },
        out_dir / "phase4_source.json",
    )
    return counts


# ---------------------------------------------------------------------------
# The shared TF-IDF arm: one vectorizer for every target, against the per-target pipelines
# ---------------------------------------------------------------------------

# The arm's two variants as the page's (family, stage) rows: the TF-IDF family, scored at tf4,
# told apart from the per-target pipeline by the stage value.
SHARED_TFIDF_STAGES = {"tfidf_shared_c": "tf4_shared_c", "tfidf_per_target_c": "tf4_per_target_c"}


def shared_tfidf_cells(preds: dict, corpus: str, n_boot: int = N_BOOT) -> dict[Any, Cell]:
    """Cells of the shared TF-IDF variants in `preds` (model_arm_compare.unit_predictions'
    {design: {head: predictions}}): each one fitted pipeline's test score with the same two-level
    interval as the per-target pipeline's cell (model_cells.bootstrap_intervals, one copy)."""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_cells import bootstrap_intervals
    from src.evaluation.model_runs import macro_scores  # pylint: disable=import-outside-toplevel

    out: dict[Any, Cell] = {}
    for (_arch, name), by_head in preds.items():
        stage = SHARED_TFIDF_STAGES.get(name)
        if stage is None:
            continue
        for head in CORPUS_HEADS[corpus]:
            if head not in by_head:
                continue
            p = by_head[head]
            scores = macro_scores(p["y_true"], p["y_pred"])
            ci = bootstrap_intervals(np.asarray(p["y_true"]), [np.asarray(p["y_pred"])], n_boot=n_boot)
            for measure in ("f1", "accuracy"):
                cell = Cell(corpus, head, "tfidf", stage, measure, (float(scores[measure]),), ci[measure])
                out[cell.key] = cell
    return out


def stage_shared_tfidf(out_dir: Path, corpora: tuple[str, ...] = tuple(CORPUS_HEADS), n_boot: int = N_BOOT) -> dict[str, int]:
    """Write the shared TF-IDF arm's tables to `out_dir`; returns rows per table:
        shared_cells, shared_copies   each variant's test score and 95 % interval, shaped as cells
        shared_pairs                  tfidf_shared_compare's paired tests (macro-F1 bootstrap and
                                      McNemar, Holm within each target over the arm's three pairs)"""
    # Lazy: tfidf_shared_compare imports significance (mlflow, scipy, sklearn) at load.
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation import model_arm_compare as tsc
    from src.schema.mlflow_naming import TFIDF_SHARED_EXPERIMENT  # pylint: disable=import-outside-toplevel
    from src.tracking.mlflow_logging import EXPERIMENT_TFIDF  # pylint: disable=import-outside-toplevel

    out_dir.mkdir(parents=True, exist_ok=True)
    client = _phase4_client()
    runs = fetch_eval_runs(client, experiment_ids(client, (EXPERIMENT_TFIDF, TFIDF_SHARED_EXPERIMENT)))
    cells: list[dict] = []
    copies: list[dict] = []
    pairs: list[dict] = []
    for corpus in corpora:
        preds = tsc.unit_predictions(client, runs, corpus)
        summary, copy_rows = cell_rows(shared_tfidf_cells(preds, corpus, n_boot=n_boot))
        cells += summary
        copies += copy_rows
        compared = tsc.compare_corpus(corpus, preds, n_boot=n_boot)
        pairs += compared.to_dicts() if compared.height else []
    return {
        "shared_cells": _write(cells, out_dir / "shared_cells.parquet"),
        "shared_copies": _write(copies, out_dir / "shared_copies.parquet"),
        "shared_pairs": _write(pairs, out_dir / "shared_pairs.parquet"),
    }

