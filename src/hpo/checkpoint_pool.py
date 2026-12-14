"""src/hpo/checkpoint_pool.py: statistical pruning and promotion of a stage's checkpoint pool.

`promote_checkpoint_pool` is the periodic, real-statistics counterpart to
`src/model/transformer_worker.py`'s per-trial checkpoint-pool retention (`_update_pool`, a cheap
margin-based rule: too heavy to run a full Reporter build inside the trial loop): it decides
which of a small retained pool of checkpoints (uh1's per-head specialists, uh3's own combiner)
can be pruned now that more evidence has accumulated, and promotes the survivor to the
canonical filename `build_embedding_cache`/`load_ensemble_checkpoint` expect. It reads the
stage's own trials through `src/hpo/hpo_config_selection.py`'s cell resolution, with the same
selection options. `torch` is imported locally inside it, not at module level.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import polars as pl

from src.config.model import FAMILY_KIND
from src.evaluation.hpo_report_design import _MIN_REPS
from src.hpo.hpo_config_selection import _load_frames, _resolve_cell, selection_options
from src.hpo.hpo_search_space import stage_space
from src.schema.checkpoint_layout import write_checkpoint_manifest
from src.schema.hp_registry import canon_level
from src.schema.hpo_report import ReportOptions, TrialFrames
from src.schema.mlflow_naming import LANG_ALL, MetricKey
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from utils.logging_setup import model_logger as log


def _pool_entry_score(stored: dict, metric_key_name: str, path: Path) -> float:
    """Read one retained checkpoint's score, tolerating pre-canonical blobs.

    Checkpoints written before the metric keys were canonicalised hold the old flat
    names ("f1_mean", "f1_priority") in their embedded `metrics` dict, and those
    files are still on disk and still in the pools. Reading them is artifact
    backward compatibility: the same category as the historical-run fallbacks in
    src/hpo/hpo_stage_transformer.py's head_keys, and deliberately NOT a revival of
    the flat vocabulary anywhere on the write path.

    Missing entirely still scores -inf, so a genuinely score-less checkpoint loses
    to any scored one rather than silently winning the max().
    """
    if metric_key_name in stored:
        return float(stored[metric_key_name])
    mk = MetricKey.parse(metric_key_name)
    if mk is not None and mk.base == "f1" and mk.lang == LANG_ALL:
        legacy = "f1_mean" if mk.head == "global" else f"f1_{mk.head}"
        if legacy in stored:
            log.debug("[promote] %s: read legacy metric key %s", path.name, legacy)
            return float(stored[legacy])
    return float("-inf")


def promote_checkpoint_pool(
    corpus: str,
    family: str,
    stage: str,
    checkpoint_dir: Path,
    filename_prefix: str,
    axes: Sequence[str],
    metric_key: str,
    canonical_path: Path,
    *,
    head: Optional[str] = None,
    options: Optional[ReportOptions] = None,
    run_id: Optional[str] = None,
) -> Optional[Path]:
    """Statistically prune and promote one checkpoint retention pool: uh1's per-head
    specialist pool (`head=target_head`) or uh3's own combiner pool (`head=None`).

    Reads `stage`'s OWN accumulated trial history (not a prior stage: this isn't inheritance,
    it's re-checking the same stage's own pool against everything learned since each checkpoint
    was saved) to test whether each retained checkpoint's `axes` values are still competitive:
    a discrete axis passes if its value is the winner or `equivalent` to it in `axis_levels()`;
    a continuous axis passes if its value falls inside `range_resolution()`'s current
    `proposed_lo`/`proposed_hi`. Any retained checkpoint failing on any axis is moved to `archive/`: this
    is "which of the saved models we can toss, as we have better specialists in the meantime."
    If NOTHING currently passes (the accumulated evidence has moved past every retained
    checkpoint's own configuration), nothing is moved: proceed-but-flag, matching this
    project's convention elsewhere, rather than pruning down to zero on a single cell's
    evidence. The best-by-`metric_key` SURVIVING entry is copied to `canonical_path`, the fixed
    filename `build_embedding_cache`/`load_ensemble_checkpoint` require.

    Returns `canonical_path` on success, `None` if the pool directory has no matching files at
    all (nothing to promote): the caller should treat that the way a missing checkpoint always
    has, not as a new case to special-case."""
    # pylint: disable-next=import-outside-toplevel
    import shutil

    # pylint: disable-next=import-outside-toplevel
    import torch  # local - see module docstring

    entries: list[tuple[Path, dict, float, dict]] = []
    for path in sorted(checkpoint_dir.glob(f"{filename_prefix}__*.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        entries.append(
            (
                path,
                blob["hp"],
                _pool_entry_score(blob["metrics"], metric_key, path),
                blob["metrics"],
            )
        )
    if not entries:
        log.warning(
            "[promote] no retained checkpoints under %s matching %s__*.pt; nothing to promote",
            checkpoint_dir,
            filename_prefix,
        )
        return None

    options = options if options is not None else selection_options(stage)
    exp_name = EXPERIMENT_BY_FAMILY[family]
    frames = _load_frames(exp_name, stage, corpus)
    prior_space = stage_space(stage, FAMILY_KIND[family])
    resolved = _resolve_cell(frames, stage, corpus, family, prior_space, head, options)

    # Which trial each file came from, and whether that trial is in the cohort the selection
    # read. A file whose trial is outside it (a legacy constant-LR trial under the scheduler-only
    # cohort, a soft-deleted or off-space trial) cannot be judged by this evidence: it is never
    # promoted, and never deleted either.
    trial_of = {path: _pool_entry_run(stored, frames, metric_key) for path, _, _, stored in entries}
    cohort = None if resolved.empty else set(resolved.rep.prepared.dm["run_id"].to_list())
    eligible = {
        path: cohort is None or (trial_of[path] is not None and trial_of[path] in cohort)
        for path, _, _, _ in entries
    }
    for path, _, _, _ in entries:
        if not eligible[path]:
            log.info(
                "[promote] skipping %s: its trial (%s) is not in the %s selection cohort; kept on "
                "disk, never promoted",
                path.name,
                trial_of[path] or "no matching trial",
                stage,
            )

    if resolved.empty:
        log.warning(
            "[promote] no trial history yet for %s/%s/%s; promoting by raw %s only, no pruning",
            stage,
            corpus,
            family,
            metric_key,
        )
        worse = {path: False for path, _, _, _ in entries}
    else:
        al = resolved.rep.axis_levels()
        rr = resolved.continuous_view.range_resolution()
        al_axes = set(al["axis"].to_list()) if not al.is_empty() else set()
        rr_axes = set(rr["axis"].to_list()) if not rr.is_empty() else set()
        margin = resolved.rep.options.margin
        worse = {}
        for path, hp, _val, _stored in entries:
            bad = False
            for axis in axes if eligible[path] else ():
                if axis in al_axes:
                    level = canon_level(hp.get(axis))
                    row = al.filter((pl.col("axis") == axis) & (pl.col("level") == level))
                    # Archiving takes a file out of the pool, so it needs evidence that the level
                    # is WORSE: its simultaneous CI against the winner lies entirely below zero
                    # and the estimated deficit is at least the margin. Failing to show
                    # equivalence is not that (at n <= ~10 it never can be): 3 layers at .483
                    # (n=11) against 12 at .490 (n=3) on linux_bugs was deleted on exactly that.
                    # A level with fewer than _MIN_REPS trials, or absent, is unassessed: kept.
                    bad = (
                        not row.is_empty()
                        and int(row["n_reps"][0]) >= _MIN_REPS
                        and float(row["tukey_ci_hi"][0]) < 0.0
                        and float(row["diff_vs_winner"][0]) <= -margin
                    )
                elif axis in rr_axes:
                    row = rr.filter(pl.col("axis") == axis)
                    lo, hi = float(row["proposed_lo"][0]), float(row["proposed_hi"][0])
                    v = hp.get(axis)
                    bad = v is not None and not lo <= float(v) <= hi
                if bad:
                    break
            worse[path] = bad

    survivors = [e for e in entries if eligible[e[0]] and not worse[e[0]]]
    if survivors:
        for p, _, _, _ in entries:
            if worse[p]:
                log.info(
                    "[promote] archiving %s: shown worse than the winner by at least the margin on "
                    "%s given accumulated evidence",
                    p.name,
                    list(axes),
                )
                # Moved, not deleted: a pruned file can still be the carried recipe's checkpoint
                # (the manual recipe promotion script looks in archive/ too).
                archive = p.parent / "archive"
                archive.mkdir(exist_ok=True)
                if p.exists():
                    shutil.move(str(p), str(archive / p.name))
    else:
        candidates = [e for e in entries if eligible[e[0]]]
        if not candidates:
            log.warning(
                "[promote] no retained checkpoint under %s comes from a trial in the %s selection "
                "cohort; nothing promoted, %s left as it is",
                checkpoint_dir,
                stage,
                canonical_path.name,
            )
            return canonical_path if canonical_path.exists() else None
        log.warning(
            "[promote] every eligible checkpoint under %s is shown worse on %s; keeping all, "
            "promoting the best by raw %s instead of pruning blind",
            checkpoint_dir,
            list(axes),
            metric_key,
        )
        survivors = candidates

    best_path, _, best_val, _ = max(survivors, key=lambda e: e[2])
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, canonical_path)
    log.info("[promote] %s (%s=%.4f) -> %s", best_path.name, metric_key, best_val, canonical_path)
    source = trial_of[best_path] or run_id
    if source is not None:
        # the trial that produced these weights, not the launch that happened to promote them
        write_checkpoint_manifest(canonical_path, source, stage)
    return canonical_path


# Stored validation metrics are the floats log_trial wrote to MLflow, so a match is exact up to
# float64 round-tripping.
_POOL_MATCH_TOL = 1e-9


def _pool_entry_run(stored: dict, frames: TrialFrames, metric_key: str) -> Optional[str]:
    """run_id of the trial a pool file was saved from: the run whose logged metrics equal the
    file's stored validation metrics (`metric_key` first, then every other stored metric to break
    ties). None when no single trial matches (a soft-deleted or never-logged trial)."""
    if frames.metrics.is_empty():
        return None
    candidates: Optional[set] = None
    keys = [metric_key] + sorted(k for k in stored if k != metric_key)
    for key in keys:
        value = stored.get(key)
        if not isinstance(value, (int, float)) or value != value:
            continue
        hits = set(
            frames.metrics.filter(
                (pl.col("metric") == key)
                & ((pl.col("value") - float(value)).abs() <= _POOL_MATCH_TOL)
            )["run_id"].to_list()
        )
        if not hits and candidates is None:
            continue
        candidates = hits if candidates is None else candidates & hits
        if len(candidates) <= 1:
            break
    if candidates is None or len(candidates) != 1:
        return None
    return next(iter(candidates))
