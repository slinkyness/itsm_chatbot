"""Tests for src/hpo/checkpoint_pool.py: statistical pruning and promotion of a stage's
checkpoint pool (`promote_checkpoint_pool`) and its pool-file helpers (`_pool_entry_score`).

The trial history `promote_checkpoint_pool` reads from Postgres is replaced by a `make_trials`
frame (tests/src/conftest.py) patched over `checkpoint_pool._load_frames`.
"""

from __future__ import annotations

import json

import polars as pl
import pytest

from src.hpo import checkpoint_pool
from src.hpo.checkpoint_pool import _pool_entry_score
from src.schema.hpo_report import ReportOptions, TrialFrames
from tests.conftest import checked

# ── _pool_entry_score ──────────────────────────────────────────────────────────


def test_pool_entry_score():
    from pathlib import Path

    violations: list[str] = []
    cases = [
        ("canonical_key", {"f1__global__all__m": 0.75}, "f1__global__all__m", 0.75),
        ("legacy_global_key", {"f1_mean": 0.6}, "f1__global__all__m", 0.6),
        ("legacy_per_head_key", {"f1_priority": 0.55}, "f1__priority__all__m", 0.55),
        ("missing_is_negative_infinity", {}, "f1__global__all__m", float("-inf")),
    ]
    for label, metrics, key, want in cases:
        with checked(violations, label):
            got = _pool_entry_score(metrics, key, Path("x.pt"))
            if got != want:
                violations.append(f"{label}: score for {key!r} from {metrics!r} must be {want}, got {got}")

    if violations:
        raise AssertionError(
            f"Validation def _pool_entry_score failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── promote_checkpoint_pool replication ───────────────────────────────────────────────────────
#
# `promote_checkpoint_pool` prunes retained checkpoints and promotes the best survivor. Two rules,
# both because deleting a file is the one irreversible step in the engine's consumers:
#
#   * a file is deleted only when its level is SHOWN worse (simultaneous CI against the winner
#     entirely below zero, deficit at least the margin). Failing to show equivalence is not that:
#     at n <= ~10 it never can be, and on linux_bugs it deleted the three scheduler checkpoints
#     (3 layers .483, n=11, against 12 layers .490, n=3);
#   * only a file whose trial is in the cohort the selection read can be promoted. The others (a
#     legacy constant-LR trial under the scheduler-only cohort, a trial absent from the view) are
#     kept on disk and never promoted: on 2026-10-16 such a file won on raw validation F1.
#
# A file is tied to its trial through its stored validation metrics. The trial history (a Postgres
# read in production) is replaced by a `make_trials` frame; the checkpoints are real `torch.save`
# blobs of the shape the training code writes, carrying the metrics of a real trial in that frame.


torch = pytest.importorskip("torch")


TARGET = "f1__global__all__m"


OPTS = ReportOptions(n_boot=40, n_mc=40, seed=1)


def _history(make_trials, effects: dict, single_12: bool = True) -> TrialFrames:
    """uh1 history; with `single_12`, unfrozen_layers=12 keeps only ONE trial (unassessed)."""
    full = make_trials(
        stage="uh1", family="mbert", model_name="mbert", corpus="multi_lang",
        effects={"unfrozen_layers": effects}, reps=6, seed=3,
    )
    if not single_12:
        return full
    on_12 = full.params.filter(
        (pl.col("param") == "model__train_layers") & (pl.col("value") == "12")
    )["run_id"].to_list()
    keep = ~pl.col("run_id").is_in(on_12[1:])
    return TrialFrames(full.runs.filter(keep), full.metrics.filter(keep), full.params.filter(keep))


def _trial(frames: TrialFrames, level: int, best: bool = True) -> tuple[str, float]:
    """(run_id, score) of the best (or worst) trial at `level`."""
    ids = frames.params.filter(
        (pl.col("param") == "model__train_layers") & (pl.col("value") == str(level))
    )["run_id"]
    m = frames.metrics.filter((pl.col("metric") == TARGET) & pl.col("run_id").is_in(ids.implode()))
    row = m.sort("value", descending=best).row(0, named=True)
    return row["run_id"], float(row["value"])


def _save(directory, level: int, score: float, name: str | None = None) -> None:
    torch.save(
        {"hp": {"unfrozen_layers": level}, "metrics": {TARGET: score}},
        directory / f"pool__{name or level}.pt",
    )


def _promote(tmp_path, monkeypatch, frames, run_id="launch-parent"):
    monkeypatch.setattr(checkpoint_pool, "_load_frames", lambda *a, **k: frames)
    canonical = tmp_path / "best.pt"
    got = checkpoint_pool.promote_checkpoint_pool(
        "multi_lang", "mbert", "uh1", tmp_path, "pool", ("unfrozen_layers",), TARGET, canonical,
        options=OPTS, run_id=run_id,
    )
    return got, canonical


def test_unassessed_level_is_kept_and_a_level_shown_worse_is_pruned(tmp_path, monkeypatch, make_trials):
    violations: list[str] = []
    frames = _history(make_trials, {9: 0.15})
    _, s9 = _trial(frames, 9)
    _, s12 = _trial(frames, 12)  # the only level-12 trial: unassessed
    _, s0 = _trial(frames, 0)  # replicated, .15 under the winner
    _save(tmp_path, 9, s9)
    _save(tmp_path, 12, s12)
    _save(tmp_path, 0, s0)

    got, canonical = _promote(tmp_path, monkeypatch, frames)

    with checked(violations, "promotion_return_canonical_checkpoint"):
        if not (got == canonical):
            violations.append(f"promotion_return_canonical_checkpoint: promotion must return the canonical checkpoint path, got {got}")
    with checked(violations, "winning_level_checkpoint_stays"):
        if not ((tmp_path / "pool__9.pt").exists()):
            violations.append("winning_level_checkpoint_stays: the winning level's checkpoint stays")
    with checked(violations, "unassessed_level_checkpoint_not_deleted"):
        if not ((tmp_path / "pool__12.pt").exists()):
            violations.append("unassessed_level_checkpoint_not_deleted: an unassessed level's checkpoint must not be deleted")
    with checked(violations, "replicated_level_shown_worse_pruned"):
        if not (not (tmp_path / "pool__0.pt").exists()):
            violations.append("replicated_level_shown_worse_pruned: a replicated level shown worse is pruned")
    with checked(violations, "pruned_checkpoint_archived"):
        if not ((tmp_path / "archive" / "pool__0.pt").exists()):
            violations.append("pruned_checkpoint_archived: a pruned checkpoint is moved to archive/, not deleted")
    expected = 12 if s12 > s9 else 9
    with checked(violations, "promoted_checkpoint"):
        if not (torch.load(canonical, weights_only=False)["hp"]["unfrozen_layers"] == expected):
            violations.append("promoted_checkpoint: the promoted checkpoint must be the expected level's")

    if violations:
        raise AssertionError(
            f"Validation def unassessed_level_is_kept_and_a_level_shown_worse_is_pruned failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_level_not_shown_equivalent_but_not_shown_worse_is_kept(tmp_path, monkeypatch, make_trials):
    """Level 6 trails the winner 9 by .005, inside the margin, but n=6 cannot certify
    equivalence: the old rule deleted such a file, the new one must keep it."""
    violations: list[str] = []
    frames = _history(make_trials, {9: 0.15, 6: 0.145}, single_12=False)
    _save(tmp_path, 9, _trial(frames, 9)[1])
    _save(tmp_path, 6, _trial(frames, 6)[1])

    _promote(tmp_path, monkeypatch, frames)

    with checked(violations, "level_not_shown_worse_kept"):
        if not ((tmp_path / "pool__6.pt").exists()):
            violations.append("level_not_shown_worse_kept: a level not shown worse must be kept")
    with checked(violations, "level_not_shown_worse_kept_2"):
        if not ((tmp_path / "pool__9.pt").exists()):
            violations.append("level_not_shown_worse_kept_2: a level not shown worse must be kept")

    if violations:
        raise AssertionError(
            f"Validation def a_level_not_shown_equivalent_but_not_shown_worse_is_kept failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_a_file_whose_trial_is_outside_the_view_is_kept_but_never_promoted(tmp_path, monkeypatch, make_trials):
    """Level 6 is absent from the view (e.g. trained only in the legacy regime that the
    scheduler-only cohort drops) and carries the best raw score: kept, not promoted."""
    violations: list[str] = []
    frames = _history(make_trials, {9: 0.15})
    rid6, _ = _trial(frames, 6)
    keep = pl.col("run_id") != rid6
    view = TrialFrames(frames.runs.filter(keep), frames.metrics.filter(keep), frames.params.filter(keep))
    _save(tmp_path, 9, _trial(view, 9)[1])
    _save(tmp_path, 6, 0.99)  # matches no trial in view: the legacy file of 2026-10-16
    _save(tmp_path, 0, _trial(view, 0)[1])

    _, canonical = _promote(tmp_path, monkeypatch, view)

    with checked(violations, "file_evidence_cannot_judge_not_deleted"):
        if not ((tmp_path / "pool__6.pt").exists()):
            violations.append("file_evidence_cannot_judge_not_deleted: a file the evidence cannot judge must not be deleted")
    with checked(violations, "file_whose_trial_outside_selection"):
        if not (torch.load(canonical, weights_only=False)["hp"]["unfrozen_layers"] == 9):
            violations.append("file_whose_trial_outside_selection: a file whose trial is outside the selection cohort must never be promoted")
    with checked(violations, "level_shown_worse_pruned"):
        if not (not (tmp_path / "pool__0.pt").exists()):
            violations.append("level_shown_worse_pruned: a level shown worse must be pruned")

    if violations:
        raise AssertionError(
            f"Validation def a_file_whose_trial_is_outside_the_view_is_kept_but_never_promoted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_manifest_credits_the_trial_that_produced_the_weights(tmp_path, monkeypatch, make_trials):
    frames = _history(make_trials, {9: 0.15})
    rid9, s9 = _trial(frames, 9)
    _save(tmp_path, 9, s9)

    _, canonical = _promote(tmp_path, monkeypatch, frames, run_id="launch-parent")

    manifest = json.loads((tmp_path / "best.manifest.json").read_text())
    assert manifest["run_id"] == rid9, (
        f"the manifest must credit the trial that produced the weights, got {manifest['run_id']!r}"
    )


def test_nothing_eligible_leaves_the_canonical_file_untouched(tmp_path, monkeypatch, make_trials):
    violations: list[str] = []
    frames = _history(make_trials, {9: 0.15})
    canonical = tmp_path / "best.pt"
    torch.save({"hp": {"unfrozen_layers": 3}, "metrics": {TARGET: 0.5}}, canonical)
    _save(tmp_path, 12, 0.99, name="legacy")  # matches no trial

    got, _ = _promote(tmp_path, monkeypatch, frames)

    with checked(violations, "promotion_return_canonical_checkpoint"):
        if not (got == canonical):
            violations.append(f"promotion_return_canonical_checkpoint: promotion must return the canonical checkpoint path, got {got}")
    with checked(violations, "with_nothing_eligible_canonical"):
        if not (torch.load(canonical, weights_only=False)["hp"]["unfrozen_layers"] == 3):
            violations.append("with_nothing_eligible_canonical: with nothing eligible the canonical checkpoint must stay untouched")
    with checked(violations, "pool_file_outside_view_kept"):
        if not ((tmp_path / "pool__legacy.pt").exists()):
            violations.append("pool_file_outside_view_kept: a pool file outside the view must be kept")

    if violations:
        raise AssertionError(
            f"Validation def nothing_eligible_leaves_the_canonical_file_untouched failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
