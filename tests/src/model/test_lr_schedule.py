"""
Tests for src/model/training_loop.py's WarmupCosinePlateauScheduler -- the sh3/uh1
LR schedule (warmup + cosine decay + a ReduceLROnPlateau-style safety shrink).

See tests/src/model/test_training_loop_family_adapter.py for the train_epoch(...,
scheduler=..., lr_sink=...) wiring test, and tests/src/model/test_train_runtime.py
for resolve_lr_schedule/resolve_lr_schedule_peak.

Covers:
  - warmup ramps linearly to peak; decay follows the cosine formula to floor
  - the total-steps-overshoot clamp holds at floor rather than extrapolating
  - step_epoch's plateau detection timing, persistence, and compounding
  - plateau_min_lr clamping
  - the optimiser's param_groups are what actually mutates (every group)
"""

import inspect
import math

import torch

from src.model.training_loop import WarmupCosinePlateauScheduler
from tests.conftest import checked

_PLATEAU_FACTOR = inspect.signature(WarmupCosinePlateauScheduler).parameters["plateau_factor"].default


def _optimiser(n_groups: int = 1) -> torch.optim.Optimizer:
    params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(n_groups)]
    if n_groups == 1:
        return torch.optim.SGD(params, lr=1.0)
    return torch.optim.SGD([{"params": [p]} for p in params], lr=1.0)


# ── warmup / decay curve ──────────────────────────────────────────────────────


def test_warmup_ramps_linearly_to_peak():
    violations: list[str] = []
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=10, warmup_steps=4
    )
    seen = []
    for _ in range(4):
        sched.step()
        seen.append(opt.param_groups[0]["lr"])
    with checked(violations, "warmup_ramp_linearly_from_peak_warmup"):
        if not (seen == [1e-4 * (i + 1) / 4 for i in range(4)]):
            violations.append("warmup_ramp_linearly_from_peak_warmup: warmup must ramp linearly from peak/warmup_steps up to peak")
    with checked(violations, "last_warmup_step_land_on_peak_lr"):
        if not (math.isclose(seen[-1], 1e-4, rel_tol=1e-9)):
            violations.append("last_warmup_step_land_on_peak_lr: the last warmup step must land on peak_lr")

    if violations:
        raise AssertionError(
            f"Validation def warmup_ramps_linearly_to_peak failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_post_warmup_follows_cosine_decay_formula():
    opt = _optimiser()
    total_steps, warmup_steps = 10, 4
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=total_steps, warmup_steps=warmup_steps
    )
    for _ in range(warmup_steps):
        sched.step()
    span = total_steps - warmup_steps
    violations: list[str] = []
    for i in range(span):
        with checked(violations, f"decay_step_{i}"):
            sched.step()
            want = 1e-5 + 0.5 * (1e-4 - 1e-5) * (1 + math.cos(math.pi * i / span))
            got = opt.param_groups[0]["lr"]
            if not math.isclose(got, want, rel_tol=1e-9):
                violations.append(f"decay_step_{i}: the LR must follow the cosine from peak to floor, want {want}, got {got}")

    if violations:
        raise AssertionError(
            f"Validation def WarmupCosinePlateauScheduler.step (decay) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_decay_starts_exactly_where_warmup_ended():
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=10, warmup_steps=4
    )
    for _ in range(4):
        sched.step()
    warmup_end = opt.param_groups[0]["lr"]
    sched.step()  # first decay-phase step
    assert math.isclose(opt.param_groups[0]["lr"], warmup_end, rel_tol=1e-9), (
        "the decay curve's first value (progress=0) must equal peak_lr, matching warmup's last value"
    )


def test_decay_holds_at_floor_if_training_runs_past_total_steps():
    """Safety net: if actual batches ever exceed the count total_steps was planned
    from (OOM halving normally re-bases the plan via replan()), hold at floor,
    not extrapolate."""
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=5, warmup_steps=0
    )
    for _ in range(10):  # twice the planned budget
        sched.step()
    assert math.isclose(opt.param_groups[0]["lr"], 1e-5, rel_tol=1e-9), (
        "running past total_steps must clamp progress to 1.0 (floor_lr), not error or overshoot"
    )


def test_zero_warmup_steps_never_consults_the_warmup_formula():
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=5, warmup_steps=0
    )
    sched.step()
    assert math.isclose(opt.param_groups[0]["lr"], 1e-4, rel_tol=1e-9), (
        "warmup_steps=0 must start directly at peak via the decay formula, not divide by zero"
    )


def test_warmup_steps_clamped_below_total_steps():
    """A misconfigured warmup_steps >= total_steps must not leave zero room for
    decay -- the two phases must occupy strictly disjoint step ranges."""
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=3, warmup_steps=10
    )
    assert sched.warmup_steps < sched.total_steps, (
        f"warmup must be clamped below total steps to leave room for decay, got warmup {sched.warmup_steps} of {sched.total_steps}"
    )


# ── replan (OOM batch halving) ────────────────────────────────────────────────


def test_replan_preserves_progress_when_steps_per_epoch_doubles():
    """Epoch-boundary progress must be identical before/after a batch halve:
    2 of 5 planned epochs done at 4 steps/epoch == 16 of 40 steps at 8/epoch."""
    ref = WarmupCosinePlateauScheduler(
        _optimiser(), peak_lr=1e-4, floor_lr=1e-5, total_steps=20, warmup_steps=4
    )
    for _ in range(8):
        ref.step()
    ref.step()
    want = ref.last_lr

    sched = WarmupCosinePlateauScheduler(
        _optimiser(), peak_lr=1e-4, floor_lr=1e-5, total_steps=20, warmup_steps=4
    )
    for _ in range(3):  # a failed attempt's partial steps, discarded by replan
        sched.step()
    sched.replan(total_steps=40, warmup_steps=8, step=16)
    sched.step()
    assert math.isclose(sched.last_lr, want, rel_tol=1e-9), (
        "replan must keep the cosine at the same progress, not exhaust it early"
    )


def test_replan_leaves_plateau_state_untouched():
    violations: list[str] = []
    sched = WarmupCosinePlateauScheduler(
        _optimiser(), peak_lr=1e-4, floor_lr=1e-5, total_steps=10, plateau_patience=1
    )
    with checked(violations, "first_epoch_sets_best_not_shrink"):
        if not (sched.step_epoch(1.0) is False):
            violations.append("first_epoch_sets_best_not_shrink: the first epoch sets the best and must not shrink")
    with checked(violations, "stall_at_patience_1_fire_shrink"):
        if not (sched.step_epoch(1.0) is True):
            violations.append("stall_at_patience_1_fire_shrink: a stall at patience 1 must fire the shrink")
    scale = sched.plateau_scale
    sched.replan(total_steps=20, warmup_steps=0, step=0)
    with checked(violations, "replan_not_touch_plateau_scale"):
        if not (sched.plateau_scale == scale):
            violations.append(f"replan_not_touch_plateau_scale: replan must not touch the plateau scale, got {sched.plateau_scale}")

    if violations:
        raise AssertionError(
            f"Validation def replan_leaves_plateau_state_untouched failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_replan_clamps_warmup_below_total():
    sched = WarmupCosinePlateauScheduler(
        _optimiser(), peak_lr=1e-4, floor_lr=1e-5, total_steps=10
    )
    sched.replan(total_steps=3, warmup_steps=10, step=0)
    assert sched.warmup_steps < sched.total_steps, (
        f"warmup must be clamped below total steps to leave room for decay, got warmup {sched.warmup_steps} of {sched.total_steps}"
    )


# ── plateau safety ────────────────────────────────────────────────────────────


def test_step_epoch_does_not_shrink_before_patience_exhausted():
    violations: list[str] = []
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=10, plateau_patience=2
    )
    with checked(violations, "first_epoch_sets_best_not_shrink"):
        if not (sched.step_epoch(1.0) is False):
            violations.append("first_epoch_sets_best_not_shrink: the first epoch sets the best and must not shrink")
    with checked(violations, "1st_stall_at_patience_2_not_shrink_yet"):
        if not (sched.step_epoch(1.0) is False):
            violations.append("1st_stall_at_patience_2_not_shrink_yet: the 1st stall at patience 2 must not shrink yet")
    with checked(violations, "no_shrink_may_have_happened"):
        if not (sched.plateau_scale == 1.0):
            violations.append(f"no_shrink_may_have_happened: no shrink may have happened, got scale {sched.plateau_scale}")

    if violations:
        raise AssertionError(
            f"Validation def step_epoch_does_not_shrink_before_patience_exhausted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_step_epoch_shrinks_exactly_at_patience():
    violations: list[str] = []
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=10,
        plateau_patience=2, plateau_factor=_PLATEAU_FACTOR,
    )
    sched.step_epoch(1.0)  # sets the best
    sched.step_epoch(1.0)  # 1st stall
    with checked(violations, "2nd_consecutive_stall_fire_shrink_at"):
        if not (sched.step_epoch(1.0) is True):
            violations.append("2nd_consecutive_stall_fire_shrink_at: the 2nd consecutive stall must fire the shrink at plateau_patience=2")
    with checked(violations, "one_shrink_by_plateau_factor"):
        if not (sched.plateau_scale == _PLATEAU_FACTOR):
            violations.append(f"one_shrink_by_plateau_factor: one shrink by plateau_factor {_PLATEAU_FACTOR} is expected, got scale {sched.plateau_scale}")

    if violations:
        raise AssertionError(
            f"Validation def step_epoch_shrinks_exactly_at_patience failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_step_epoch_improvement_resets_the_wait_counter():
    violations: list[str] = []
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=10, plateau_patience=2
    )
    sched.step_epoch(1.0)  # sets the best
    sched.step_epoch(1.0)  # 1st stall
    with checked(violations, "improvement_reset_wait_counter_not"):
        if not (sched.step_epoch(0.5) is False):
            violations.append("improvement_reset_wait_counter_not: an improvement must reset the wait counter, not compound toward a shrink")
    with checked(violations, "1st_stall_after_reset_not_fire_yet"):
        if not (sched.step_epoch(0.5) is False):
            violations.append("1st_stall_after_reset_not_fire_yet: 1st stall after the reset must not fire yet")
    with checked(violations, "no_shrink_may_have_happened"):
        if not (sched.plateau_scale == 1.0):
            violations.append(f"no_shrink_may_have_happened: no shrink may have happened, got scale {sched.plateau_scale}")

    if violations:
        raise AssertionError(
            f"Validation def step_epoch_improvement_resets_the_wait_counter failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_plateau_shrink_persists_across_subsequent_steps():
    """Regression guard for the 'not immediately overridden' property: step()'s
    warmup/decay curve is a pure function of the step count with no memory of
    plateau state, so a shrink at epoch k must stay in effect for every batch of
    every later epoch -- nothing can silently override it."""
    violations: list[str] = []
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=100, warmup_steps=0,
        plateau_patience=1, plateau_factor=_PLATEAU_FACTOR,
    )
    sched.step_epoch(1.0)  # sets the best
    sched.step_epoch(1.0)  # fires the shrink (patience=1)
    with checked(violations, "one_shrink_by_plateau_factor"):
        if not (sched.plateau_scale == _PLATEAU_FACTOR):
            violations.append(f"one_shrink_by_plateau_factor: one shrink by plateau_factor {_PLATEAU_FACTOR} is expected, got scale {sched.plateau_scale}")
    sched.step()
    lr_after_first_shrink = opt.param_groups[0]["lr"]
    for _ in range(5):
        sched.step()
    with checked(violations, "plateau_scale_still_applied_on_every"):
        if not (opt.param_groups[0]["lr"] <= lr_after_first_shrink):
            violations.append("plateau_scale_still_applied_on_every: the plateau scale must still be applied on every later step, compounding with the ongoing decay")
    # A later improvement must not restore the shrink -- matches
    # torch.optim.lr_scheduler.ReduceLROnPlateau's own never-auto-restore behavior.
    sched.step_epoch(0.1)
    with checked(violations, "improving_val_loss_never_undo_prior"):
        if not (sched.plateau_scale == _PLATEAU_FACTOR):
            violations.append("improving_val_loss_never_undo_prior: an improving val_loss must never undo a prior plateau shrink")

    if violations:
        raise AssertionError(
            f"Validation def plateau_shrink_persists_across_subsequent_steps failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_multiple_plateaus_compound_multiplicatively():
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=100,
        plateau_patience=1, plateau_factor=_PLATEAU_FACTOR,
    )
    sched.step_epoch(1.0)
    sched.step_epoch(1.0)  # 1st shrink -> plateau_factor
    sched.step_epoch(1.0)  # 2nd shrink -> plateau_factor ** 2
    assert sched.plateau_scale == _PLATEAU_FACTOR**2, "each additional plateau must multiply the existing scale, not replace it"


def test_plateau_min_lr_clamps_the_effective_lr():
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=100, warmup_steps=0,
        plateau_patience=1, plateau_factor=0.01, plateau_min_lr=5e-6,
    )
    sched.step_epoch(1.0)
    sched.step_epoch(1.0)  # shrinks by 0.01x -- would fall below plateau_min_lr unclamped
    sched.step()
    assert opt.param_groups[0]["lr"] == 5e-6, "the effective LR must never drop below plateau_min_lr"


# ── who writes to the optimiser ───────────────────────────────────────────────


def test_step_writes_every_param_group():
    violations: list[str] = []
    opt = _optimiser(n_groups=2)
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=10, warmup_steps=0
    )
    sched.step()
    with checked(violations, "step_write_same_lr_every_param_group_not"):
        if not (opt.param_groups[0]["lr"] == opt.param_groups[1]["lr"]):
            violations.append("step_write_same_lr_every_param_group_not: step() must write the same LR to every param group, not just the first")
    with checked(violations, "with_no_warmup_first_step_sit_at_peak_lr"):
        if not (math.isclose(opt.param_groups[0]["lr"], 1e-4, rel_tol=1e-9)):
            violations.append(f"with_no_warmup_first_step_sit_at_peak_lr: with no warmup the first step must sit at peak_lr, got {opt.param_groups[0]['lr']}")

    if violations:
        raise AssertionError(
            f"Validation def step_writes_every_param_group failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_last_lr_tracks_the_most_recent_write():
    opt = _optimiser()
    sched = WarmupCosinePlateauScheduler(
        opt, peak_lr=1e-4, floor_lr=1e-5, total_steps=10, warmup_steps=4
    )
    sched.step()
    assert sched.last_lr == opt.param_groups[0]["lr"], (
        f"last_lr must be the LR most recently written, got {sched.last_lr} vs {opt.param_groups[0]['lr']}"
    )
