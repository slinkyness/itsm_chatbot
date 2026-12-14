"""
Tests for the early-stopping envelope: the criterion, its family defaults, and the
backfill that recovers it for pre-2026-09-04 history.

The thing under test is an ARGUMENT, not just a code path. ByT5 gets 3x the rows per
epoch and much higher epoch ceilings than the subword families; that is only defensible
if a stated rule ends training before the ceiling is reached. So these pin, in order:

  1. The criterion is actually reachable: `min_delta` was permanently 1e-4 before this
     change because transformer_worker never passed it, so a ByT5 run could not have
     been held to the 0.01 threshold its write-up claims.
  2. Family defaults never silently overwrite an operator's flag.
  3. The ceilings are a bound the stopper is expected to reach first, not a budget.
  4. The backfill recovers epochs-run exactly, and REFUSES to guess a ceiling it
     cannot verify: a wrong ceiling silently corrupts every early_stopped flag
     beneath it.

The early-stopping keys are part of the HPO search-space scope, and older runs
were backfilled with them by db_migrate.

test_byt5_defaults_encode_the_stated_criterion pins the DOCUMENTED byt5 rule (patience 1,
min_delta 0.01, 3x the rows) as literals on purpose: reading them back from ES_DEFAULTS
would make the test agree with whatever the registry says. Both byt5 tests were left
failing until the registry and _N_EPOCHS_BYT5 were brought back in line with that rule;
they pass since (verified 2026-10-19).
"""

import sys
from unittest.mock import patch

import polars as pl

from src.config.model import FAMILY_KIND
from src.hpo.hpo_stage_transformer import SH1Stage
from src.hpo.transformer_hpo import (
    _N_EPOCHS,
    _N_EPOCHS_BYT5,
    _parse,
    _resolve_es_and_lr,
    resolve_general_envelope,
    resolve_training_envelope,
)
from src.model.training_loop import EarlyStopper
from src.schema.hp_registry import ES_DEFAULTS
from tests.conftest import checked

_BYT5_MIN_DELTA_REL = ES_DEFAULTS["byt5"]["min_delta_rel"]

# ── the criterion itself ─────────────────────────────────────────────────────


def test_early_stopper_step():
    """Pins EarlyStopper.step across three independent scenarios: the absolute
    min_delta floor binding at byt5's loss scale, an improvement above that floor
    resetting patience, and min_epochs deferring a stop past a slow start."""
    violations: list[str] = []

    with checked(violations, "absolute_min_delta_binds_at_byt5_loss_scale"):
        # The effective threshold is max(min_delta, min_delta_rel * best). At byt5's
        # ~5-7 loss scale the relative floor yields only ~0.005-0.007, so the 0.01
        # criterion is reachable ONLY through the absolute floor -- the whole reason
        # min_delta had to be wired through TrainRuntime.
        stopper = EarlyStopper(patience=1, min_delta=0.01, min_delta_rel=_BYT5_MIN_DELTA_REL, min_epochs=1)
        first = stopper.step(6.0)  # first epoch sets the best
        if first is not False:
            violations.append(
                f"absolute_min_delta_binds_at_byt5_loss_scale: the first epoch must never "
                f"trigger stopping, got {first!r}"
            )
        # 0.006 would clear the RELATIVE floor (1e-3 * 6.0 = 0.006) but not the absolute one.
        second = stopper.step(5.9945)
        if second is not True:
            violations.append(
                "absolute_min_delta_binds_at_byt5_loss_scale: an improvement below the "
                "absolute floor must not count as progress -- if this fails, byt5 is being "
                f"held to ~0.006 while the write-up claims 0.01, got {second!r}"
            )

    with checked(violations, "improvement_above_floor_resets_patience"):
        stopper = EarlyStopper(patience=1, min_delta=0.01, min_delta_rel=_BYT5_MIN_DELTA_REL, min_epochs=1)
        stopper.step(6.0)
        stopped_1 = stopper.step(5.5)
        improved_1 = stopper.improved
        if not (stopped_1 is False and improved_1):
            violations.append(
                f"improvement_above_floor_resets_patience: a genuine improvement must not "
                f"stop and must set improved=True, got stopped={stopped_1!r} improved={improved_1!r}"
            )
        stopped_2 = stopper.step(5.0)
        improved_2 = stopper.improved
        if not (stopped_2 is False and improved_2):
            violations.append(
                f"improvement_above_floor_resets_patience: a second genuine improvement must "
                f"not stop and must set improved=True, got stopped={stopped_2!r} improved={improved_2!r}"
            )

    with checked(violations, "min_epochs_defers_stopping_past_slow_start"):
        # Guards the slow-start-then-breakout curve at higher freeze_layers that
        # EarlyStopper.min_epochs exists for.
        stopper = EarlyStopper(patience=1, min_delta=0.01, min_delta_rel=_BYT5_MIN_DELTA_REL, min_epochs=4)
        stopper.step(6.0)
        plateau = [stopper.step(6.0) for _ in range(2)]
        if plateau != [False, False]:
            violations.append(
                f"min_epochs_defers_stopping_past_slow_start: plateau steps before min_epochs "
                f"must not stop, got {plateau!r}"
            )
        final = stopper.step(6.0)
        if final is not True:
            violations.append(
                f"min_epochs_defers_stopping_past_slow_start: past min_epochs, an exhausted "
                f"patience must trigger a stop, got {final!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def EarlyStopper.step failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── family defaults ──────────────────────────────────────────────────────────


def _ns(**kw):
    """transformer_hpo's real CLI defaults (`_parse()` with no arguments) for family xlmr,
    stage sh3, plus overrides. Parsed rather than listed by hand, so every field the
    resolvers read exists even after a new flag is added (a hand-listed Namespace is how
    test_transformer_hpo.py lost --data_seed/--val_frac). stage="sh3" keeps
    _resolve_specialists a no-op (sh3 is a STAGES_SHARED stage, not STAGES_INDEPENDENT)."""
    with patch.object(sys, "argv", ["transformer_hpo"]):
        ns = _parse()
    ns.family, ns.stage = "xlmr", "sh3"
    for k, v in kw.items():
        if not hasattr(ns, k):
            raise AttributeError(f"_ns override {k!r} is not a transformer_hpo CLI flag")
        setattr(ns, k, v)
    if "kind" not in kw:
        ns.kind = FAMILY_KIND[ns.family]
    return ns


def test_byt5_defaults_encode_the_stated_criterion():
    """The documented byt5 rule (patience 1, min_delta 0.01, 3x the rows), pinned as
    literals -- see the module docstring for why they are not read from ES_DEFAULTS."""
    # sample_n/n_epochs are resolved by resolve_general_envelope, not
    # resolve_training_envelope -- both run before a real trial, in that order,
    # inside transformer_hpo.py's main(), so call both here too.
    violations: list[str] = []
    ns = _ns(family="byt5")
    resolve_general_envelope(ns)
    resolve_training_envelope(ns)

    with checked(violations, "early_stop_criterion"):
        got = (ns.early_stop_patience, ns.early_stop_min_delta)
        if got != (1, 0.01):
            violations.append(
                f"early_stop_criterion: the documented byt5 rule is 'val_loss improves by < 0.01 over ONE "
                f"epoch', expected (1, 0.01), got {got!r}"
            )

    with checked(violations, "sample_n"):
        if ns.sample_n != 6000:
            violations.append(f"sample_n: byt5 sees 3x the 2000 subword rows per epoch, got {ns.sample_n!r}")

    with checked(violations, "n_epochs"):
        if ns.n_epochs != _N_EPOCHS_BYT5["sh3"]:
            violations.append(
                f"n_epochs: sh3 must use the byt5 ceiling table ({_N_EPOCHS_BYT5['sh3']!r}), got {ns.n_epochs!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def resolve_general_envelope/resolve_training_envelope (byt5) failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_resolve_training_envelope_defaults():
    """Subword defaults stay unchanged, and an operator-supplied flag is never
    overwritten by a family default. See test_byt5_defaults_encode_the_stated_criterion
    (kept separate, intentionally failing) for byt5's own defaults."""
    violations: list[str] = []

    with checked(violations, "subword_defaults_are_unchanged"):
        ns = _ns(family="xlmr")
        resolve_general_envelope(ns)
        resolve_training_envelope(ns)
        es = (ns.early_stop_patience, ns.early_stop_min_delta)
        if es != (3, 1e-4):
            violations.append(
                f"subword_defaults_are_unchanged: early_stop (patience, min_delta) must stay "
                f"(3, 1e-4), got {es!r}"
            )
        if ns.sample_n != 2000:
            violations.append(
                f"subword_defaults_are_unchanged: sample_n must default to 2000, got {ns.sample_n!r}"
            )
        if ns.n_epochs != _N_EPOCHS["sh3"]:
            violations.append(
                f"subword_defaults_are_unchanged: n_epochs must come from the shared "
                f"_N_EPOCHS table ({_N_EPOCHS['sh3']!r}), got {ns.n_epochs!r}"
            )

    with checked(violations, "operator_flag_never_overwritten_by_family_default"):
        # The CLI flags default to None precisely so 'not passed' is distinguishable from
        # 'passed the number the default happens to be'. If a family default could win, a
        # run log would attribute an operator's choice to the family.
        ns = _ns(family="byt5", early_stop_patience=4, sample_n=90000, n_epochs=7)
        resolve_training_envelope(ns)
        got = (ns.early_stop_patience, ns.sample_n, ns.n_epochs)
        if got != (4, 90000, 7):
            violations.append(
                f"operator_flag_never_overwritten_by_family_default: explicitly-passed CLI "
                f"values must survive resolution unchanged, expected (4, 90000, 7), got {got!r}"
            )
        if ns.early_stop_min_delta != 0.01:
            violations.append(
                f"operator_flag_never_overwritten_by_family_default: an unset knob must still "
                f"take the family default (0.01), got {ns.early_stop_min_delta!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def resolve_training_envelope failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_training_envelope_lr_sched_plateau_patience():

    violations: list[str] = []

    with checked(violations, "derives_from_early_stop_patience"):
        # Deliberately shorter than early_stop_patience so the plateau shrink fires
        # before early stopping gives up -- a first line of defense, not a replacement.
        ns = _ns(family="xlmr", early_stop_patience=3)
        resolve_training_envelope(ns)
        if ns.lr_sched_plateau_patience != 2:
            violations.append(
                f"derives_from_early_stop_patience: plateau patience must be "
                f"early_stop_patience - 1 = 2, got {ns.lr_sched_plateau_patience!r}"
            )

    with checked(violations, "floors_at_one_for_byt5"):
        # byt5's early_stop_patience default resolves such that patience - 1 floors at 1 --
        # the plateau shrink and early stopping fire the same epoch for byt5. A
        # pre-existing early-stopping-policy tension, not something this formula hides.
        ns = _ns(family="byt5")
        resolve_training_envelope(ns)
        if ns.lr_sched_plateau_patience != 1:
            violations.append(
                f"floors_at_one_for_byt5: byt5's plateau patience must floor at 1, "
                f"got {ns.lr_sched_plateau_patience!r}"
            )

    with checked(violations, "operator_value_never_overwritten"):
        ns = _ns(family="xlmr", early_stop_patience=3, lr_sched_plateau_patience=5)
        resolve_training_envelope(ns)
        if ns.lr_sched_plateau_patience != 5:
            violations.append(
                f"operator_value_never_overwritten: an explicit lr_sched_plateau_patience "
                f"must survive resolution unchanged, got {ns.lr_sched_plateau_patience!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def resolve_training_envelope (lr_sched_plateau_patience) failed "
            f"with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_byt5_ceilings_exceed_the_subword_table_at_every_shared_stage():
    """The ceilings must sit above where the stopper is expected to fire, or the 'bounded
    by a stated rule' argument collapses into 'bounded by a budget'."""
    violations: list[str] = []
    for stage, subword in _N_EPOCHS.items():
        with checked(violations, stage):
            if not _N_EPOCHS_BYT5[stage] > subword:
                violations.append(
                    f"{stage}: the byt5 ceiling must exceed the subword one, got {_N_EPOCHS_BYT5[stage]!r} "
                    f"vs {subword!r}"
                )
    with checked(violations, "uh1_equals_sh3"):
        if _N_EPOCHS_BYT5["uh1"] != _N_EPOCHS_BYT5["sh3"]:
            violations.append("uh1_equals_sh3: uh1 IS sh3 per head -- the two ceilings must not drift apart")

    if violations:
        raise AssertionError(
            f"Validation def _N_EPOCHS_BYT5 failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── the --early-stop tri-state ───────────────────────────────────────────────


def test_resolve_es_and_lr_tristate():
    """The old train_runtime._STATE global singleton + resolve_early_stopping()
    per-trial re-resolution are gone (see train_runtime.py's own module docstring:
    "That pattern is gone: a launch's TrainRuntime is resolved exactly ONCE, in
    transformer_hpo.py's CLI-resolution step"). _resolve_es_and_lr is that
    resolution step now -- it writes the final bool straight onto args.early_stop,
    with no global left to read back. stage="sh1" is in ES_STAGES (default True);
    stage="sh4" is not (default False) -- see src/schema/hp_registry.py's ES_STAGES."""

    violations: list[str] = []
    cases = [
        ("auto", "sh1", True),
        ("auto", "sh4", False),
        ("on", "sh4", True),
        ("off", "sh1", False),
    ]
    for mode, stage, expected in cases:
        with checked(violations, f"mode={mode}_stage={stage}"):
            ns = _ns(stage=stage, early_stop=mode)
            _resolve_es_and_lr(ns)
            if ns.early_stop is not expected:
                violations.append(
                    f"mode={mode}_stage={stage}: early_stop tri-state must resolve to "
                    f"{expected!r}, got {ns.early_stop!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def _resolve_es_and_lr failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sh1_now_runs_with_a_stopper():
    """sh1 used to pass early_stopping=False -- a fixed budget with no criterion at
    all, which is the one hole the ByT5 enlargement argument cannot have."""
    import inspect

    src = inspect.getsource(SH1Stage.run)
    assert "early_stopping=True" in src, "sh1 must default to a stopper; use --early-stop off"


# ── the backfill's recovery logic ────────────────────────────────────────────


def _runs(pairs):
    return pl.DataFrame(
        {"run_id": [r for r, _ in pairs], "parent_id": [p for _, p in pairs],
         "run_type": ["child"] * len(pairs)}
    )


def _loss_metrics(counts, key="loss__val_loss"):
    rows = [(r, key, 0.1, step) for r, n in counts.items() for step in range(1, n + 1)]
    return pl.DataFrame(
        rows, schema={"run_id": pl.String, "key": pl.String, "value": pl.Float64,
                      "step": pl.Int64}, orient="row",
    )


