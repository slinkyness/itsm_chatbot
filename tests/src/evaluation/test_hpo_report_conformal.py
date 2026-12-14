"""Tests for src/evaluation/hpo_report_conformal.py: the config winner set (Q4)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.hpo_report import Reporter
from src.schema.hpo_report import ReportOptions
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import build_frames, fast_report_options


@pytest.fixture
def fast_opts() -> ReportOptions:
    """Small resample counts so the bootstrap/conformal paths run fast in CI."""
    return fast_report_options()


# ── Q4 config winner: conformal set >= parametric set ─────────────────────


def test_conformal_not_smaller_than_parametric(make_trials, fast_opts):
    trials = make_trials(reps=8, sigma=0.03, stage="sh1", family="mbert")
    cw = Reporter.build(trials, "sh1", "multi_lang", "mbert", options=fast_opts).config_winner()
    if cw.conformal_set_size > 0 and cw.winner_set_size > 0:
        assert cw.conformal_set_size >= cw.winner_set_size, (
            "the conformal set must not be smaller than the parametric one, got "
            f"{cw.conformal_set_size} < {cw.winner_set_size}"
        )


def test_n1_config_kept_in_winner_set(fast_opts):
    # one configuration ran once and is the argmax; it must be surfaced, not dropped.
    violations: list[str] = []
    rng = np.random.default_rng(0)
    reps_map = {("mean", "full"): 1, ("mean", "truncated"): 5,
                ("cls", "full"): 5, ("cls", "truncated"): 5}
    rows = []
    for (pool, inp), k in reps_map.items():
        for r in range(k):
            f1 = (0.55 if (pool, inp) == ("mean", "full") else 0.30) + rng.normal(0, 0.01)
            rows.append(dict(
                run_id=f"{pool}-{inp}-{r}", model_family="mbert", model_name="mbert",
                corpus="multi_lang", stage="sh1",
                metrics={"f1__global__all__m": f1},
                params={"model__pool": pool, "model__input": inp,
                        "model__layer_agg": "last", "model__n_layers": "1"},
            ))
    cw = Reporter.build(build_frames(rows), "sh1", "multi_lang", "mbert", options=fast_opts).config_winner()
    with checked(violations, "single_trial_configuration_counted_as"):
        if not (cw.n_points_unreplicated >= 1):
            violations.append("single_trial_configuration_counted_as: the single-trial configuration must be counted as unreplicated")
    with checked(violations, "minimum_replicate_count_1"):
        if not (cw.reps_min == 1):
            violations.append(f"minimum_replicate_count_1: the minimum replicate count must be 1, got {cw.reps_min}")
    # the single-trial argmax (point_id = "full|last@1|mean") is the reported best, not dropped
    with checked(violations, "single_trial_argmax_reported_as_best_not"):
        if not ("mean" in cw.best_point_id and "full" in cw.best_point_id):
            violations.append(f"single_trial_argmax_reported_as_best_not: the single-trial argmax must be reported as best, not dropped, got {cw.best_point_id!r}")
    with checked(violations, "winner_set_not_empty"):
        if not (cw.winner_set_size >= 1):
            violations.append("winner_set_not_empty: the winner set must not be empty")

    if violations:
        raise AssertionError(
            f"Validation def n1_config_kept_in_winner_set failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
