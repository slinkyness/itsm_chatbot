"""Tests for src/evaluation/hpo_report_base.py: coverage (Q1), base partitions and confounds."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.config.model import SUBWORD_KIND
from src.evaluation.hpo_report import Reporter
from src.schema.hpo_report import ReportOptions
from tests.conftest import checked
from tests.src.evaluation.hpo_sim import build_frames, fast_report_options, sh2_rows


@pytest.fixture
def fast_opts() -> ReportOptions:
    """Small resample counts so the bootstrap/conformal paths run fast in CI."""
    return fast_report_options()


# ── Q1 coverage ─────────────────────


def test_coverage_full_vs_sparse(make_trials, SPACES, fast_opts):
    violations: list[str] = []
    full = make_trials(reps=4, stage="sh1", family="mbert")
    cov_full = Reporter.build(full, "sh1", "multi_lang", "mbert", options=fast_opts).coverage()
    with checked(violations, "full_grid_have_reachable_points"):
        if not (cov_full.n_reachable > 0):
            violations.append("full_grid_have_reachable_points: the full grid must have reachable points")
    with checked(violations, "visiting_every_reachable_point_full"):
        if not (cov_full.coverage_frac == pytest.approx(1.0)):
            violations.append(f"visiting_every_reachable_point_full: visiting every reachable point is full coverage, got {cov_full.coverage_frac}")
    with checked(violations, "full_coverage_leaves_nothing_unvisited"):
        if not (cov_full.n_unvisited == 0):
            violations.append(f"full_coverage_leaves_nothing_unvisited: full coverage leaves nothing unvisited, got {cov_full.n_unvisited}")

    # a single design point → most of the grid unvisited
    axes = make_trials.axes("sh1")
    space = SPACES[("sh1", SUBWORD_KIND)]
    one_point = [tuple(space[a][0] if isinstance(space[a], list) else space[a] for a in axes)]
    sparse = make_trials(reps=6, stage="sh1", family="mbert", points=one_point)
    cov_sparse = Reporter.build(sparse, "sh1", "multi_lang", "mbert", options=fast_opts).coverage()
    with checked(violations, "sparse_sample_visit_fewer_points_than"):
        if not (cov_sparse.n_visited < cov_full.n_reachable):
            violations.append("sparse_sample_visit_fewer_points_than: a sparse sample must visit fewer points than are reachable")
    with checked(violations, "sparse_sample_leave_points_unvisited"):
        if not (cov_sparse.n_unvisited > 0):
            violations.append("sparse_sample_leave_points_unvisited: a sparse sample must leave points unvisited")
    with checked(violations, "sparse_sample_cannot_full_coverage"):
        if not (cov_sparse.coverage_frac < 1.0):
            violations.append(f"sparse_sample_cannot_full_coverage: a sparse sample cannot be full coverage, got {cov_sparse.coverage_frac}")

    if violations:
        raise AssertionError(
            f"Validation def coverage_full_vs_sparse failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_base_partition_and_confounds(fast_opts):
    violations: list[str] = []
    rng = np.random.default_rng(0)
    frames = build_frames(sh2_rows(["mean", "cls"], rng))
    parts = Reporter.build_partitioned(frames, "sh2", "multi_lang", "mbert", options=fast_opts)
    with checked(violations, "two_pooling_bases_give_two_partitions"):
        if not (len(parts) == 2):
            violations.append(f"two_pooling_bases_give_two_partitions: two pooling bases must give two partitions, got {sorted(parts)}")
    with checked(violations, "partitions_keyed_by_their_pooling_base"):
        if not (all("pooling=" in k for k in parts)):
            violations.append(f"partitions_keyed_by_their_pooling_base: partitions must be keyed by their pooling base, got {sorted(parts)}")
    mixed = [k for k, r in parts.items() if r.base_homogeneous() is not True]
    with checked(violations, "every_pooling_partition_base_homogeneous"):
        if not (not mixed):
            violations.append(f"every_pooling_partition_base_homogeneous: every pooling partition must be base-homogeneous, mixed: {mixed}")

    rep = Reporter.build(frames, "sh2", "multi_lang", "mbert", options=fast_opts)
    with checked(violations, "cell_over_two_pooling_bases_not_base"):
        if not (rep.base_homogeneous() is False):
            violations.append("cell_over_two_pooling_bases_not_base: a cell over two pooling bases is not base-homogeneous")
    prow = rep.confounds().filter(pl.col("column") == "pooling")
    with checked(violations, "pooling_get_one_confound_row"):
        if not (prow.height == 1):
            violations.append(f"pooling_get_one_confound_row: pooling must get one confound row, got {prow.height}")
    with checked(violations, "pooling_flagged_as_not_homogeneous"):
        if not (prow["homogeneous"][0] is False):
            violations.append("pooling_flagged_as_not_homogeneous: pooling must be flagged as not homogeneous")
    with checked(violations, "mixed_base_handled_by_partitioning"):
        if not (prow["handling"][0] == "partition"):
            violations.append(f"mixed_base_handled_by_partitioning: a mixed base must be handled by partitioning, got {prow['handling'][0]!r}")
    # a homogeneous cell (one base) → single partition, no base confounder
    solo = Reporter.build_partitioned(
        build_frames(sh2_rows(["mean"], rng)), "sh2", "multi_lang", "mbert", options=fast_opts
    )
    with checked(violations, "cell_with_one_base_give_single_partition"):
        if not (len(solo) == 1):
            violations.append(f"cell_with_one_base_give_single_partition: a cell with one base must give a single partition, got {len(solo)}")

    if violations:
        raise AssertionError(
            f"Validation def base_partition_and_confounds failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
