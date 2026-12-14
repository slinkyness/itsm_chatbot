"""eda/_db_health_helpers.py: the database-health verdicts from a staged snapshot."""

from datetime import date

import _db_health_helpers as dbh
import polars as pl

from tests.conftest import checked


def _snap(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame([dict(zip(dbh.SNAPSHOT_SCHEMA, r)) for r in rows], schema=dbh.SNAPSHOT_SCHEMA)


_HEALTHY = [
    ("completeness", "ticket_cls_xlmr", "sh1", "lr", "unrecoverable", 5.0),
    ("reader_keys", dbh.COMPUTE_COST, "", "cell runs", "all", 3.0),
    ("reader_keys", dbh.COMPUTE_COST, "", "cell runs", "complete", 3.0),
    ("runs", "ticket_cls_xlmr", "sh1", "FINISHED", "active", 10.0),
    ("provenance", "", "", "batch_size", "import:bench (params)", 3.0),
]
_META = {"staged_on": "2026-11-18", "db_bytes": 22 * 2**30, "log_pass_at": "2026-11-17 10:00:05,000", "dry_run": False}


def test_healthy_snapshot_is_green_with_marked_keys_apart():
    violations: list[str] = []
    rows = dbh.summary(_snap(_HEALTHY), _META, today=date(2026, 11, 18))
    verdicts = dict(zip(rows["check"].to_list(), rows["verdict"].to_list()))

    with checked(violations, "overall_green"):
        if dbh.overall(rows) != dbh.GREEN:
            violations.append(f"overall_green: got {verdicts}")

    with checked(violations, "marked_keys_not_a_gap"):
        found = rows.filter(pl.col("check").str.starts_with("Required"))["found"][0]
        if verdicts["Required keys (HPO runs)"] != dbh.GREEN or "5 run-key pairs marked" not in found:
            violations.append(f"marked_keys_not_a_gap: got {found!r}")

    with checked(violations, "provenance_is_information"):
        if verdicts["Provenance markers"] != dbh.INFO:
            violations.append(f"provenance_is_information: got {verdicts}")

    assert not violations, "\n".join(violations)


def test_each_failure_raises_its_own_verdict():
    violations: list[str] = []
    broken = [r for r in _HEALTHY if r[4] != "complete"] + [
        ("reader_keys", dbh.COMPUTE_COST, "", "cell runs", "complete", 2.0),
        ("completeness", "ticket_cls_mbert", "uh1", "seed", "missing param", 4.0),
        ("runs", "ticket_cls_mbert", "uh1", "soft_deleted", "deleted_no_time", 7.0),
    ]
    old_dry = {**_META, "log_pass_at": "2026-11-01 10:00:00,000", "dry_run": True}
    rows = dbh.summary(_snap(broken), old_dry, today=date(2026, 11, 18))
    verdicts = dict(zip(rows["check"].to_list(), rows["verdict"].to_list()))
    expected = {
        "Required keys (HPO runs)": dbh.RED,
        "Reader keys (compute_cost cells)": dbh.RED,
        "Soft-deleted runs": dbh.INFO,  # neutral until a retention rule exists
        "Newest migration pass": dbh.AMBER,
    }
    for check, verdict in expected.items():
        with checked(violations, f"verdict_{check}"):
            if verdicts.get(check) != verdict:
                violations.append(f"verdict_{check}: got {verdicts.get(check)!r}, want {verdict!r}")

    with checked(violations, "overall_red"):
        if dbh.overall(rows) != dbh.RED:
            violations.append(f"overall_red: got {dbh.overall(rows)!r}")

    with checked(violations, "empty_snapshot_has_no_pass_and_no_space_checks"):
        empty = dbh.summary(pl.DataFrame(schema=dbh.SNAPSHOT_SCHEMA), {}, today=date(2026, 11, 18))
        if dict(zip(empty["check"].to_list(), empty["verdict"].to_list()))["Newest migration pass"] != dbh.AMBER:
            violations.append("empty_snapshot_has_no_pass: a missing pass must not read green")
        if {"Planner statistics", "Reclaimable space"} & set(empty["check"].to_list()):
            violations.append("empty_snapshot_has_no_space_checks: no space view, so no space verdict")

    assert not violations, "\n".join(violations)


_GIB = dbh.GIB
_SPACE = [
    ("size", "e1", "", "metrics", "rows", 1000.0),
    ("size", "e1", "", "metrics", "deleted rows", 100.0),
    ("size", "e1", "", "params", "rows", 200.0),
    ("space", "", "", "metrics", "heap", 4 * _GIB),
    ("space", "", "", "metrics", "packed", 3 * _GIB),
    ("space", "", "", "metrics", "toast", 0.0),
    ("space", "", "", "metrics", "planner rows", 700.0),
    ("space", "", "", "metrics", "indexes", 10 * _GIB),
    ("space", "", "", "metrics.metric_pk", "bytes", 6 * _GIB),
    ("space", "", "", "metrics.metric_pk", "packed", 3 * _GIB),
    ("space", "", "", "metrics.index_metrics_run_uuid", "bytes", 4 * _GIB),
    ("space", "", "", "metrics.index_metrics_run_uuid", "packed", 4 * _GIB),
    ("space", "", "", "params", "heap", 1 * _GIB),
    ("space", "", "", "params", "packed", 1 * _GIB),
    ("space", "", "", "params", "planner rows", 200.0),
    ("space", "", "", "params", "indexes", 0.0),
    ("history", "e1", "sh3", "loss__batch_train_loss", "rows", 800.0),
    ("history", "e1", "sh3", "loss__batch_train_loss", "beyond 500", 300.0),
    ("history", "e1", "sh3", "loss__batch_train_loss", "beyond 500 (deleted)", 50.0),
    ("history", "e1", "sh3", "other (once per run)", "rows", 200.0),
    ("growth", "e1", "", "2026-11-02", "metric rows", 600.0),
    ("growth", "e1", "", "2026-11-09", "metric rows", 300.0),
    ("growth", "e1", "", "2026-11-16", "metric rows", 100.0),
    ("growth", "e1", "", "2026-11-16", "runs", 2.0),
]
_SPACE_META = {**_META, "db_bytes": 20 * _GIB}


def test_space_views_give_components_options_and_growth():
    violations: list[str] = []
    health = _snap(_HEALTHY + _SPACE)
    rows = dbh.summary(health, _SPACE_META, today=date(2026, 11, 18))
    verdicts = dict(zip(rows["check"].to_list(), rows["verdict"].to_list()))
    slack = (4 - 3) + (6 - 3) + (4 - 4)  # GiB: metrics heap, metric_pk, run index (already packed)

    with checked(violations, "stale_statistics_amber"):
        # planner 700 against 1,000 exact rows is a 30 % gap, above STALE_STATS
        if verdicts.get("Planner statistics") != dbh.AMBER:
            violations.append(f"stale_statistics_amber: got {verdicts.get('Planner statistics')!r}")

    with checked(violations, "slack_share_amber"):
        if (slack / 20 > dbh.SLACK_SHARE) != (verdicts.get("Reclaimable space") == dbh.AMBER):
            violations.append(f"slack_share_amber: {slack} of 20 GiB, got {verdicts.get('Reclaimable space')!r}")

    comps = dbh.space_components(health, _SPACE_META)
    with checked(violations, "components_add_to_the_database"):
        if abs(comps["GiB"].sum() - 20) > 0.05:
            violations.append(f"components_add_to_the_database: {comps['GiB'].sum()} GiB against 20")
    with checked(violations, "empty_space_is_the_metrics_slack"):
        empty = comps.filter(pl.col("kind") == "empty space")["GiB"].sum()
        if abs(empty - slack) > 0.01:
            violations.append(f"empty_space_is_the_metrics_slack: {empty} against {slack}")

    opts = dbh.reduction_options(health)
    per_row = (3 + 3 + 4) * _GIB / 1000  # packed metrics heap and indexes per exact row
    with checked(violations, "rebuild_frees_the_slack"):
        if abs(opts["GiB"][0] - slack) > 0.01:
            violations.append(f"rebuild_frees_the_slack: {opts['GiB'][0]} against {slack}")
    with checked(violations, "thinning_counts_active_runs_only"):
        if abs(opts["GiB"][1] - 300 * per_row / _GIB) > 0.01:
            violations.append(f"thinning_counts_active_runs_only: {opts['GiB'][1]}")
    with checked(violations, "purge_counts_deleted_rows"):
        if abs(opts["GiB"][2] - 100 * per_row / _GIB) > 0.01:
            violations.append(f"purge_counts_deleted_rows: {opts['GiB'][2]}")

    weekly = dbh.weekly_growth(health, _SPACE_META)
    with checked(violations, "snapshot_week_is_partial"):
        partial = weekly.filter(pl.col("partial"))["week"].to_list()
        if [str(w) for w in partial] != ["2026-11-16"]:
            violations.append(f"snapshot_week_is_partial: got {partial}")
    with checked(violations, "band_ignores_the_partial_week"):
        low, mid, high = dbh.growth_band(weekly)
        done = weekly.filter(~pl.col("partial"))["GiB"]
        if not (done.min() <= low <= mid <= high <= done.max()):
            violations.append(f"band_ignores_the_partial_week: {(low, mid, high)} against {done.to_list()}")

    with checked(violations, "next_step_follows_the_amber_checks"):
        step = dbh.next_step(health, _SPACE_META)
        if "ANALYZE" not in step or ("rebuild" in step) != (verdicts.get("Reclaimable space") == dbh.AMBER):
            violations.append(f"next_step_follows_the_amber_checks: {step!r} for {verdicts}")

    assert not violations, "\n".join(violations)
