"""src/evaluation/model_cost_bench.py: units and CHF only from passed prices, home/Colab pairing,
the report files, the MLflow run per row (layout, round trip, newest cell), the fixed sample and a
write that fails partway (the CLI is test_model_cost_bench_cli.py). MLflow is a throwaway sqlite
store (mlflow_scratch_client), never the tracking database."""

import json

from src.evaluation import model_cost_bench as ccb
from src.schema.mlflow_naming import COMPUTE_COST_EXPERIMENT
from src.tracking.mlflow_db import ensure_experiment
from tests.conftest import checked

# Arbitrary test inputs, not real prices: the module holds no price of its own.
CU_PER_HOUR = 5.0
PRICES = ccb.Prices(date="2026-11-01", chf_per_cu=0.1, chf_per_kwh=0.3)


def _row(label, billing, precision, seconds, family="mbert", batch_size=8, power=None,
         started="2026-10-30T10:00:00.000000Z", cu_per_hour=None):
    return {
        "kind": ccb.KIND_CELL, "family": family, "corpus": ccb.DEFAULT_CORPUS, "seq_len": ccb.DEFAULT_SEQ_LEN,
        "batch_size": batch_size, "train_layers": 3, "n_examples": ccb.DEFAULT_N_EXAMPLES, "precision": precision,
        "pass_seconds": list(seconds), "mean_power_w": power, "device_label": label, "billing": billing,
        "cell_started_at": started, "cu_per_hour": cu_per_hour,
    }


def _colab(seconds, **kw):
    return _row("colab_a100", ccb.BILLING_COLAB, "bf16", seconds, cu_per_hour=CU_PER_HOUR, **kw)


def _home(precision, seconds, **kw):
    return _row("home_1660ti", ccb.BILLING_ELECTRICITY, precision, seconds, **kw)


def _full_cell():
    """A cell row with every kind of field the measure path writes."""
    return {
        **_home("fp16", [40.0, 44.0, 42.0], power=120.0),
        "n_warmup": ccb.DEFAULT_N_WARMUP, "repeats": 3, "tf32": False, "on_colab": False,
        "warmup_seconds": 9.5, "pass_started_at": ["2026-10-30T10:01:00Z", "2026-10-30T10:02:00Z", "2026-10-30T10:03:00Z"],
        "pass_ended_at": ["2026-10-30T10:01:40Z", "2026-10-30T10:02:44Z", "2026-10-30T10:03:42Z"],
        "n_power_readings": 120, "peak_vram_mb": 3500.5, "trainable_params": 21_000_000, "n_heads": 3,
        "gpu_name": "GPU", "gpu_memory_mib": 6144.0, "colab_release_tag": None, "runtime_type": None,
        "cell_ended_at": "2026-10-30T10:05:00Z",
    }


class _FailingBatch:
    """A client whose log_batch raises, as a dropped tunnel does between create_run and the
    values; every other call reaches the scratch store."""

    def __init__(self, client):
        self._client = client

    def __getattr__(self, name):
        return getattr(self._client, name)

    def log_batch(self, *args, **kwargs):
        raise ConnectionError("tunnel dropped")


def test_units_and_chf_only_from_passed_prices():
    violations: list[str] = []
    colab = _colab([10.0, 12.0, 11.0], power=300.0)
    home = _home("fp16", [40.0, 44.0, 42.0], power=120.0)
    unit = ccb.WORK_UNIT_EXAMPLES / ccb.DEFAULT_N_EXAMPLES

    with checked(violations, "no_price_constants_in_module"):
        leftovers = [n for n in dir(ccb) if "EUR" in n.upper() or n.startswith("COLAB_CU")]
        if leftovers:
            violations.append(f"no_price_constants_in_module: found {leftovers}")
    with checked(violations, "seconds_per_unit_uses_median_pass"):
        if abs(ccb.seconds_per_unit(colab) - 11.0 * unit) > 1e-9:
            violations.append(f"seconds_per_unit_uses_median_pass: expected {11.0 * unit}, got {ccb.seconds_per_unit(colab)}")
    with checked(violations, "cu_per_unit_from_recorded_rate"):
        got = ccb.cu_per_unit(colab, ccb.Prices())
        expected = CU_PER_HOUR * 11.0 * unit / 3600
        if got is None or abs(got - expected) > 1e-12:
            violations.append(f"cu_per_unit_from_recorded_rate: expected {expected}, got {got}")
    with checked(violations, "cu_rate_override"):
        got = ccb.cu_per_unit(colab, ccb.Prices(date="d", cu_per_hour=2 * CU_PER_HOUR))
        expected = 2 * CU_PER_HOUR * 11.0 * unit / 3600
        if got is None or abs(got - expected) > 1e-12:
            violations.append(f"cu_rate_override: expected {expected}, got {got}")
    with checked(violations, "no_chf_without_prices"):
        got = (ccb.chf_per_unit(colab, ccb.Prices()), ccb.chf_per_unit(home, ccb.Prices()))
        if got != (None, None):
            violations.append(f"no_chf_without_prices: got {got}")
    with checked(violations, "colab_chf_is_units_times_price"):
        expected = CU_PER_HOUR * 11.0 * unit / 3600 * PRICES.chf_per_cu
        got = ccb.chf_per_unit(colab, PRICES)
        if got is None or abs(got - expected) > 1e-12:
            violations.append(f"colab_chf_is_units_times_price: expected {expected}, got {got}")
    with checked(violations, "home_chf_is_energy_times_price"):
        expected = 120.0 / 1000 * 42.0 * unit / 3600 * PRICES.chf_per_kwh
        got = ccb.chf_per_unit(home, PRICES)
        if got is None or abs(got - expected) > 1e-12:
            violations.append(f"home_chf_is_energy_times_price: expected {expected}, got {got}")
    with checked(violations, "home_without_power_is_missing"):
        unpowered = {**home, "mean_power_w": None}
        if ccb.chf_per_unit(unpowered, PRICES) is not None:
            violations.append(f"home_without_power_is_missing: got {ccb.chf_per_unit(unpowered, PRICES)}")

    if violations:
        raise AssertionError(
            f"Validation def chf_per_unit failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_ratio_pairs_only_identical_cells():
    violations: list[str] = []
    rows = [
        _colab([10.0]),
        _home("fp16", [40.0]),
        _home("fp32", [60.0]),
        # another batch size: not the same workload, never paired with the bs-8 Colab row
        _home("fp16", [5.0], batch_size=16),
        _colab([20.0], family="byt5", batch_size=16),
        {"kind": ccb.KIND_SESSION, "device_label": "colab_a100", "billing": ccb.BILLING_COLAB},
    ]
    pairs = ccb.ratio_rows(rows)
    mbert = sorted((p for p in pairs if p["family"] == "mbert"), key=lambda p: p["home_precision"])
    byt5 = [p for p in pairs if p["family"] == "byt5"]

    with checked(violations, "one_pair_per_home_precision"):
        if [p["home_precision"] for p in mbert] != ["fp16", "fp32"]:
            violations.append(f"one_pair_per_home_precision: got {[p['home_precision'] for p in mbert]}")
    with checked(violations, "time_ratio_home_over_colab"):
        if [p["time_ratio"] for p in mbert] != [4.0, 6.0]:
            violations.append(f"time_ratio_home_over_colab: expected [4.0, 6.0], got {[p['time_ratio'] for p in mbert]}")
    with checked(violations, "cu_per_home_hour"):
        expected = CU_PER_HOUR / 4.0
        if abs(mbert[0]["cu_per_home_hour"] - expected) > 1e-12:
            violations.append(f"cu_per_home_hour: expected {expected}, got {mbert[0]['cu_per_home_hour']}")
    with checked(violations, "chf_columns_empty_without_prices"):
        if any(p["colab_chf_per_unit"] is not None or p["home_chf_per_unit"] is not None for p in pairs):
            violations.append(f"chf_columns_empty_without_prices: got {pairs}")
    with checked(violations, "colab_only_family_kept_without_ratio"):
        if len(byt5) != 1 or byt5[0]["time_ratio"] is not None or byt5[0]["colab_cu_per_unit"] is None:
            violations.append(f"colab_only_family_kept_without_ratio: got {byt5}")

    if violations:
        raise AssertionError(
            f"Validation def ratio_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_newest_cell_and_every_session_from_the_reports(tmp_path):
    violations: list[str] = []
    old = _home("fp16", [99.0], started="2026-10-30T09:00:00.000000Z")
    new = _home("fp16", [40.0], started="2026-10-30T11:00:00.000000Z")
    other = _home("fp32", [60.0])
    session = {"kind": ccb.KIND_SESSION, "device_label": "home_1660ti", "billing": ccb.BILLING_ELECTRICITY}
    report = tmp_path / "bench_home_1660ti.jsonl"
    report.write_text("".join(json.dumps(r) + "\n" for r in (new, old, other, session)) + "\n", encoding="utf-8")
    read = ccb.report_rows(tmp_path)
    rows = ccb.newest_cells(row for _, row in read)
    cells = sorted((r for r in rows if r["kind"] == ccb.KIND_CELL), key=lambda r: r["precision"])

    with checked(violations, "report_rows_every_line_with_its_file"):
        if [(p, r) for p, r in read] != [(report, r) for r in (new, old, other, session)]:
            violations.append(f"report_rows_every_line_with_its_file: blank lines skipped, order kept, got {read}")
    with checked(violations, "newest_cell_wins"):
        if [r["pass_seconds"] for r in cells] != [[40.0], [60.0]]:
            violations.append(f"newest_cell_wins: expected newest fp16 and the fp32 row, got {cells}")
    with checked(violations, "session_kept"):
        if sum(r["kind"] == ccb.KIND_SESSION for r in rows) != 1:
            violations.append(f"session_kept: got {rows}")

    if violations:
        raise AssertionError(
            f"Validation def newest_cells failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_a_row_round_trips_through_its_mlflow_layout():
    violations: list[str] = []
    row = _full_cell()
    tags, params, metrics, series = ccb.row_to_mlflow(row)
    back = ccb.row_from_mlflow({**tags, "mlflow.runName": "x"}, params, metrics, series)

    with checked(violations, "round_trip_drops_only_none"):
        want = {k: v for k, v in row.items() if v is not None}
        if back != want:
            diff = {k: (want.get(k), back.get(k)) for k in set(want) | set(back) if want.get(k) != back.get(k)}
            violations.append(f"round_trip_drops_only_none: fields differ {diff}")
    with checked(violations, "layout_by_field_kind"):
        got = (params.get("batch_size"), "pass_seconds" in series, tags.get("tf32"), metrics.get("mean_power_w"),
               json.loads(tags["pass_started_at"]) == row["pass_started_at"])
        if got != ("8", True, "False", 120.0, True):
            violations.append(f"layout_by_field_kind: ints as params, passes as steps, flags and lists as tags, got {got}")
    with checked(violations, "row_id_identifies_the_row"):
        if tags[ccb.BENCH_ROW_ID_TAG] != ccb.row_id(row) or ccb.row_id(row) == ccb.row_id({**row, "repeats": 4}):
            violations.append("row_id_identifies_the_row: the tag is the row's hash and any field changes it")

    if violations:
        raise AssertionError(
            f"Validation def row_to_mlflow failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_rows_logged_to_mlflow_read_back_newest_cell_first(mlflow_scratch_client):
    violations: list[str] = []
    client = mlflow_scratch_client
    exp_id = ensure_experiment(client, COMPUTE_COST_EXPERIMENT)
    old ={**_full_cell(), "pass_seconds": [99.0, 98.0, 97.0], "cell_started_at": "2026-10-30T09:00:00.000000Z"}
    new = _full_cell()
    session = {"kind": ccb.KIND_SESSION, "device_label": "home_1660ti", "billing": ccb.BILLING_ELECTRICITY,
               "session_started_at": "2026-10-30T08:59:00Z", "session_ended_at": "2026-10-30T10:06:00Z",
               "wall_seconds": 4020.0, "n_cells": 2, "n_failed": 0}
    run_ids = [ccb.log_row(client, exp_id, r) for r in (old, new, session)]
    rows = ccb.read_rows_mlflow(client)

    with checked(violations, "runs_finished_and_named"):
        got = [(client.get_run(r).info.status, client.get_run(r).info.run_name) for r in run_ids]
        if got[0] != ("FINISHED", "cell__home_1660ti__mbert__fp16") or got[2][1] != "session__home_1660ti":
            violations.append(f"runs_finished_and_named: got {got}")
    with checked(violations, "newest_cell_and_session"):
        cells = [r for r in rows if r["kind"] == ccb.KIND_CELL]
        if [c["pass_seconds"] for c in cells] != [[40.0, 44.0, 42.0]] or sum(r["kind"] == ccb.KIND_SESSION for r in rows) != 1:
            violations.append(f"newest_cell_and_session: got {rows}")
    with checked(violations, "passes_in_step_order"):
        cell = next(r for r in rows if r["kind"] == ccb.KIND_CELL)
        if cell != {k: v for k, v in new.items() if v is not None}:
            violations.append(f"passes_in_step_order: the read row must equal the logged one, got {cell}")
    with checked(violations, "logged_row_ids"):
        if ccb.logged_row_ids(client, exp_id) != {ccb.row_id(r) for r in (old, new, session)}:
            violations.append("logged_row_ids: every logged row's id, and only those")

    if violations:
        raise AssertionError(
            f"Validation def read_rows_mlflow failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_a_write_that_fails_partway_is_never_read_back(mlflow_scratch_client):
    violations: list[str] = []
    client = mlflow_scratch_client
    exp_id = ensure_experiment(client, COMPUTE_COST_EXPERIMENT)
    complete, half = _full_cell(), {**_full_cell(), "precision": "fp32"}
    ccb.log_row(client, exp_id, complete)

    with checked(violations, "failure_is_raised"):
        try:
            ccb.log_row(_FailingBatch(client), exp_id, half)
        except ConnectionError:
            pass
        else:
            violations.append("failure_is_raised: log_row must raise when the values cannot be written")
    runs = client.search_runs([exp_id])
    with checked(violations, "half_written_run_marked_failed_without_row_id"):
        failed = [r for r in runs if r.info.status != "FINISHED"]
        got = [(r.info.status, r.data.tags.get(ccb.BENCH_ROW_ID_TAG)) for r in failed]
        if got != [("FAILED", None)]:
            violations.append(f"half_written_run_marked_failed_without_row_id: expected [('FAILED', None)], got {got}")
    with checked(violations, "row_counts_as_not_logged"):
        got = ccb.logged_row_ids(client, exp_id)
        if got != {ccb.row_id(complete)}:
            violations.append(f"row_counts_as_not_logged: only the complete row's id, got {got}")
    with checked(violations, "never_read_back"):
        got = [r["precision"] for r in ccb.read_rows_mlflow(client)]
        if got != ["fp16"]:
            violations.append(f"never_read_back: only the complete fp16 row is read, got {got}")
    with checked(violations, "running_run_with_a_row_id_is_skipped"):
        # A run that got its values but not its FINISHED status (set_terminated lost) is skipped too.
        stuck = client.create_run(exp_id, tags={ccb.BENCH_ROW_ID_TAG: ccb.row_id(half)})
        got = (ccb.logged_row_ids(client, exp_id), [r["precision"] for r in ccb.read_rows_mlflow(client)])
        if got != ({ccb.row_id(complete)}, ["fp16"]):
            violations.append(f"running_run_with_a_row_id_is_skipped: run {stuck.info.run_id}, got {got}")

    if violations:
        raise AssertionError(
            f"Validation def log_row failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_sample_is_fixed_and_disjoint():
    violations: list[str] = []
    warm, timed = ccb.sample_indices(10_000, ccb.DEFAULT_N_WARMUP, ccb.DEFAULT_N_EXAMPLES)

    with checked(violations, "sizes"):
        if (len(warm), len(timed)) != (ccb.DEFAULT_N_WARMUP, ccb.DEFAULT_N_EXAMPLES):
            violations.append(f"sizes: got {(len(warm), len(timed))}")
    with checked(violations, "disjoint"):
        if set(warm) & set(timed):
            violations.append(f"disjoint: {len(set(warm) & set(timed))} indices in both")
    with checked(violations, "deterministic"):
        if ccb.sample_indices(10_000, ccb.DEFAULT_N_WARMUP, ccb.DEFAULT_N_EXAMPLES) != (warm, timed):
            violations.append("deterministic: a second draw differs")
    with checked(violations, "oversized_sample_raises"):
        try:
            ccb.sample_indices(100, ccb.DEFAULT_N_WARMUP, ccb.DEFAULT_N_EXAMPLES)
        except ValueError:
            pass
        else:
            violations.append("oversized_sample_raises: no ValueError for a sample larger than the split")

    if violations:
        raise AssertionError(
            f"Validation def sample_indices failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
