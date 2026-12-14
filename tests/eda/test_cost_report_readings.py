"""eda/_cost_report_readings.py: the section readings of eda/cost_report.py name what the
displayed rows hold and stay silent, without raising, when there are none."""

from __future__ import annotations

import _cost_report_readings as readings
import polars as pl
from src.evaluation.model_peak_vram import NO_VRAM, OK
from tests.conftest import checked


def _model(family: str, **fields) -> dict:
    return {"corpus": "c", "arch": "shared", "family": family, **fields}


def test_training_cost_reading():
    violations: list[str] = []
    table = pl.DataFrame({"model_family": ["a", "b", "a"], "gpu_hours": [3.0, 2.0, 1.0], "n_trials": [5, 6, 7]})
    hours = table.group_by("model_family").agg(pl.col("gpu_hours").sum()).sort("gpu_hours", descending=True)

    with checked(violations, "total_and_leading_family"):
        out = readings.training_cost_reading(table)
        top_hours, total = hours["gpu_hours"][0], hours["gpu_hours"].sum()
        expected = (f"{total:,.1f} hours", f"{table['n_trials'].sum()} trials", f"`{hours['model_family'][0]}`",
                    f"{top_hours / total:.1%}", f"{top_hours / hours['gpu_hours'][1]:.1f} times")
        if not all(part in out for part in expected):
            violations.append(f"total_and_leading_family: totals and the leading family, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [readings.training_cost_reading(pl.DataFrame()), readings.training_cost_reading(table.head(0))]
        if any(outs):
            violations.append(f"nothing_to_describe: no rows gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def training_cost_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_peak_vram_reading():
    violations: list[str] = []
    table = pl.DataFrame({
        "model_family": ["a", "b", "c"],
        "arch": ["shared"] * 3,
        "corpus": ["c"] * 3,
        "status": [OK, OK, NO_VRAM],
        "peak_vram_mb": [2000.0, 500.0, None],
        "batch_size": ["32:4", "16:2", None],
        "device": ["GPU-X:4", "GPU-Y:2", None],
    })

    with checked(violations, "extremes_with_batch_size_and_device"):
        out = readings.peak_vram_reading(table)
        expected = [f"{v:,.0f} MB" for v in table["peak_vram_mb"].drop_nulls()]
        expected += [f"batch size {v.split(':')[0]}" for v in table["batch_size"].drop_nulls()]
        expected += [f"device {v.split(':')[0]}" for v in table["device"].drop_nulls()]
        if not all(part in out for part in expected):
            violations.append(f"extremes_with_batch_size_and_device: each peak is cited with both, got {out!r}")

    with checked(violations, "rows_without_figure_counted"):
        out = readings.peak_vram_reading(table)
        if f"1 of the {table.height} rows carry no figure ({NO_VRAM} 1)" not in out:
            violations.append(f"rows_without_figure_counted: the gap and its status, got {out!r}")

    with checked(violations, "nothing_measured"):
        out = readings.peak_vram_reading(table.filter(pl.col("status") != OK))
        if not out.startswith("None of"):
            violations.append(f"nothing_measured: must say no peak was measured, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        out = readings.peak_vram_reading(pl.DataFrame())
        if out:
            violations.append(f"nothing_to_describe: no rows gives no reading, got {out!r}")

    if violations:
        raise AssertionError(
            f"Validation def peak_vram_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_footprint_and_latency_readings():
    violations: list[str] = []
    files = [_model("big", artefact_bytes=8 * 2**20), _model("small", artefact_bytes=2 * 2**20, head="type")]
    timed = [_model("slow", device="cpu", p50_ms_bs1=40.0), _model("fast", device="cpu", p50_ms_bs1=4.0),
             _model("broken", device="cpu", error="boom")]

    with checked(violations, "largest_and_smallest_file"):
        out = readings.footprint_reading(files)
        expected = [f"{r['artefact_bytes'] / 2**20:,.2f} MB" for r in files]
        expected.append(f"head {files[1]['head']}")
        if not all(part in out for part in expected) or out.index("`big`") > out.index("`small`"):
            violations.append(f"largest_and_smallest_file: largest first, head named, got {out!r}")

    with checked(violations, "fastest_and_slowest_model"):
        out = readings.latency_reading(timed)
        if not (out.index("`fast`") < out.index("`slow`") and "`broken`" not in out):
            violations.append(f"fastest_and_slowest_model: untimed rows left out, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [readings.footprint_reading([]), readings.latency_reading([]), readings.latency_reading(timed[-1:])]
        if any(outs):
            violations.append(f"nothing_to_describe: no measurements gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def footprint_reading/latency_reading failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_summary_reading():
    violations: list[str] = []
    table = pl.DataFrame({"x": [1.0, 2.0, None], "y": [None, 2.0, None]})
    measures = list(table.columns)

    with checked(violations, "complete_rows_and_most_missing"):
        out = readings.summary_reading(table, measures)
        expected = (f"{table.drop_nulls().height} of the {table.height} rows",
                    f"`y`, absent from {table['y'].null_count()} rows")
        if not all(part in out for part in expected):
            violations.append(f"complete_rows_and_most_missing: counts from the table, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        out = readings.summary_reading(table.head(0), measures)
        if out:
            violations.append(f"nothing_to_describe: no rows gives no reading, got {out!r}")

    if violations:
        raise AssertionError(
            f"Validation def summary_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
