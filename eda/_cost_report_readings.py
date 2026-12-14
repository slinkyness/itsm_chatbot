"""eda/cost_report.py's section readings: one or two sentences on what a section shows,
computed from the rows that section displays; "" when they hold nothing to describe.

A same-directory sibling of cost_report.py (`_filename.py`), bundled by marimo's WASM export as
its own wheel. Pure functions, rows in and string out.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party polars; first-party src/schema/staged_columns.py.
"""

from __future__ import annotations

from collections import Counter

import polars as pl

from src.schema.staged_columns import gpu_label


def _name(row: dict) -> str:
    head = f", head {row['head']}" if row.get("head") else ""
    return f"`{row['family']}` ({row['arch']}, {row['corpus']}{head})"


def counted_values(values: str | None) -> str:
    """The values of a peak_vram value-count string ("32:5, 16:1") without their counts."""
    if not values:
        return "not logged"
    return " / ".join(part.rsplit(":", 1)[0] for part in values.split(", "))


def device_names(values: str | None) -> str:
    """`counted_values` over device names, each shortened the way every staged table names a GPU."""
    if not values:
        return "not logged"
    return " / ".join(dict.fromkeys(gpu_label(name) for name in counted_values(values).split(" / ")))


def training_cost_reading(table: pl.DataFrame) -> str:
    """Total logged trial hours and the model family with the largest share of them."""
    if table.is_empty() or not {"model_family", "gpu_hours", "n_trials"} <= set(table.columns):
        return ""
    families = (table.group_by("model_family").agg(pl.col("gpu_hours").sum())
                .sort(["gpu_hours", "model_family"], descending=[True, False]))
    total = float(families["gpu_hours"].sum())
    if not total:
        return ""
    top, hours = families["model_family"][0], float(families["gpu_hours"][0])
    first = f"The rows total {total:,.1f} hours of logged trial time over {int(table['n_trials'].sum()):,} trials."
    if families.height == 1:
        return f"{first} All of it belongs to `{top}`."
    second, second_hours = families["model_family"][1], float(families["gpu_hours"][1])
    times = f", {hours / second_hours:.1f} times that of `{second}`" if second_hours else ""
    return f"{first} `{top}` accounts for the most, {hours:,.1f} hours ({hours / total:.1%}){times}."


def peak_vram_reading(table: pl.DataFrame) -> str:
    """The highest and lowest measured recipe peak, each with its batch size and device, and how
    many recipe rows carry no figure."""
    needed = {"model_family", "arch", "corpus", "status", "peak_vram_mb"}
    if table.is_empty() or not needed <= set(table.columns):
        return ""
    rows = [{**r, "family": r["model_family"]} for r in table.iter_rows(named=True)]
    measured = sorted((r for r in rows if r["status"] == "OK" and r["peak_vram_mb"] is not None),
                      key=lambda r: r["peak_vram_mb"], reverse=True)
    others = Counter(r["status"] for r in rows if r not in measured)
    gaps = ", ".join(f"{status} {n}" for status, n in sorted(others.items()))
    if not measured:
        return f"None of the {len(rows)} recipe rows has a measured peak ({gaps})."

    def _cell(row: dict) -> str:
        return (f"{_name(row)} at {row['peak_vram_mb']:,.0f} MB (batch size {counted_values(row.get('batch_size'))}, "
                f"device {device_names(row.get('device'))})")

    if len(measured) == 1:
        first = f"The one measured recipe peak is {_cell(measured[0])}."
    else:
        first = (f"Of the {len(measured)} measured recipe peaks, the highest is {_cell(measured[0])} and the "
                 f"lowest {_cell(measured[-1])}.")
    if not others:
        return first
    return f"{first} {sum(others.values())} of the {len(rows)} rows carry no figure ({gaps})."


def footprint_reading(rows: list[dict]) -> str:
    """The largest and smallest model file of the footprint table."""
    sized = sorted((r for r in rows if r.get("artefact_bytes") is not None),
                   key=lambda r: r["artefact_bytes"], reverse=True)
    if not sized:
        return ""

    def _cell(row: dict) -> str:
        return f"{_name(row)} at {row['artefact_bytes'] / 2**20:,.2f} MB"

    if len(sized) == 1:
        return f"The one model file measured is {_cell(sized[0])}."
    large, small = sized[0], sized[-1]
    times = (f", a factor of {large['artefact_bytes'] / small['artefact_bytes']:,.1f} apart"
             if small["artefact_bytes"] else "")
    return f"Of {len(sized)} model files, the largest is {_cell(large)} and the smallest {_cell(small)}{times}."


def latency_reading(rows: list[dict]) -> str:
    """Per device, the lowest and highest median (p50) latency at batch size 1."""
    sentences = []
    for device in sorted({r["device"] for r in rows if r.get("device")}):
        timed = sorted((r for r in rows if r.get("device") == device and r.get("p50_ms_bs1") is not None),
                       key=lambda r: r["p50_ms_bs1"])
        if not timed:
            continue
        low, high = timed[0], timed[-1]
        if len(timed) == 1:
            sentences.append(f"On {device}, the one model timed, {_name(low)}, has a p50 latency of "
                             f"{low['p50_ms_bs1']:,.2f} ms at batch size 1.")
        else:
            sentences.append(f"On {device}, p50 latency at batch size 1 is lowest for {_name(low)} at "
                             f"{low['p50_ms_bs1']:,.2f} ms and highest for {_name(high)} at "
                             f"{high['p50_ms_bs1']:,.2f} ms.")
    return " ".join(sentences)


def summary_reading(table: pl.DataFrame, measures: list[str]) -> str:
    """How many summary rows carry every measure in `measures`, and which one is missing most."""
    columns = [c for c in measures if c in table.columns]
    if table.is_empty() or not columns:
        return ""
    complete = table.drop_nulls(columns).height
    first = f"{complete} of the {table.height} rows carry all {len(columns)} measures."
    missing = {c: table[c].null_count() for c in columns}
    most = max(missing.values())
    if not most:
        return first
    names = " and ".join(f"`{c}`" for c, n in missing.items() if n == most)
    return f"{first} The most often missing: {names}, absent from {most} rows."
