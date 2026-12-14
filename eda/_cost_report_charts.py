"""eda/cost_report.py's charts, drawn with the bars from zero of _chart_forms.py: the logged
training hours per phase and family, the peak VRAM of each family's carried recipe, the size of
each model file and the offline latency, each value printed at its bar's end and each bar in its
model family's colour (src/schema/display_names.py). Each function takes the rows its section
displays and returns one themed chart, or None when there is nothing to draw.

A same-directory sibling of cost_report.py (`_filename.py`), bundled by marimo's WASM export as
its own wheel.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair, polars; first-party eda/_chart_forms.py, eda/_chart_helpers.py,
eda/_cost_report_readings.py, src/schema/{display_names,mlflow_naming,staged_columns}.py.
"""

from __future__ import annotations

import altair as alt
import polars as pl
import _chart_forms as cf
from _cost_report_readings import counted_values, device_names

from src.schema.display_names import (
    ARCH_STAGE, CORPUS_NAMES, FAMILY_COLOURS, FAMILY_LABELS, FAMILY_ORDER, HEAD_NAMES, STAGE_LABELS,
)
from src.schema.mlflow_naming import STAGES

# The specialists' combiner phases (uh2, uh3) log model_family "<family>-ensemble".
_ENSEMBLE_SUFFIX = "-ensemble"
ARCH_ORDER = ("tfidf", "shared", "independent")
DEVICE_NAMES = {"cpu": "CPU", "cuda": "GPU"}
# src/evaluation/model_peak_vram.py's status of a recipe with a measured peak (that module reads the
# database, so it is not imported here).
_MEASURED = "OK"


def family_label(family: str) -> str:
    """'xlmr' and 'xlmr-ensemble' -> 'XLM-R'; an unknown family keeps its name."""
    base = family.removesuffix(_ENSEMBLE_SUFFIX)
    return FAMILY_LABELS.get(base, base)


def family_colour(family: str) -> str:
    return FAMILY_COLOURS.get(family.removesuffix(_ENSEMBLE_SUFFIX), cf.DIM)


def design_label(family: str, arch: str, head: str | None = None) -> str:
    """'XLM-R · shared encoder', 'TF-IDF · pipeline · Type'."""
    label = f"{family_label(family)} · {STAGE_LABELS.get(ARCH_STAGE.get(arch, ''), arch)}"
    return f"{label} · {HEAD_NAMES.get(head, head)}" if head else label


def _rank(family: str, arch: str, head: str | None = None) -> tuple:
    base = family.removesuffix(_ENSEMBLE_SUFFIX)
    return (FAMILY_ORDER.index(base) if base in FAMILY_ORDER else len(FAMILY_ORDER), base,
            ARCH_ORDER.index(arch) if arch in ARCH_ORDER else len(ARCH_ORDER), head or "")


def _corpora(values) -> list[str]:
    """The corpora in `values`, the named ones first in CORPUS_NAMES order."""
    present = set(values)
    return [c for c in CORPUS_NAMES if c in present] + sorted(present - set(CORPUS_NAMES))


def _panels(bars: list[dict], keys: list[tuple], *, title, x_title: str, tooltip: list, dark: bool,
            width: int = 300, step: int = 24, reach: float = 1.25) -> list:
    """One `cf.bar_panel` per key of `keys` over `bars` ({key, row, rank, value, colour, text}),
    the rows in rank order and every panel on one scale from zero, `reach` times the largest
    value wide so the printed values fit."""
    domain = (0.0, max([1e-9, *(b["value"] for b in bars)]) * reach)
    panels = []
    for key in keys:
        here = sorted((b for b in bars if b["key"] == key), key=lambda b: b["rank"])
        if not here:
            continue
        frame = pl.DataFrame([{c: b[c] for c in ("row", "value", "colour", "text")} for b in here],
                             schema={"row": pl.Utf8, "value": pl.Float64, "colour": pl.Utf8, "text": pl.Utf8})
        panels.append(cf.bar_panel(frame, order=frame["row"].to_list(), x_title=x_title, dark=dark, domain=domain,
                                   title=title(key), width=width, step=step, tooltip=tooltip, axis_format=",.0f"))
    return panels


def training_cost_chart(cost_table: pl.DataFrame, dark: bool = False):
    """Logged trial hours per phase and family (summed over machines), one panel per corpus on
    one scale."""
    if cost_table.is_empty():
        return None
    agg = cost_table.group_by("corpus", "stage", "model_family").agg(pl.col("gpu_hours").sum(), pl.col("n_trials").sum())
    stage_rank = {s: i for i, s in enumerate(STAGES)}
    bars = [{"key": r["corpus"], "row": f"{r['stage']} · {family_label(r['model_family'])}",
             "rank": (stage_rank.get(r["stage"], len(STAGES)), r["stage"], *_rank(r["model_family"], "")),
             "value": r["gpu_hours"], "colour": family_colour(r["model_family"]), "text": f"{r['gpu_hours']:,.1f}"}
            for r in agg.iter_rows(named=True)]
    tips = [alt.Tooltip("row:N", title="Phase · family"), alt.Tooltip("value:Q", title="GPU-hours", format=",.1f")]
    panels = _panels(bars, _corpora(agg["corpus"]), title=lambda c: CORPUS_NAMES.get(c, c),
                     x_title="GPU-hours (sum of trial wall-clock time)", tooltip=tips, dark=dark, step=22)
    return cf.grid(panels, dark, columns=2, spacing=40)


def peak_vram_chart(vram_table: pl.DataFrame, dark: bool = False):
    """Peak allocated VRAM of each family's carried recipe, one panel per corpus on one scale,
    printed with the batch size and device it ran on; a recipe row without a measured peak
    (a status other than OK) has no bar and names its status."""
    if vram_table.is_empty():
        return None
    bars = []
    for r in vram_table.iter_rows(named=True):
        measured = r["status"] == _MEASURED and r["peak_vram_mb"] is not None
        bars.append({
            "key": r["corpus"], "row": design_label(r["model_family"], r["arch"]),
            "rank": _rank(r["model_family"], r["arch"]), "value": r["peak_vram_mb"] if measured else 0.0,
            "colour": family_colour(r["model_family"]),
            "text": (f"{r['peak_vram_mb']:,.0f} MB · batch {counted_values(r.get('batch_size'))} · "
                     f"{device_names(r.get('device'))}") if measured else f"no figure ({r['status']})",
        })
    tips = [alt.Tooltip("row:N", title="Recipe"), alt.Tooltip("value:Q", title="Peak VRAM (MB)", format=",.0f")]
    panels = _panels(bars, _corpora(vram_table["corpus"]), title=lambda c: CORPUS_NAMES.get(c, c),
                     x_title="Peak allocated VRAM of the carried recipe (MB)", tooltip=tips, dark=dark, reach=1.1)
    return cf.grid(panels, dark, columns=1, spacing=30)


def footprint_chart(footprint_rows: list[dict], dark: bool = False):
    """Size of each model file on disk, one panel per corpus on one scale. A specialists row
    whose file is the combiner's checkpoint (an "_ensemble" directory) says so: the specialists'
    own checkpoints are not in it."""
    sized = [r for r in footprint_rows if r.get("artefact_bytes") is not None]
    if not sized:
        return None

    def _label(r: dict) -> str:
        combiner = r["arch"] == "independent" and "_ensemble" in str(r.get("path") or "")
        return design_label(r["family"], r["arch"], r.get("head")) + (" (combiner file)" if combiner else "")

    bars = [{"key": r["corpus"], "row": _label(r),
             "rank": _rank(r["family"], r["arch"], r.get("head")), "value": r["artefact_bytes"] / 2**20,
             "colour": family_colour(r["family"]), "text": f"{r['artefact_bytes'] / 2**20:,.2f} MB"} for r in sized]
    tips = [alt.Tooltip("row:N", title="Model file"), alt.Tooltip("value:Q", title="Size (MB)", format=",.2f")]
    panels = _panels(bars, _corpora(r["corpus"] for r in sized), title=lambda c: CORPUS_NAMES.get(c, c),
                     x_title="Model file size on disk (MB)", tooltip=tips, dark=dark, reach=1.35)
    return cf.grid(panels, dark, columns=2, spacing=40)


def latency_chart(latency_rows: list[dict], dark: bool = False):
    """Median (p50) latency at batch size 1 of each timed model, one panel per device and corpus;
    the panels of one device share a scale."""
    timed = [r for r in latency_rows if r.get("p50_ms_bs1") is not None and r.get("device")]
    if not timed:
        return None
    tips = [alt.Tooltip("row:N", title="Model"), alt.Tooltip("value:Q", title="p50 latency (ms)", format=",.2f")]
    panels = []
    for device in sorted({r["device"] for r in timed}, key=lambda d: (d not in DEVICE_NAMES, d)):
        here = [r for r in timed if r["device"] == device]
        bars = [{"key": r["corpus"], "row": design_label(r["family"], r["arch"], r.get("head")),
                 "rank": _rank(r["family"], r["arch"], r.get("head")), "value": r["p50_ms_bs1"],
                 "colour": family_colour(r["family"]), "text": f"{r['p50_ms_bs1']:,.2f} ms"} for r in here]
        name = DEVICE_NAMES.get(device, device)
        panels += _panels(bars, _corpora(r["corpus"] for r in here), title=lambda c, n=name: f"{CORPUS_NAMES.get(c, c)} · {n}",
                          x_title=f"p50 latency at batch size 1 on the {name} (ms)", tooltip=tips, dark=dark, reach=1.35)
    return cf.grid(panels, dark, columns=2, spacing=40)
