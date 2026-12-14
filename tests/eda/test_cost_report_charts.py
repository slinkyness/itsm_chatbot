"""eda/_cost_report_charts.py: every chart of eda/cost_report.py builds (and compiles, where
vl_convert is installed) from the rows its section displays, in the family colours and labels,
and draws nothing when there are no rows."""

from __future__ import annotations

import importlib.util
import json

import _cost_report_charts as charts
import polars as pl
from src.schema.display_names import FAMILY_COLOURS, FAMILY_LABELS
from src.schema.staged_columns import gpu_label
from tests.conftest import checked

HAS_VEGA_COMPILER = importlib.util.find_spec("vl_convert") is not None


def _model(family: str, arch: str = "shared", corpus: str = "multi_lang", **fields) -> dict:
    return {"corpus": corpus, "arch": arch, "family": family, **fields}


def _inputs() -> dict:
    cost = pl.DataFrame({"model_family": ["xlmr", "xlmr-ensemble", "mbert"], "arch": ["shared", "independent", "shared"],
                         "stage": ["sh1", "uh2", "sh2"], "corpus": ["multi_lang", "multi_lang", "linux_bugs"],
                         "source_name": ["local"] * 3, "gpu_hours": [3.0, 0.5, 2.0], "n_trials": [4, 5, 6]})
    vram = pl.DataFrame({"model_family": ["xlmr", "byt5"], "arch": ["shared", "independent"], "corpus": ["multi_lang"] * 2,
                         "status": ["OK", "NO_VRAM"], "peak_vram_mb": [2000.0, None], "batch_size": ["16:3", None],
                         "device": ["NVIDIA GeForce GTX 1660 Ti:3", None]})
    files = [_model("tfidf", "tfidf", head="type", artefact_bytes=3 * 2**20), _model("xlmr", artefact_bytes=900 * 2**20)]
    timed = [_model("xlmr", device="cpu", p50_ms_bs1=250.0), _model("xlmr", device="cuda", p50_ms_bs1=20.0),
             _model("tfidf", "tfidf", head="type", device="cpu", p50_ms_bs1=2.0), _model("mbert", device="cpu", error="boom")]
    return {"cost": cost, "vram": vram, "files": files, "timed": timed}


def test_charts_build_in_family_colours_and_labels():
    violations: list[str] = []
    data = _inputs()
    built = {
        "training_cost": charts.training_cost_chart(data["cost"], dark=False),
        "peak_vram": charts.peak_vram_chart(data["vram"], dark=True),
        "footprint": charts.footprint_chart(data["files"], dark=False),
        "latency": charts.latency_chart(data["timed"], dark=True),
    }
    for name, chart in built.items():
        with checked(violations, f"{name}_builds"):
            if chart is None:
                violations.append(f"{name}_builds: no chart")
                continue
            spec = json.dumps(chart.to_dict(), ensure_ascii=False)
            if HAS_VEGA_COMPILER:
                # Vega-Lite's own compiler: a spec Altair accepts can still fail in the browser.
                import vl_convert  # pylint: disable=import-outside-toplevel

                vl_convert.vegalite_to_vega(spec)
    with checked(violations, "combiner_under_its_family"):
        spec = json.dumps(built["training_cost"].to_dict(), ensure_ascii=False)
        if "xlmr-ensemble" in spec or f"uh2 · {FAMILY_LABELS['xlmr']}" not in spec:
            violations.append("combiner_under_its_family: the combiner phase must read as its family's label")
        if FAMILY_COLOURS["xlmr"] not in spec or FAMILY_COLOURS["mbert"] not in spec:
            violations.append("combiner_under_its_family: bars must be in the family colours")
    with checked(violations, "vram_cites_batch_and_device_or_the_gap"):
        spec = json.dumps(built["peak_vram"].to_dict(), ensure_ascii=False)
        ok, gap = data["vram"].row(0, named=True), data["vram"].row(1, named=True)
        expected = [f"batch {ok['batch_size'].split(':')[0]}", gpu_label(ok["device"].rsplit(":", 1)[0]),
                    f"no figure ({gap['status']})"]
        if not all(part in spec for part in expected):
            violations.append("vram_cites_batch_and_device_or_the_gap: batch size, device and the status of the gap")
    with checked(violations, "untimed_rows_left_out"):
        spec = json.dumps(built["latency"].to_dict(), ensure_ascii=False)
        if FAMILY_LABELS["mbert"] in spec:
            violations.append("untimed_rows_left_out: a row without a p50 got a bar")
    with checked(violations, "nothing_to_draw"):
        empty = [charts.training_cost_chart(pl.DataFrame()), charts.peak_vram_chart(pl.DataFrame()),
                 charts.footprint_chart([]), charts.latency_chart(data["timed"][-1:])]
        if any(c is not None for c in empty):
            violations.append("nothing_to_draw: no rows must give no chart")

    if violations:
        raise AssertionError(
            f"Validation def charts_build_in_family_colours_and_labels failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
