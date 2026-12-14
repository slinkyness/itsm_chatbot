"""Validation probes staged for the findings notebook (src/evaluation/findings_probes.py)."""

import polars as pl
import pytest

from src.evaluation import findings_probes as fp
from src.schema.cohort import LR_SCHED_ON, LR_SCHED_PARAM
from src.schema.hpo_report import TrialFrames
from tests.conftest import checked

DEVICE = "NVIDIA GeForce GTX 1660 Ti"


def _frames(trials: list[dict], metric: str) -> TrialFrames:
    """trials: dicts with 'y', optional 'head' and 'device', the rest params (scheduler on)."""
    runs, metrics, params = [], [], []
    for i, t in enumerate(trials):
        rid = f"r{i}"
        runs.append({"run_id": rid, "stage": "sh3", "head": t.get("head", "all"), "device_name": t.get("device", DEVICE)})
        metrics.append({"run_id": rid, "metric": metric.format(head=t.get("head", "all")), "value": t["y"]})
        for k, v in {LR_SCHED_PARAM: LR_SCHED_ON, **t}.items():
            if k not in ("y", "head", "device"):
                params.append({"run_id": rid, "param": k, "value": str(v)})
    return TrialFrames(pl.DataFrame(runs), pl.DataFrame(metrics), pl.DataFrame(params))


def _fusion(mode: str, ys: list[float], layers: str) -> list[dict]:
    point = "post" if mode == "post" else "pre"
    cascade = "soft" if mode == "soft" else "independent"
    return [{"model__train_layers": layers, "model__cascade_weight": "1.0", "model__fusion_mode": mode,
             "model__fusion_point": point, "model__cascade_mode": cascade, "y": y} for y in ys]


def test_conditioning_probe_compares_each_strategy_with_independent_heads():
    violations: list[str] = []
    cells = {
        family: _fusion("independent", [0.47, 0.48, 0.49], layers)
        + _fusion("soft", [0.49, 0.50, 0.51], layers)
        + _fusion("post", [0.47, 0.48], layers)
        + [{**_fusion("independent", [0.60], layers)[0], "model__cascade_weight": "0.5"}]  # another cell
        for family, layers in fp.CONDITIONING_LAYERS.items()
    }
    probes, trials = fp.conditioning_frames(lambda family, *_: _frames(cells[family], "f1__global__all__m"))
    p, t = pl.concat(probes), pl.concat(trials)
    soft = p.filter((pl.col("family") == "mbert") & (pl.col("arm") == "H2 soft")).row(0, named=True)

    with checked(violations, "one_row_per_backbone_and_strategy"):
        got = sorted(zip(p["family"].to_list(), p["arm"].to_list()))
        expected = sorted((f, a) for f in fp.CONDITIONING_LAYERS for a in fp.CONDITIONING_ARMS)
        if got != expected:
            violations.append(f"one_row_per_backbone_and_strategy: got {got}")

    with checked(violations, "difference_is_strategy_minus_independent_mean"):
        if soft["diff"] != pytest.approx(0.50 - 0.48) or (soft["n"], soft["ref_n"]) != (3, 3):
            violations.append(f"difference_is_strategy_minus_independent_mean: got {soft}")

    with checked(violations, "other_child_weight_stays_out"):
        if t.filter(pl.col("y") == 0.60).height:
            violations.append("other_child_weight_stays_out: the cw 0.5 trial was matched")

    with checked(violations, "trials_carry_their_arm_and_device"):
        ref = t.filter((pl.col("family") == "byt5") & (pl.col("arm") == fp.REFERENCE_ARM))
        if ref.height != 3 or set(ref["device"].to_list()) != {DEVICE}:
            violations.append(f"trials_carry_their_arm_and_device: got {ref}")

    with checked(violations, "only_thesis_backbones_unmarked"):
        got = {r["family"]: r["in_thesis"] for r in p.iter_rows(named=True)}
        expected = {f: f in fp.CONDITIONING_IN_THESIS for f in fp.CONDITIONING_LAYERS}
        if got != expected:
            violations.append(f"only_thesis_backbones_unmarked: got {got}")

    assert not violations, "\n".join(violations)


def test_depth_probe_reads_each_target_against_the_kept_depth():
    violations: list[str] = []
    rows = []
    for head, (peak, depths) in fp.DEPTH_ARMS.items():
        base = {"head": head, "model__lr": peak, **fp.DEPTH_RECIPE}
        rows += [{**base, "model__train_layers": fp.DEPTH_KEPT, "y": y} for y in (0.50, 0.52, 0.54)]
        rows.append({**base, "model__train_layers": fp.DEPTH_KEPT, "model__dropout": "0.4", "y": 0.10})
        rows += [{**base, "model__train_layers": d, "y": y} for d in depths for y in (0.40, 0.42)]
    probes, trials = fp.depth_frames(lambda *_: _frames(rows, "f1__{head}__all__m"))
    p, t = pl.concat(probes), pl.concat(trials)

    with checked(violations, "one_row_per_target_and_depth"):
        got = sorted(zip(p["head"].to_list(), p["arm"].to_list()))
        expected = sorted((h, d) for h, (_, ds) in fp.DEPTH_ARMS.items() for d in ds)
        if got != expected:
            violations.append(f"one_row_per_target_and_depth: got {got}")

    with checked(violations, "other_dropout_stays_out_of_the_reference"):
        if t.filter(pl.col("y") == 0.10).height or set(p["ref_n"].to_list()) != {3}:
            violations.append(f"other_dropout_stays_out_of_the_reference: ref_n {p['ref_n'].to_list()}")

    with checked(violations, "difference_against_kept_mean"):
        if any(d != pytest.approx(0.41 - 0.52) for d in p["diff"].to_list()):
            violations.append(f"difference_against_kept_mean: got {p['diff'].to_list()}")

    with checked(violations, "kept_depth_is_labelled"):
        if set(p["reference_value"].to_list()) != {fp.DEPTH_KEPT}:
            violations.append(f"kept_depth_is_labelled: got {set(p['reference_value'].to_list())}")

    assert not violations, "\n".join(violations)
