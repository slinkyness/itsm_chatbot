"""model_cost_bench_cli.py: the command line of the compute-cost benchmark (model_cost_bench.py).

  measure  time the cells on this machine; log one MLflow run per cell, plus one session
           run, and append the same rows to <out>/bench_<device-label>.jsonl as the human
           report. Needs the GPU to itself.
  note     log a fact read off the provider's UI after the run (the Colab compute-unit
           balance at the end of the session).
  ratio    read every row from MLflow, pair the home rows with the Colab rows of the same
           cell, and print the time ratio, the compute units per unit of work and, only
           when prices are passed, the CHF figures (ratio_markdown, session_summary).

  python -m src.evaluation.model_cost_bench_cli measure --device-label home_1660ti --precision fp16 fp32
  python -m src.evaluation.model_cost_bench_cli measure --device-label colab_a100 --family mbert xlmr byt5 --cu-per-hour <from UI>
  python -m src.evaluation.model_cost_bench_cli ratio
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.evaluation.model_cost_bench import (
    BILLING_COLAB,
    BILLING_ELECTRICITY,
    DEFAULT_CORPUS,
    DEFAULT_N_EXAMPLES,
    DEFAULT_N_WARMUP,
    DEFAULT_REPEATS,
    DEFAULT_SEQ_LEN,
    KIND_NOTE,
    KIND_SESSION,
    RECIPE_CELLS,
    WORK_UNIT_EXAMPLES,
    Cell,
    Prices,
    log_row,
    measure_cell,
    nvidia_smi_info,
    ratio_rows,
    read_rows_mlflow,
    resolve_precision,
    seconds_per_unit,
    utc_now,
)
from src.schema.display_names import MISSING
from src.schema.mlflow_naming import COMPUTE_COST_EXPERIMENT
from src.tracking.latency_bench import environment_info
from src.tracking.mlflow_db import ensure_experiment, get_mlflow_client
from utils.paths import DOCS_DIR

log = logging.getLogger(__name__)

DEFAULT_OUT_DIR = DOCS_DIR / "results" / "compute_cost"


def session_summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per device label: session wall time, and for Colab the compute units used by the
    balance read off the UI (start from the session row, end from a note) beside the rate
    times the wall time."""
    out = []
    for label in sorted({r["device_label"] for r in rows}):
        sessions = [r for r in rows if r["device_label"] == label and r.get("kind") == KIND_SESSION]
        notes = [r for r in rows if r["device_label"] == label and r.get("kind") == KIND_NOTE]
        if not sessions:
            continue
        s = max(sessions, key=lambda r: r["session_started_at"])
        end = next((n["cu_balance_end"] for n in sorted(notes, key=lambda n: n["noted_at"], reverse=True)
                    if n.get("cu_balance_end") is not None and n["noted_at"] >= s["session_ended_at"]), None)
        start = s.get("cu_balance_start")
        rate = s.get("cu_per_hour")
        out.append({
            "device_label": label,
            "session_started_at": s["session_started_at"],
            "session_ended_at": s["session_ended_at"],
            "wall_seconds": s["wall_seconds"],
            "cu_per_hour": rate,
            "cu_by_rate": None if rate is None else rate * s["wall_seconds"] / 3600,
            "cu_balance_start": start,
            "cu_balance_end": end,
            "cu_by_balance": None if start is None or end is None else start - end,
        })
    return out


def _fmt(value: Any, digits: int) -> str:
    return MISSING if value is None else f"{value:.{digits}f}"


def ratio_markdown(pairs: Sequence[Dict[str, Any]]) -> str:
    """The ratio table as Markdown; a missing figure prints as MISSING."""
    lines = [
        "| Family | Batch | Trainable blocks | Home precision | Colab precision | Home s/1k | Colab s/1k "
        "| Ratio home/Colab | Colab CU/1k | CU per home hour | Home kWh/1k | Colab CHF/1k | Home CHF/1k |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in pairs:
        lines.append(
            f"| {p['family']} | {p['batch_size']} | {p['train_layers']} | {p['home_precision'] or 'not run'} "
            f"| {p['colab_precision']} | {_fmt(p['home_s_per_unit'], 1)} | {_fmt(p['colab_s_per_unit'], 1)} "
            f"| {_fmt(p['time_ratio'], 2)} | {_fmt(p['colab_cu_per_unit'], 4)} | {_fmt(p['cu_per_home_hour'], 2)} "
            f"| {_fmt(p['home_kwh_per_unit'], 5)} | {_fmt(p['colab_chf_per_unit'], 4)} | {_fmt(p['home_chf_per_unit'], 4)} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _plan(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """The cells `measure` will time, before any model is built."""
    plan = []
    for family in args.family:
        recipe = RECIPE_CELLS[family]
        cell = Cell(
            batch_size=args.batch_size if args.batch_size is not None else recipe.batch_size,
            train_layers=args.train_layers if args.train_layers is not None else recipe.train_layers,
        )
        for precision in args.precision:
            plan.append({"family": family, "cell": cell, "precision": precision})
    return plan


def _default_billing(device_label: str) -> str:
    return BILLING_COLAB if device_label.startswith("colab") else BILLING_ELECTRICITY


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.model_cost_bench_cli",
        description="Time one fixed training workload per family on this GPU, or compare two GPUs' results.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("measure", help="time the recipe cells on this machine (needs the GPU to itself)")
    m.add_argument("--device-label", required=True, help="e.g. home_1660ti or colab_a100; names the output file")
    m.add_argument("--billing", choices=(BILLING_COLAB, BILLING_ELECTRICITY), default=None,
                   help="how this machine is billed (default: colab if the label starts with 'colab')")
    m.add_argument("--cu-per-hour", type=float, default=None,
                   help="Colab compute units per hour of this runtime, read off the Colab UI (required for colab billing)")
    m.add_argument("--cu-balance-start", type=float, default=None,
                   help="Colab compute-unit balance before the run, read off the Colab UI")
    m.add_argument("--runtime-type", default=None,
                   help="runtime type as the provider names it, e.g. the Colab 'Change runtime type' choice")
    m.add_argument("--family", nargs="+", choices=sorted(RECIPE_CELLS), default=["mbert", "xlmr"])
    m.add_argument("--corpus", default=DEFAULT_CORPUS)
    m.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    m.add_argument("--precision", nargs="+", choices=("auto", "fp32", "fp16", "bf16"), default=["auto"],
                   help="one cell per value; auto = bf16 on sm80+, else fp16")
    m.add_argument("--tf32", choices=("auto", "on", "off"), default="auto", help="auto = on for sm80+")
    m.add_argument("--batch-size", type=int, default=None, help="override every family's recipe batch size")
    m.add_argument("--train-layers", type=int, default=None, help="override every family's trainable blocks")
    m.add_argument("--n-examples", type=int, default=DEFAULT_N_EXAMPLES)
    m.add_argument("--n-warmup", type=int, default=DEFAULT_N_WARMUP)
    m.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    m.add_argument("--device", default="cuda")
    m.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,
                   help="folder of the JSON-lines report")
    m.add_argument("--dry-run", action="store_true", help="print the cells and output file, build nothing")

    n = sub.add_parser("note", help="log a fact read off the provider's UI after the run")
    n.add_argument("--device-label", required=True)
    n.add_argument("--cu-balance-end", type=float, required=True, help="Colab compute-unit balance after the run")
    n.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,
                   help="folder of the JSON-lines report")

    r = sub.add_parser(
        "ratio",
        help="pair home and Colab rows from MLflow; CHF figures only when prices are passed",
    )
    r.add_argument("--price-date", default=None, help="the date the prices hold for (required with any price)")
    r.add_argument("--chf-per-cu", type=float, default=None, help="CHF per Colab compute unit")
    r.add_argument("--chf-per-kwh", type=float, default=None, help="home electricity price, CHF per kWh")
    r.add_argument("--cu-per-hour", type=float, default=None,
                   help="override the Colab compute units per hour recorded with the run")
    r.add_argument("--json", action="store_true", help="print the pairs as JSON instead of Markdown")
    args = parser.parse_args(argv)
    if args.command == "measure" and not args.dry_run and args.cu_per_hour is None \
            and (args.billing or _default_billing(args.device_label)) == BILLING_COLAB:
        parser.error("--cu-per-hour is required for a Colab run: read it off the Colab UI (Resources panel)")
    if args.command == "ratio" and args.price_date is None and any(
            v is not None for v in (args.chf_per_cu, args.chf_per_kwh, args.cu_per_hour)):
        parser.error("--price-date is required whenever a price or rate is passed")
    return args


def _append(out_path: Path, row: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


class _Recorder:
    """Writes each row to the JSON-lines report, then to MLflow. A tracking database that cannot
    be reached (a Colab runtime without the tunnel, say) never costs a measurement: the row stays
    in the report and db_migrate's `runs:import_compute_cost_rows` logs it later."""

    def __init__(self, out_path: Path) -> None:
        self.out_path = out_path
        self.n_unlogged = 0
        try:
            self.client: Any = get_mlflow_client()
            self.experiment_id: Optional[str] = ensure_experiment(self.client, COMPUTE_COST_EXPERIMENT)
        # Any failure to reach the store (driver, network, MLflow) only defers the MLflow write.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            log.warning("MLflow unreachable (%r): rows go to %s only", exc, out_path)
            self.client, self.experiment_id = None, None

    def record(self, row: Dict[str, Any]) -> None:
        """Append `row` to the JSON-lines report, then log it to MLflow (log_row); a write that
        fails or
        cannot be made only counts in n_unlogged."""
        _append(self.out_path, row)
        if self.client is None or self.experiment_id is None:
            self.n_unlogged += 1
            return
        try:
            log_row(self.client, self.experiment_id, row)
        # Same reason as above: the report keeps the row for the import step.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.n_unlogged += 1
            log.warning("MLflow write failed (%r): the row stays in %s", exc, self.out_path)


def _measure(args: argparse.Namespace) -> int:
    billing = args.billing or _default_billing(args.device_label)
    out_path = args.out / f"bench_{args.device_label}.jsonl"
    plan = _plan(args)
    print(f"device_label={args.device_label} billing={billing} cu_per_hour={args.cu_per_hour} "
          f"corpus={args.corpus} seq_len={args.seq_len} n_examples={args.n_examples} n_warmup={args.n_warmup} "
          f"repeats={args.repeats} -> {out_path}")
    for p in plan:
        print(f"  {p['family']}: batch {p['cell'].batch_size}, {p['cell'].train_layers} trainable blocks, "
              f"precision {p['precision']}")
    if args.dry_run:
        return 0

    import torch  # pylint: disable=import-outside-toplevel

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available -- the benchmark times a GPU and would mean nothing on the CPU")
        return 1
    recorder = _Recorder(out_path)
    session_started_at = utc_now()
    t0 = time.perf_counter()
    sm80 = args.device.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8
    tf32 = sm80 if args.tf32 == "auto" else args.tf32 == "on"
    env = {**environment_info(args.device), **nvidia_smi_info()}
    facts = {"device_label": args.device_label, "billing": billing, "cu_per_hour": args.cu_per_hour,
             "runtime_type": args.runtime_type}
    failed = 0
    for p in plan:
        precision = resolve_precision(p["precision"])
        try:
            row = measure_cell(p["family"], args.corpus, args.seq_len, p["cell"], precision, tf32,
                               n_examples=args.n_examples, n_warmup=args.n_warmup, repeats=args.repeats,
                               device_str=args.device)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            failed += 1
            print(f"  {p['family']} {precision}: FAILED {exc!r}")
            continue
        row.update(env, **facts)
        recorder.record(row)
        print(f"  {p['family']} {precision}: {seconds_per_unit(row):.1f} s per {WORK_UNIT_EXAMPLES} examples, "
              f"passes {[round(s, 1) for s in row['pass_seconds']]}, power {row['mean_power_w']} W")
        print("  " + json.dumps(row))
    session = {"kind": KIND_SESSION, **env, **facts, "session_started_at": session_started_at,
               "session_ended_at": utc_now(), "wall_seconds": time.perf_counter() - t0,
               "cu_balance_start": args.cu_balance_start, "n_cells": len(plan), "n_failed": failed}
    recorder.record(session)
    print("  " + json.dumps(session))
    print(f"wrote {out_path}; {recorder.n_unlogged} row(s) not in MLflow yet"
          + (" (db_migrate imports them from the report)" if recorder.n_unlogged else ""))
    return 1 if failed else 0


def _note(args: argparse.Namespace) -> int:
    out_path = args.out / f"bench_{args.device_label}.jsonl"
    recorder = _Recorder(out_path)
    recorder.record({"kind": KIND_NOTE, "device_label": args.device_label, "billing": None,
                     "noted_at": utc_now(), "cu_balance_end": args.cu_balance_end})
    print(f"noted cu_balance_end={args.cu_balance_end} in {out_path}"
          + ("" if recorder.n_unlogged else f" and in MLflow ({COMPUTE_COST_EXPERIMENT})"))
    return 0


def _ratio(args: argparse.Namespace) -> int:
    rows = read_rows_mlflow(get_mlflow_client())
    if not rows:
        print(f"no rows in the MLflow experiment {COMPUTE_COST_EXPERIMENT}")
        return 1
    prices = Prices(date=args.price_date, chf_per_cu=args.chf_per_cu, chf_per_kwh=args.chf_per_kwh,
                    cu_per_hour=args.cu_per_hour)
    pairs = ratio_rows(rows, prices)
    sessions = session_summary(rows)
    print(f"unit = {WORK_UNIT_EXAMPLES} training examples; prices: "
          + (f"{prices} " if prices.date else "none given (time and compute-unit figures only)"))
    if args.json:
        print(json.dumps({"pairs": pairs, "sessions": sessions}, indent=2))
        return 0
    print(ratio_markdown(pairs))
    for s in sessions:
        print(f"session {s['device_label']}: {s['session_started_at']} -> {s['session_ended_at']} "
              f"({s['wall_seconds']:.0f} s); CU by rate {_fmt(s['cu_by_rate'], 2)}, "
              f"CU by balance {_fmt(s['cu_by_balance'], 2)}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry: run the subcommand (measure, note or ratio) and return its exit code."""
    args = _parse_args(argv)
    return {"measure": _measure, "note": _note, "ratio": _ratio}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
