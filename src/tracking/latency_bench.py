"""Offline inference-latency measurement for eda/cost_report.py's latency cell
(the cost and deployment metrics, SQ5).

Kept OUT of eda/cost_report.py's own source deliberately: marimo's WASM export
statically scans a notebook file's own text for `import X` statements to
decide what to micropip-install in the browser, and Pyodide has no torch
wheel at all (confirmed 2026-09-27, even a `sys_platform != 'emscripten'`
marker on a PEP 723 dependency line doesn't stop the scan, since it reads
bare import statements in the cell body, not the header). Nothing here is
imported by the notebook's own module-level code, only called lazily from
inside its run_button-gated cell, so this file's own `import torch` never
appears in cost_report.py's text and never gets picked up by that scan.

Also a CLI (`python -m src.tracking.latency_bench`): logs the rows as flat
latency_*/throughput_* metrics onto each design's promoted phase-four run (tf4's
promote__{head}, sh4, uh4), which is the record SQ4's latency numbers are read from
(`logged_rows`), and writes the same rows to docs/results/latency/ as CSV + Markdown (with
device names and torch/transformers versions) as the human report. --no-mlflow skips the
MLflow write, for a machine without the tracking database.

Transformer inputs are tokenized exactly as docker/model_service/app.py's
SharedRunner/IndependentRunner do (tokenizer from cfg.model_name, padded to
cfg.max_seq_length), so the numbers match the serving path. Those runners
themselves aren't reused: they load from MLflow runs, and importing that
module triggers its manifest-loading startup.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.config.model import ALL_CORPORA, ensure_local_model
from src.evaluation.model_runs import eval_runs
from src.schema import checkpoint_layout
from src.schema.mlflow_naming import (
    BEST_FOR_CORPUS_TAG,
    BEST_FOR_HEAD_TAG,
    LATENCY_METRIC_KEYS,
    SOURCE_RUN_ID_TAG,
    TAG_ARCH,
)
from src.tracking import model_footprint
from src.tracking.mlflow_db import get_mlflow_client
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from utils import paths

_N_TEXTS = 500
_N_WARMUP = 20
_BATCH_SIZES = (1, 32)

log = logging.getLogger(__name__)


def discover_models(
    corpora: Optional[Iterable[str]] = None, checkpoints_dir: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Materialised models on disk: only what is actually present, never trained or
    downloaded. One {corpus, arch, family, path} dict per model; TF-IDF entries add
    `head`, since serving loads one pipeline per head."""
    root = Path(checkpoints_dir) if checkpoints_dir is not None else paths.CHECKPOINTS_DIR
    found: List[Dict[str, Any]] = []
    for corpus in corpora if corpora is not None else ALL_CORPORA:
        tfidf_dir = root / corpus / "tfidf"
        if tfidf_dir.is_dir():
            # tf3 keeps a dated file per pass and copies the winner to best_{head}.pkl
            # (the transformer families' best_mean.pt layout) - benchmark only the
            # canonical one per head, not every historical pipeline.
            for pkl_path in sorted(tfidf_dir.glob("best_*.pkl")):
                head = pkl_path.stem.removeprefix("best_")
                if "." in head:  # best_<head>.prev.pkl: the pipeline a later pass replaced
                    continue
                found.append(
                    {
                        "corpus": corpus,
                        "arch": "tfidf",
                        "family": "tfidf",
                        "head": head,
                        "path": pkl_path,
                    }
                )
        corpus_dir = root / corpus
        if not corpus_dir.is_dir():
            continue
        for family_dir in sorted(corpus_dir.iterdir()):
            if not family_dir.is_dir():
                continue
            ckpt = family_dir / checkpoint_layout.BEST_MEAN
            if ckpt.exists():
                family, is_ensemble = checkpoint_layout.split_family_dir_name(family_dir.name)
                arch = "independent" if is_ensemble else "shared"
                found.append({"corpus": corpus, "arch": arch, "family": family, "path": ckpt})
    return found


def _test_texts(corpus: str, n: int = _N_TEXTS) -> List[str]:
    """The first n texts of the corpus's TEST split: real ticket lengths, not
    synthetic strings, since tokenized length drives transformer latency."""
    # Lazy: the dataset loader (pydantic, the cleaned-data reader) is needed only when measuring,
    # and discover_models' callers include the cost notebook.
    from src.schema.data_models_tfidf import TFIDFDataset  # pylint: disable=import-outside-toplevel

    return TFIDFDataset.load(corpus=corpus, inp_key="full", split="test").texts[:n]


def _build_predict_fn(entry: Dict[str, Any], device) -> tuple[Callable[[List[str]], Any], int]:
    """(predict_fn over a batch of raw texts, parameter count) for one discovered
    model. TF-IDF param count is filled from the fitted pipeline."""
    if entry["arch"] == "tfidf":
        import joblib  # pylint: disable=import-outside-toplevel

        pipeline = joblib.load(entry["path"])
        return pipeline.predict, model_footprint.sklearn_param_count(pipeline)

    # pylint: disable=import-outside-toplevel
    from transformers import AutoTokenizer

    from src.model import training_loop, transformer_worker

    # low_memory: the checkpoint is memory-mapped, not read in beside the model (the 17 Nov
    # window's memory guard stopped every multi-encoder and ByT5 load on that double copy)
    if entry["arch"] == "independent":
        model = transformer_worker.assemble_ensemble_model(
            entry["family"], entry["corpus"], device, low_memory=True
        )
        cfg = next(iter(model.specialists.values())).cfg
    else:
        model = training_loop.load_transformer_checkpoint(entry["path"], low_memory=True)
        cfg = model.cfg
    model = model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(ensure_local_model(cfg.model_name))

    def _predict(texts: List[str]):
        encoded = tokenizer(
            texts,
            max_length=cfg.max_seq_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        inputs = {
            k: v.to(device)
            for k, v in encoded.items()
            if k in ("input_ids", "attention_mask", "token_type_ids")
        }
        return model(**inputs)

    return _predict, model_footprint.torch_param_count(model)


def available_devices() -> List[str]:
    """['cpu'] always, plus 'cuda' when a GPU is visible to this process."""
    import torch  # pylint: disable=import-outside-toplevel

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def measure_one(entry: Dict[str, Any], device_str: str) -> Dict[str, Any]:
    """p50/p95 per-call latency (ms) and throughput (examples/s) at batch sizes 1
    and 32 over the corpus's first 500 test texts, after a 20-call warmup, under
    torch.inference_mode(), with torch.cuda.synchronize() before each GPU reading
    (plan Part 1 step 3). `entry` is one of eda/cost_report.py's discovered-model
    dicts ({corpus, arch, family, path}); `path` is serialised to str in the row.
    """
    import torch  # pylint: disable=import-outside-toplevel

    device = torch.device(device_str)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    predict, param_count = _build_predict_fn(entry, device)
    texts = _test_texts(entry["corpus"])

    row: Dict[str, Any] = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in entry.items()},
        "device": device_str,
        "param_count": param_count,
    }
    with torch.inference_mode():
        for batch_size in _BATCH_SIZES:
            batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
            try:
                for i in range(_N_WARMUP):
                    predict(batches[i % len(batches)])
                sync()
                timings = []
                for batch in batches:
                    t0 = time.perf_counter()
                    predict(batch)
                    sync()
                    timings.append((time.perf_counter() - t0) * 1000)
                row[f"p50_ms_bs{batch_size}"] = float(np.percentile(timings, 50))
                row[f"p95_ms_bs{batch_size}"] = float(np.percentile(timings, 95))
                row[f"throughput_eps_bs{batch_size}"] = len(texts) / (sum(timings) / 1000)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                row[f"error_bs{batch_size}"] = repr(exc)
    return row


def measure_all(
    discovered_models: List[Dict[str, Any]], devices: Optional[Sequence[str]] = None
) -> List[Dict[str, Any]]:
    """measure_one for every discovered model, on every relevant device
    (TF-IDF is CPU-only; transformer families also get 'cuda' when available).
    `devices` narrows that set; a requested device this process cannot see is dropped.
    Never raises: a per-model failure becomes an {"error": ...} row instead."""
    rows: List[Dict[str, Any]] = []
    devices = [d for d in available_devices() if devices is None or d in devices]
    for entry in discovered_models:
        entry_devices = [d for d in devices if d == "cpu"] if entry["arch"] == "tfidf" else devices
        for device_str in entry_devices:
            try:
                rows.append(measure_one(entry, device_str))
            except Exception as exc:  # pylint: disable=broad-exception-caught
                rows.append(
                    {
                        **{k: (str(v) if isinstance(v, Path) else v) for k, v in entry.items()},
                        "device": device_str,
                        "error": repr(exc),
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# CLI: stored CSV/MD output and optional MLflow logging
# ---------------------------------------------------------------------------

_ROW_FIELDS = ("p50_ms", "p95_ms", "throughput_eps")


def metric_name(field: str, batch_size: int, device: str) -> str:
    """Flat MLflow metric key for one measured value, e.g.
    ('p50_ms', 1, 'cpu') -> 'latency_p50_ms_bs1_cpu',
    ('throughput_eps', 32, 'cuda') -> 'throughput_eps_bs32_cuda'.
    Every key this can produce is listed in mlflow_naming.LATENCY_METRIC_KEYS."""
    prefix = "" if field.startswith("throughput") else "latency_"
    return f"{prefix}{field}_bs{batch_size}_{device}"


def row_metrics(row: Dict[str, Any]) -> Dict[str, float]:
    """One measure_one row's numbers as flat metric keys; error/missing cells are skipped."""
    out: Dict[str, float] = {}
    for batch_size in _BATCH_SIZES:
        for field in _ROW_FIELDS:
            value = row.get(f"{field}_bs{batch_size}")
            if isinstance(value, (int, float)):
                out[metric_name(field, batch_size, row["device"])] = float(value)
    return out


def environment_info(device_str: Optional[str] = None) -> Dict[str, Any]:
    """Hardware and library versions the numbers were measured under. With `device_str` (the
    compute-cost benchmark), also the GPU's memory, the CUDA version and the runtime: Colab or
    not, its release tag and the host."""
    # pylint: disable=import-outside-toplevel
    import torch

    info: Dict[str, Any] = {
        "cpu": platform.processor() or platform.machine() or "unknown",
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        info["transformers"] = "not installed"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available"
    info["gpu_name"] = gpu_name
    if device_str is not None:
        from src.model.train_runtime import is_colab

        on_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
        memory = torch.cuda.get_device_properties(0).total_memory / 2**20 if on_cuda else None
        info |= {
            "gpu_name": gpu_name if on_cuda else "not available",
            "gpu_memory_mib": memory,
            "cuda_version": torch.version.cuda,
            "on_colab": is_colab(),
            "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
            "host": platform.node(),
        }
    return info


def _promoted_run_id(client, entry: Dict[str, Any]) -> Optional[str]:
    """The phase-four run that serves `entry`: tf4's promote__{head} run for a TF-IDF
    pipeline, else the sh4/uh4 run tagged best_for_corpus (replicates never carry that
    tag). Among several, the one whose source_run_id matches the checkpoint's
    verification manifest wins, else the newest."""
    exp = client.get_experiment_by_name(EXPERIMENT_BY_FAMILY[entry["family"]])
    if exp is None:
        return None
    corpus = entry["corpus"]
    manifest_run = None
    if entry["arch"] == "tfidf":
        stage, tags = "tf4", {BEST_FOR_HEAD_TAG: entry["head"]}
    else:
        if entry["arch"] == "independent":
            stage, model_family = "uh4", f"{entry['family']}-ensemble"
        else:
            stage, model_family = "sh4", entry["family"]
        tags = {"model_family": model_family, BEST_FOR_CORPUS_TAG: corpus}
        manifest = checkpoint_layout.read_checkpoint_manifest(Path(entry["path"]))
        manifest_run = manifest["run_id"] if manifest is not None else None
    runs = eval_runs(client, exp.experiment_id, corpus, stage, tags=tags)
    if not runs:
        return None
    for run in runs:
        if manifest_run is not None and run.data.tags.get(SOURCE_RUN_ID_TAG) == manifest_run:
            return run.info.run_id
    return runs[0].info.run_id


def _label(row: Dict[str, Any]) -> str:
    head = f"/{row['head']}" if row.get("head") else ""
    return f"{row['corpus']}/{row['arch']}/{row['family']}{head}"


def log_to_mlflow(
    rows: List[Dict[str, Any]], env: Dict[str, str], client: Any = None
) -> Dict[str, Optional[str]]:
    """Log each row's metrics onto its design's promoted phase-four run. Returns
    {"model [device]": run_id or None}; a row with no matching run is skipped with a warning."""
    import mlflow  # pylint: disable=import-outside-toplevel

    if client is None:
        client = get_mlflow_client()
    logged: Dict[str, Optional[str]] = {}
    for row in rows:
        metrics = row_metrics(row)
        if not metrics:
            continue
        run_id = _promoted_run_id(client, row)
        logged[f"{_label(row)} [{row['device']}]"] = run_id
        if run_id is None:
            log.warning("no promoted phase-four run for %s — not logged", _label(row))
            continue
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
            mlflow.set_tags(
                {
                    f"latency_device_{row['device']}": (
                        env["gpu_name"] if row["device"] == "cuda" else env["cpu"]
                    ),
                    "latency_torch_version": env["torch"],
                    "latency_transformers_version": env["transformers"],
                    "latency_n_texts": str(_N_TEXTS),
                }
            )
    return logged


def write_outputs(
    rows: List[Dict[str, Any]], env: Dict[str, str], out_dir: Path, stamp: str
) -> Tuple[Path, Path]:
    """latency_{stamp}.csv (every row field) and latency_{stamp}.md (readable table plus
    the measurement environment) under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"latency_{stamp}.csv"
    md_path = out_dir / f"latency_{stamp}.md"
    fields: List[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def _cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.2f}"
        return "" if value is None else str(value)

    cols = ["device", "param_count"] + [
        f"{field}_bs{bs}" for bs in _BATCH_SIZES for field in _ROW_FIELDS
    ]
    lines = [
        f"# Offline inference latency ({stamp} UTC)",
        "",
        f"First {_N_TEXTS} test-split texts per corpus, {_N_WARMUP} warm-up calls, "
        "torch.inference_mode(), CUDA synchronised before each GPU reading. "
        "p50/p95 are per-call milliseconds; throughput is examples per second.",
        "",
        "## Environment",
        "",
        *(f"- {k}: {v}" for k, v in env.items()),
        "",
        "## Results",
        "",
        "| model | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for row in rows:
        lines.append("| " + " | ".join([_label(row)] + [_cell(row.get(c)) for c in cols]) + " |")
    errors = [(r, k, v) for r in rows for k, v in r.items() if k.startswith("error")]
    if errors:
        lines += ["", "## Errors", ""]
        lines += [f"- {_label(r)} [{r['device']}] {k}: {v}" for r, k, v in errors]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _parse_metric_name(key: str) -> Optional[Tuple[str, int, str]]:
    """(row field, batch size, device) of a LATENCY_METRIC_KEYS name; metric_name's inverse."""
    if key not in LATENCY_METRIC_KEYS:
        return None
    stem, device = key.removeprefix("latency_").rsplit("_", 1)
    field, batch = stem.rsplit("_bs", 1)
    return field, int(batch), device


def run_rows(run: Any) -> List[Dict[str, Any]]:
    """One measure_one-shaped row per device measured on one promoted phase-four run: corpus,
    arch, family (the ensemble suffix dropped), head for a TF-IDF pipeline, device, the run's
    param_count when it logged one, and the latency/throughput fields."""
    tags, metrics = run.data.tags, run.data.metrics
    family = tags.get("model_family", "").removesuffix("-ensemble")
    base: Dict[str, Any] = {
        "corpus": tags.get("corpus"),
        "arch": tags.get(TAG_ARCH),
        "family": family,
    }
    if tags.get(BEST_FOR_HEAD_TAG):
        base["head"] = tags[BEST_FOR_HEAD_TAG]
    by_device: Dict[str, Dict[str, Any]] = {}
    for key, value in metrics.items():
        parsed = _parse_metric_name(key)
        if parsed is None:
            continue
        field, batch_size, device = parsed
        row = by_device.setdefault(
            device, {**base, "device": device, "param_count": metrics.get("param_count")}
        )
        row[f"{field}_bs{batch_size}"] = value
    return [by_device[d] for d in sorted(by_device)]


def logged_rows(client: Any = None) -> List[Dict[str, Any]]:
    """The latency rows logged onto the promoted phase-four runs (`log_to_mlflow`), one per
    (design, device), in measure_one's shape. Lets a reader without the models (the browser
    export of eda/cost_report.py, staged by scripts/precompute_hpo_cache.py) show the measured
    numbers instead of measuring; [] when nothing was logged."""
    if client is None:
        client = get_mlflow_client()
    rows: List[Dict[str, Any]] = []
    for name in sorted(set(EXPERIMENT_BY_FAMILY.values())):
        exp = client.get_experiment_by_name(name)
        if exp is None:
            continue
        for run in eval_runs(client, exp.experiment_id):
            rows += run_rows(run)
    return rows


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.tracking.latency_bench",
        description="Measure offline inference latency of the materialised models under checkpoints/.",
    )
    parser.add_argument(
        "--corpus", nargs="+", choices=ALL_CORPORA, default=None, help="default: all corpora"
    )
    parser.add_argument(
        "--family", nargs="+", default=None, help="only these families (tfidf, mbert, xlmr, byt5)"
    )
    parser.add_argument(
        "--arch", nargs="+", choices=("tfidf", "shared", "independent"), default=None
    )
    parser.add_argument(
        "--device",
        nargs="+",
        choices=("cpu", "cuda"),
        default=None,
        help="default: every visible device",
    )
    parser.add_argument("--out", type=Path, default=paths.DOCS_DIR / "results" / "latency")
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="write only the CSV/Markdown report, not the metrics on each design's promoted "
        "tf4/sh4/uh4 run (MLflow is the record the readers use)",
    )
    parser.add_argument("--list", action="store_true", help="print the matching models and exit")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry: measure every materialised model of --corpus that matches --family and --arch
    on each --device (or only list them with --list), write the CSV and Markdown reports to
    --out, and log the rows to MLflow unless --no-mlflow. Returns 1 when no model matches,
    else 0."""
    args = _parse_args(argv)
    entries = [
        e
        for e in discover_models(args.corpus)
        if (args.family is None or e["family"] in args.family)
        and (args.arch is None or e["arch"] in args.arch)
    ]
    if not entries:
        print("no materialised model matches -- nothing to measure")
        return 1
    if args.list:
        for e in entries:
            print(f"{_label(e)}  {e['path']}")
        return 0
    rows = measure_all(entries, devices=args.device)
    env = environment_info()
    stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path, md_path = write_outputs(rows, env, args.out, stamp)
    print(f"wrote {csv_path}\nwrote {md_path}")
    if not args.no_mlflow:
        for label, run_id in log_to_mlflow(rows, env).items():
            print(f"{label}: " + (f"logged to {run_id}" if run_id else "NO promoted run found"))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
