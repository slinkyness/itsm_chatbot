"""model_cost_bench.py: one fixed training workload, timed on each GPU, priced later per unit of work.

SQ4's training cost converts the home GPU's trial hours into Colab A100 hours. The ratio
used so far (about 3.6, read from logged epoch times) rests on one unmatched group:
different batch sizes, and no recorded Colab GPU for the subword runs.
This module measures the ratio directly: the same tickets, the same model cell and the
same batch size, timed through the training step the trials themselves use
(src/model/training_loop.train_epoch), at each machine's own precision.

Unit of work: 1,000 training examples through one optimiser pass (forward, backward,
clipped AdamW step) at the cell's sequence length. Each family is timed at its recipe
cell (RECIPE_CELLS: batch size and trainable layers of the sh3/uh1 recipe), on a fixed
sample of the corpus's train split drawn with SAMPLE_SEED, so both machines see the same
tickets (the token caches are byte-identical, src/etl/load_model.py).

Subcommands (model_cost_bench_cli.py):

  measure  time the cells on this machine; log one MLflow run per cell, plus one session
           run, and append the same rows to <out>/bench_<device-label>.jsonl as the human
           report. Needs the GPU to itself.
  note     log a fact read off the provider's UI after the run (the Colab compute-unit
           balance at the end of the session).
  ratio    read every row from MLflow, pair the home rows with the Colab rows of the same
           cell, and print the time ratio, the compute units per unit of work and, only
           when prices are passed, the CHF figures.

Measurement records raw facts only and converts nothing: UTC start and end of the
session, of every cell and of every timed pass; the GPU's name, memory and driver from
nvidia-smi; the runtime type; mean board power on both machines; and, on Colab, the
compute-unit rate (and optionally the balance) the user reads off the Colab UI. Colab
exposes neither the rate nor the balance programmatically, so they are flags. Prices
(CHF per compute unit, CHF per kWh) are inputs of `ratio`, given with the date they
hold for, so the cost date can be chosen after the runs.

MLflow is the record: every row is a run in COMPUTE_COST_EXPERIMENT (a non-HPO experiment,
listed in db_migrate._NON_HPO_EXPERIMENTS), laid out by row_to_mlflow. A row whose MLflow write
failed stays in the JSON-lines report; db_migrate's `runs:import_compute_cost_rows` step logs
it later, matched on its BENCH_ROW_ID_TAG. No HPO stage or checkpoint is read or written. The
home GPU is costed by electricity only (hardware is not amortised); its power is the GPU board
alone.

The command line (measure, note, ratio) and the ratio report are model_cost_bench_cli.py:

  python -m src.evaluation.model_cost_bench_cli measure --device-label home_1660ti --precision fp16 fp32
  python -m src.evaluation.model_cost_bench_cli measure --device-label colab_a100 --family mbert xlmr byt5 --cu-per-hour <from UI>
  python -m src.evaluation.model_cost_bench_cli ratio
"""

from __future__ import annotations

import hashlib
import json
import logging
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.schema.mlflow_naming import COMPUTE_COST_EXPERIMENT
from src.tracking.mlflow_db import mark_run_failed, search_all_runs

log = logging.getLogger(__name__)

WORK_UNIT_EXAMPLES = 1000
SAMPLE_SEED = 20261030
DEFAULT_CORPUS = "linux_bugs"
DEFAULT_SEQ_LEN = 256
DEFAULT_N_EXAMPLES = 2048
DEFAULT_N_WARMUP = 256
DEFAULT_REPEATS = 3
DEFAULT_LR = 5e-5
BILLING_COLAB = "colab"
BILLING_ELECTRICITY = "electricity"
KIND_CELL = "cell"
KIND_SESSION = "session"
KIND_NOTE = "note"


@dataclass(frozen=True)
class Cell:
    """Batch size and trainable encoder blocks of a family's recipe cell."""

    batch_size: int
    train_layers: int


# The recipe cells of the sh3/uh1 runs (MLflow model__bs/model__train_layers of the runs
# since 2026-10-15): mbert bs 8, xlmr bs 16, both 3 trainable blocks; byt5 bs 16
# with 15 of its 18 blocks. byt5 does not fit the 6 GB home GPU and is timed on Colab only.
RECIPE_CELLS: Dict[str, Cell] = {
    "mbert": Cell(batch_size=8, train_layers=3),
    "xlmr": Cell(batch_size=16, train_layers=3),
    "byt5": Cell(batch_size=16, train_layers=15),
}

# Fields that make two rows the same workload; the ratio pairs rows only on all of them.
CELL_KEY = ("family", "corpus", "seq_len", "batch_size", "train_layers", "n_examples")
# Every field a measured cell needs to be paired and ordered (newest_cells, ratio_rows): its
# machine, precision and start time beside the cell key.
CELL_REQUIRED_KEYS = ("device_label", "precision", "cell_started_at", *CELL_KEY)

# How a row's fields sit on its MLflow run (row_to_mlflow, row_from_mlflow): whole-number
# settings and counts as params, the per-pass seconds as one metric with a step per pass, the
# per-pass timestamps as JSON-list tags, flags as "True"/"False" tags; any other number is a
# metric and any other text a tag.
_INT_PARAMS = frozenset(
    {"seq_len", "batch_size", "train_layers", "n_examples", "n_warmup", "repeats",
     "trainable_params", "n_heads", "n_power_readings", "n_cells", "n_failed"}
)
_SERIES_METRICS = frozenset({"pass_seconds"})
_LIST_TAGS = frozenset({"pass_started_at", "pass_ended_at"})
_BOOL_TAGS = frozenset({"tf32", "on_colab"})
# The row's identity on its run: a hash of the row itself, so a row logged at measure time and
# the same row in the JSON-lines report are recognised as one.
BENCH_ROW_ID_TAG = "bench_row_id"
# Readers take only completed runs: a write that failed partway leaves a RUNNING or FAILED run.
_FINISHED = "attributes.status = 'FINISHED'"


def utc_now() -> str:
    """The current UTC time as ISO 8601 with microseconds and a Z suffix, the report rows' format.
    """
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class Prices:
    """Prices for `ratio`, all optional, valid on `date`. cu_per_hour overrides the rate
    recorded with the Colab rows."""

    date: Optional[str] = None
    chf_per_cu: Optional[float] = None
    chf_per_kwh: Optional[float] = None
    cu_per_hour: Optional[float] = None


# ---------------------------------------------------------------------------
# Units and prices - pure functions, no torch
# ---------------------------------------------------------------------------


def seconds_per_unit(row: Dict[str, Any]) -> float:
    """Median seconds per WORK_UNIT_EXAMPLES training examples."""
    return statistics.median(row["pass_seconds"]) / row["n_examples"] * WORK_UNIT_EXAMPLES


def colab_cu_per_hour(row: Dict[str, Any], prices: Prices) -> Optional[float]:
    """The Colab rate in compute units per hour for a report row: Prices.cu_per_hour when given,
    else the rate recorded with the row (None when neither)."""
    return prices.cu_per_hour if prices.cu_per_hour is not None else row.get("cu_per_hour")


def cu_per_unit(row: Dict[str, Any], prices: Prices) -> Optional[float]:
    """Colab compute units per unit of work; None for a home row or an unknown rate."""
    rate = colab_cu_per_hour(row, prices) if row["billing"] == BILLING_COLAB else None
    return None if rate is None else rate * seconds_per_unit(row) / 3600


def kwh_per_unit(row: Dict[str, Any]) -> Optional[float]:
    """GPU board energy per unit of work from the mean power during the timed passes."""
    power = row.get("mean_power_w")
    return None if power is None else power / 1000 * seconds_per_unit(row) / 3600


def chf_per_unit(row: Dict[str, Any], prices: Prices) -> Optional[float]:
    """CHF per unit of work: compute units times their price on Colab, board energy times
    the electricity price at home. None whenever a needed price or reading is missing."""
    if row["billing"] == BILLING_COLAB:
        units = cu_per_unit(row, prices)
        return None if units is None or prices.chf_per_cu is None else units * prices.chf_per_cu
    energy = kwh_per_unit(row)
    return None if energy is None or prices.chf_per_kwh is None else energy * prices.chf_per_kwh


def ratio_rows(rows: Sequence[Dict[str, Any]], prices: Prices = Prices()) -> List[Dict[str, Any]]:
    """One row per (home row, Colab row) pair of the same CELL_KEY. time_ratio is home
    seconds over Colab seconds per unit of work; cu_per_home_hour is what one hour of the
    home GPU's work costs in Colab compute units (Colab CU per hour / time_ratio). Colab
    rows with no home partner (byt5) are returned alone, with the home fields None."""
    cells = [r for r in rows if r.get("kind", KIND_CELL) == KIND_CELL]
    colab = [r for r in cells if r["billing"] == BILLING_COLAB]
    home = [r for r in cells if r["billing"] == BILLING_ELECTRICITY]
    out: List[Dict[str, Any]] = []
    for c in colab:
        key = tuple(c[k] for k in CELL_KEY)
        base = {k: c[k] for k in CELL_KEY}
        base.update(
            colab_label=c["device_label"],
            colab_precision=c["precision"],
            colab_s_per_unit=seconds_per_unit(c),
            colab_cu_per_unit=cu_per_unit(c, prices),
            colab_kwh_per_unit=kwh_per_unit(c),
            colab_chf_per_unit=chf_per_unit(c, prices),
            price_date=prices.date,
        )
        partners: List[Optional[Dict[str, Any]]] = [
            h for h in home if tuple(h[k] for k in CELL_KEY) == key
        ] or [None]
        for h in partners:
            pair = dict(base, home_label=None, home_precision=None, home_s_per_unit=None,
                        home_kwh_per_unit=None, home_chf_per_unit=None, time_ratio=None, cu_per_home_hour=None)
            if h is not None:
                ratio = seconds_per_unit(h) / seconds_per_unit(c)
                rate = colab_cu_per_hour(c, prices)
                pair.update(
                    home_label=h["device_label"],
                    home_precision=h["precision"],
                    home_s_per_unit=seconds_per_unit(h),
                    home_kwh_per_unit=kwh_per_unit(h),
                    home_chf_per_unit=chf_per_unit(h, prices),
                    time_ratio=ratio,
                    cu_per_home_hour=None if rate is None else rate / ratio,
                )
            out.append(pair)
    return out


def missing_cell_keys(row: Dict[str, Any]) -> List[str]:
    """The fields of CELL_REQUIRED_KEYS a cell row lacks (empty for a complete row, and for a
    session or note row, which has no cell key). The database-health view counts the same."""
    if row.get("kind", KIND_CELL) != KIND_CELL:
        return []
    return [k for k in CELL_REQUIRED_KEYS if row.get(k) is None]


def newest_cells(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """`rows` with a cell measured again on the same machine at the same precision reduced to
    its newest row; session and note rows are all kept. A cell row missing a field of its key (an
    older or partly written run) cannot be matched to its partner and is left out with a warning."""
    latest: Dict[tuple, Dict[str, Any]] = {}
    other: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("kind", KIND_CELL) != KIND_CELL:
            other.append(row)
            continue
        missing = missing_cell_keys(row)
        if missing:
            log.warning("compute-cost cell row left out, missing %s: %s", ", ".join(missing),
                        {k: row.get(k) for k in ("device_label", "family", "precision", "cell_started_at")})
            continue
        key = (row["device_label"], row["precision"], *(row[k] for k in CELL_KEY))
        if key not in latest or row["cell_started_at"] >= latest[key]["cell_started_at"]:
            latest[key] = row
    return list(latest.values()) + other


def report_rows(in_dir: Path) -> List[Tuple[Path, Dict[str, Any]]]:
    """(file, row) for every line of every bench_*.jsonl report under in_dir, in file order.
    Read only by db_migrate's import of rows whose MLflow write failed; `ratio` reads MLflow."""
    out: List[Tuple[Path, Dict[str, Any]]] = []
    for path in sorted(Path(in_dir).glob("bench_*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            out += [(path, json.loads(line)) for line in fh if line.strip()]
    return out


# ---------------------------------------------------------------------------
# MLflow: one run per row
# ---------------------------------------------------------------------------


def row_id(row: Dict[str, Any]) -> str:
    """The row's identity: a hash of its canonical JSON, the same at measure time and in the
    report."""
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode("utf-8")).hexdigest()


def run_name(row: Dict[str, Any]) -> str:
    """The MLflow run name of a report row: cell__<device>__<family>__<precision> for a measured
    cell, <kind>__<device> for a session or note row."""
    kind = row.get("kind", KIND_CELL)
    if kind == KIND_CELL:
        return f"{kind}__{row['device_label']}__{row['family']}__{row['precision']}"
    return f"{kind}__{row['device_label']}"


def row_to_mlflow(
    row: Dict[str, Any],
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, float], Dict[str, List[float]]]:
    """(tags, params, metrics, per-step series) of one row; None fields are left out."""
    tags: Dict[str, str] = {BENCH_ROW_ID_TAG: row_id(row)}
    params: Dict[str, str] = {}
    metrics: Dict[str, float] = {}
    series: Dict[str, List[float]] = {}
    for key, value in row.items():
        if value is None:
            continue
        if key in _SERIES_METRICS:
            series[key] = [float(v) for v in value]
        elif key in _LIST_TAGS:
            tags[key] = json.dumps(value)
        elif key in _INT_PARAMS:
            params[key] = str(int(value))
        elif key in _BOOL_TAGS or isinstance(value, str):
            tags[key] = str(value)
        else:
            metrics[key] = float(value)
    return tags, params, metrics, series


def row_from_mlflow(
    tags: Dict[str, str],
    params: Dict[str, str],
    metrics: Dict[str, float],
    series: Dict[str, List[float]],
) -> Dict[str, Any]:
    """The row row_to_mlflow laid out; MLflow's own `mlflow.*` tags and the row id are dropped."""
    row: Dict[str, Any] = {}
    for key, value in tags.items():
        if key.startswith("mlflow.") or key == BENCH_ROW_ID_TAG:
            continue
        if key in _LIST_TAGS:
            row[key] = json.loads(value)
        elif key in _BOOL_TAGS:
            row[key] = value == "True"
        else:
            row[key] = value
    row.update({key: int(value) for key, value in params.items()})
    row.update(metrics)
    row.update(series)
    return row


def log_row(
    client: Any,
    experiment_id: str,
    row: Dict[str, Any],
    extra_tags: Optional[Dict[str, str]] = None,
) -> str:
    """Log one row as a FINISHED run of `experiment_id`; returns its run id. `extra_tags` carries
    a provenance tag when db_migrate imports a row from the report. The row id is written in the
    same batch as the values, so a run that carries it holds the whole row; a write that fails
    partway marks the run FAILED (when the store is still reachable) and raises."""
    # pylint: disable-next=import-outside-toplevel
    from mlflow.entities import Metric, Param, RunTag

    tags, params, metrics, series = row_to_mlflow(row)
    row_id_tag = tags.pop(BENCH_ROW_ID_TAG)
    run = client.create_run(
        experiment_id, run_name=run_name(row), tags={**tags, **(extra_tags or {})}
    )
    now = int(time.time() * 1000)
    steps = [(k, v, step) for k, values in series.items() for step, v in enumerate(values)]
    try:
        client.log_batch(
            run.info.run_id,
            metrics=[Metric(k, v, now, 0) for k, v in metrics.items()]
            + [Metric(k, v, now, step) for k, v, step in steps],
            params=[Param(k, v) for k, v in params.items()],
            tags=[RunTag(BENCH_ROW_ID_TAG, row_id_tag)],
        )
        client.set_terminated(run.info.run_id, "FINISHED")
    except Exception:
        mark_run_failed(client, run.info.run_id)
        raise
    return run.info.run_id


def logged_row_ids(client: Any, experiment_id: str) -> set[str]:
    """BENCH_ROW_ID_TAG of every active, FINISHED run in the experiment."""
    runs = search_all_runs(client, experiment_id, _FINISHED)
    return {r.data.tags.get(BENCH_ROW_ID_TAG) for r in runs} - {None}


def read_rows_mlflow(client: Any) -> List[Dict[str, Any]]:
    """Every row logged to COMPUTE_COST_EXPERIMENT (active, FINISHED runs), through
    newest_cells."""
    return newest_cells(logged_rows_mlflow(client))


def logged_rows_mlflow(client: Any) -> List[Dict[str, Any]]:
    """Every row logged to COMPUTE_COST_EXPERIMENT (active, FINISHED runs) as logged, before
    newest_cells: incomplete cell rows included, for the database-health view."""
    experiment = client.get_experiment_by_name(COMPUTE_COST_EXPERIMENT)
    if experiment is None:
        return []
    rows = []
    for run in search_all_runs(client, experiment.experiment_id, _FINISHED):
        series = {
            key: [
                m.value
                for m in sorted(
                    client.get_metric_history(run.info.run_id, key), key=lambda m: m.step
                )
            ]
            for key in _SERIES_METRICS
            if key in run.data.metrics
        }
        metrics = {k: v for k, v in run.data.metrics.items() if k not in _SERIES_METRICS}
        rows.append(row_from_mlflow(run.data.tags, run.data.params, metrics, series))
    return rows


# ---------------------------------------------------------------------------
# Measurement - torch imported lazily so `ratio` and the tests need none
# ---------------------------------------------------------------------------


def sample_indices(n_rows: int, n_warmup: int, n_examples: int, seed: int = SAMPLE_SEED) -> tuple[list[int], list[int]]:
    """(warm-up indices, timed indices): disjoint, drawn from one fixed permutation, so the
    same cache yields the same tickets on every machine."""
    import torch  # pylint: disable=import-outside-toplevel

    if n_warmup + n_examples > n_rows:
        raise ValueError(f"sample of {n_warmup}+{n_examples} exceeds the {n_rows} rows of the split")
    perm = torch.randperm(n_rows, generator=torch.Generator().manual_seed(seed)).tolist()
    return perm[:n_warmup], perm[n_warmup : n_warmup + n_examples]


def resolve_precision(requested: str) -> str:
    """'auto' -> bf16 on hardware bf16 (sm80+), else fp16, as transformer_hpo resolves it
    on CUDA; an explicit value passes through."""
    if requested != "auto":
        return requested
    from src.model.train_runtime import _bf16_hw_supported  # pylint: disable=import-outside-toplevel

    return "bf16" if _bf16_hw_supported() else "fp16"


def nvidia_smi_info() -> Dict[str, Optional[str]]:
    """GPU name, total memory (MiB) and driver of GPU 0; None fields when nvidia-smi fails."""
    fields = ("name", "memory.total", "driver_version")
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", "0", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        values = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")] if proc.returncode == 0 else []
    except (OSError, subprocess.SubprocessError, IndexError):
        values = []
    keys = ("smi_gpu_name", "smi_memory_total_mib", "smi_driver")
    return {k: (values[i] if i < len(values) else None) for i, k in enumerate(keys)}


class PowerSampler:
    """Mean GPU board power (W) from nvidia-smi, polled in a thread while a block runs.
    mean_w is None when nvidia-smi gave no reading."""

    def __init__(self, poll_s: float = 1.0) -> None:
        self.poll_s = poll_s
        self.readings: List[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                proc = subprocess.run(
                    ["nvidia-smi", "-i", "0", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=False,
                )
                if proc.returncode == 0:
                    self.readings.append(float(proc.stdout.strip().splitlines()[0]))
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                pass
            self._stop.wait(self.poll_s)

    def __enter__(self) -> "PowerSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    @property
    def mean_w(self) -> Optional[float]:
        """Mean of the readings in watts, None when nvidia-smi gave none."""
        return statistics.fmean(self.readings) if self.readings else None


# One cell's settings are each a separate measured knob.
# pylint: disable-next=too-many-arguments,too-many-locals
def measure_cell(
    family: str,
    corpus: str,
    seq_len: int,
    cell: Cell,
    precision: str,
    tf32: bool,
    n_examples: int = DEFAULT_N_EXAMPLES,
    n_warmup: int = DEFAULT_N_WARMUP,
    repeats: int = DEFAULT_REPEATS,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    """Time `repeats` passes of train_epoch over the fixed timed sample, after one pass
    over the warm-up sample. The model is built as _run_family_trial builds it (same
    config class, AdamW over the trainable parameters, GradScaler for fp16)."""
    # pylint: disable=import-outside-toplevel
    import torch
    from torch.utils.data import DataLoader, Subset

    from src.config.etl import CORPUS_SPECS
    from src.model.byt5_model import ByT5Classifier
    from src.model.subword_model import SubwordEncoder
    from src.model.train_runtime import make_grad_scaler
    from src.model.training_loop import train_epoch
    from src.schema.data_models_transformers import ProcessedDataset, torch_collate_fn
    from src.schema.training import TransformerEncoderConfig

    cell_started_at = utc_now()
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
    data = ProcessedDataset.load(corpus=corpus, model_key=family, split="train", max_len=seq_len, inp_key="full")
    warm_idx, timed_idx = sample_indices(len(data), n_warmup, n_examples)

    def _loader(indices: list[int]) -> DataLoader:
        return DataLoader(Subset(data, indices), batch_size=cell.batch_size, shuffle=False,
                          collate_fn=torch_collate_fn, drop_last=True, pin_memory=device.type == "cuda")

    cfg = TransformerEncoderConfig(corpus=corpus, model_name=family, max_seq_length=seq_len,
                                   unfreeze_encoder_layers=cell.train_layers, seed=SAMPLE_SEED)
    torch.manual_seed(SAMPLE_SEED)
    model = (ByT5Classifier(cfg) if cfg.is_byt5 else SubwordEncoder(cfg)).to(device)
    optimiser = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=DEFAULT_LR)
    scaler = make_grad_scaler(precision)
    sync: Callable[[], None] = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    pass_started_at: List[str] = []
    pass_ended_at: List[str] = []

    def _pass(loader: DataLoader) -> float:
        sync()
        pass_started_at.append(utc_now())
        t0 = time.perf_counter()
        train_epoch(model, loader, optimiser, corpus, device, scaler=scaler, precision=precision)
        sync()
        seconds = time.perf_counter() - t0
        pass_ended_at.append(utc_now())
        return seconds

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    warmup_seconds = _pass(_loader(warm_idx))
    timed_loader = _loader(timed_idx)
    with PowerSampler() as power:
        pass_seconds = [_pass(timed_loader) for _ in range(repeats)]
    n_timed = len(timed_loader) * cell.batch_size  # drop_last
    row = {
        "kind": KIND_CELL,
        "family": family,
        "corpus": corpus,
        "seq_len": seq_len,
        "batch_size": cell.batch_size,
        "train_layers": cell.train_layers,
        "n_examples": n_timed,
        "n_warmup": n_warmup,
        "repeats": repeats,
        "precision": precision,
        "tf32": bool(tf32 and device.type == "cuda"),
        "warmup_seconds": warmup_seconds,
        "warmup_started_at": pass_started_at[0],
        "warmup_ended_at": pass_ended_at[0],
        "pass_seconds": pass_seconds,
        "pass_started_at": pass_started_at[1:],
        "pass_ended_at": pass_ended_at[1:],
        "mean_power_w": power.mean_w,
        "n_power_readings": len(power.readings),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "n_heads": len(CORPUS_SPECS[corpus].head_classes),
        "cell_started_at": cell_started_at,
    }
    del model, optimiser
    if device.type == "cuda":
        torch.cuda.empty_cache()
    row["cell_ended_at"] = utc_now()
    return row
