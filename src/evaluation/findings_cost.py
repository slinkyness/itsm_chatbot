"""
findings_cost.py: the cost table of the findings notebook (eda/findings.py, section 7), the
thesis's Table 9, staged beside the phase-four tables of findings_data.

One row per corpus and phase-four design (tf4, sh4, uh4 per family), one column per measure:

    training_a100_h     every trial of phases one to three of the design's arch, in A100 hours: a
                        Colab trial counts as it ran, a home trial is divided by the time ratio
                        measured for its family and precision (model_cost_bench.ratio_rows).
                        Home trials with no ratio for their family and precision are summed in
                        training_home_h instead (their own unit, shown beside the A100 hours);
                        null when a trial's device is unknown, so a partial sum never shows as
                        the total. A home trial logged as 'auto' ran at fp16. FINISHED trials
                        only. cost_ratios.parquet holds the measured ratios themselves.
    training_cpu_h      TF-IDF only (it trains on the processor): tf1 to tf3 from the logged fit
                        times (mean per CV fold x folds), each stage's timed trials scaled to all
                        its trials, so the hours compare with the transformers' every-trial sums;
                        training_cpu_logged_h is the timed trials alone. From the trimmed mirror,
                        with training_devices and training_source_date (the mirror's staging
                        date). The per-target TF-IDF
                        experiment only: the shared-vectorizer arm is a different design, in its
                        own experiment, and is not counted.
    memory_gb           peak GPU memory of the carried recipe in training (peak_vram), decimal
                        GB (1e9 bytes); the logged peak_vram_mb is in units of 2**20 bytes
    latency_*_ms        median and 95th percentile per prediction at batch sizes 1 and 32, as
                        latency_bench logged them on the promoted run (CPU preferred)
    params_m            parameters in millions (latency_bench for a transformer, the pickled
                        pipeline for TF-IDF), heads included
    file_mb             size of the model file(s) under checkpoints/, MB: for the specialists the
                        combiner and every specialist_<head>.pt it loads

A design with one model per target (specialists, TF-IDF) is summed over its models for file size,
parameters and latency: serving one ticket needs all of them.

and, for the reader, n_trials, n_unconverted and latency_device. A measure that has not been
measured yet stays null and the notebook prints it as pending. Read-only on MLflow; the training
sum and the recipe memory read the trial store, latency the eval runs, footprint the checkpoints.
Run through scripts/precompute_hpo_cache.py: `--only findings`.
"""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import polars as pl

from src.schema.mlflow_naming import ARCH_PREFIX, arch_of_stage
from src.schema.staged_columns import check_columns

TRANSFORMER_FAMILIES = ("mbert", "xlmr", "byt5")
TRAINING_PHASES = ("1", "2", "3")
# What a home trial logged as 'auto' ran at: the GTX 1660 Ti has no bf16 (resolve_precision).
HOME_AUTO_PRECISION = "fp16"
# peak_vram_mb is torch.cuda.max_memory_allocated / 2**20; the cost table reports 1e9 bytes.
BYTES_PER_LOGGED_MB = 2**20
BYTES_PER_GB = 10**9
KEYS = ("corpus", "family", "stage")


def _phase4_stage(arch: str) -> str:
    return f"{ARCH_PREFIX[arch]}4"


def ratio_by_precision(pairs: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], float]:
    """(family, home precision) -> home seconds over A100 seconds per unit of work, the median
    over the bench's matched cells (ratio_rows); a Colab-only cell (ByT5) has no ratio."""
    by: dict[tuple[str, str], list[float]] = {}
    for p in pairs:
        if p.get("time_ratio") is not None and p.get("home_precision"):
            by.setdefault((p["family"], p["home_precision"]), []).append(float(p["time_ratio"]))
    return {k: statistics.median(v) for k, v in by.items()}


def training_rows(trials: pl.DataFrame, ratios: Mapping[tuple[str, str], float]) -> list[dict]:
    """One row per (corpus, family, phase-four stage) from a trial frame with model_family,
    stage, corpus, device ('colab' / 'local' / other), precision and elapsed_seconds."""
    if trials.is_empty():
        return []
    t = trials.filter(
        pl.col("elapsed_seconds").is_not_null()
        & pl.col("stage").str.slice(2).is_in(list(TRAINING_PHASES))
        & pl.col("model_family").is_in(list(TRANSFORMER_FAMILIES))
    )
    rows = []
    for (corpus, family, stage), part in sorted(
        t.with_columns(pl.col("stage").map_elements(lambda s: _phase4_stage(arch_of_stage(s)), return_dtype=pl.Utf8))
        .group_by("corpus", "model_family", "stage"), key=lambda g: g[0],
    ):
        # Home trials with no measured ratio for their family and precision (ByT5's frozen-encoder
        # sweep of June) are summed in their own unit beside the A100 hours, never converted with
        # another family's ratio (user decision, 19 Nov 2026). A trial whose device is unknown
        # cannot be placed either way and leaves the A100 total pending.
        total, home_h, n_home, n_unknown = 0.0, 0.0, 0, 0
        for r in part.iter_rows(named=True):
            hours = r["elapsed_seconds"] / 3600
            if r["device"] == "colab":
                total += hours
            elif r["device"] != "local":
                n_unknown += 1
            else:
                precision = HOME_AUTO_PRECISION if r["precision"] == "auto" else r["precision"]
                ratio = ratios.get((family, precision))
                if ratio is None:
                    home_h, n_home = home_h + hours, n_home + 1
                else:
                    total += hours / ratio
        rows.append({"corpus": corpus, "family": family, "stage": stage, "n_trials": part.height,
                     "n_unconverted": n_home + n_unknown, "training_home_h": home_h if n_home else None,
                     "training_a100_h": None if n_unknown else total})
    return rows


# A stage's timed trials stand for its untimed ones only when they ran the same kind of
# work: the share of each classifier family and of n-gram ranges of 2 or more may differ by at
# most this much between them (decided 19 Nov 2026; the bug reports' tf1 and tf2 sweeps differ
# by 0.77 and 0.64, the helpdesk ones by at most 0.08).
REPRESENTATIVE_GAP = 0.25
_DRIVERS = ("clf_nb_sgd", "clf_logreg", "clf_svc", "ngram_ge2")


def _largest_gap(stage_part: pl.DataFrame) -> float:
    """The largest difference in a fit-time driver's share between timed and untimed trials."""
    timed = stage_part.filter(pl.col("trial_s").is_not_null())
    untimed = stage_part.filter(pl.col("trial_s").is_null())
    if timed.is_empty() or untimed.is_empty():
        return 0.0
    return max(abs(float(timed[c].mean() or 0) - float(untimed[c].mean() or 0)) for c in _DRIVERS
               if c in stage_part.columns) if any(c in stage_part.columns for c in _DRIVERS) else 0.0


def tfidf_training_rows(trials: pl.DataFrame) -> list[dict]:
    """TF-IDF's processor hours per corpus over tf1 to tf3 (no ratio: the GPU bench does not
    apply). A trial's time is its logged fit time, the mean over its CV folds (`fit_seconds`)
    times its folds (`cv_splits`); only part of the trials logged it, so each stage counts its
    timed trials' mean times all its trials (training_cpu_h, scaled), with the sum of the timed
    trials alone beside it (training_cpu_logged_h). Fit time leaves out scoring, so both sit a
    little under the processor time. When any stage's timed trials are unrepresentative (a
    driver share differs by more than REPRESENTATIVE_GAP), the corpus's total is not resolvable:
    training_cpu_h stays null and the logged sum is shown as a lower bound. Null both when no
    trial of the corpus is timed; the notebook then prints CPU without a number. `trials` has
    corpus, stage, device, fit_seconds, cv_splits and the 0/1 driver columns of _DRIVERS."""
    if trials.is_empty():
        return []
    t = trials.filter(pl.col("stage").is_in([f"tf{p}" for p in TRAINING_PHASES])).with_columns(
        (pl.col("fit_seconds") * pl.col("cv_splits")).alias("trial_s"))
    rows = []
    for (corpus,), part in sorted(t.group_by("corpus"), key=lambda g: g[0]):
        timed = part.filter(pl.col("trial_s").is_not_null())
        scaled = logged = gap = 0.0
        for (_stage,), stage_part in part.group_by("stage"):
            stage_timed = stage_part.filter(pl.col("trial_s").is_not_null())
            if stage_timed.height:
                logged += float(stage_timed["trial_s"].sum())
                scaled += float(stage_timed["trial_s"].mean()) * stage_part.height
            gap = max(gap, _largest_gap(stage_part))
        devices = ", ".join(f"{d}:{n}" for d, n in sorted(Counter(timed["device"].to_list()).items()))
        rows.append({"corpus": corpus, "family": "tfidf", "stage": "tf4", "n_trials": part.height,
                     "n_unconverted": part.height - timed.height, "training_driver_gap": gap,
                     "training_cpu_h": scaled / 3600 if timed.height and gap <= REPRESENTATIVE_GAP else None,
                     "training_cpu_logged_h": logged / 3600 if timed.height else None,
                     "training_devices": devices or None})
    return rows


def memory_rows(vram: pl.DataFrame) -> list[dict]:
    """model_peak_vram.recipe_peak_vram rows (carried recipe, sh3 / uh1) as phase-four designs, in GB."""
    if vram.is_empty():
        return []
    return [{"corpus": r["corpus"], "family": r["model_family"], "stage": _phase4_stage(r["arch"]),
             "memory_gb": None if r.get("peak_vram_mb") is None
             else r["peak_vram_mb"] * BYTES_PER_LOGGED_MB / BYTES_PER_GB}
            for r in vram.iter_rows(named=True)]


def latency_rows(logged: Sequence[Mapping[str, Any]], prefer: str = "cpu") -> list[dict]:
    """latency_bench.logged_rows per design, on `prefer` where measured there, else the other
    device; a TF-IDF pipeline per target is summed into its design (the designs predict every
    target, one pipeline each)."""
    by: dict[tuple, dict[str, list[Mapping[str, Any]]]] = {}
    for r in logged:
        if not r.get("arch") or not r.get("family"):
            continue
        key = (r["corpus"], r["family"], _phase4_stage(r["arch"]))
        by.setdefault(key, {}).setdefault(r["device"], []).append(r)
    out = []
    for key, devices in sorted(by.items()):
        device = prefer if prefer in devices else sorted(devices)[0]
        rows = devices[device]
        row: dict[str, Any] = dict(zip(KEYS, key), latency_device=device)
        for bs in (1, 32):
            for q in ("p50", "p95"):
                values = [r.get(f"{q}_ms_bs{bs}") for r in rows]
                row[f"latency_{bs}_{q}_ms"] = (
                    None if any(v is None for v in values) else float(sum(v for v in values if v is not None))
                )
        # A count of 0 is not a measurement (no model has none): latency rows logged before
        # model_footprint unwrapped ConvergenceTracking carry 0 for every TF-IDF pipeline. It reads
        # as missing, so the footprint's count fills it in cost_rows.
        counts = [r.get("param_count") or None for r in rows]
        row["params_m"] = None if any(c is None for c in counts) else sum(c for c in counts if c is not None) / 1e6
        out.append(row)
    return out


def specialist_entries(models: Sequence[Mapping[str, Any]], root: Path) -> list[dict]:
    """The specialist files a specialist design also loads to serve (assemble_ensemble_model):
    latency_bench.discover_models lists only its combiner (best_mean.pt of <family>_ensemble).
    One footprint-shaped row per head ({corpus, arch, family, head, path, artefact_bytes}); a
    specialist file that is missing gets artefact_bytes None, so its design's size stays pending
    rather than showing a partial sum."""
    # pylint: disable=import-outside-toplevel
    from src.config.model import resolve_head_families
    from src.schema.checkpoint_layout import specialist_checkpoint

    out = []
    for m in models:
        if m["arch"] != "independent":
            continue
        for head, family in resolve_head_families(m["corpus"], m["family"]).items():
            path = specialist_checkpoint(root, m["corpus"], family, head)
            out.append({"corpus": m["corpus"], "arch": "independent", "family": m["family"], "head": head,
                        "path": path, "artefact_bytes": path.stat().st_size if path.exists() else None})
    return out


def footprint_rows(footprint: Sequence[Mapping[str, Any]]) -> list[dict]:
    """model_footprint.footprint_row per model file, summed per design (a specialist design is
    its combiner plus one specialist per target, TF-IDF one pipeline per target); a TF-IDF
    pipeline also gives its parameter count. A file of unknown size leaves the sum null."""
    by: dict[tuple, list[Mapping[str, Any]]] = {}
    for r in footprint:
        by.setdefault((r["corpus"], r["family"], _phase4_stage(r["arch"])), []).append(r)
    out = []
    for key, rows in sorted(by.items()):
        sizes = [r.get("artefact_bytes") for r in rows]
        row: dict[str, Any] = dict(zip(KEYS, key),
                                   file_mb=None if any(s is None for s in sizes)
                                   else sum(s for s in sizes if s is not None) / 1e6)
        counts = [r.get("param_count") for r in rows]
        if key[1] == "tfidf" and all(c is not None for c in counts):
            row["params_m"] = sum(c for c in counts if c is not None) / 1e6
        out.append(row)
    return out


def cost_rows(*parts: Sequence[Mapping[str, Any]]) -> list[dict]:
    """The parts merged per (corpus, family, stage); a later part's non-null value fills a
    measure an earlier part left null (latency's parameter count before the footprint's)."""
    merged: dict[tuple, dict[str, Any]] = {}
    for part in parts:
        for r in part:
            row = merged.setdefault(tuple(r[k] for k in KEYS), {k: r[k] for k in KEYS})
            for k, v in r.items():
                if k not in KEYS and (row.get(k) is None):
                    row[k] = v
    return [merged[k] for k in sorted(merged)]


def _trial_frame(get_pg_connection) -> pl.DataFrame:
    """Every transformer trial of phases one to three with its device, precision and duration."""
    from src.tracking import trial_frames as tfr  # pylint: disable=import-outside-toplevel
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY  # pylint: disable=import-outside-toplevel

    stages = [f"{prefix}{p}" for prefix in ("sh", "uh") for p in TRAINING_PHASES]
    parts = []
    for family in TRANSFORMER_FAMILIES:
        frames = tfr.load_trial_pair_raw(get_pg_connection, EXPERIMENT_BY_FAMILY[family], {"stage": stages})
        if frames.runs.is_empty():
            continue
        wide = tfr.to_wide(tfr.TrialFrames(
            runs=frames.runs,
            metrics=frames.metrics.filter(pl.col("metric") == "elapsed_seconds"),
            params=frames.params.filter(pl.col("param") == "model__precision") if "param" in frames.params.columns
            else frames.params,
        ))
        del frames
        cols = {"run_id", "model_family", "stage", "corpus", "source_name", "elapsed_seconds",
                "param_model__precision"}
        wide = wide.select([c for c in wide.columns if c in cols])
        parts.append(wide.with_columns(
            pl.col("source_name").map_elements(tfr.device_label, return_dtype=pl.Utf8).alias("device")
            if "source_name" in wide.columns else pl.lit("unknown").alias("device"),
            (pl.col("param_model__precision").cast(pl.Utf8) if "param_model__precision" in wide.columns
             else pl.lit(None, dtype=pl.Utf8)).alias("precision"),
        ))
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


def mirror_staged_on(trim_dir: Path) -> Optional[str]:
    """The date the trimmed mirror was staged: stage_mlflow_trim rewrites partitions.parquet on
    every staging, so its modification date is the snapshot's. None when it is missing."""
    marker = Path(trim_dir) / "partitions.parquet"
    if not marker.exists():
        return None
    return date.fromtimestamp(marker.stat().st_mtime).isoformat()


def _tfidf_trial_frame(trim_dir: Path) -> pl.DataFrame:
    """Every TF-IDF trial of tf1 to tf3 with its device, its logged fit time (fit_seconds, the
    mean over its CV folds, summed over its targets: a trial has one) and its folds (cv_splits),
    from the trimmed MLflow mirror (stage_mlflow_trim): the live loader returns every metric of
    ~130k tf1 children and ran out of memory beside training; the mirror holds exactly these."""
    from src.tracking import trial_frames as tfr  # pylint: disable=import-outside-toplevel
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY  # pylint: disable=import-outside-toplevel

    exp = EXPERIMENT_BY_FAMILY["tfidf"]
    tables = tfr.TrialTables.from_dir(trim_dir, exp)
    parts = []
    for stage in (f"tf{p}" for p in TRAINING_PHASES):
        frames = tfr.load_trial_pair_raw(tables, exp, {"stage": stage})
        if frames.runs.is_empty():
            continue
        fit = frames.metrics.filter(pl.col("metric").str.contains(r"^fit_seconds__\w+__all__m$")).group_by(
            "run_id").agg(pl.col("value").sum().alias("fit_seconds"))
        folds = frames.params.filter(pl.col("param") == "cv_splits").select(
            "run_id", pl.col("value").cast(pl.Float64, strict=False).alias("cv_splits"))
        # What drives fit time, as 0/1 per trial: the classifier family (by the hyperparameter key
        # the trial carries) and an n-gram range reaching 2 or more.
        p = frames.params.filter(pl.col("param").is_in(["clf__alpha", "clf__C", "clf__estimator__C",
                                                         "tfidf__ngram_range"]))
        drivers = p.group_by("run_id").agg(
            (pl.col("param") == "clf__alpha").any().cast(pl.Int8).alias("clf_nb_sgd"),
            (pl.col("param") == "clf__C").any().cast(pl.Int8).alias("clf_logreg"),
            (pl.col("param") == "clf__estimator__C").any().cast(pl.Int8).alias("clf_svc"),
            ((pl.col("param") == "tfidf__ngram_range") & pl.col("value").str.contains(r"[2-9]\)"))
            .any().cast(pl.Int8).alias("ngram_ge2"),
        )
        runs = frames.runs.select(
            "run_id", "corpus", "stage",
            (pl.col("source_name").map_elements(tfr.device_label, return_dtype=pl.Utf8)
             if "source_name" in frames.runs.columns else pl.lit("unknown")).alias("device"),
        )
        del frames
        parts.append(runs.join(fit, on="run_id", how="left").join(folds, on="run_id", how="left")
                     .join(drivers, on="run_id", how="left").drop("run_id"))
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


def stage_cost(out_dir: Path, get_pg_connection=None, mlflow_client: Optional[Any] = None,
               trim_dir: Optional[Path] = None, transformer_training: bool = True) -> dict[str, int]:
    """Write cost.parquet (see the module docstring); every source that cannot be read leaves
    its measures null instead of failing the findings stage. `trim_dir`: the staged MLflow
    mirror the TF-IDF hours are read from (skipped when None). `transformer_training=False`
    leaves the transformers' training hours pending: their trial load is the stage's largest
    (about 4 GB), too much beside a training run."""
    # pylint: disable=import-outside-toplevel
    from src.config.model import ALL_CORPORA
    from src.evaluation import model_cost_bench as ccb
    from src.evaluation.model_peak_vram import recipe_peak_vram
    from src.tracking import latency_bench, model_footprint
    from src.tracking.mlflow_db import get_pg_connection as default_connection

    conn = get_pg_connection or default_connection
    client = mlflow_client
    if client is None:
        from src.tracking.mlflow_db import get_mlflow_client

        client = get_mlflow_client()
    parts: list[list[dict]] = []
    problems = []
    ratios: dict[tuple[str, str], float] = {}
    try:
        ratios = ratio_by_precision(ccb.ratio_rows(ccb.read_rows_mlflow(client)))
        print(f"  [findings/cost] time ratios {ratios or 'none logged yet'}")
        if transformer_training:
            parts.append(training_rows(_trial_frame(conn), ratios))
        else:
            print("  [findings/cost] transformer training hours left pending (not loaded in this run)")
    except Exception as exc:  # noqa: BLE001 - one unreadable source leaves its measures pending
        problems.append(f"training: {exc!r}")
    try:
        if trim_dir is not None:
            # The mirror's staging date goes with the figure, so an older mirror is never read as final.
            staged_on = mirror_staged_on(trim_dir)
            parts.append([dict(r, training_source_date=staged_on)
                          for r in tfidf_training_rows(_tfidf_trial_frame(trim_dir))])
    except Exception as exc:  # noqa: BLE001
        problems.append(f"tfidf training: {exc!r}")
    try:
        parts.append(latency_rows(latency_bench.logged_rows(client)))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"latency: {exc!r}")
    try:
        parts.append(memory_rows(recipe_peak_vram(conn)))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"memory: {exc!r}")
    try:
        from utils.paths import CHECKPOINTS_DIR

        models = latency_bench.discover_models(ALL_CORPORA)
        parts.append(footprint_rows([model_footprint.footprint_row(m) for m in models]
                                    + specialist_entries(models, CHECKPOINTS_DIR)))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"footprint: {exc!r}")
    for p in problems:
        print(f"  [findings/cost] not read: {p}")
    rows = cost_rows(*parts)
    out_dir.mkdir(parents=True, exist_ok=True)
    cost = pl.DataFrame(rows, infer_schema_length=None)
    check_columns("cost", cost.columns)  # an export ships the file
    cost.write_parquet(out_dir / "cost.parquet")
    # The measured speed of the same training step on both GPUs (compute_cost_bench), which the
    # notebook shows beside the table: one row per family and home precision.
    speeds = pl.DataFrame([{"family": f, "home_precision": p, "ratio": r} for (f, p), r in sorted(ratios.items())],
                          schema={"family": pl.Utf8, "home_precision": pl.Utf8, "ratio": pl.Float64})
    check_columns("cost_ratios", speeds.columns)
    speeds.write_parquet(out_dir / "cost_ratios.parquet")
    return {"cost": len(rows), "cost_ratios": len(ratios)}
