"""
findings_assistant.py: the assistant's (MQ1) tables of the findings notebook (eda/findings.py),
staged beside findings_phase4.py's phase-four tables.

    stage_assistant(out_dir, kpi_dir, es_rows)   the assistant (MQ1):
        kpi_outcomes     per level of what the scripted customer knows and way of releasing the
                         text: conversations completed without a question, completed after one,
                         submitted manually, and targets asked per conversation
        kpi_labels       KPI 3 per level, release and target over every ticket: macro precision
                         and accuracy of the final labels, and the share with all three correct
        kpi_coverage     per target: conversations asked about it and those where the customer
                         confirmed an option (for a customer who knows every answer, the share of
                         questions whose correct label was among the three options offered)
        kpi_turns        KPI 2: completed conversations per number of turns, with or without a
                         question
        kpi_backends     Appendix E's outcomes per classifier (backend_rows)
        threshold_curves Figure E1's curves (agent_thresholds) with the thresholds in use and
                         the knees marked; threshold_rows.json holds the development rows (gold
                         labels, predicted label, confidence and probabilities, no identifiers),
                         so the notebook can score thresholds a reader picks with the same code

The KPI tables come from the per-conversation CSVs of the frozen agent test run (labels and
outcomes only, no ticket text). Their measures follow src/evaluation/agent_kpi_summary.py, which
is not imported here because it loads the assistant's live configuration at import time. The
threshold tables come from the classifier probabilities logged under agent_eval
(agent_dev_probs).

Read-only. Run through scripts/precompute_hpo_cache.py: `--only findings`.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import polars as pl

from src.evaluation import agent_dev_probs
from src.evaluation.agent_thresholds import (
    ENTROPY_CUTOFF,
    HEADS,
    MARGIN_CUTOFF,
    THRESHOLD_GRID,
    THRESHOLDS_IN_USE,
    Row,
    macro_precision,
    threshold_tradeoff,
)
from src.evaluation.findings_phase4 import _write, _write_source
from src.evaluation.model_cells import BOOT_SEED, N_BOOT
from src.schema.agent_eval import KPI_HEADS
from src.schema.display_names import ALPHA, KPI_LEVELS
from utils.paths import DATA_DIR
# The agent test run the thesis reports (Table 10: the repeat on the code of 27 Nov with the XLM-R
# classifier of agent_dev_probs.REPORTED_CLASSIFIER_RUN_ID and its thresholds of 17 Nov): one
# folder per level of what the scripted customer knows, each with a per-conversation CSV
# (scenarios_*.csv) for all three ways of releasing the text.
KPI_RUN_DIR = DATA_DIR / "agent" / "evaluation" / "2026-11-27" / "rerun_today" / "xlmr" / "test"
# The classifier runs of Appendix E's table, first complete run per backend wins: the repeats
# on the code of 27 Nov (XLM-R, mBERT, TF-IDF), then the folder of the 17 Nov runs, which also
# holds ByT5's descriptive run of 27 Nov.
KPI_BACKEND_DIRS = (
    KPI_RUN_DIR.parent.parent,
    DATA_DIR / "agent" / "evaluation" / "2026-11-13" / "backends",
)
ALL_VARIANTS = "all"  # the three ways of releasing the text pooled, as Table 10 reports them


# ---------------------------------------------------------------------------
# The assistant (MQ1): KPIs of the frozen test run, the threshold trade-off
# ---------------------------------------------------------------------------


def _flag(column: str) -> pl.Expr:
    """A True/False CSV column as a boolean, whether polars read it as text or as booleans."""
    return pl.col(column).cast(pl.Utf8).str.to_lowercase() == "true"


def _target_flags(column: str, prefix: str) -> list[pl.Expr]:
    """One boolean per target: whether the space-separated `column` names it."""
    words = pl.concat_str([pl.lit(" "), pl.col(column).fill_null(""), pl.lit(" ")])
    return [words.str.contains(f" {h} ", literal=True).alias(f"{prefix}_{h}") for h in KPI_HEADS]


def kpi_gold(level_dir: Path, heads: Sequence[str] = KPI_HEADS) -> pl.DataFrame:
    """The correct label per target of every conversation in one level folder of an agent run,
    from the run's own record (logs/partial_results_*.jsonl; the per-conversation CSV carries only
    whether a label is correct): scenario_id, instruction_variant and gold_<head>."""
    (path,) = sorted((level_dir / "logs").glob("partial_results_*.jsonl"))
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pl.DataFrame(
        {
            "scenario_id": [str(r["scenario_id"]) for r in records],
            "instruction_variant": [r["instruction_variant"] for r in records],
            **{f"gold_{h}": [(r.get("gold") or {}).get(h) for r in records] for h in heads},
        },
        schema={"scenario_id": pl.Utf8, "instruction_variant": pl.Utf8, **{f"gold_{h}": pl.Utf8 for h in heads}},
    )


def with_kpi_gold(frame: pl.DataFrame, level_dir: Path, heads: Sequence[str] = KPI_HEADS) -> pl.DataFrame:
    """`frame` (one row per conversation, with scenario_id and instruction_variant) with
    gold_<head> joined from kpi_gold, in its own row order. Fails when a conversation has no record."""
    joined = frame.with_columns(pl.col("scenario_id").cast(pl.Utf8)).join(
        kpi_gold(level_dir, heads), on=["scenario_id", "instruction_variant"], how="left", maintain_order="left"
    )
    if joined.height != frame.height or joined[f"gold_{heads[0]}"].null_count():
        raise ValueError(f"{level_dir}: the run's record does not cover every conversation once")
    return joined


def load_kpi_conversations(run_dir: Path = KPI_RUN_DIR) -> pl.DataFrame:
    """One row per conversation of every level: outcome, turns, the targets asked about and
    confirmed, and per target the final label, the correct label and whether it is correct. No
    ticket text and no scenario identifier leave this function."""
    frames = []
    for level in KPI_LEVELS:
        (path,) = sorted((run_dir / level).glob("scenarios_*.csv"))
        raw = with_kpi_gold(pl.read_csv(path, infer_schema_length=None), run_dir / level)
        frames.append(
            raw.select(
                pl.lit(level).alias("level"),
                pl.col("instruction_variant").alias("variant"),
                pl.col("terminal_state"),
                pl.col("turns_used").cast(pl.Int64).alias("turns"),
                # the ticket's position among the level's tickets, for the ticket bootstrap of kpi_tables
                (pl.col("scenario_id").str.extract(r"(\d+)$").cast(pl.Int64).rank("dense") - 1).cast(pl.Int64).alias("ticket"),
                *_target_flags("asked_heads", "asked"),
                *_target_flags("confirmed_heads", "confirmed"),
                *[pl.col(f"predicted_{h}").cast(pl.Utf8) for h in KPI_HEADS],
                *[pl.col(f"gold_{h}") for h in KPI_HEADS],
                *[_flag(f"correct_{h}").alias(f"correct_{h}") for h in KPI_HEADS],
            )
        )
    return pl.concat(frames)


def _groups(conv: pl.DataFrame):
    """(level, variant, rows) for every level, each release variant and all variants pooled."""
    for level in KPI_LEVELS:
        here = conv.filter(pl.col("level") == level)
        for variant in [*sorted(set(here["variant"].to_list())), ALL_VARIANTS]:
            yield level, variant, here if variant == ALL_VARIANTS else here.filter(pl.col("variant") == variant)


def kpi_macro_precision(rows: pl.DataFrame, head: str, every_class: bool = True) -> float:
    """KPI 3 of one target over `rows`, the conversations that carry a label for it.

    every_class=True (the thesis since 1 Dec 2026): the classifiers' macro precision (Section 5.6,
    agent_thresholds.macro_precision), over every class among the correct labels (gold_<head>,
    load_kpi_conversations / with_kpi_gold) and the predictions, a class never predicted counting
    as 0. every_class=False: agent_kpi's earlier definition, the mean over the classes predicted at
    least once of the share of their predictions that are correct (the backend rule of 13 Nov was
    fixed on it)."""
    labelled = rows.filter(pl.col(f"predicted_{head}").is_not_null())
    if not every_class:
        per_class = labelled.group_by(f"predicted_{head}").agg(pl.col(f"correct_{head}").mean().alias("p"))
        return float(per_class["p"].mean())
    if f"gold_{head}" not in rows.columns:
        raise ValueError(f"every_class needs gold_{head}: load the rows with load_kpi_conversations or with_kpi_gold")
    pairs = list(zip(labelled[f"predicted_{head}"].to_list(), labelled[f"gold_{head}"].to_list()))
    return macro_precision(pairs, {p for p, _ in pairs} | {g for _, g in pairs if g is not None})


def _share_interval(flags: pl.Series, weights: np.ndarray) -> tuple[float, float]:
    """95 % percentile interval of a share under the ticket weights of each bootstrap round."""
    draws = (weights @ flags.cast(pl.Float64).to_numpy()) / weights.sum(axis=1)
    return float(np.quantile(draws, ALPHA / 2)), float(np.quantile(draws, 1 - ALPHA / 2))


def kpi_precision_draws(rows: pl.DataFrame, head: str, weights: np.ndarray, every_class: bool = True) -> np.ndarray:
    """kpi_macro_precision under each round's conversation weights (`weights`: rounds x rows): a
    class counts in a round when it occurs there, among the predictions (every_class=False) or
    among the correct labels and the predictions (every_class=True, an unpredicted class as 0)."""
    predicted = rows[f"predicted_{head}"].fill_null("").to_numpy()
    # The earlier definition counts only predicted classes: the predictions stand in for the gold labels.
    gold = rows[f"gold_{head}"].fill_null("").to_numpy() if every_class else predicted
    correct = rows[f"correct_{head}"].cast(pl.Float64).to_numpy()
    labelled = predicted != ""
    total, present = np.zeros(len(weights)), np.zeros(len(weights))
    for label in sorted(set(predicted[labelled]) | set(gold[labelled])):
        mask = labelled & (predicted == label)
        n = weights[:, mask].sum(axis=1)
        occurs = weights[:, mask | (labelled & (gold == label))].sum(axis=1) > 0
        total += np.divide(weights[:, mask] @ correct[mask], n, out=np.zeros_like(n), where=n > 0) * occurs
        present += occurs
    return total / np.maximum(present, 1)


def _precision_interval(rows: pl.DataFrame, head: str, weights: np.ndarray, every_class: bool = True) -> tuple[float, float]:
    """The same interval for kpi_macro_precision, from kpi_precision_draws."""
    draws = kpi_precision_draws(rows, head, weights, every_class)
    return float(np.quantile(draws, ALPHA / 2)), float(np.quantile(draws, 1 - ALPHA / 2))


def kpi_tables(conv: pl.DataFrame, n_boot: int = N_BOOT, every_class: bool = True) -> dict[str, list[dict]]:
    """The four KPI tables of stage_assistant from load_kpi_conversations' rows. The completed
    share and the label measures carry 95 % bootstrap intervals over the tickets (`n_boot` rounds,
    one draw of ticket weights for every cell; pooled, a ticket carries its release styles along).
    `every_class` selects KPI 3's definition (kpi_macro_precision)."""
    # Lazy: stats_utils loads statsmodels.
    from src.evaluation.stats_utils import boot_weights  # pylint: disable=import-outside-toplevel

    asked_any = pl.any_horizontal([pl.col(f"asked_{h}") for h in KPI_HEADS])
    drawn = boot_weights(np.random.default_rng(BOOT_SEED), n_boot, int(conv["ticket"].max()) + 1)
    outcomes, labels, coverage, turns = [], [], [], []
    for level, variant, rows in _groups(conv):
        weights = drawn[:, rows["ticket"].to_numpy()]
        completed = rows.filter(pl.col("terminal_state") == "dispatched")
        completed_low, completed_high = _share_interval(rows["terminal_state"] == "dispatched", weights)
        outcomes.append(
            {
                "level": level,
                "variant": variant,
                "n": rows.height,
                "completed_unasked": completed.filter(~asked_any).height,
                "completed_asked": completed.filter(asked_any).height,
                "manual": rows.filter(pl.col("terminal_state") == "dispatched_manual").height,
                "targets_asked": float(rows.select(pl.sum_horizontal([pl.col(f"asked_{h}") for h in KPI_HEADS]).mean()).item()),
                "completed_low": completed_low,
                "completed_high": completed_high,
            }
        )
        for h in KPI_HEADS:
            low, high = _precision_interval(rows, h, weights, every_class)
            acc_low, acc_high = _share_interval(rows[f"correct_{h}"], weights)
            labels.append({"level": level, "variant": variant, "head": h, "macro_precision": kpi_macro_precision(rows, h, every_class),
                           "accuracy": float(rows[f"correct_{h}"].mean()), "precision_low": low, "precision_high": high,
                           "accuracy_low": acc_low, "accuracy_high": acc_high})
        all_correct = rows.select(pl.all_horizontal([pl.col(f"correct_{h}") for h in KPI_HEADS]).alias("all"))["all"]
        acc_low, acc_high = _share_interval(all_correct, weights)
        labels.append({"level": level, "variant": variant, "head": "all", "macro_precision": None, "accuracy": float(all_correct.mean()),
                       "precision_low": None, "precision_high": None, "accuracy_low": acc_low, "accuracy_high": acc_high})
        coverage += [
            {
                "level": level,
                "variant": variant,
                "head": h,
                "asked": int(rows[f"asked_{h}"].sum()),
                "confirmed": int(rows.filter(pl.col(f"asked_{h}"))[f"confirmed_{h}"].sum()),
            }
            for h in KPI_HEADS
        ]
        counted = completed.with_columns(asked_any.alias("asked")).group_by("asked", "turns").len("n")
        turns += [{"level": level, "variant": variant, **r} for r in counted.sort("asked", "turns").to_dicts()]
    return {"kpi_outcomes": outcomes, "kpi_labels": labels, "kpi_coverage": coverage, "kpi_turns": turns}


def _run_thresholds(run_dir: Path) -> dict[str, float]:
    """The thresholds an agent run used, read from its scenarios file name
    (`..._entropy_threshold-0.7_margin_threshold-0.15_priority-0.6_queue-0.5_type-0.6.csv`)."""
    (path,) = sorted((run_dir / KPI_LEVELS[0]).glob("scenarios_*.csv"))
    # A key starts after "_": a cost-gate run's `temperature.type-1.39` is not the type threshold.
    keys = "|".join(("entropy_threshold", "margin_threshold", *KPI_HEADS))
    pairs = re.findall(rf"(?<=_)({keys})-([0-9.]+?)(?=_|\.csv$)", path.name)
    return {key: float(value) for key, value in pairs}


def backend_rows(backends_dir: Path | Sequence[Path], split: str = "test") -> list[dict]:
    """Appendix E's table of outcomes per classifier: for every backend folder under
    `backends_dir` whose `split` run holds one scenarios file per level, the pooled outcomes and
    label quality per level (kpi_tables on load_kpi_conversations, as for the reported run), with
    the thresholds that run used and the folder it came from. Given several folders, the first
    complete run of each backend wins (KPI_BACKEND_DIRS: the repeats of 27 Nov before the
    folder of the 17 Nov runs). A backend whose run is not complete is left out."""
    rows, seen = [], set()
    for root in [backends_dir] if isinstance(backends_dir, Path) else list(backends_dir):
        for backend in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
            if backend.name in seen:
                continue
            run = backend / split
            if not all(len(list((run / level).glob("scenarios_*.csv"))) == 1 for level in KPI_LEVELS):
                continue
            seen.add(backend.name)
            rows += _backend_run_rows(backend.name, run, "/".join(root.parts[-2:]))
    return rows


def _backend_run_rows(backend: str, run: Path, source: str) -> list[dict]:
    """One backend run's rows of backend_rows, one per level, pooled over the release variants."""
    tables = kpi_tables(load_kpi_conversations(run))
    labels = {(r["level"], r["head"]): r for r in tables["kpi_labels"] if r["variant"] == ALL_VARIANTS}
    thresholds = _run_thresholds(run)
    return [
        {
            "backend": backend, "source": source, "level": o["level"], "n": o["n"],
            "completed": (o["completed_unasked"] + o["completed_asked"]) / o["n"], "manual": o["manual"] / o["n"],
            **{f"precision_{h}": labels[(o["level"], h)]["macro_precision"] for h in KPI_HEADS},
            **{f"accuracy_{h}": labels[(o["level"], h)]["accuracy"] for h in KPI_HEADS},
            "all_correct": labels[(o["level"], "all")]["accuracy"],
            **{f"threshold_{k}": v for k, v in thresholds.items()},
        }
        for o in tables["kpi_outcomes"] if o["variant"] == ALL_VARIANTS
    ]


def threshold_tables(rows: Sequence[Row]) -> tuple[list[dict], list[dict], dict]:
    """(Figure E1's curve points, the development rows stripped to what scoring a threshold
    reads, the knees and joint shares) from threshold_tradeoff on the development rows."""
    result = threshold_tradeoff(rows)
    curves = [
        {
            "head": h,
            "threshold": p.threshold,
            "share_accepted": p.share_accepted,
            "macro_precision": p.macro_precision,
            "accuracy": p.accuracy,
        }
        for h in HEADS
        for p in result.curves[h]
    ]
    stripped = [
        {
            "gold": {h: r["gold"][h] for h in HEADS},
            "pred": {h: {k: r["pred"][h].get(k) for k in ("label", "confidence", "probs")} for h in HEADS},
        }
        for r in rows
    ]
    source = {
        "n_rows": result.n_rows,
        "grid": list(THRESHOLD_GRID),
        "thresholds_in_use": THRESHOLDS_IN_USE,
        "entropy_cutoff": ENTROPY_CUTOFF,
        "margin_cutoff": MARGIN_CUTOFF,
        "knees": result.knees,
        "knees_accuracy": result.knees_accuracy,
        "clear_shares": result.clear_shares,
    }
    return curves, stripped, source


def stage_assistant(
    out_dir: Path, kpi_dir: Path = KPI_RUN_DIR, es_rows: Optional[Sequence[Row]] = None
) -> dict[str, int]:
    """Write the assistant's tables to `out_dir`; returns rows per table. `es_rows` are the
    development rows of the classifier's probabilities on the early-stopping subset, by default
    read from MLflow (agent_dev_probs.load_dev_rows, the reported classifier's run); with none
    logged, the threshold tables are left out."""
    if es_rows is None:
        es_rows = agent_dev_probs.load_dev_rows(
            classifier_run_id=agent_dev_probs.REPORTED_CLASSIFIER_RUN_ID
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {name: _write(rows, out_dir / f"{name}.parquet") for name, rows in kpi_tables(load_kpi_conversations(kpi_dir)).items()}
    # Every classifier run on the same scenarios (Appendix E): KPI_BACKEND_DIRS for the reported run,
    # otherwise the folder that holds kpi_dir's backend (<backends>/<backend>/test).
    backend_dirs = KPI_BACKEND_DIRS if kpi_dir == KPI_RUN_DIR else (kpi_dir.parent.parent,)
    backends = [{k: v for k, v in r.items() if k != "source"} for r in backend_rows(backend_dirs, kpi_dir.name)]
    counts["kpi_backends"] = _write(backends, out_dir / "kpi_backends.parquet")
    source: dict[str, Any] = {"staged_on": date.today().isoformat(), "kpi_run": "/".join(kpi_dir.parts[-3:])}
    if es_rows:
        curves, stripped, source["thresholds"] = threshold_tables(es_rows)
        counts["threshold_curves"] = _write(curves, out_dir / "threshold_curves.parquet")
        (out_dir / "threshold_rows.json").write_text(json.dumps(stripped), encoding="utf-8")
        counts["threshold_rows"] = len(stripped)
    source["rows"] = counts
    _write_source(source, out_dir / "assistant_source.json")
    return counts
