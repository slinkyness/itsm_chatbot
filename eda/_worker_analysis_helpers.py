"""eda/worker_analysis.py's helpers: the HPO phase summary and the presentation state
its sections share.

- `phase_summary` / `PHASE_SUMMARY_SCHEMA` / `next_phase`: one stage's phase as one row
  per (stage, family, corpus, target): what was swept, the trial count, the best observed
  trial and its configuration, what the next phase pinned, and the compute time.
  scripts/precompute_hpo_cache.py writes it from the trimmed MLflow mirror
  (`stage_phase_summary`, `parent_reasons`); the notebook only reads that table.
- `with_base_family`: the combiner phases' "<family>-ensemble" runs under their family.
- `selection_scores`: one stage's trial scores on the metric each trial was chosen on.
- `PHASE_ORDER` / `FAMILY_ORDER` / `FAMILY_LABELS`: the fixed category orders.
- `overview_chart` / `cost_chart` / `trial_distribution_chart`: the sections' charts, drawn
  with the forms of _chart_forms.py (annotated matrix, bars from zero, strip), one colour per
  model family (src/schema/display_names.py).

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair, polars; first-party eda/_chart_forms.py, eda/_chart_helpers.py,
src/schema/{display_names,hp_registry,hpo_report,mlflow_naming,cohort,corpus}.py,
src/tracking/{hp_log_format,trial_frames}.py, src/config/{etl,model}.py, utils/paths.py.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import _chart_forms as cf
import altair as alt
import polars as pl

from src.schema.display_names import CORPUS_NAMES, FAMILY_COLOURS, FAMILY_LABELS, FAMILY_ORDER, HEAD_NAMES
from src.schema.hp_registry import HP_REGISTRY, PRIOR_STAGE
from src.schema.hpo_report import TrialFrames
from src.schema.mlflow_naming import HEAD_GLOBAL, NON_HP_PARAMS, metric_key
from src.tracking.hp_log_format import format_stored
from src.tracking.trial_frames import TrialTables, device_label, load_trial_pair_raw

# --------------------------------------------------------------------------------------
# phase summary
# --------------------------------------------------------------------------------------

# Phase order every table and chart uses. sh4 is left out: it promotes a phase-3 winner
# and logs no score (only param_count), so it is not a sweep to summarise.
PHASE_ORDER: tuple[str, ...] = ("tf1", "tf2", "tf3", "sh1", "sh2", "sh3", "uh1", "uh2", "uh3")

_TARGET_METRIC = "f1"
_ELAPSED = "elapsed_seconds"
INHERITED_REASON = "inherited_config_reason"
# The specialists' combiner phases (uh2, uh3) log model_family "<family>-ensemble".
_ENSEMBLE_SUFFIX = "-ensemble"

PHASE_SUMMARY_SCHEMA: dict[str, Any] = {
    "stage": pl.Utf8,
    "lineage": pl.Utf8,
    "model_family": pl.Utf8,
    "corpus": pl.Utf8,
    "target": pl.Utf8,
    "selected_by": pl.Utf8,
    "n_trials": pl.Int64,
    "n_sweeps": pl.Int64,
    "best_f1": pl.Float64,
    "median_f1": pl.Float64,
    "best_model_name": pl.Utf8,
    "best_run_id": pl.Utf8,
    "swept": pl.Utf8,
    "selected_config": pl.Utf8,
    "selected_from": pl.Utf8,
    "best_matches": pl.Utf8,
    "best_trial_config": pl.Utf8,
    "next_reason": pl.Utf8,
    "compute_hours": pl.Float64,
    "cost_source": pl.Utf8,
    "median_trial_sec": pl.Float64,
    "devices": pl.Utf8,
}


def next_phase(stage: str) -> str | None:
    """The phase that inherits this one's configuration (tf1 -> tf2), or None: from phase 3
    on, and for uh1, whose next phase tunes the combiner and inherits nothing from the
    specialists (hp_registry.PRIOR_STAGE)."""
    if len(stage) != 3 or not stage[2].isdigit() or int(stage[2]) >= 3:
        return None
    following = f"{stage[:2]}{int(stage[2]) + 1}"
    return following if PRIOR_STAGE.get(following) == stage else None


def with_base_family(frames: TrialFrames) -> TrialFrames:
    """The frames with the combiner phases' "-ensemble" bookkeeping suffix taken off
    model_family, so they share their family's label, colour and order. The one place the
    suffix is handled: every reader of trial frames here goes through it."""
    if frames.runs.is_empty():
        return frames
    runs = frames.runs.with_columns(pl.col("model_family").str.strip_suffix(_ENSEMBLE_SUFFIX))
    return replace(frames, runs=runs)


def _lineage(stage: str) -> str:
    return {"tf": "tfidf", "sh": "shared", "uh": "independent"}.get(stage[:2], "?")


def _registry_key_by_stored() -> dict[str, str]:
    return {entry.stored_name or key: key for key, entry in HP_REGISTRY.items()}


def _param_label(stored: str) -> str:
    """A stored param's short display name: HP_REGISTRY's log alias, else the name itself."""
    entry = HP_REGISTRY.get(_registry_key_by_stored().get(stored, stored))
    return (entry.log_alias if entry and entry.log_alias else None) or stored


def _swept_values(params: pl.DataFrame, run_ids: list[str]) -> pl.DataFrame:
    """(param, n_values) for every hyperparameter with more than one observed value."""
    if params.is_empty() or not run_ids:
        return pl.DataFrame(schema={"param": pl.Utf8, "n_values": pl.UInt32})
    return (
        params.filter(pl.col("run_id").is_in(run_ids) & ~pl.col("param").is_in(list(NON_HP_PARAMS)))
        .group_by("param")
        .agg(pl.col("value").drop_nulls().n_unique().alias("n_values"))
        .filter(pl.col("n_values") > 1)
        .sort("param")
    )


def _pinned_values(params: pl.DataFrame, run_ids: list[str]) -> dict[str, str]:
    """{param: value} for every param with exactly one observed value in these runs."""
    if params.is_empty() or not run_ids:
        return {}
    pinned = (
        params.filter(pl.col("run_id").is_in(run_ids) & pl.col("value").is_not_null())
        .group_by("param")
        .agg(pl.col("value").unique().alias("values"))
        .filter(pl.col("values").list.len() == 1)
    )
    return {row["param"]: row["values"][0] for row in pinned.iter_rows(named=True)}


def _same_value(a: str | None, b: str | None) -> bool:
    if a == b:
        return True
    try:
        return a is not None and b is not None and float(a) == float(b)
    except ValueError:
        return False


def _devices(runs: pl.DataFrame) -> str:
    """"local 120, colab 30": trial counts per machine (trial_frames.device_label)."""
    if runs.is_empty() or "source_name" not in runs.columns:
        return ""
    counts = (
        runs.select(pl.col("source_name").map_elements(device_label, return_dtype=pl.Utf8).alias("device"))
        .group_by("device")
        .len()
        .sort("device")
    )
    return ", ".join(f"{d} {n}" for d, n in counts.iter_rows())


def _cells(
    runs: pl.DataFrame, metric_cols: set[str], stage: str
) -> Iterator[tuple[str, str, str, str, pl.DataFrame]]:
    """(family, corpus, target, selected_by, rows) per summary cell of one stage.

    A shared-encoder stage (sh*) trains every head jointly and is selected on global F1, so
    its per-head rows report the global winner's head F1 (selected_by "global"). So is a
    specialists' combiner stage (uh2, uh3), whose runs carry head "all": one model over every
    head. TF-IDF and the specialists' own stage (tf*, uh1) train one pipeline per head,
    selected on that head's own F1.
    """
    global_col = metric_key(_TARGET_METRIC, HEAD_GLOBAL)
    head_cols = sorted(
        c for c in metric_cols
        if c.startswith(f"{_TARGET_METRIC}__") and c.endswith("__all__m") and c != global_col
    )
    for (family, corpus), group in runs.group_by(["model_family", "corpus"], maintain_order=True):
        combined = "head" in group.columns and set(group["head"].drop_nulls().unique().to_list()) == {"all"}
        if stage.startswith("sh") or combined:
            if global_col not in metric_cols:
                continue
            yield family, corpus, HEAD_GLOBAL, HEAD_GLOBAL, group
            for col in head_cols:
                if group[col].drop_nulls().len():
                    yield family, corpus, col.split("__")[1], HEAD_GLOBAL, group
        else:
            for head in sorted(group["head"].drop_nulls().unique().to_list()):
                if metric_key(_TARGET_METRIC, head) in metric_cols:
                    yield family, corpus, head, head, group.filter(pl.col("head") == head)


def _wide_metrics(frames: TrialFrames) -> pl.DataFrame:
    """runs plus only the f1__*__all__m and elapsed_seconds metrics, pivoted wide."""
    wanted = frames.metrics.filter(
        (pl.col("metric").str.starts_with(f"{_TARGET_METRIC}__") & pl.col("metric").str.ends_with("__all__m"))
        | (pl.col("metric") == _ELAPSED)
    )
    if wanted.is_empty():
        return frames.runs
    wide = wanted.group_by("run_id", "metric").agg(pl.col("value").max()).pivot(
        index="run_id", on="metric", values="value"
    )
    return frames.runs.join(wide, on="run_id", how="left")


def selection_scores(frames: TrialFrames) -> pl.DataFrame:
    """(model_family, corpus, target, value): every trial of one stage on the metric it was
    chosen on, by `_cells`' rule (global F1 for the shared encoder and the specialists'
    combiner phases, the head's own F1 otherwise)."""
    schema = {"model_family": pl.Utf8, "corpus": pl.Utf8, "target": pl.Utf8, "value": pl.Float64}
    parts: list[pl.DataFrame] = []
    if not frames.runs.is_empty():
        wide = _wide_metrics(with_base_family(frames))
        stage = wide["stage"][0]
        for family, corpus, target, selected_by, group in _cells(wide, set(wide.columns), stage):
            column = metric_key(_TARGET_METRIC, target)
            if target != selected_by or column not in group.columns:
                continue
            parts.append(
                group.select(
                    pl.lit(family, dtype=pl.Utf8).alias("model_family"),
                    pl.lit(corpus, dtype=pl.Utf8).alias("corpus"),
                    pl.lit(target, dtype=pl.Utf8).alias("target"),
                    pl.col(column).alias("value"),
                ).drop_nulls("value")
            )
    return pl.concat(parts) if parts else pl.DataFrame(schema=schema)


def _numeric_ranges(params: pl.DataFrame, run_ids: list[str]) -> dict[str, tuple[float, float]]:
    """{param: (min, max)} over these runs, for params whose every value is numeric."""
    if params.is_empty() or not run_ids:
        return {}
    ranges = (
        params.filter(pl.col("run_id").is_in(run_ids) & pl.col("value").is_not_null())
        .with_columns(pl.col("value").cast(pl.Float64, strict=False).alias("num"))
        .group_by("param")
        .agg(pl.col("num").null_count().alias("n_text"), pl.col("num").min().alias("lo"), pl.col("num").max().alias("hi"))
        .filter(pl.col("n_text") == 0)
    )
    return {row["param"]: (row["lo"], row["hi"]) for row in ranges.iter_rows(named=True)}


def _value_text(param: str, value: object) -> str:
    return format_stored({param: value if value is None else str(value)}).split("=", 1)[1]


def _selected(
    next_frames: TrialFrames,
    nxt_runs: pl.DataFrame,
    swept_names: list[str],
    best: dict[str, str | None],
) -> tuple[str, int, int]:
    """What the next phase's matching cell ran for each param swept here: the one value
    it held fixed ("alias=value"), or the range it swept again ("alias re-swept a..b").
    Also (k, n): how many of the n fixed values the best single trial here matches."""
    nxt_ids = nxt_runs["run_id"].to_list()
    pinned = _pinned_values(next_frames.params, nxt_ids)
    ranges = _numeric_ranges(next_frames.params, nxt_ids)
    resweep = dict(_swept_values(next_frames.params, nxt_ids).iter_rows())
    parts, k, n = [], 0, 0
    for param in swept_names:
        if param in pinned:
            parts.append(format_stored({param: pinned[param]}))
            n += 1
            k += int(_same_value(pinned[param], best.get(param)))
        elif param in ranges:
            lo, hi = ranges[param]
            parts.append(f"{_param_label(param)} re-swept {_value_text(param, lo)}..{_value_text(param, hi)}")
        elif param in resweep:
            parts.append(f"{_param_label(param)} re-swept ({resweep[param]} values)")
    return "; ".join(parts), k, n


def _common_reason(reasons: pl.DataFrame, parent_ids: list[str]) -> str:
    common = (
        reasons.filter(pl.col("parent_run_id").is_in(parent_ids))
        .group_by(INHERITED_REASON)
        .len()
        .sort(["len", INHERITED_REASON], descending=[True, False])
    )
    return (common[INHERITED_REASON][0] or "") if not common.is_empty() else ""


# One row per cell; every column is its own small derivation from the same group.
# pylint: disable-next=too-many-locals
def phase_summary(
    frames: TrialFrames,
    next_frames: TrialFrames | None = None,
    next_parent_reasons: pl.DataFrame | None = None,
    parent_elapsed: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """One stage's HPO phase as one row per (stage, family, corpus, target).

    `frames` is one stage's `load_trial_pair_raw` output (any number of families);
    `next_frames` is the next phase of the same lineage (`next_phase`), read for what was
    carried forward; `next_parent_reasons` is (parent_run_id, inherited_config_reason) for
    that next phase's parent runs, the reason its HPO stage logged for the inheritance;
    `parent_elapsed` is (parent_run_id, elapsed_seconds) for this stage's parent runs.

    - `swept`: params with more than one observed value in the cell (observed, not the
      declared space), with their value counts. Bookkeeping params (NON_HP_PARAMS) are out.
    - `best_f1`/`best_run_id`: the cell's trial with the highest validation F1 on
      `selected_by`'s metric (the observed argmax, not a promoted configuration; ties go to
      the earlier trial), among the trials that logged the `target` head too. `best_f1` is
      that trial's `target` F1.
    - `selected_config`: for each param swept here, the value the next phase (`next_phase`)
      held fixed in its matching cell, or the range it swept again. This is what the phase
      chose: the HPO stage's selection rules (margins over repeated trials) and launch
      decisions, not the argmax trial. Empty when the next phase has no runs in this
      snapshot, and for phase 3 (its promotion runs carry no params in the trimmed mirror);
      `selected_from` names the stage it was read from.
    - `best_matches`: "k of n": how many of those n fixed values the best single trial has.
    - `best_trial_config`: the swept params' values on the best single trial, kept for audit.
    - `compute_hours`: summed trial wall-clock time (elapsed_seconds), whatever the device;
      `cost_source` "trials". TF-IDF logs the time per sweep (parent run), not per trial,
      so its cells sum their sweeps' time instead (`cost_source` "sweeps").
      A shared-encoder stage's per-head rows repeat the global row's cost: sum only rows
      with target == selected_by.
    """
    if frames.runs.is_empty():
        return pl.DataFrame(schema=PHASE_SUMMARY_SCHEMA)
    frames = with_base_family(frames)
    next_frames = None if next_frames is None else with_base_family(next_frames)
    wide = _wide_metrics(frames).sort("start_time")
    stage = wide["stage"][0]
    has_next = next_frames is not None and not next_frames.runs.is_empty()
    has_reasons = next_parent_reasons is not None and not next_parent_reasons.is_empty()

    rows: list[dict[str, object]] = []
    for family, corpus, target, selected_by, group in _cells(wide, set(wide.columns), stage):
        select_col = metric_key(_TARGET_METRIC, selected_by)
        report_col = metric_key(_TARGET_METRIC, target)
        # A shared-encoder head row only counts trials that logged the head: older trials
        # logged global F1 alone, and their winner would leave the head cell empty.
        scored = group.filter(pl.col(select_col).is_not_null() & pl.col(report_col).is_not_null())
        if scored.is_empty():
            continue
        best = scored.sort(select_col, descending=True, maintain_order=True).row(0, named=True)

        swept = _swept_values(frames.params, scored["run_id"].to_list())
        best_params = dict(
            frames.params.filter(pl.col("run_id") == best["run_id"]).select("param", "value").iter_rows()
        )
        best_config = {p: best_params.get(p) for p in swept["param"] if p in best_params}

        selected, selected_from, matches, reason = "", "", "", ""
        if has_next:
            nxt = next_frames.runs.filter((pl.col("model_family") == family) & (pl.col("corpus") == corpus))
            if selected_by != HEAD_GLOBAL and "head" in nxt.columns:
                nxt = nxt.filter(pl.col("head") == target)
            if not nxt.is_empty():
                selected, k, n = _selected(next_frames, nxt, swept["param"].to_list(), best_config)
                selected_from = str(nxt["stage"][0]) if "stage" in nxt.columns else ""
                matches = f"{k} of {n}" if n else ""
            if has_reasons and not nxt.is_empty():
                reason = _common_reason(next_parent_reasons, nxt["parent_run_id"].unique().to_list())

        elapsed = scored[_ELAPSED].drop_nulls() if _ELAPSED in scored.columns else pl.Series(dtype=pl.Float64)
        cost_source = "trials" if elapsed.len() else ""
        hours = float(elapsed.sum()) / 3600 if elapsed.len() else None
        if hours is None and parent_elapsed is not None:
            sweeps = parent_elapsed.filter(
                pl.col("parent_run_id").is_in(scored["parent_run_id"].unique().to_list())
            )[_ELAPSED].drop_nulls()
            if sweeps.len():
                hours, cost_source = float(sweeps.sum()) / 3600, "sweeps"
        rows.append(
            {
                "stage": stage,
                "lineage": _lineage(stage),
                "model_family": family,
                "corpus": corpus,
                "target": target,
                "selected_by": selected_by,
                "n_trials": scored.height,
                "n_sweeps": scored["parent_run_id"].n_unique(),
                "best_f1": best[report_col],
                "median_f1": scored[report_col].median(),
                "best_model_name": best.get("model_name") or "",
                "best_run_id": best["run_id"],
                "swept": ", ".join(f"{_param_label(p)} ({n})" for p, n in swept.iter_rows()),
                "selected_config": selected,
                "selected_from": selected_from,
                "best_matches": matches,
                "best_trial_config": format_stored(best_config),
                "next_reason": reason,
                "compute_hours": hours,
                "cost_source": cost_source,
                "median_trial_sec": elapsed.median() if elapsed.len() else None,
                "devices": _devices(scored),
            }
        )
    return pl.DataFrame(rows, schema=PHASE_SUMMARY_SCHEMA) if rows else pl.DataFrame(schema=PHASE_SUMMARY_SCHEMA)


def parent_reasons(tables: TrialTables, parent_ids: list[str]) -> pl.DataFrame:
    """(parent_run_id, inherited_config_reason) for these parent runs of a `TrialTables`
    mirror. load_trial_pair_raw reads no parent param but sample_abs, hence this lookup."""
    return (
        tables.params.filter(pl.col("run_uuid").is_in(parent_ids) & (pl.col("key") == INHERITED_REASON))
        .select(pl.col("run_uuid").alias("parent_run_id"), pl.col("value").alias(INHERITED_REASON))
        .cast({"parent_run_id": pl.Utf8, INHERITED_REASON: pl.Utf8})
    )


# --------------------------------------------------------------------------------------
# generated readings and the search-to-test table
# --------------------------------------------------------------------------------------

_DESIGN_LABELS = {"tfidf": "pipeline", "shared": "shared encoder", "independent": "specialists"}


def _design_name(family: str, design: str) -> str:
    return f"{FAMILY_LABELS.get(family, family)} {_DESIGN_LABELS.get(design, design)}"


def _corpus_order(frame: pl.DataFrame) -> list[str]:
    present = set(frame["corpus"].to_list())
    return [c for c in CORPUS_NAMES if c in present]


def overview_reading(summary: pl.DataFrame) -> str:
    """Per corpus and target, which phase and family logged the highest single trial."""
    if summary.is_empty():
        return ""
    lines = []
    for corpus in _corpus_order(summary):
        rows = summary.filter((pl.col("corpus") == corpus) & (pl.col("target") != HEAD_GLOBAL))
        parts = []
        for target, name in HEAD_NAMES.items():
            here = rows.filter(pl.col("target") == target).drop_nulls("best_f1")
            if here.is_empty():
                continue
            top = here.sort("best_f1", descending=True, maintain_order=True).row(0, named=True)
            parts.append(f"{name} {top['best_f1']:.3f} ({FAMILY_LABELS.get(top['model_family'], top['model_family'])}, "
                         f"`{top['stage']}`)")
        if parts:
            lines.append(f"- **{CORPUS_NAMES[corpus]}:** {'; '.join(parts)}.")
    if not lines:
        return ""
    return "Highest single-trial validation macro F1 per target, over every phase:\n\n" + "\n".join(lines)


def cost_reading(summary: pl.DataFrame) -> str:
    """The total logged compute time and the phase and family that took the most of it."""
    rows = summary.filter(pl.col("target") == pl.col("selected_by")).drop_nulls("compute_hours")
    if rows.is_empty():
        return ""
    by_phase = rows.group_by("stage", "model_family").agg(pl.col("compute_hours").sum()).sort(
        "compute_hours", "stage", descending=[True, False])
    total = float(by_phase["compute_hours"].sum())
    stage, family, hours = by_phase.row(0)
    return (f"The phases with logged time took {total:,.0f} hours in all; the largest share, {hours:,.0f} hours "
            f"({hours / total:.0%}), went into `{stage}` of {FAMILY_LABELS.get(family, family)}.")


def detail_reading(summary: pl.DataFrame, stage: str) -> str:
    """How many trials the picked phase ran, over which families, and how often the best trial's
    settings were all carried on."""
    rows = summary.filter((pl.col("stage") == stage) & (pl.col("target") == pl.col("selected_by")))
    if rows.is_empty():
        return ""
    families = [FAMILY_LABELS[f] for f in FAMILY_ORDER if f in set(rows["model_family"].to_list())]
    text = f"`{stage}` ran {int(rows['n_trials'].sum()):,} trials ({', '.join(families)})."
    compared = rows.filter(pl.col("best_matches").str.contains(" of "))
    if not compared.is_empty():
        full = sum(match.split(" of ")[0] == match.split(" of ")[1] for match in compared["best_matches"])
        text += (f" In {full} of {compared.height} cells the best single trial has every value that "
                 "was carried on.")
    return text


def _score_text(row: dict) -> str:
    return f"{row['test_f1']:.3f} [{row['test_low']:.3f}, {row['test_high']:.3f}]"


def lineage_table(lineage: pl.DataFrame, corpus: str) -> list[dict[str, object]]:
    """One table row per design and target of `corpus`: what each phase carried, the recipe, the
    settings phase four scored and the test macro F1."""
    rows = []
    for row in lineage.filter(pl.col("corpus") == corpus).iter_rows(named=True):
        specialists = row["design"] == "independent"
        rows.append({
            "Design": _design_name(row["family"], row["design"]),
            "Target": HEAD_NAMES.get(row["target"], row["target"]),
            "After phase 1": "one specialist per target" if specialists else row["phase1"],
            "After phase 2": row["phase2"],
            "Recipe": row["recipe"],
            "Recipe runs": row["recipe_runs"],
            "Recipe mean (validation)": None if row["recipe_mean"] is None else round(row["recipe_mean"], 3),
            "Scored in phase 4": row["scored_settings"],
            "Test macro F1 [95 %]": _score_text(row),
        })
    return rows


def lineage_reading(lineage: pl.DataFrame) -> str:
    """Per corpus and target, the design with the highest mean test score."""
    if lineage.is_empty():
        return ""
    lines = []
    for corpus in _corpus_order(lineage):
        parts = []
        for target, name in HEAD_NAMES.items():
            here = lineage.filter((pl.col("corpus") == corpus) & (pl.col("target") == target))
            if here.is_empty():
                continue
            top = here.sort("test_f1", descending=True, maintain_order=True).row(0, named=True)
            parts.append(f"{name} {top['test_f1']:.3f} ({_design_name(top['family'], top['design'])})")
        lines.append(f"- **{CORPUS_NAMES[corpus]}:** {'; '.join(parts)}.")
    return "Highest mean test macro F1 per target:\n\n" + "\n".join(lines)


def stage_phase_summary(tables: TrialTables, exp_name: str, stage: str) -> pl.DataFrame:
    """`phase_summary` for one experiment's stage, loading the stage, its next phase and
    that phase's parent reasons from a `TrialTables` mirror (scripts/precompute_hpo_cache.py
    passes one read with both stages' partitions)."""
    frames = load_trial_pair_raw(tables, exp_name, {"stage": stage})
    if frames.runs.is_empty():
        return pl.DataFrame(schema=PHASE_SUMMARY_SCHEMA)
    nxt_stage = next_phase(stage)
    nxt = load_trial_pair_raw(tables, exp_name, {"stage": nxt_stage}) if nxt_stage else None
    reasons = (
        parent_reasons(tables, nxt.runs["parent_run_id"].drop_nulls().unique().to_list())
        if nxt is not None and not nxt.runs.is_empty()
        else None
    )
    parents = frames.runs["parent_run_id"].drop_nulls().unique().to_list()
    elapsed = tables.latest_metrics.filter(
        pl.col("run_uuid").is_in(parents) & (pl.col("key") == _ELAPSED)
    ).select(pl.col("run_uuid").alias("parent_run_id"), pl.col("value").alias(_ELAPSED))
    return phase_summary(frames, nxt, reasons, elapsed)


# --------------------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------------------

# The trials drawn per family and target in the phase detail; the printed best, mean and
# count use every trial.
MAX_POINTS = 2_000


def target_label(target: str) -> str:
    """'global' -> 'Global', 'l1' -> 'Product'; an unknown target keeps its name."""
    return "Global" if target == HEAD_GLOBAL else HEAD_NAMES.get(target, target)


def phase_family_order(rows: pl.DataFrame) -> list[str]:
    """The "sh2 · XLM-R" labels of `rows` in phase order, then family order."""
    seen = set(rows["phase_family"].to_list())
    return [
        f"{s} · {FAMILY_LABELS[f]}" for s in PHASE_ORDER for f in FAMILY_ORDER if f"{s} · {FAMILY_LABELS[f]}" in seen
    ]


def _family_colour() -> pl.Expr:
    return pl.col("model_family").replace_strict(FAMILY_COLOURS, default=cf.DIM, return_dtype=pl.Utf8)


def _corpora(frame: pl.DataFrame) -> list[str]:
    """The corpora of `frame`, the named ones first in CORPUS_NAMES order."""
    present = set(frame["corpus"].to_list())
    return [c for c in CORPUS_NAMES if c in present] + sorted(present - set(CORPUS_NAMES))


def overview_chart(summary: pl.DataFrame, corpus: str, targets: list[str], dark: bool = False):
    """The best validation macro F1 of each phase and family (rows) for each target (columns) of
    one corpus, on the fixed 0 to 1 ramp with the value printed; no cell where no trial of the
    phase and family logged the target. `targets` is the column order (raw target names)."""
    rows = summary.filter(pl.col("corpus") == corpus)
    if rows.is_empty():
        return None
    cells = rows.select(
        pl.col("target").map_elements(target_label, return_dtype=pl.Utf8).alias("x"),
        pl.col("phase_family").alias("y"),
        pl.col("best_f1").alias("value"),
        pl.col("best_f1").map_elements(lambda v: f"{v:.3f}", return_dtype=pl.Utf8).fill_null("").alias("text"),
        pl.col("n_trials"),
    )
    tips = [alt.Tooltip("y:N", title="Phase · family"), alt.Tooltip("x:N", title="Target"),
            alt.Tooltip("value:Q", title="Best validation macro F1", format=".3f"),
            alt.Tooltip("n_trials:Q", title="Trials", format=",")]
    panel = cf.matrix_panel(
        cells, x_order=[target_label(t) for t in targets], y_order=phase_family_order(rows), dark=dark,
        legend="Best validation macro F1", x_title="Target (Global = every head pooled)",
        y_title="Phase · model family", step=72, height_step=24, x_top=True, tooltip=tips)
    return cf.grid([panel], dark)


def cost_chart(summary: pl.DataFrame, dark: bool = False):
    """Summed compute hours per phase and family, one panel per corpus on one scale, bars from
    zero in the family's colour with the hours printed; None when no time is logged."""
    rows = (
        summary.filter((pl.col("target") == pl.col("selected_by")) & pl.col("compute_hours").is_not_null())
        .group_by("corpus", "phase_family", "model_family", maintain_order=True)
        .agg(pl.col("compute_hours").sum().round(1).alias("value"))
    )
    if rows.is_empty():
        return None
    rows = rows.with_columns(
        pl.col("phase_family").alias("row"), _family_colour().alias("colour"),
        pl.col("value").map_elements(lambda v: f"{v:,.1f}", return_dtype=pl.Utf8).alias("text"))
    domain = (0.0, max(float(rows["value"].max()), 1.0) * 1.2)
    tips = [alt.Tooltip("row:N", title="Phase · family"), alt.Tooltip("value:Q", title="Compute hours", format=",.1f")]
    panels = [
        cf.bar_panel(here, order=phase_family_order(here), x_title="Compute hours (sum of wall-clock time)", dark=dark,
                     domain=domain, title=CORPUS_NAMES.get(corpus, corpus), width=320, step=22, tooltip=tips,
                     axis_format=",.0f")
        for corpus in _corpora(rows)
        for here in [rows.filter(pl.col("corpus") == corpus)]
    ]
    return cf.grid(panels, dark, columns=2, spacing=40)


def _category_order(scores: pl.DataFrame) -> list[str]:
    """"XLM-R · Type" categories: families in FAMILY_ORDER (unknown ones after), global first."""
    present = set(scores["model_family"].to_list())
    families = [f for f in FAMILY_ORDER if f in present] + sorted(present - set(FAMILY_ORDER))
    targets = sorted(set(scores["target"].to_list()), key=lambda t: (t != HEAD_GLOBAL, t))
    return [f"{FAMILY_LABELS.get(f, f)} · {target_label(t)}" for f in families for t in targets]


def trial_distribution_chart(scores: pl.DataFrame, dark: bool = False, max_points: int = MAX_POINTS):
    """`selection_scores` per corpus: each trial's validation macro F1 as a tick per family and
    target (at most `max_points` drawn per category, a seeded random sample), the median as a bold
    tick, and above each category the trial count, best and median over every trial."""
    if scores.is_empty():
        return None
    scores = scores.with_columns(
        _family_colour().alias("colour"),
        (pl.col("model_family").replace_strict(FAMILY_LABELS, default=pl.col("model_family"))
         + " · " + pl.col("target").map_elements(target_label, return_dtype=pl.Utf8)).alias("category"),
    )
    order = _category_order(scores)
    tips = [alt.Tooltip("category:N", title=" "), alt.Tooltip("value:Q", title="Validation macro F1", format=".3f")]
    panels = []
    for corpus in _corpora(scores):
        here = scores.filter(pl.col("corpus") == corpus)
        shown = here.filter(pl.int_range(pl.len()).shuffle(seed=0).over("category") < max_points)
        means = here.group_by("category").agg(
            pl.col("value").median().alias("mean"), pl.col("value").max().alias("best"), pl.len().alias("n"))
        means = means.with_columns(pl.Series("text", [
            f"n = {n:,}\nbest {b:.3f}\nmedian {m:.3f}" for n, b, m in means.select("n", "best", "mean").iter_rows()],
            dtype=pl.Utf8))
        categories = [c for c in order if c in set(means["category"].to_list())]
        panels.append(cf.strip_panel(
            shown.select("category", "value", "colour"), means.select("category", "mean", "text"), order=categories,
            y_title="Validation macro F1", dark=dark, domain=(0, 1),
            x_title=f"{CORPUS_NAMES.get(corpus, corpus)}: model family · target",
            width=max(220, 112 * len(categories)), tooltip=tips, centre="Median"))
    return cf.grid(panels, dark, columns=1, spacing=56)
