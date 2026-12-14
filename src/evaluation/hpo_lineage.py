"""
hpo_lineage.py: how each design's search led to its test score (eda/worker_analysis.py).

One row per corpus, design and target: the settings phases one and two carried forward (the
phase summary), the carried recipe (for the transformers the most replicated cell of the recipe
stage, hpo_probe.recipe_cells; sh3 for the shared encoder, uh1 per target for the specialists),
the configuration phase four scored (the staged phase-four settings; for TF-IDF the checkpoint of
each target's phase-three winner) and the test macro F1 (the staged phase-four cells).

`lineage_rows` builds the table from plain inputs; `stage_result_lineage` reads them and writes
lineage.parquet. scripts/precompute_hpo_cache.py `--only lineage` runs it after the trial mirror,
the phase summary and the findings tables are staged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import polars as pl

from src.config.etl import CORPUS_SPECS
from src.evaluation import hpo_probe
from src.schema.display_names import ARCH_STAGE, FAMILY_ORDER
from src.schema.hpo_report import TrialFrames
from src.schema.mlflow_naming import HEAD_GLOBAL, metric_key
from src.schema.staged_columns import check_columns
from src.tracking.hp_log_format import format_stored
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from src.tracking.trial_frames import TrialTables, load_trial_pair_raw

# design -> (stage prefix, the stage its recipe is read from)
DESIGN_STAGES: dict[str, tuple[str, str]] = {
    "tfidf": ("tf", "tf3"),
    "shared": ("sh", "sh3"),
    "independent": ("uh", "uh1"),
}
TFIDF_RECIPE = "phase-three winner of each target, chosen by mean minus spread over passes and folds"
# The vectorizer and classifier settings a TF-IDF checkpoint is described by.
_TFIDF_KEYS = ("analyzer", "ngram_range", "min_df", "max_df", "max_features", "sublinear_tf",
               "C", "alpha", "penalty", "loss", "solver", "class_weight")

LINEAGE_SCHEMA = {
    "corpus": pl.Utf8,
    "family": pl.Utf8,
    "design": pl.Utf8,
    "target": pl.Utf8,
    "phase1": pl.Utf8,
    "phase2": pl.Utf8,
    "recipe": pl.Utf8,
    "recipe_runs": pl.Int64,
    "recipe_mean": pl.Float64,
    "scored_settings": pl.Utf8,
    "test_f1": pl.Float64,
    "test_low": pl.Float64,
    "test_high": pl.Float64,
    "n_copies": pl.Int64,
}


def _designs(family: str) -> tuple[str, ...]:
    return ("tfidf",) if family == "tfidf" else ("shared", "independent")


def recipe_summary(table: pl.DataFrame) -> tuple[str, int | None, float | None]:
    """(recipe text, its runs, their mean score) of one `hpo_probe.trial_table`: the most
    replicated scheduler-on cell. Tied cells are all named, without a count or mean."""
    cells = hpo_probe.recipe_cells(table)
    if not cells:
        return "", None, None
    # A recipe axis a design does not have (fusion on a flat corpus) is null in the cell.
    texts = [format_stored({k: v for k, v in cell.items() if v is not None}) for cell in cells]
    if len(cells) > 1:
        return "tied between: " + " | ".join(texts), None, None
    # hpo_probe.match_rows never matches a null, so the cell's rows are taken null-aware here.
    rows = hpo_probe.scheduler_on(table)
    for key, value in cells[0].items():
        rows = rows.filter(pl.col(key).cast(pl.Utf8).eq_missing(None if value is None else str(value)))
    scores = rows["y"].drop_nulls()
    return texts[0], scores.len(), float(scores.mean()) if scores.len() else None


def _cell_of(frames: TrialFrames, corpus: str, head: str | None) -> TrialFrames:
    runs = frames.runs.filter(pl.col("corpus") == corpus)
    if head is not None:
        runs = runs.filter(pl.col("head") == head)
    ids = runs["run_id"]
    return TrialFrames(
        runs=runs,
        metrics=frames.metrics.filter(pl.col("run_id").is_in(ids)),
        params=frames.params.filter(pl.col("run_id").is_in(ids)),
    )


def read_recipes(trim_dir: Path) -> dict[tuple[str, str, str, str], tuple[str, int | None, float | None]]:
    """{(corpus, family, design, target): recipe_summary} from the trimmed mirror. The shared
    encoder has one recipe per corpus (target "global"), the specialists one per target."""
    recipes = {}
    for family in FAMILY_ORDER:
        if family == "tfidf":
            continue
        experiment = EXPERIMENT_BY_FAMILY[family]
        for design in ("shared", "independent"):
            stage = DESIGN_STAGES[design][1]
            frames = load_trial_pair_raw(
                TrialTables.from_dir(trim_dir, experiment, [stage]), experiment, {"stage": stage}
            )
            if frames.runs.is_empty():
                continue
            for corpus, spec in CORPUS_SPECS.items():
                targets = [HEAD_GLOBAL] if design == "shared" else list(spec.head_names)
                for target in targets:
                    cell = _cell_of(frames, corpus, None if design == "shared" else target)
                    if cell.runs.is_empty():
                        continue
                    table = hpo_probe.trial_table(cell, metric_key("f1", target))
                    recipes[(corpus, family, design, target)] = recipe_summary(table)
    return recipes


def _short_value(value: object) -> str:
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def describe_pipeline(pipeline) -> str:
    """"LinearSVC: C=0.5, max_df=0.9, ..." for a fitted TF-IDF pipeline: the final estimator and
    the vectorizer and classifier settings of `_TFIDF_KEYS`. No vocabulary, no paths."""
    params = pipeline.get_params(deep=True)
    values: dict[str, object] = {}
    for key in sorted(params):
        name = key.rsplit("__", 1)[-1]
        value = params[key]
        if "__" in key and name in _TFIDF_KEYS and isinstance(value, (int, float, str, bool, tuple)):
            values.setdefault(name, value)
    # The classifier itself, under the convergence and calibration wrappers.
    final = pipeline.steps[-1][1]
    while (inner := getattr(final, "wrapped", None) or getattr(final, "estimator", None)) is not None:
        final = inner
    estimator = type(final).__name__
    settings = ", ".join(f"{n}={_short_value(values[n])}" for n in _TFIDF_KEYS if n in values
                         and values[n] != "deprecated")
    return f"{estimator}: {settings}"


def read_tfidf_settings() -> dict[tuple[str, str], str]:
    """{(corpus, target): describe_pipeline} of the checkpoints phase four scored."""
    # pylint: disable=import-outside-toplevel  # sklearn arrives with joblib.load: keep it lazy
    import joblib

    from src.schema import checkpoint_layout
    from utils import paths

    found = {}
    for corpus, spec in CORPUS_SPECS.items():
        for head in spec.head_names:
            path = checkpoint_layout.tfidf_best_checkpoint(paths.CHECKPOINTS_DIR / corpus / "tfidf", head)
            if path.exists():
                found[(corpus, head)] = describe_pipeline(joblib.load(path))
    return found


def _carried(summary: pl.DataFrame, corpus: str, family: str, stage: str, target: str) -> str:
    rows = summary.filter(
        (pl.col("corpus") == corpus) & (pl.col("model_family") == family)
        & (pl.col("stage") == stage) & (pl.col("target") == target)
    )
    return "" if rows.is_empty() else (rows["selected_config"][0] or "")


def lineage_rows(
    summary: pl.DataFrame,
    cells: pl.DataFrame,
    settings: pl.DataFrame,
    recipes: Mapping[tuple[str, str, str, str], tuple[str, int | None, float | None]],
    tfidf_settings: Mapping[tuple[str, str], str],
) -> list[dict]:
    """One row per corpus, design and target that has a test score in `cells` (measure "f1").

    `summary` is the phase summary, `settings` the staged phase-four settings, `recipes` is
    `read_recipes`' mapping and `tfidf_settings` `read_tfidf_settings`'. The shared encoder's
    carried values and recipe are per corpus; TF-IDF's and the specialists' are per target, the
    specialists' second phase being the combiner's (one per corpus)."""
    scored = cells.filter(pl.col("measure") == "f1")
    rows = []
    for corpus, spec in CORPUS_SPECS.items():
        for family in FAMILY_ORDER:
            for design in _designs(family):
                prefix, _ = DESIGN_STAGES[design]
                phase4 = ARCH_STAGE[design]
                # Several scorings of one design can be logged; the distinct configurations are listed.
                here = settings.filter(
                    (pl.col("corpus") == corpus) & (pl.col("family") == family) & (pl.col("stage") == phase4)
                    & (pl.col("settings") != "")
                )["settings"].unique(maintain_order=True)
                for head in spec.head_names:
                    test = scored.filter(
                        (pl.col("corpus") == corpus) & (pl.col("family") == family)
                        & (pl.col("stage") == phase4) & (pl.col("head") == head)
                    )
                    if test.is_empty():
                        continue
                    first = {"tfidf": head, "shared": HEAD_GLOBAL, "independent": head}[design]
                    second = head if design == "tfidf" else HEAD_GLOBAL
                    recipe: tuple[str, int | None, float | None]
                    if design == "tfidf":
                        recipe = (TFIDF_RECIPE, None, None)
                        scored_settings = tfidf_settings.get((corpus, head), "")
                    else:
                        recipe = recipes.get((corpus, family, design, first), ("", None, None))
                        scored_settings = " | ".join(here.to_list())
                    rows.append({
                        "corpus": corpus,
                        "family": family,
                        "design": design,
                        "target": head,
                        "phase1": _carried(summary, corpus, family, f"{prefix}1", first),
                        "phase2": _carried(summary, corpus, family, f"{prefix}2", second),
                        "recipe": recipe[0],
                        "recipe_runs": recipe[1],
                        "recipe_mean": recipe[2],
                        "scored_settings": scored_settings,
                        "test_f1": test["mean"][0],
                        "test_low": test["ci_low"][0],
                        "test_high": test["ci_high"][0],
                        "n_copies": test["n_copies"][0],
                    })
    return rows


def stage_result_lineage(out_dir: Path, trim_dir: Path, findings_dir: Path) -> int:
    """Write `out_dir`/lineage.parquet; returns its row count."""
    rows = lineage_rows(
        pl.read_parquet(out_dir / "phase_summary.parquet"),
        pl.read_parquet(findings_dir / "cells.parquet"),
        pl.read_parquet(findings_dir / "phase4_settings.parquet"),
        read_recipes(trim_dir),
        read_tfidf_settings(),
    )
    frame = pl.DataFrame(rows, schema=LINEAGE_SCHEMA)
    check_columns("lineage", frame.columns)  # an export ships the file
    frame.write_parquet(out_dir / "lineage.parquet")
    return frame.height
