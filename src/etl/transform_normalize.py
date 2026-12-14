"""src/etl/transform_normalize.py: normalizes raw per-source CSVs (Bugzilla, Kaggle) into the
unified NORMALIZE_SCHEMA column set (filling missing language/type columns with defaults) and
writes the result to NORMALIZED_DATA.

Input: data/raw/*.csv with at least subject, body, language (or none: "en"), queue, priority
and optionally type. Output columns: raw_text ("<xx> subject[JOIN]body", literal [JOIN] in the
text escaped as [JOIN_ESC]), priority, label (the queue, or "L1[CONCAT]L2" for Bugzilla),
type (null when absent) and language. All multi-language Kaggle files are concatenated into
data/normalized/multi_lang.csv; every other file keeps its stem. Next step:
src/etl/transform_cleaning.py.

Usage: python -m src.etl.transform_normalize [--in-dir ...] [--out-dir ...]
[--tag-language label|detected].
"""

import argparse
from pathlib import Path
from typing import List

import polars as pl

from src.config.etl import (
    BODY_SUBJECT_SEPARATOR,
    BODY_SUBJECT_SEPARATOR_ESCAPED,
    MULTI_LANG_PATTERN,
    NORMALIZE_SCHEMA,
    RAW_MARKER,
    TAG_LANGUAGE_SOURCES,
)
from utils.logging_setup import pipeline_logger as log
from utils.paths import NORMALIZED_DATA, RAW_DATA


def _detect_language(texts: pl.Series) -> pl.Series:
    """langdetect (the agent's detector, agent/tools.py), seeded for reproducibility;
    'en' where detection fails, as the agent does."""
    # pylint: disable-next=import-outside-toplevel
    from langdetect import DetectorFactory, LangDetectException, detect

    DetectorFactory.seed = 0

    def one(text):
        try:
            return detect(text) if text else "en"
        except LangDetectException:
            return "en"

    return pl.Series(texts.name, [one(t) for t in texts], dtype=pl.String)


def _process(file_path: Path, tag_language: str = "label") -> pl.LazyFrame:
    """Normalise one raw CSV. Each text starts with a `<xx> ` language tag (Xue et al. 2022,
    section 4.4). `tag_language` picks where the tag's code comes from: "label" (the dataset's
    language column, the default) or "detected" (langdetect on the ticket text), because about
    a quarter of the helpdesk tickets labelled German are written in English (a langdetect
    audit of the labels, 2026-10-18). The `language` column itself always keeps
    the dataset's label, which the per-language metrics use."""
    if tag_language not in TAG_LANGUAGE_SOURCES:
        raise ValueError(
            f"tag_language must be one of {TAG_LANGUAGE_SOURCES}, got {tag_language!r}"
        )
    log.info("Processing %s", file_path)
    df = pl.scan_csv(file_path)
    df_cols = df.collect_schema().names()
    if "language" not in df_cols:
        log.debug("No 'language' column — defaulting to 'en'")
        df = df.with_columns(pl.lit("en").alias("language"))
        df_cols.append("language")

    if "type" not in df_cols:
        log.debug("No 'type' column — defaulting to null")
        df = df.with_columns(pl.lit(None).cast(pl.Utf8).alias("type"))
        df_cols.append("type")

    if not NORMALIZE_SCHEMA.issubset(df_cols):
        raise ValueError(
            f"Need at least the following columns: {NORMALIZE_SCHEMA}, "
            f"received {df_cols} for {file_path}"
        )

    _sep = BODY_SUBJECT_SEPARATOR.decode()
    _sep_esc = BODY_SUBJECT_SEPARATOR_ESCAPED.decode()

    formatted = df.with_columns(
        pl.concat_str(
            [
                pl.col("subject").str.replace_all(_sep, _sep_esc, literal=True),
                pl.col("body").str.replace_all(_sep, _sep_esc, literal=True),
            ],
            separator=_sep,
            ignore_nulls=True,
        ).alias("_text"),
    )
    tag_col = "language"
    if tag_language == "detected":
        formatted = formatted.with_columns(
            pl.col("_text")
            .str.replace_all(_sep, " ", literal=True)
            .map_batches(_detect_language, return_dtype=pl.String)
            .alias("_tag_language")
        )
        tag_col = "_tag_language"
    formatted = formatted.with_columns(
        pl.concat_str(
            [pl.lit("<") + pl.col(tag_col) + pl.lit(">"), pl.col("_text")],
            separator=" ",
            ignore_nulls=True,
        ).alias("raw_text"),
        pl.col("queue").alias("label"),
    )

    if log.isEnabledFor(10):
        try:
            unique_priority = (
                formatted.select(pl.col("priority").str.to_uppercase().unique())
                .collect()
                .to_series()
                .to_list()
            )
            unique_type = (
                formatted.select(pl.col("type").drop_nulls().str.to_uppercase().unique())
                .collect()
                .to_series()
                .to_list()
            )
            unique_label = (
                formatted.select(pl.col("label").str.to_uppercase().unique())
                .collect()
                .to_series()
                .to_list()
            )

            log.debug("priority levels : %s", sorted(unique_priority))
            log.debug("type values : %s", sorted(unique_type))
            log.debug("label classes : %s", sorted(unique_label))
        except Exception as e:  # pylint: disable=broad-exception-caught
            log.warning("Could not compute unique values for logging: %s", e)

    row_count = formatted.select(pl.len()).collect().item()
    label_count = formatted.select(pl.col("label").unique()).select(pl.len()).collect().item()

    log.info(
        "Done — %d rows, %d label classes",
        row_count,
        label_count,
    )

    return formatted.select("raw_text", "priority", "label", "type", "language")


def transform(file_paths: List[Path], out_dir: Path, tag_language: str = "label") -> List[Path]:
    """Normalise every file (files whose name contains RAW_MARKER, the unfiltered Bugzilla
    dump, are skipped) and write the CSVs to `out_dir`; returns the paths written.
    `tag_language` is "label" | "detected", see `_process`."""
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)

    output_paths = []
    multi_lang_frames = []
    single_frames = []

    for fp in file_paths:
        if RAW_MARKER in fp.name:
            log.info("Skipping raw dataset %s", fp.name)
            continue
        lf = _process(fp, tag_language)
        if MULTI_LANG_PATTERN.search(fp.name):
            log.debug("Queued %s for multi_lang group", fp.name)
            multi_lang_frames.append(lf)
        else:
            single_frames.append((fp, lf))

    if multi_lang_frames:
        out = out_dir / "multi_lang.csv"
        pl.concat(multi_lang_frames).sink_csv(out)
        log.info("Wrote multi_lang group — %d files → %s", len(multi_lang_frames), out)
        output_paths.append(out)
    else:
        log.warning("No multi_lang files found — skipping group")

    for fp, lf in single_frames:
        out = (out_dir / fp.stem).with_suffix(".csv")
        lf.sink_csv(out)
        log.info("Wrote %s", out)
        output_paths.append(out)

    return output_paths


def build_parser() -> argparse.ArgumentParser:
    """CLI arg parser for this script, see module docstring for usage."""
    parser = argparse.ArgumentParser(
        description=(
            "Normalise raw CSV extracts into a unified schema. "
            "Multi-lang files are concatenated into a single output; "
            "all others are written individually."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    io = parser.add_argument_group("I/O")
    io.add_argument(
        "--in-dir",
        type=Path,
        default=RAW_DATA,
        help="Directory containing raw CSV files",
    )
    io.add_argument(
        "--out-dir",
        type=Path,
        default=NORMALIZED_DATA,
        help="Directory to write normalised CSV files",
    )
    io.add_argument(
        "--suffix",
        type=str,
        default="csv",
        help="Suffix of file ending for glob",
    )
    parser.add_argument(
        "--tag-language",
        choices=TAG_LANGUAGE_SOURCES,
        default="label",
        help="Where the leading <xx> language tag comes from: the dataset's label, or "
        "langdetect on the text (the language column always keeps the label).",
    )
    return parser


def main(args: argparse.Namespace) -> None:
    """Normalize every args.in_dir/*.{suffix} file and write results to args.out_dir."""
    suffix = args.suffix
    transform(list(args.in_dir.glob(f"*.{suffix}")), args.out_dir, args.tag_language)


if __name__ == "__main__":
    main(build_parser().parse_args())
