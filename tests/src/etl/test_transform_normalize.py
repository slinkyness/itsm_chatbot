"""Unit tests for src/etl/transform_normalize.py.

One test function per production callable, each collecting every failure into a
`violations` list and raising once at the end, see tests/README_TESTS.md.
"""

import logging
from pathlib import Path

import polars as pl

from src.config.etl import BODY_SUBJECT_SEPARATOR, BODY_SUBJECT_SEPARATOR_ESCAPED
from src.etl.transform_normalize import _process, build_parser, transform
from tests.conftest import checked
from utils.paths import NORMALIZED_DATA, RAW_DATA

SEP = BODY_SUBJECT_SEPARATOR.decode()
SEP_ESC = BODY_SUBJECT_SEPARATOR_ESCAPED.decode()


# ── _process ───────────────────────────────────────────────────────────────────


def test_process(tmp_path, multilang_csv, no_type_csv, caplog):
    violations: list[str] = []

    with checked(violations, "schema"):
        columns = set(_process(multilang_csv).collect_schema().names())
        expected = {"raw_text", "priority", "label", "type", "language"}
        if columns != expected:
            violations.append(f"schema: processed output columns {columns} != expected {expected}")

    with checked(violations, "empty_input"):
        fp = tmp_path / "empty.csv"
        pl.DataFrame(
            {
                col: pl.Series([], dtype=pl.String)
                for col in ("subject", "body", "queue", "language", "priority", "type")
            }
        ).write_csv(fp)
        result = _process(fp).collect()
        if len(result) != 0:
            violations.append(f"empty_input: an empty input CSV must process to zero rows, got {len(result)}")
        if "raw_text" not in result.columns:
            violations.append("empty_input: the schema must still be correct even with zero rows")

    with checked(violations, "missing_type_column"):
        out = _process(no_type_csv).collect()
        if "type" not in out.columns:
            violations.append("missing_type_column: type must be present (as null) even when absent from the source")
        elif out["type"][0] is not None:
            violations.append(
                f"missing_type_column: a missing type column must default to null, got {out['type'][0]!r}"
            )

    with checked(violations, "missing_language_column_defaults_to_en"):
        fp = tmp_path / "no_lang.csv"
        pl.DataFrame(
            {
                "subject": ["Hello"],
                "body": ["World"],
                "queue": ["cat"],
                "priority": ["low"],
                "type": ["q"],
            }
        ).write_csv(fp)
        result = _process(fp).collect()
        if result["language"][0] != "en":
            violations.append(
                f"missing_language_column_defaults_to_en: expected 'en', got {result['language'][0]!r}"
            )

    with checked(violations, "missing_required_columns_raises"):
        fp = tmp_path / "collision.csv"
        pl.DataFrame(
            {
                "Ticket Priority": ["Low"],
                "Ticket Type": ["billing"],
                "Ticket Subject": ["Hello"],
                "Ticket Description": ["World"],
                "queue": ["old_queue"],
            }
        ).write_csv(fp)
        try:
            _process(fp)
            violations.append(
                "missing_required_columns_raises: a CSV missing the normalized schema must raise ValueError"
            )
        except ValueError as exc:
            if "Need at least the following columns" not in str(exc):
                violations.append(
                    f"missing_required_columns_raises: raised, but with an unexpected message: {exc!r}"
                )

    with checked(violations, "debug_logging"):
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            _process(multilang_csv)
        if not any(r.levelno == logging.DEBUG for r in caplog.records):
            violations.append("debug_logging: _process() must emit debug-level logging")

    with checked(violations, "raw_text_language_prefix"):
        out = _process(multilang_csv).collect()
        for row in out.iter_rows(named=True):
            if not row["raw_text"].startswith(f"<{row['language']}>"):
                violations.append(
                    f"raw_text_language_prefix: {row['raw_text']!r} must start with "
                    f"<{row['language']}>"
                )

    with checked(violations, "literal_separator_in_subject_is_escaped"):
        fp = tmp_path / "pipe_subject.csv"
        pl.DataFrame(
            {
                "subject": [f"title{SEP}subtitle"],
                "body": ["the actual body text"],
                "queue": ["cat"],
                "language": ["en"],
                "priority": ["low"],
                "type": ["q"],
            }
        ).write_csv(fp)
        raw = _process(fp).collect()["raw_text"][0]
        if raw.count(SEP) != 1:
            violations.append(
                f"literal_separator_in_subject_is_escaped: expected exactly 1 real separator "
                f"(subject/body boundary), got {raw.count(SEP)} in {raw!r}"
            )
        if f"title{SEP_ESC}subtitle" not in raw:
            violations.append(
                "literal_separator_in_subject_is_escaped: a literal separator inside the subject "
                f"must be escaped, not confused with the real subject/body join — got {raw!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _process failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── transform ──────────────────────────────────────────────────────────────────


def test_transform(multi_lang_files, tmp_path, out_dir, multilang_df, unfiltered_csv, single_csv):
    violations: list[str] = []

    with checked(violations, "empty_file_list"):
        if transform([], out_dir) != []:
            violations.append("empty_file_list: transforming an empty file list must return an empty result")

    with checked(violations, "multi_lang_files_concatenated"):
        files, _ = multi_lang_files
        d = tmp_path / "out"
        transform(files, d)
        if not (d / "multi_lang.csv").exists():
            violations.append("multi_lang_files_concatenated: multi_lang inputs must concatenate into multi_lang.csv")

    with checked(violations, "concatenated_row_count"):
        files, _ = multi_lang_files
        transform(files, out_dir)
        written_rows = len(pl.read_csv(out_dir / "multi_lang.csv"))
        expected_rows = len(multilang_df) * len(files)
        if written_rows != expected_rows:
            violations.append(
                f"concatenated_row_count: expected {expected_rows} rows (every input file), "
                f"got {written_rows}"
            )

    with checked(violations, "unfiltered_marker_skipped"):
        result = transform([unfiltered_csv], out_dir)
        if result != []:
            violations.append(
                f"unfiltered_marker_skipped: a file whose name contains the RAW_MARKER must be "
                f"skipped, not transformed — got {result}"
            )

    with checked(violations, "single_corpus_written_individually"):
        transform([single_csv], out_dir)
        if not (out_dir / "linux_bugs.csv").exists():
            violations.append(
                "single_corpus_written_individually: a non-multi_lang file must be written "
                "individually, by its own name"
            )

    if violations:
        raise AssertionError(
            f"Validation def transform failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── build_parser ───────────────────────────────────────────────────────────────


def test_parser():
    parser = build_parser()
    defaults = parser.parse_args([])

    violations: list[str] = []

    with checked(violations, "defaults"):
        if defaults.in_dir != RAW_DATA:
            violations.append(f"defaults: --in-dir must default to RAW_DATA ({RAW_DATA}), got {defaults.in_dir}")
        if defaults.out_dir != NORMALIZED_DATA:
            violations.append(
                f"defaults: --out-dir must default to NORMALIZED_DATA ({NORMALIZED_DATA}), "
                f"got {defaults.out_dir}"
            )

    with checked(violations, "overrides"):
        args = parser.parse_args(["--in-dir", "data/foo", "--out-dir", "data/bar"])
        if args.in_dir != Path("data/foo"):
            violations.append(f"overrides: --in-dir must override the default, got {args.in_dir}")
        if args.out_dir != Path("data/bar"):
            violations.append(f"overrides: --out-dir must override the default, got {args.out_dir}")

    if violations:
        raise AssertionError(
            f"Validation def build_parser failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
