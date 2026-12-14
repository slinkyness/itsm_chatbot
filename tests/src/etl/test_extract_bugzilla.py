"""Unit tests for src/etl/extract_bugzilla.py: checkpointing, dataframe assembly, label
filtering, and the parser/main/run wiring.

HTTP-driven scraper behaviour (pagination, product discovery, description fetching,
scrape()) lives in test_extract_bugzilla_scraper.py, which drives the scraper through a
mocked aiohttp session.

One test function per production callable/behaviour group, each collecting every
failure into a `violations` list and raising once at the end, see
tests/README_TESTS.md.
"""

import argparse
import asyncio
import json
import logging
from unittest.mock import MagicMock, patch

import polars as pl

from src.config.etl import BUGZILLA_P_C_MERGE_MAP, HIERARCHICAL_CONCATENATION
from src.etl.extract_bugzilla import (
    BugzillaScraper,
    ScrapeConfig,
    build_parser,
    filter_rare_labels,
    main,
    run,
)
from tests.conftest import checked
from tests.src.etl.conftest import make_bug
from utils.paths import RAW_DATA

# ── checkpoint round-trip ────────────────────────────────────────────────────────


def test_checkpoint(scraper, checkpoint_path, tmp_path):
    violations: list[str] = []

    with checked(violations, "missing_file_loads_empty"):
        loaded = scraper._load_checkpoint(tmp_path / "ghost.json")
        if loaded != {}:
            violations.append(f"missing_file_loads_empty: expected {{}}, got {loaded}")

    with checked(violations, "round_trip"):
        data = {1: "first", 2: "second"}
        scraper._save_checkpoint(checkpoint_path, data)
        loaded = scraper._load_checkpoint(checkpoint_path)
        if loaded != data:
            violations.append(f"round_trip: expected {data}, got {loaded}")

    with checked(violations, "save_overwrites_not_merges"):
        scraper._save_checkpoint(checkpoint_path, {2: "b"})
        loaded = scraper._load_checkpoint(checkpoint_path)
        if 1 in loaded:
            violations.append("save_overwrites_not_merges: a fresh save must overwrite, not merge with the old cache")
        if 2 not in loaded:
            violations.append("save_overwrites_not_merges: the newly saved key must be present after overwrite")

    with checked(violations, "string_keys_coerced_to_int"):
        checkpoint_path.write_text(json.dumps({"7": "text"}), encoding="utf-8")
        loaded = scraper._load_checkpoint(checkpoint_path)
        if 7 not in loaded:
            violations.append("string_keys_coerced_to_int: string keys in the JSON file must be loaded")
        if not all(isinstance(k, int) for k in loaded):
            violations.append("string_keys_coerced_to_int: checkpoint keys must be coerced from str to int on load")

    with checked(violations, "non_string_value_raises"):
        checkpoint_path.write_text(json.dumps({"1": 42}), encoding="utf-8")
        try:
            scraper._load_checkpoint(checkpoint_path)
            violations.append("non_string_value_raises: a non-str checkpoint value must raise ValueError")
        except ValueError as exc:
            if "Corrupt checkpoint" not in str(exc):
                violations.append(f"non_string_value_raises: raised, but unexpected message: {exc!r}")

    if violations:
        raise AssertionError(
            f"Validation def _load_checkpoint/_save_checkpoint failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


# ── _build_dataframe ───────────────────────────────────────────────────────────


def test_build_dataframe(minimal_bugs, mergeable_bug):
    sep = HIERARCHICAL_CONCATENATION.decode()
    violations: list[str] = []

    with checked(violations, "schema_and_row_count"):
        df = BugzillaScraper._build_dataframe(minimal_bugs, {b["id"]: "" for b in minimal_bugs})
        required = {"id", "product", "component", "subject", "priority", "body", "queue"}
        if not required.issubset(df.columns):
            violations.append(f"schema_and_row_count: missing columns {required - set(df.columns)}")
        if len(df) != len(minimal_bugs):
            violations.append(f"schema_and_row_count: expected {len(minimal_bugs)} rows, got {len(df)}")

    with checked(violations, "missing_description_is_empty_string"):
        df = BugzillaScraper._build_dataframe(minimal_bugs, {})
        bodies = df["body"].to_list()
        if not all(v == "" for v in bodies):
            violations.append(f"missing_description_is_empty_string: expected all '', got {bodies}")
        if not all(v is not None for v in bodies):
            violations.append("missing_description_is_empty_string: missing descriptions must be '', never None")

    with checked(violations, "queue_is_product_component_join"):
        df = BugzillaScraper._build_dataframe(minimal_bugs, {b["id"]: "" for b in minimal_bugs})
        for row in df.iter_rows(named=True):
            expected = f"{row['product']}{sep}{row['component']}"
            if row["queue"] != expected:
                violations.append(f"queue_is_product_component_join: expected {expected!r}, got {row['queue']!r}")

    with checked(violations, "rare_pair_remapped"):
        expected_product, expected_component = BUGZILLA_P_C_MERGE_MAP[
            (mergeable_bug["product"], mergeable_bug["component"])
        ]
        df = BugzillaScraper._build_dataframe([mergeable_bug], {mergeable_bug["id"]: ""})
        if df["product"][0] != expected_product:
            violations.append(
                f"rare_pair_remapped: product must remap via BUGZILLA_P_C_MERGE_MAP to "
                f"{expected_product!r}, got {df['product'][0]!r}"
            )
        if df["component"][0] != expected_component:
            violations.append(
                f"rare_pair_remapped: component must remap via BUGZILLA_P_C_MERGE_MAP to "
                f"{expected_component!r}, got {df['component'][0]!r}"
            )

    with checked(violations, "distinct_pairs_do_not_collide"):
        bug_ab_c = {"id": 1, "product": "a_b", "component": "c", "summary": "s", "severity": "n"}
        bug_a_bc = {"id": 2, "product": "a", "component": "b_c", "summary": "s", "severity": "n"}
        df = BugzillaScraper._build_dataframe([bug_ab_c, bug_a_bc], {1: "", 2: ""})
        queues = df["queue"].to_list()
        if queues[0] == queues[1]:
            violations.append(
                f"distinct_pairs_do_not_collide: (a_b, c) and (a, b_c) must not collide into "
                f"the same queue string, both got {queues[0]!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _build_dataframe failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── filter_rare_labels ─────────────────────────────────────────────────────────


def test_filter_rare_labels(rare_label_df):
    violations: list[str] = []

    with checked(violations, "min_bugs_3"):
        out = filter_rare_labels(rare_label_df, min_bugs=3)
        if len(out) != 3:
            violations.append(f"min_bugs_3: expected 3 rows, got {len(out)}")
        products = set(out["product"].to_list())
        if products != {"A"}:
            violations.append(f"min_bugs_3: expected only {{'A'}}, got {products}")

    with checked(violations, "min_bugs_2_still_drops_b"):
        products = set(filter_rare_labels(rare_label_df, min_bugs=2)["product"].to_list())
        if "B" in products:
            violations.append("min_bugs_2_still_drops_b: 'B' has fewer than 2 samples and must stay filtered")

    with checked(violations, "min_bugs_1_keeps_all"):
        n = len(filter_rare_labels(rare_label_df, min_bugs=1))
        if n != 4:
            violations.append(f"min_bugs_1_keeps_all: min_bugs=1 must keep every row, expected 4, got {n}")

    with checked(violations, "unreachable_threshold_drops_all"):
        n = len(filter_rare_labels(rare_label_df, min_bugs=999))
        if n != 0:
            violations.append(f"unreachable_threshold_drops_all: expected 0 rows, got {n}")

    with checked(violations, "empty_input"):
        empty = pl.DataFrame({"product": [], "component": [], "text": []})
        n = len(filter_rare_labels(empty, min_bugs=1))
        if n != 0:
            violations.append(f"empty_input: filtering an empty dataframe must not raise, got {n} rows")

    if violations:
        raise AssertionError(
            f"Validation def filter_rare_labels failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── parser / main / run ────────────────────────────────────────────────────────


def test_parser_and_main(tmp_path, caplog):
    violations: list[str] = []

    with checked(violations, "parser_defaults"):
        args = build_parser().parse_args([])
        if args.out_dir != RAW_DATA:
            violations.append(f"parser_defaults: --out-dir must default to RAW_DATA ({RAW_DATA}), got {args.out_dir}")
        for flag, attr, cfg_field in [
            ("--stem", "stem", "stem"),
            ("--min-bugs", "min_bugs", "min_bugs"),
            ("--max-workers", "max_workers", "max_workers"),
            ("--page-size", "page_size", "page_size"),
        ]:
            actual = getattr(args, attr)
            expected = getattr(ScrapeConfig, cfg_field)
            if actual != expected:
                violations.append(
                    f"parser_defaults: {flag} defaults to {actual!r}, but ScrapeConfig.{cfg_field} "
                    f"is {expected!r} — the CLI has drifted from the dataclass"
                )
        if args.checkpoint_batch != ScrapeConfig.cp_batch:
            violations.append(
                f"parser_defaults: --checkpoint-batch defaults to {args.checkpoint_batch!r}, but "
                f"ScrapeConfig.cp_batch is {ScrapeConfig.cp_batch!r}"
            )
        if args.no_descriptions is not False:
            violations.append("parser_defaults: --no-descriptions must default to off (fetch_descriptions=True)")
        if args.test is not False:
            violations.append("parser_defaults: --test must default to off")

    with checked(violations, "main_builds_config_and_calls_run"):
        args = argparse.Namespace(
            out_dir=tmp_path,
            stem="test_bugs",
            min_bugs=1,
            checkpoint_batch=200,
            max_workers=1,
            page_size=5,
            test=False,
            no_descriptions=True,
        )
        called = []

        async def fake_run(cfg):
            called.append(cfg)

        with patch("src.etl.extract_bugzilla.run", fake_run):
            main(args)
        if len(called) != 1:
            violations.append(
                f"main_builds_config_and_calls_run: main() must invoke run() exactly once, "
                f"got {len(called)} call(s)"
            )

    with checked(violations, "run_writes_both_csvs"):
        cfg = ScrapeConfig(out_dir=tmp_path, stem="bugs", min_bugs=1, fetch_descriptions=False)
        bugs = [make_bug(i) for i in range(5)]

        async def fake_scrape_success(fetch_descriptions=True, limit=None):
            return BugzillaScraper._build_dataframe(bugs, {b["id"]: "" for b in bugs})

        scraper_instance = MagicMock()
        scraper_instance.scrape = fake_scrape_success
        with patch("src.etl.extract_bugzilla.BugzillaScraper", return_value=scraper_instance):
            asyncio.run(run(cfg))
        if not (tmp_path / "bugs.csv").exists():
            violations.append("run_writes_both_csvs: run() must write the filtered CSV")
        if not (tmp_path / "bugs_unfiltered.csv").exists():
            violations.append("run_writes_both_csvs: run() must also write the pre-filter CSV")

    with checked(violations, "run_logs_cancellation"):
        cfg = ScrapeConfig(out_dir=tmp_path, stem="bugs", min_bugs=1, fetch_descriptions=False)

        async def fake_scrape_cancelled(fetch_descriptions=True, limit=None):
            raise asyncio.CancelledError()

        scraper_instance = MagicMock()
        scraper_instance.scrape = fake_scrape_cancelled
        caplog.clear()
        with patch("src.etl.extract_bugzilla.BugzillaScraper", return_value=scraper_instance):
            with caplog.at_level(logging.WARNING, logger="ETL"):
                asyncio.run(run(cfg))
        if not any("cancelled" in r.message.lower() for r in caplog.records):
            violations.append(
                "run_logs_cancellation: a CancelledError during scrape must be logged as a "
                f"warning, not raised — captured {[r.message for r in caplog.records]}"
            )

    if violations:
        raise AssertionError(
            f"Validation def build_parser/main/run failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
