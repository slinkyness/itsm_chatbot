"""
src/etl/extract_bugzilla.py
────────────────────────────
Asynchronous scraper for the Bugzilla REST API (https://bugzilla.kernel.org).

Fetches bug reports (id, product, component, summary, severity) across all
selectable products, retrieves the first comment of each bug as its description,
and assembles the result into a Polars DataFrame. Rare product/component pairs
below a configurable threshold are dropped before saving.

Pipeline steps:
  1. Fetch all selectable product names
  2. Paginate through bugs per product (configurable page size)
  3. Fetch descriptions (first comment) with checkpointing and retry logic
  4. Normalise product/component labels via BUGZILLA_P_C_MERGE_MAP (src/config/etl.py)
  5. Filter rare labels and write CSV output

Concurrency:
  Async I/O (aiohttp + asyncio) is favored over threading or multiprocessing
  because scraping is network-bound, not CPU-bound: the bottleneck is waiting
  for HTTP responses, not computation.
  A single async event loop can have hundreds of requests in flight simultaneously
  without the overhead of OS thread context switching.

  asyncio.Semaphore is used instead of a thread pool executor to cap concurrent
  requests. Semaphore acts as a lightweight counter inside the event loop
  that gates coroutine execution without threading overhead.

Checkpointing:
  Descriptions are checkpointed: saved incrementally to
  <out-dir>/descriptions_checkpoint.json every ScrapeConfig.cp_batch requests
  (--checkpoint-batch, default 200).
  This means interrupted runs skip already-fetched descriptions while always
  picking up any new bugs added since the last run.

CLI usage:
  python -m src.etl.extract_bugzilla --test
  python -m src.etl.extract_bugzilla --out-dir data/raw --stem linux_bugs --min-bugs 100
  python -m src.etl.extract_bugzilla --no-descriptions   # skip descriptions, empty body column

Produces:
  <out-dir>/<stem>.csv: filtered output
  <out-dir>/<stem>_unfiltered.csv: full output before label filtering

Project dependencies:
  - log : pre-configured ETL pipeline logger, provided by utils.logging_setup.
          Replace with a standard logger if used outside this project.
"""

import argparse
import asyncio
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import polars as pl
from aiohttp import ClientTimeout

from src.config.etl import (
    BUGZILLA_FIELDS,
    BUGZILLA_P_C_MERGE_MAP,
    BUGZILLA_URL,
    HIERARCHICAL_CONCATENATION,
    RAW_MARKER,
)
from utils.logging_setup import pipeline_logger as log
from utils.paths import RAW_DATA

_SEP = HIERARCHICAL_CONCATENATION.decode()
_BASE_URL = os.environ.get("BUGZILLA_URL", BUGZILLA_URL)
_MERGE_DF = pl.DataFrame(
    [
        {"product": sp, "component": sc, "_new_product": dp, "_new_component": dc}
        for (sp, sc), (dp, dc) in BUGZILLA_P_C_MERGE_MAP.items()
    ]
)


@dataclass
class ScrapeConfig:
    """Scrape settings (CLI flags in brackets).

    Attributes:
        out_dir: Output directory of the CSVs and the description checkpoint [--out-dir].
        stem: Output file stem [--stem].
        min_bugs: Minimum bugs per (product, component) pair kept [--min-bugs].
        max_workers: Concurrent HTTP requests (semaphore size) [--max-workers].
        page_size: Bugs per /bug page [--page-size].
        cp_batch: Descriptions fetched between checkpoint saves [--checkpoint-batch].
        crawl_delay: Seconds slept after each request; drawn once from U(0, 1) when the
            class is defined, so it is constant for the process.
        client_timeout: Per-request timeout in seconds.
        limit: Keep only the first `limit` bugs (--test uses 10); None keeps all.
        fetch_descriptions: Fetch each bug's first comment as its body [--no-descriptions].
    """

    out_dir: Path
    stem: str = "linux_bugs"
    min_bugs: int = 100
    max_workers: int = 10
    page_size: int = 500
    cp_batch: int = 200
    crawl_delay: float = random.uniform(0.0, 1)
    client_timeout: int = 15
    limit: Optional[int] = None
    fetch_descriptions: bool = True


class BugzillaScraper:
    """Async client of the Bugzilla REST API for one scrape; failed description fetches are
    collected in `self.failed` (guarded by `fail_lock`) and retried once."""

    def __init__(self, cfg: ScrapeConfig) -> None:
        self.cfg = cfg
        self.sem = asyncio.Semaphore(self.cfg.max_workers)
        self.cp_description = self.cfg.out_dir / "descriptions_checkpoint.json"
        self.failed: List[int] = []
        self.fail_lock = asyncio.Lock()

    @staticmethod
    def _load_checkpoint(checkpoint: Path) -> Dict[int, str]:
        """{bug_id: description} from the checkpoint JSON, {} when absent; raises ValueError
        when a value is not a string (a corrupt file)."""
        if checkpoint.exists():
            with open(checkpoint, encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.items():
                if not isinstance(v, str):
                    raise ValueError(
                        f"Corrupt checkpoint: key {k!r} has value type "
                        f"{type(v).__name__!r}, expected str"
                    )
            return {int(k): v for k, v in data.items()}
        return {}

    @staticmethod
    def _save_checkpoint(checkpoint: Path, cache: Dict[int, str]) -> None:
        with open(checkpoint, "w", encoding="utf-8") as f:
            json.dump(cache, f)

    # ── Products ──────────────────────────────────────────────────────────────

    async def _get_product_ids(self, session: aiohttp.ClientSession) -> List[int]:
        async with self.sem:
            async with session.get(f"{_BASE_URL}/product_selectable") as resp:
                resp.raise_for_status()
                return (await resp.json())["ids"]

    async def _get_product_names(self, session: aiohttp.ClientSession, ids: List[int]) -> List[str]:
        """Fetch product names in chunks to avoid URL length limits."""
        names: List[Any] = []
        chunk_size = 20
        tasks = [
            self._fetch_product_chunk(session, ids[i : i + chunk_size])
            for i in range(0, len(ids), chunk_size)
        ]
        chunks = await asyncio.gather(*tasks, return_exceptions=True)
        for chunk in chunks:
            if not isinstance(chunk, BaseException):
                names.extend(chunk)
        return names

    async def _fetch_product_chunk(
        self, session: aiohttp.ClientSession, ids: List[int]
    ) -> List[str]:
        """Names of one chunk of product ids (GET /product?ids=...)."""
        async with self.sem:
            async with session.get(
                f"{_BASE_URL}/product",
                params={"ids": ids},
                timeout=ClientTimeout(total=self.cfg.client_timeout),
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()
                return [p["name"] for p in data["products"]]

    async def get_product_names(self, session: aiohttp.ClientSession) -> List[str]:
        """Fetch all Bugzilla product ids, then resolve them to product names."""
        ids = await self._get_product_ids(session)
        return await self._get_product_names(session, ids)

    # ── Bugs ──────────────────────────────────────────────────────────────────

    async def _fetch_bug_page(
        self,
        session: aiohttp.ClientSession,
        product: str,
        offset: int,
    ) -> List[Dict]:
        """One page of a product's bugs (GET /bug), each a dict with the BUGZILLA_FIELDS keys
        id, product, component, summary, severity; [] past the last page."""
        async with self.sem:
            async with session.get(
                f"{_BASE_URL}/bug",
                params={
                    "product": product,
                    "include_fields": BUGZILLA_FIELDS,
                    "limit": self.cfg.page_size,
                    "offset": offset,
                },
                timeout=ClientTimeout(total=self.cfg.client_timeout),
            ) as resp:
                resp.raise_for_status()
                result = (await resp.json()).get("bugs", [])
            await asyncio.sleep(self.cfg.crawl_delay)
            return result

    async def _fetch_all_bugs_for_product(
        self, session: aiohttp.ClientSession, product: str
    ) -> List[Dict]:
        """Paginate through all bugs for one product."""
        all_bugs, offset = [], 0
        while True:
            batch = await self._fetch_bug_page(session, product, offset)
            if not batch:
                break
            all_bugs.extend(batch)
            if len(batch) < self.cfg.page_size:
                break
            offset += self.cfg.page_size
        log.info("[%s] %d bugs", product, len(all_bugs))
        return all_bugs

    async def fetch_all_bugs(
        self, session: aiohttp.ClientSession, products: List[str]
    ) -> List[Dict]:
        """Fetch every bug for every product concurrently, skipping any product
        whose fetch raised (rather than failing the whole batch). Returns one dict per bug
        with the BUGZILLA_FIELDS keys (id, product, component, summary, severity)."""
        tasks = [self._fetch_all_bugs_for_product(session, p) for p in products]
        chunks = await asyncio.gather(*tasks, return_exceptions=True)
        return [bug for chunk in chunks if not isinstance(chunk, BaseException) for bug in chunk]

    # ── Descriptions ──────────────────────────────────────────────────────────

    async def _fetch_description(
        self, session: aiohttp.ClientSession, bug_id: int
    ) -> Tuple[int, str]:
        """(bug_id, first comment text); "" and the id recorded in `self.failed` on a
        non-200 response or any error, "" without failure when the bug has no comments."""
        url = f"{_BASE_URL}/bug/{bug_id}/comment"
        try:
            async with self.sem:
                async with session.get(
                    url, timeout=ClientTimeout(total=self.cfg.client_timeout)
                ) as resp:
                    if resp.status != 200:
                        async with self.fail_lock:
                            self.failed.append(bug_id)
                        return bug_id, ""
                    data = await resp.json()
                    comments = data["bugs"].get(str(bug_id), {}).get("comments", [])
                    await asyncio.sleep(self.cfg.crawl_delay)
                    return bug_id, comments[0]["text"] if comments else ""
        except Exception as e:  # pylint: disable=broad-exception-caught
            log.debug("failed to fetch description for bug %s: %s", bug_id, e)
            async with self.fail_lock:
                self.failed.append(bug_id)
            return bug_id, ""

    async def fetch_descriptions(
        self, session: aiohttp.ClientSession, bug_ids: List[int]
    ) -> Dict[int, str]:
        """Fetch each bug's first comment as its description, resuming from a
        checkpoint cache and retrying failures once before giving up on them. Returns
        {bug_id: text} for the cached plus the new ids ("" where the fetch failed)."""
        cache = self._load_checkpoint(self.cp_description)
        missing = [bid for bid in bug_ids if bid not in cache]
        n = len(missing)
        log.info("fetching %d descriptions (%d already cached)", n, len(cache))

        for batch_start in range(0, n, self.cfg.cp_batch):
            batch = missing[batch_start : batch_start + self.cfg.cp_batch]
            tasks = [self._fetch_description(session, bid) for bid in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            cache.update(
                {
                    bid: text
                    for result in results
                    if not isinstance(result, BaseException)
                    for bid, text in [result]
                }
            )
            self._save_checkpoint(self.cp_description, cache)

            fetched_so_far = min(batch_start + self.cfg.cp_batch, n)
            log.info(
                "%d / %d descriptions fetched, saved at checkpoint %s",
                fetched_so_far,
                n,
                self.cp_description,
            )

        if self.failed:
            log.debug("%d descriptions failed, retrying...", len(self.failed))
            cache = await self._retry_failed(session, cache)
            if self.failed:
                log.warning("%d descriptions unrecoverable after retry", len(self.failed))
                self.failed = []
        log.info("done — %d descriptions fetched", len(cache))
        return cache

    async def _retry_failed(
        self, session: aiohttp.ClientSession, cache: Dict[int, str]
    ) -> Dict[int, str]:
        """Re-fetch every id in `self.failed` once, in checkpointed batches; ids that fail
        again are left in `self.failed`."""
        retry = self.failed.copy()
        self.failed = []

        for batch_start in range(0, len(retry), self.cfg.cp_batch):
            batch = retry[batch_start : batch_start + self.cfg.cp_batch]
            tasks = [self._fetch_description(session, bid) for bid in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            cache.update(
                {
                    bid: text
                    for result in results
                    if not isinstance(result, BaseException)
                    for bid, text in [result]
                }
            )
            self._save_checkpoint(self.cp_description, cache)

        return cache

    # ── Full pipeline ─────────────────────────────────────────────────────────

    async def scrape(
        self,
        limit: Optional[int] = None,
        fetch_descriptions: bool = True,
    ) -> pl.DataFrame:
        """Run the full scrape: products -> bugs -> (optionally) descriptions,
        joined into one DataFrame."""
        async with aiohttp.ClientSession() as session:
            log.info("fetching product names...")
            products = await self.get_product_names(session)
            log.info("found %d products", len(products))

            log.info("fetching bugs...")
            bugs = await self.fetch_all_bugs(session, products)
            log.info("Total bugs fetched: %d", len(bugs))

            if limit:
                bugs = bugs[:limit]

            if fetch_descriptions:
                bug_ids = [b["id"] for b in bugs]
                descriptions = await self.fetch_descriptions(session, bug_ids)
            else:
                descriptions = {b["id"]: "" for b in bugs}

        return self._build_dataframe(bugs, descriptions)

    # ── DataFrame assembly ────────────────────────────────────────────────────

    @staticmethod
    def _build_dataframe(bugs: List[Dict], descriptions: Dict[int, str]) -> pl.DataFrame:
        """One row per bug: id, product, component (both after the merge map), subject (the
        summary), priority (Bugzilla severity), body (the description, "" when missing) and
        queue ("product[CONCAT]component", the hierarchical label)."""
        return (
            pl.DataFrame(
                [
                    {
                        "id": b["id"],
                        "product": b["product"],
                        "component": b["component"],
                        "subject": b["summary"],
                        "priority": b.get("severity"),
                        "body": descriptions.get(b["id"], ""),
                    }
                    for b in bugs
                ]
            )
            .join(_MERGE_DF, on=["product", "component"], how="left")
            .with_columns(
                pl.coalesce(["_new_product", "product"]).alias("product"),
                pl.coalesce(["_new_component", "component"]).alias("component"),
            )
            .drop("_new_product", "_new_component")
            .with_columns(
                pl.concat_str([pl.col("product"), pl.col("component")], separator=_SEP).alias(
                    "queue"
                ),
            )
        )


def filter_rare_labels(df: pl.DataFrame, min_bugs: int) -> pl.DataFrame:
    """Drop product/component pairs with fewer than min_bugs samples (`df` needs the
    product and component columns; all columns are kept)."""
    counts = df.group_by(["product", "component"]).len().filter(pl.col("len") >= min_bugs)
    return df.join(
        counts.select(["product", "component"]),
        on=["product", "component"],
        how="inner",
    )


async def run(cfg: ScrapeConfig) -> None:
    """Scrape per cfg, writing both the unfiltered and rare-label-filtered
    results to cfg.out_dir."""
    log.info(
        "Starting %s scrape — dir=%s stem=%s min_bugs=%d page_size=%d",
        "test" if cfg.limit else "full",
        cfg.out_dir,
        cfg.stem,
        cfg.min_bugs,
        cfg.page_size,
    )
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        scraper = BugzillaScraper(cfg=cfg)
        df = await scraper.scrape(fetch_descriptions=cfg.fetch_descriptions, limit=cfg.limit)
    except asyncio.CancelledError:
        log.warning("Scrape cancelled — checkpoint saved, re-run to resume")
        return
    before = len(df)
    unfiltered_path = out_dir / f"{cfg.stem}_{RAW_MARKER}.csv"
    df.write_csv(unfiltered_path)
    log.info("Found %d results before filtering saved to %s", before, unfiltered_path)

    df = filter_rare_labels(df, min_bugs=cfg.min_bugs)
    log.info("After filtering: %d → %d bugs", before, len(df))

    filtered_path = out_dir / f"{cfg.stem}.csv"
    df.write_csv(filtered_path)
    log.info("Filtered results saved to %s", filtered_path)


def build_parser() -> argparse.ArgumentParser:
    """CLI arg parser for this script, see module docstring for usage."""
    parser = argparse.ArgumentParser(
        description=(
            "Scrape bug reports from the Bugzilla REST API and save them as a CSV. "
            "Fetches bugs in paginated batches, optionally filtering by a minimum count. "
            "Use --test to preview the data structure before a full run."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_argument_group("mode")
    mode.add_argument("--test", action="store_true", help="Fetch 10 bugs and print structure")

    io = parser.add_argument_group("I/O")
    io.add_argument(
        "--out-dir",
        type=Path,
        default=RAW_DATA,
        help="Directory to write output CSV files",
    )
    io.add_argument(
        "--stem",
        default="linux_bugs",
        help="File stem for output CSVs — produces <stem>.csv and <stem>_unfiltered.csv",
    )

    scraping = parser.add_argument_group("scraping")
    scraping.add_argument(
        "--max-workers",
        type=int,
        default=10,
        help="Maximum number of concurrent HTTP requests",
    )
    scraping.add_argument(
        "--page-size",
        type=int,
        default=500,
        help="Number of bugs to fetch per API page",
    )
    scraping.add_argument(
        "--checkpoint-batch", type=int, default=200, help="Batch size of periodical save"
    )
    scraping.add_argument(
        "--no-descriptions",
        action="store_true",
        help="Skip fetching bug descriptions (first comment) — faster, produces empty body column",
    )

    filtering = parser.add_argument_group("filtering")
    filtering.add_argument(
        "--min-bugs",
        type=int,
        default=100,
        help="Minimum number of bugs per product/component pair",
    )
    return parser


def main(args: argparse.Namespace) -> None:
    """Build a ScrapeConfig from parsed CLI args and run the async scrape."""
    cfg = ScrapeConfig(
        out_dir=args.out_dir,
        stem=args.stem,
        min_bugs=args.min_bugs,
        max_workers=args.max_workers,
        cp_batch=args.checkpoint_batch,
        page_size=args.page_size,
        limit=10 if args.test else None,
        fetch_descriptions=not args.no_descriptions,
    )
    asyncio.run(run(cfg))


if __name__ == "__main__":
    main(build_parser().parse_args())
