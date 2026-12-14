"""src/etl/transform_deduplication.py: duplicate removal over a corpus's text column, run by
src/etl/transform_cleaning.py before cleaning and splitting, to reduce near-identical tickets
landing on both sides of the train/test split.

Two phases in Deduplicator.run: exact duplicates (same whitespace-stripped text, hashed), then
near duplicates via MinHash over word-bigram shingles and LSH banding (DedupeConfig's
n_perm/n_bands/band_rows control the hash/banding scheme); LSH candidate pairs whose
MinHash-estimated Jaccard similarity reaches DedupeConfig.threshold are dropped. The earlier
row of each duplicate pair is kept. Not exhaustive: it runs on the raw text, so texts that
differ only in what cleaning later masks (URLs, numbers, paths) can still end up identical,
and pairs in buckets larger than max_bucket_size are never compared.
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import xxhash

from utils.logging_setup import pipeline_logger as log
from utils.paths import NORMALIZED_DATA


@dataclass
class DedupeConfig:
    """MinHash/LSH settings. n_bands * band_rows must equal n_perm (asserted); with b=16
    bands of r=16 rows a pair becomes a candidate with probability 1 - (1 - J^16)^16, which
    rises steeply around J ~ 0.84. `seed` draws the hash coefficients; buckets with more than
    `max_bucket_size` rows are skipped to bound the pair count (n rows give n(n-1)/2 pairs)."""

    n_perm: int = 256  # hash functions
    n_bands: int = 16  # b
    band_rows: int = 16  # r
    threshold: float = 0.80  # final Jaccard filter
    seed: int = 0

    # Hash constants (populated in __post_init__)
    _a: np.ndarray = field(init=False, repr=False)
    _b: np.ndarray = field(init=False, repr=False)

    prime: int = field(default=(1 << 61) - 1, init=False, repr=False)
    fold: int = field(default=int(np.uint64(0x9E3779B97F4A7C15)), init=False, repr=False)
    max_bucket_size: int = field(default=50, init=False, repr=False)

    @property
    def a(self) -> "np.ndarray":
        """Multipliers of the n_perm universal hashes (a * h + b) mod prime, int64 (n_perm,)."""
        return self._a

    @property
    def b(self) -> "np.ndarray":
        """Offsets of the n_perm universal hashes, int64 (n_perm,)."""
        return self._b

    def __post_init__(self) -> None:
        assert self.n_bands * self.band_rows == self.n_perm, (
            f"n_bands ({self.n_bands}) × band_rows ({self.band_rows}) "
            f"must equal n_perm ({self.n_perm})"
        )
        rng = np.random.default_rng(self.seed)
        self._a = rng.integers(1, self.prime, self.n_perm, dtype=np.int64)
        self._b = rng.integers(0, self.prime, self.n_perm, dtype=np.int64)


class Deduplicator:
    """
    Deduplicator pipeline for normalized data.
    Corpus wide inspection and deduplication for similar entries.
    """

    # Docs per batch when vectorizing signature hashing (_build_signatures). Bounds
    # the peak (n_perm x total_shingles_in_batch) projection matrix so a corpus
    # with very long documents doesn't blow up memory the way flattening the
    # *entire* corpus into one matrix would.
    _SIG_BATCH_DOCS: int = 2000

    def __init__(self, cfg: DedupeConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def _find_exact_duplicates(lf: pl.LazyFrame, input_col: str) -> pl.LazyFrame:
        """Row indices (`_idx`, from with_row_index) to drop as exact duplicates: every row
        of a same-stripped-text group except the lowest index."""
        # Exclude non-empty strings whose stripped form is empty (whitespace-only):
        # stripping collapses all whitespace variants to "" causing false duplicates.
        # Truly empty strings ("") still participate so exact empty dupes are caught.
        return (
            lf.with_columns(pl.col(input_col).str.strip_chars().alias("_stripped"))
            .filter(
                (pl.col(input_col).str.len_bytes() == 0) | (pl.col("_stripped").str.len_bytes() > 0)
            )
            .with_columns(pl.col("_stripped").hash().alias("_hash"))
            .group_by("_hash")
            .agg(pl.col("_idx").sort())
            .filter(pl.col("_idx").list.len() > 1)
            .with_columns(pl.col("_idx").list.slice(1))
            .explode("_idx", empty_as_null=True)  # lists hold >= 1 index here, so no-op
            .select("_idx")
        )

    @staticmethod
    def _hash_shingle(s: str) -> int:
        return xxhash.xxh64(s).intdigest() & 0x7FFFFFFFFFFFFFFF

    @staticmethod
    def _shingles(text: str) -> list[str]:
        """
        Word bigrams as shingles. Captures structural order so that tickets
        with the same vocabulary but different sentence structure get a lower
        Jaccard score than bag-of-words would give them.
        Falls back to unigrams when the text is a single word.
        """
        toks = (text or "").split()
        if len(toks) < 2:
            return toks
        return [f"{toks[i]}\x00{toks[i + 1]}" for i in range(len(toks) - 1)]

    def _build_signatures(self, idx: np.ndarray, texts: pl.Series) -> np.ndarray:
        """MinHash signatures, uint32 array (n_docs, n_perm), one row per text. `idx` is the
        int64 row index (np.arange), `texts` the stripped String column in the same order.
        Texts without shingles get a row-unique signature so they never match each other."""
        cfg = self.cfg
        a = cfg.a  # (n_perm,)
        b = cfg.b
        n_docs = len(idx)
        sigs: np.ndarray = np.full((n_docs, cfg.n_perm), np.iinfo(np.uint32).max, dtype=np.uint32)

        all_shingles = [
            list(dict.fromkeys(self._shingles(text))) for text in texts  # dedupe, preserve order
        ]
        counts: np.ndarray = np.fromiter(
            (len(s) for s in all_shingles), dtype=np.int64, count=n_docs
        )
        empty_mask = counts == 0
        if empty_mask.any():
            # No content to compare - assign a signature unique to this row so
            # whitespace-only texts never hash-collide with each other.
            sigs[empty_mask] = (idx[empty_mask] % (np.iinfo(np.uint32).max + 1)).astype(np.uint32)[
                :, None
            ]

        nonempty_pos = np.flatnonzero(~empty_mask)
        for start in range(0, len(nonempty_pos), self._SIG_BATCH_DOCS):
            batch_pos = nonempty_pos[start : start + self._SIG_BATCH_DOCS]
            batch_counts = counts[batch_pos]
            flat_shingles = [s for p in batch_pos for s in all_shingles[p]]
            # np.fromiter + count pre-allocates; avoids building an intermediate Python list
            tok_hashes: np.ndarray = np.fromiter(
                (xxhash.xxh64_intdigest(s) & 0x7FFFFFFFFFFFFFFF for s in flat_shingles),
                dtype=np.int64,
                count=len(flat_shingles),
            )
            # One projection matrix for the whole batch: (n_perm, total_batch_shingles).
            # Per-shingle hashing is unavoidably Python-level (xxhash has no vectorized
            # batch API), but this replaces one small matrix build+reduce per document
            # with one per batch, segmented back out per document via reduceat.
            proj = (a[:, None] * tok_hashes[None, :] + b[:, None]) % cfg.prime
            offsets = np.concatenate(([0], np.cumsum(batch_counts)))[:-1]
            batch_mins = np.minimum.reduceat(proj, offsets, axis=1).T.astype(np.uint32)
            sigs[batch_pos] = batch_mins

        return sigs

    def _lsh_candidates(self, idx: np.ndarray, sigs: np.ndarray) -> pl.DataFrame:
        """Candidate pairs sharing at least one LSH band bucket: DataFrame (a: Int64,
        b: Int64) of row indices with a < b, unique. `sigs` is `_build_signatures`' output."""
        n_docs = len(idx)
        # Build all band hashes at once: (n_docs, n_bands)
        band_sigs: np.ndarray = sigs.reshape(n_docs, self.cfg.n_bands, self.cfg.band_rows).astype(
            np.uint64
        )
        acc: np.ndarray = np.zeros((n_docs, self.cfg.n_bands), dtype=np.uint64)
        for r in range(self.cfg.band_rows):
            acc = acc * self.cfg.fold ^ band_sigs[:, :, r]

        # Single Polars frame: (n_docs * n_bands, 3)
        doc_ids: np.ndarray = np.repeat(idx, self.cfg.n_bands)
        band_ids: np.ndarray = np.tile(np.arange(self.cfg.n_bands, dtype=np.int32), n_docs)
        buckets: np.ndarray = acc.ravel().view(np.int64)

        band_df = pl.DataFrame(
            {
                "idx": pl.Series(doc_ids),
                "band": pl.Series(band_ids),
                "bucket": pl.Series(buckets),
            }
        )

        band_df = band_df.join(
            band_df.group_by(["band", "bucket"])
            .agg(pl.len().alias("cnt"))
            .filter((pl.col("cnt") > 1) & (pl.col("cnt") <= self.cfg.max_bucket_size))
            .select(["band", "bucket"]),
            on=["band", "bucket"],
        )

        return (
            band_df.join(band_df, on=["band", "bucket"])
            .filter(pl.col("idx") < pl.col("idx_right"))
            .select(pl.col("idx").alias("a"), pl.col("idx_right").alias("b"))
            .unique()
        )

    def _score_candidates(
        self,
        idx: np.ndarray,
        sigs: np.ndarray,
        cands: pl.DataFrame,
    ) -> pl.DataFrame:
        """
        Estimates Jaccard for each candidate pair via MinHash agreement fraction.
        Returns pairs at or above threshold, sorted descending by jaccard.
        Drops _idx values for the 'b' side (higher index = later seen).
        """
        if len(cands) == 0:
            return pl.DataFrame(schema={"_idx": pl.Int64})

        a_arr = cands["a"].to_numpy()
        b_arr = cands["b"].to_numpy()

        # idx is sorted (it's np.arange), so searchsorted gives O(log n) per lookup
        # but np.searchsorted is fully vectorized - one call for all pairs
        a_pos = np.searchsorted(idx, a_arr)
        b_pos = np.searchsorted(idx, b_arr)

        jaccard = (sigs[a_pos] == sigs[b_pos]).mean(axis=1).astype(np.float32)

        return (
            cands.with_columns(pl.Series("jaccard", jaccard))
            .filter(pl.col("jaccard") >= self.cfg.threshold)
            .sort("jaccard", descending=True)
            .select(pl.col("b").alias("_idx"))
        )

    @staticmethod
    def _report(df_annotated: pl.DataFrame) -> None:
        """Log row counts per `_dedup_phase` ("exact" | "near" | "keep") and the drop share."""
        counts = (
            df_annotated.group_by("_dedup_phase").agg(pl.len().alias("cnt")).sort("_dedup_phase")
        )
        total = counts["cnt"].sum()
        dropped = counts.filter(pl.col("_dedup_phase") != "keep")["cnt"].sum()
        if total != 0:
            for row in counts.iter_rows(named=True):
                log.info(
                    "%-6s %5d rows  (%.1f%%)",
                    row["_dedup_phase"],
                    row["cnt"],
                    100 * row["cnt"] / total,
                )
            log.info(
                "total dropped: %d / %d  (%.1f%%)",
                dropped,
                total,
                100 * dropped / total,
            )

    def run(self, lf: pl.LazyFrame, input_col: str) -> pl.LazyFrame:
        """Drop exact and near-duplicate rows (MinHash LSH candidates scored
        against DedupeConfig.threshold) from lf's input_col, logging a
        per-phase drop report, and return the deduplicated frame (same columns, original
        row order). Collects the whole frame: memory is O(rows x n_perm) for the signatures."""
        texts = lf.select(pl.col(input_col).str.strip_chars()).collect().to_series()
        idx: np.ndarray = np.arange(len(texts), dtype=np.int64)

        lf = lf.with_row_index("_idx")
        drop_exact = self._find_exact_duplicates(lf, input_col)

        sigs = self._build_signatures(idx, texts)
        cands = self._lsh_candidates(idx, sigs)
        drop_near = self._score_candidates(idx, sigs, cands)

        drop_exact_list = drop_exact.collect()["_idx"].to_list()
        drop_near_list = drop_near["_idx"].to_list()

        lf_annotated = lf.with_columns(
            pl.when(pl.col("_idx").is_in(drop_exact_list))
            .then(pl.lit("exact"))
            .when(pl.col("_idx").is_in(drop_near_list))
            .then(pl.lit("near"))
            .otherwise(pl.lit("keep"))
            .alias("_dedup_phase")
        )
        df_annotated = lf_annotated.collect()
        self._report(df_annotated)

        return (
            df_annotated.filter(pl.col("_dedup_phase") == "keep")
            .drop("_idx", "_dedup_phase")
            .lazy()
        )


def build_parser() -> argparse.ArgumentParser:
    """CLI arg parser for this script, see module docstring for usage."""
    parser = argparse.ArgumentParser(
        description=(
            "Deduplicate normalised CSV files by removing exact and near-duplicate "
            "entries. Processes files whose stem contains 'multi_lang' or 'linux'."
        )
    )
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=NORMALIZED_DATA,
        help="Directory containing normalised CSV files (default: NORMALIZED_DATA from "
        "utils.paths)",
    )
    parser.add_argument(
        "--n-perm",
        type=int,
        default=DedupeConfig.n_perm,
        help="Number of MinHash permutations — higher = more accurate, slower (default: 256)",
    )
    parser.add_argument(
        "--n-bands",
        type=int,
        default=DedupeConfig.n_bands,
        help="Number of LSH bands b — must satisfy b * band_rows == n_perm (default: 16)",
    )
    parser.add_argument(
        "--band-rows",
        type=int,
        default=DedupeConfig.band_rows,
        help="Rows per band r — must satisfy n_bands * r == n_perm (default: 16)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DedupeConfig.threshold,
        help="Minimum Jaccard similarity to consider a near-duplicate (default: 0.80)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DedupeConfig.seed,
        help="Random seed for reproducible MinHash (default: 0)",
    )
    return parser
