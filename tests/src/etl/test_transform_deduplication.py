"""Unit tests for src/etl/transform_deduplication.py.

One test function per production callable, each collecting every failure into a
`violations` list and raising once at the end, see tests/README_TESTS.md.

Also covers dedup/cleaning ordering (recovered from the deleted
tests/etl/test_dedup_cleaning_order.py): deduplication must run on raw text, before
DataCleaner._clean masks distinguishing content (URLs, emails, error codes, addresses,
paths) to identical placeholder tokens, otherwise genuinely distinct incidents that
only share boilerplate wording collapse into one.
"""

import numpy as np
import polars as pl
import pytest

from src.etl.transform_deduplication import DedupeConfig, Deduplicator, build_parser
from tests.conftest import checked
from tests.src.etl.conftest import clean_texts


def _run(deduplicator: Deduplicator, texts: list[str], **extra_cols) -> pl.DataFrame:
    data = {"raw_text": pl.Series(texts), **{k: pl.Series(v) for k, v in extra_cols.items()}}
    return deduplicator.run(pl.LazyFrame(data), "raw_text").collect()


def _dedup_row_count(deduplicator: Deduplicator, texts: list[str]) -> int:
    lf = pl.LazyFrame({"raw_text": pl.Series(texts)})
    return deduplicator.run(lf, "raw_text").collect().height


# ── DedupeConfig ───────────────────────────────────────────────────────────────


def test_config():
    violations: list[str] = []

    with checked(violations, "band_config_invariant"):
        cfg = DedupeConfig()
        if cfg.n_bands * cfg.band_rows != cfg.n_perm:
            violations.append(
                f"band_config_invariant: bands × rows-per-band must equal n_perm exactly, "
                f"got {cfg.n_bands} × {cfg.band_rows} != {cfg.n_perm}"
            )
        custom = DedupeConfig(n_perm=128, n_bands=8, band_rows=16)
        if custom.n_bands * 16 != 128:
            violations.append("band_config_invariant: a custom band config must also satisfy the invariant")

    with checked(violations, "hash_coefficients"):
        cfg = DedupeConfig()
        if not (cfg._a > 0).all():
            violations.append("hash_coefficients: 'a' must be strictly positive (required by the hash family)")
        if not (cfg._b >= 0).all():
            violations.append("hash_coefficients: 'b' must be non-negative")
        if not isinstance(cfg.fold, int):
            violations.append(f"hash_coefficients: fold must be a plain int, got {type(cfg.fold).__name__}")

    with checked(violations, "hash_arrays_shape_and_seed"):
        cfg = DedupeConfig(n_perm=128, n_bands=8, band_rows=16)
        if cfg._a.shape != (128,):
            violations.append(f"hash_arrays_shape_and_seed: 'a' shape must be (128,), got {cfg._a.shape}")
        if cfg._b.shape != (128,):
            violations.append(f"hash_arrays_shape_and_seed: 'b' shape must be (128,), got {cfg._b.shape}")
        if np.array_equal(DedupeConfig(seed=0)._a, DedupeConfig(seed=99)._a):
            violations.append("hash_arrays_shape_and_seed: different seeds must produce different coefficients")
        if not np.array_equal(DedupeConfig(seed=7)._a, DedupeConfig(seed=7)._a):
            violations.append("hash_arrays_shape_and_seed: the same seed must produce identical coefficients")

    with checked(violations, "invalid_band_config_raises"):
        try:
            DedupeConfig(n_bands=5, band_rows=7, n_perm=256)
            violations.append(
                "invalid_band_config_raises: n_bands × band_rows != n_perm must raise, not construct"
            )
        except AssertionError as exc:
            if "must equal n_perm" not in str(exc):
                violations.append(
                    f"invalid_band_config_raises: raised, but the message doesn't explain the "
                    f"invariant — got {exc!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def DedupeConfig failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _build_signatures / _hash_shingle ────────────────────────────────────────────


def test_signatures(deduplicator):
    violations: list[str] = []

    with checked(violations, "shape_and_dtype"):
        idx = np.arange(4, dtype=np.int64)
        sigs = deduplicator._build_signatures(idx, pl.Series(["a b c", "d e f", "g h i", "j k l"]))
        if sigs.shape != (4, deduplicator.cfg.n_perm):
            violations.append(
                f"shape_and_dtype: expected (4, {deduplicator.cfg.n_perm}), got {sigs.shape}"
            )
        if sigs.dtype != np.uint32:
            violations.append(f"shape_and_dtype: signatures must be uint32, got {sigs.dtype}")

    with checked(violations, "identical_docs_match"):
        idx2 = np.arange(2, dtype=np.int64)
        same = deduplicator._build_signatures(idx2, pl.Series(["same content here"] * 2))
        if not np.array_equal(same[0], same[1]):
            violations.append("identical_docs_match: identical documents must produce identical signatures")

    with checked(violations, "distinct_docs_differ"):
        idx2 = np.arange(2, dtype=np.int64)
        diff = deduplicator._build_signatures(
            idx2, pl.Series(["hello world foo", "completely different content bar"])
        )
        if np.array_equal(diff[0], diff[1]):
            violations.append("distinct_docs_differ: unrelated documents must produce different signatures")

    with checked(violations, "zero_documents"):
        sigs = deduplicator._build_signatures(np.arange(0, dtype=np.int64), pl.Series([], dtype=pl.String))
        if sigs.shape != (0, deduplicator.cfg.n_perm):
            violations.append(
                f"zero_documents: expected shape (0, {deduplicator.cfg.n_perm}), got {sigs.shape}"
            )

    with checked(violations, "hash_shingle_determinism"):
        h = Deduplicator._hash_shingle("hello world")
        if not isinstance(h, int):
            violations.append(f"hash_shingle_determinism: must return a plain int, got {type(h).__name__}")
        if h < 0:
            violations.append(f"hash_shingle_determinism: output must be non-negative, got {h}")
        if Deduplicator._hash_shingle("hello world") != h:
            violations.append("hash_shingle_determinism: hashing the same shingle twice must be deterministic")
        if Deduplicator._hash_shingle("hello world") == Deduplicator._hash_shingle("goodbye world"):
            violations.append(
                "hash_shingle_determinism: different shingles must (almost certainly) hash differently"
            )

    if violations:
        raise AssertionError(
            f"Validation def _build_signatures failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── run ────────────────────────────────────────────────────────────────────────


def test_dedup_run(deduplicator, deduplicator_lenient, near_duplicate_pair):
    base, near = near_duplicate_pair
    violations: list[str] = []

    with checked(violations, "exact_duplicates"):
        for label, texts, expected in [
            ("simple_pair", ["hello world", "hello world", "other"], 2),
            ("five_copies", ["same"] * 5, 1),
            ("all_distinct", ["alpha", "beta", "gamma", "delta"], 4),
            ("whitespace_padding", ["  hello  ", "  hello  ", "other"], 2),
            ("empty_strings", ["", "", "non-empty"], 2),
        ]:
            height = _run(deduplicator, texts).height
            if height != expected:
                violations.append(
                    f"exact_duplicates/{label}: expected {expected} surviving row(s), got {height}"
                )
        result = _run(deduplicator, ["keep me", "keep me", "also keep"])
        if "keep me" not in result["raw_text"].to_list():
            violations.append("exact_duplicates: one copy of the duplicated text must survive, not both dropped")

    with checked(violations, "near_duplicates"):
        height = _run(deduplicator_lenient, [base, near, "unrelated content databases"]).height
        if height != 2:
            violations.append(
                f"near_duplicates: a pair above the similarity threshold must collapse to one "
                f"row (2 rows total with the unrelated text), got {height}"
            )
        distinct_texts = [
            "machine learning gradient descent optimisation neural network",
            "python database indexing query optimizer statistics planner",
            "network packet routing firewall intrusion detection system",
        ]
        height = _run(deduplicator_lenient, distinct_texts).height
        if height != 3:
            violations.append(f"near_duplicates: 3 genuinely unrelated texts must all be kept, got {height}")

    with checked(violations, "stricter_threshold_keeps_at_least_as_many"):
        # A stricter (higher) similarity threshold must never drop more rows than a lenient
        # one - build two genuinely independent Deduplicators; threshold lives on DedupeConfig,
        # not on the Deduplicator instance, and aliasing one object under two names (as the
        # original test did) would silently compare a config against itself.
        d_strict = Deduplicator(DedupeConfig(threshold=0.99, seed=0))
        d_lenient = Deduplicator(DedupeConfig(threshold=0.50, seed=0))
        strict_height = _run(d_strict, [base, near]).height
        lenient_height = _run(d_lenient, [base, near]).height
        if strict_height < lenient_height:
            violations.append(
                f"stricter_threshold_keeps_at_least_as_many: threshold=0.99 kept {strict_height} "
                f"rows, fewer than threshold=0.50's {lenient_height} — a stricter threshold must "
                "never drop more"
            )

    with checked(violations, "schema"):
        result = _run(deduplicator, ["hello world", "hello world", "other"], lang=["en", "en", "de"])
        if "lang" not in result.columns:
            violations.append("schema: extra input columns must be preserved through dedup")
        if "raw_text" not in result.columns:
            violations.append("schema: the deduped text column must be preserved")
        clean = _run(deduplicator, ["a", "b", "a"])
        for internal_col in ("_idx", "_dedup_phase", "_hash"):
            if internal_col in clean.columns:
                violations.append(f"schema: internal bookkeeping column {internal_col} must not leak into output")
        lf = pl.LazyFrame({"raw_text": pl.Series(["a", "b"])})
        if not isinstance(deduplicator.run(lf, "raw_text"), pl.LazyFrame):
            violations.append("schema: run() must return a LazyFrame, not eagerly collect")

    with checked(violations, "edge_cases"):
        d_aggressive = Deduplicator(DedupeConfig(threshold=0.0, seed=0))
        height = _run(d_aggressive, ["alpha beta gamma", "alpha beta delta", "alpha beta epsilon"]).height
        if height < 1:
            violations.append(
                f"edge_cases: even threshold=0.0 (maximally aggressive) must not drop every row, "
                f"got {height}"
            )

        lf_null = pl.LazyFrame({"raw_text": pl.Series(["valid text", None, "other text"])})
        height = deduplicator.run(lf_null, "raw_text").collect().height
        if height < 1:
            violations.append(f"edge_cases: a null row must not crash dedup or wipe out the output, got {height}")

        height = _run(deduplicator, ["the quick brown fox jumps over the lazy dog"] * 60).height
        if height < 1:
            violations.append(
                f"edge_cases: an oversized identical-hash bucket must not be dropped entirely, got {height}"
            )

        lf_repeat = pl.LazyFrame({"raw_text": pl.Series(["foo bar baz"] * 3 + ["unique text here"])})
        first = deduplicator.run(lf_repeat, "raw_text").collect()
        second = deduplicator.run(lf_repeat, "raw_text").collect()
        if not first.equals(second):
            violations.append("edge_cases: running dedup twice with the same seed must be deterministic")

        height = _run(deduplicator, ["only one document"]).height
        if height != 1:
            violations.append(f"edge_cases: a single-row input must pass through unchanged, got {height}")

    with checked(violations, "whitespace_only_not_falsely_deduped"):
        texts = ["   ", "  \t  ", " \n ", "   ", "   ", "   ", "   ", "   ", "   ", "   "]
        height = _run(deduplicator, texts).height
        if height != len(texts):
            violations.append(
                f"whitespace_only_not_falsely_deduped: distinct whitespace-only strings must not "
                f"collapse into each other, expected {len(texts)}, got {height}"
            )

    if violations:
        raise AssertionError(
            f"Validation def run failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _lsh_candidates ────────────────────────────────────────────────────────────


def test_lsh_candidates(deduplicator):
    violations: list[str] = []

    with checked(violations, "none_on_unique_data"):
        texts = pl.Series([" ".join(str(i * 1000 + j) for j in range(20)) for i in range(100)])
        idx = np.arange(100, dtype=np.int64)
        sigs = deduplicator._build_signatures(idx, texts)
        n_cands = len(deduplicator._lsh_candidates(idx, sigs))
        if n_cands != 0:
            violations.append(
                f"none_on_unique_data: 100 mutually unique documents must produce zero LSH "
                f"candidate pairs, got {n_cands}"
            )

    with checked(violations, "false_positive_rate"):
        rng = np.random.default_rng(42)
        vocab = [f"tok{i}" for i in range(500)]
        texts = pl.Series(
            [" ".join(rng.choice(vocab, size=30, replace=False).tolist()) for _ in range(200)]
        )
        idx = np.arange(200, dtype=np.int64)
        sigs = deduplicator._build_signatures(idx, texts)
        cands = deduplicator._lsh_candidates(idx, sigs)
        max_allowed = int(0.01 * 200 * 199 / 2)
        if len(cands) > max_allowed:
            violations.append(
                f"false_positive_rate: too many LSH false positives — {len(cands)} exceeds the "
                f"1% budget of {max_allowed}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _lsh_candidates failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _score_candidates ──────────────────────────────────────────────────────────


def test_score_candidates(deduplicator_lenient, near_duplicate_pair):
    base, near = near_duplicate_pair
    texts = pl.Series([base, near, "completely unrelated database indexing query"])
    idx = np.arange(3, dtype=np.int64)
    sigs = deduplicator_lenient._build_signatures(idx, texts)
    cands = deduplicator_lenient._lsh_candidates(idx, sigs)
    if len(cands) == 0:
        pytest.skip("LSH did not find the near-duplicate pair at this seed — increase n_perm")

    dropped = deduplicator_lenient._score_candidates(idx, sigs, cands)
    dropped_indices = set(dropped["_idx"].to_list())

    violations: list[str] = []
    with checked(violations, "drops_higher_index"):
        if 1 not in dropped_indices:
            violations.append(
                "drops_higher_index: the higher-index member of a near-duplicate pair must be "
                f"dropped, got dropped={sorted(dropped_indices)!r}"
            )
    with checked(violations, "retains_lower_index"):
        if 0 in dropped_indices:
            violations.append(
                "retains_lower_index: the lower-index member of a near-duplicate pair must "
                f"survive, got dropped={sorted(dropped_indices)!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _score_candidates failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── MinHash accuracy ───────────────────────────────────────────────────────────


def test_minhash_jaccard_accuracy(deduplicator, near_duplicate_pair):
    base, near = near_duplicate_pair
    base_shingles = set(Deduplicator._shingles(base))
    near_shingles = set(Deduplicator._shingles(near))
    true_jaccard = len(base_shingles & near_shingles) / len(base_shingles | near_shingles)
    idx = np.arange(2, dtype=np.int64)
    sigs = deduplicator._build_signatures(idx, pl.Series([base, near]))
    estimated = float((sigs[0] == sigs[1]).mean())

    if abs(estimated - true_jaccard) >= 0.08:
        raise AssertionError(
            f"Validation def _build_signatures (Jaccard accuracy) failed with 1 error(s):\n"
            f"MinHash estimate {estimated:.4f} too far from true Jaccard {true_jaccard:.4f}"
        )


# ── Dedup/cleaning ordering ────────────────────────────────────────────────────


def test_dedup_cleaning_order(deduplicator, dc_default, distinct_incident_pair, near_duplicate_pair):
    violations: list[str] = []

    with checked(violations, "cleaning_masks_distinguishing_content"):
        a, b = distinct_incident_pair
        cleaned_a, cleaned_b = clean_texts(dc_default, [a, b])
        if cleaned_a != cleaned_b:
            violations.append(
                "cleaning_masks_distinguishing_content: sanity check failed — after cleaning, "
                "the two distinct incident reports must become byte-identical, otherwise this "
                f"pair doesn't exercise the mechanism under test: {cleaned_a!r} != {cleaned_b!r}"
            )

    with checked(violations, "dedup_before_cleaning_keeps_distinct_incidents"):
        a, b = distinct_incident_pair
        height = _dedup_row_count(deduplicator, [a, b])
        if height != 2:
            violations.append(
                "dedup_before_cleaning_keeps_distinct_incidents: two distinct incident reports "
                "sharing only boilerplate wording, with all identifying content unique per "
                f"report, must both survive dedup on raw pre-cleaning text — got {height} row(s)"
            )

    with checked(violations, "dedup_after_cleaning_would_wrongly_collapse"):
        # This documents the failure mode dedup-before-cleaning ordering avoids: running dedup
        # on already-cleaned text collapses two distinct incidents into one, because cleaning
        # replaced their only distinguishing content with identical placeholder tokens.
        a, b = distinct_incident_pair
        cleaned_a, cleaned_b = clean_texts(dc_default, [a, b])
        height = _dedup_row_count(deduplicator, [cleaned_a, cleaned_b])
        if height != 1:
            violations.append(
                "dedup_after_cleaning_would_wrongly_collapse: expected the false-merge failure "
                f"mode (1 row) when dedup runs on cleaned text, got {height} row(s) — if this is "
                "no longer reproducible, the ordering safeguard may no longer be load-bearing"
            )

    with checked(violations, "genuine_near_duplicates_caught_regardless_of_order"):
        base, near = near_duplicate_pair
        raw_height = _dedup_row_count(deduplicator, [base, near])
        if raw_height != 1:
            violations.append(
                "genuine_near_duplicates_caught_regardless_of_order: a real near-duplicate pair "
                f"must collapse to one row on raw text, got {raw_height} row(s)"
            )
        cleaned_base, cleaned_near = clean_texts(dc_default, [base, near])
        cleaned_height = _dedup_row_count(deduplicator, [cleaned_base, cleaned_near])
        if cleaned_height != 1:
            violations.append(
                "genuine_near_duplicates_caught_regardless_of_order: the same pair must still "
                f"collapse to one row after cleaning, got {cleaned_height} row(s) — ordering only "
                "changes the outcome for pairs whose similarity was manufactured by cleaning"
            )

    if violations:
        raise AssertionError(
            f"Validation def run (dedup/cleaning order) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── build_parser ───────────────────────────────────────────────────────────────


def test_build_parser_defaults():
    args = build_parser().parse_args([])

    violations: list[str] = []
    for flag, attr, actual in [
        ("--n-perm", "n_perm", args.n_perm),
        ("--n-bands", "n_bands", args.n_bands),
        ("--band-rows", "band_rows", args.band_rows),
        ("--threshold", "threshold", args.threshold),
    ]:
        with checked(violations, flag):
            expected = getattr(DedupeConfig, attr)
            if actual != expected:
                violations.append(
                    f"{flag}: the CLI default must match DedupeConfig.{attr} ({expected!r}), "
                    f"got {actual!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def build_parser failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
