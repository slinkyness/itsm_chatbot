"""src/etl/transform_cleaning.py: cleans normalized per-corpus data (text cleanup, absent-label
filling for columns a corpus's CorpusSpec doesn't define, hierarchical-label splitting) and
runs deduplication (src/etl/transform_deduplication.py) before writing to CLEANED_DATA.

Pipeline position: data/normalized/<corpus>.csv (src/etl/transform_normalize.py) ->
deduplicate -> DataCleaner.transform -> DataCleaner.split -> data/cleaned/<corpus>/
{train,test}.parquet, one <column>_encoded_vocab.json per encoded column and
cleaning_meta.json. Every model reads these splits (TF-IDF directly, transformers via the
tokenised caches of src/etl/load_model.py).

Usage: python -m src.etl.transform_cleaning [--in-dir ...] [--out-dir ...] [--max-length 1024]
[--test-frac 0.1] [--seed 42] [--drop-language-tag]. Re-running writes a NEW train/test split
over the existing one; the reported models were trained on the existing split, which the
current normalized CSVs no longer reproduce.
"""

import argparse
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import polars as pl
import polars.selectors as cs

from src.config.etl import (
    ABSENT_LABEL,
    BODY_SUBJECT_SEPARATOR,
    BODY_SUBJECT_SEPARATOR_ESCAPED,
    CORPUS_SPECS,
    GLOBAL_LANG_TO_ID,
    GLOBAL_LANG_VOCAB,
    HIERARCHICAL_CONCATENATION,
    LANGUAGE_TAG_PATTERN,
    CorpusSpec,
    corpus_spec_for,
    write_cleaning_meta,
)
from src.etl.transform_deduplication import DedupeConfig, Deduplicator
from utils.logging_setup import pipeline_logger as log
from utils.paths import CLEANED_DATA, NORMALIZED_DATA

# Absent-column filler names derived from the registry
_UNION_TYPE_COLS: List[str] = sorted({s.type_col for s in CORPUS_SPECS.values() if s.type_col})
_UNION_HIER_COLS: List[str] = sorted(
    {c for s in CORPUS_SPECS.values() if s.hierarchical_cols for c in s.hierarchical_cols}
)


@dataclass
class CleanConfig:
    """Cleaning settings: `max_length` is the UTF-8 byte budget of the `truncated` column
    (max_length - 1 bytes are kept), `test_frac` the per-class share held out as test, `seed`
    the shuffle seed of the split."""

    max_length: int = 1024
    test_frac: float = 0.1
    seed: int = 42
    # Keep normalisation's leading `<xx> ` language tag in `full` and `truncated` (Xue et al.
    # 2022, section 4.4: multilingual fine-tuning "with a prefix indicating the language").
    # Until 2026-10-18 _clean's markup rule removed it, so every model trained before then saw
    # no language; False reproduces that data. Recorded in cleaning_meta.json.
    keep_language_tag: bool = True


class DataCleaner:
    """
    Preprocessing pipeline for support tickets and kernel bug reports: `transform` cleans
    text and encodes labels, `split` makes the stratified train/test split.
    Label columns a corpus does not have are filled with ABSENT_LABEL (-1), so both corpora
    share one column set.
    """

    _MASK: int = ABSENT_LABEL
    _SEP: bytes = BODY_SUBJECT_SEPARATOR
    _SEP_ESC: bytes = BODY_SUBJECT_SEPARATOR_ESCAPED
    # Placeholder swapped in for _SEP_ESC before byte-slicing in
    # _truncate_overflow_row. Built from a repeated Private-Use-Area codepoint
    # (3 bytes each in UTF-8) so it's byte-length-matched to _SEP: truncation's
    # budget accounting stays honest (unlike _SEP_ESC, which is longer than the
    # _SEP it unmasks to), and any cut landing inside it hits an invalid UTF-8
    # boundary, so `.decode(errors="ignore")` drops it cleanly instead of
    # leaking a mangled "[JOIN_ESC]" fragment. PUA codepoints never occur in
    # real ticket text, so this can't collide with genuine content.
    _ESC_MARKER: str = "\ue000" * (len(BODY_SUBJECT_SEPARATOR) // 3)

    def __init__(self, config: CleanConfig) -> None:
        assert len(self._ESC_MARKER.encode("utf-8")) == len(self._SEP), (
            "_ESC_MARKER must match _SEP's byte length exactly for _truncate_overflow_row's "
            "budget accounting to stay correct"
        )
        self.cfg = config

    # ── Cleaning ──────────────────────────────────────────────────────────────

    @staticmethod
    def _clean(expr: pl.Expr) -> pl.Expr:
        """The text-cleaning rules, in order, on a String expression: drop control and
        bidi-override characters, replace HTML tags with a space, then mask URLs ([URL]),
        e-mail addresses ([EMAIL]), codes like ABC-123 ([ERRCODE]), 8+ digit numbers ([NUM]),
        8+ hex runs ([ADDR]), slash paths a/b/c ([PATH]), stack frames ([STACK]), register
        dumps ([REG]) and x.y.z versions ([KVER]); finally collapse whitespace. Every rule runs
        on every corpus: the last five target kernel bug text but also rewrite multi_lang
        tickets. The leading language tag is split off before this runs (transform)."""
        return (
            expr.str.replace_all(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x{202a}-\x{202e}]", "")
            .str.replace_all(r"<[^>]+>", " ")
            .str.replace_all(r"https?://\S+", "[URL]")
            .str.replace_all(r"\S+@\S+\.\S+", "[EMAIL]")
            .str.replace_all(r"\b[A-Z]{2,10}-[0-9]{3,}\b", "[ERRCODE]")
            .str.replace_all(r"\b\d{8,}\b", "[NUM]")
            # Patterns aimed at kernel bug text (applied to every corpus)
            .str.replace_all(r"\b(?:0x)?[0-9a-fA-F]{8,}\b", "[ADDR]")
            .str.replace_all(r"(?:[\w/\-]+/){2,}[\w/\-\.]+", "[PATH]")
            .str.replace_all(
                r"\[[ \t\n\r<>0-9a-fA-F]+\]\s*\S+\+0x[0-9a-fA-F]+/0x[0-9a-fA-F]+",
                "[STACK]",
            )
            .str.replace_all(
                r"\b(?:RIP|RSP|RAX|RBX|RCX|RDX|RDI|RSI|R\d{1,2}|CS|SS|CR\d):[ \t0-9a-fA-F]+",
                "[REG]",
            )
            .str.replace_all(r"\d+\.\d+\.\d+[-\w]*", "[KVER]")
            # Normalize spaces
            .str.replace_all(r"\n{3,}", "\n\n")
            .str.replace_all(r"[ \t\n\r]+", " ")
            .str.strip_chars()
        )

    @staticmethod
    def _nfc_normalize(expr: pl.Expr) -> pl.Expr:
        """
        NFC-normalize a string expression.
        """
        return expr.map_batches(
            lambda s: pl.Series(
                s.name,
                [unicodedata.normalize("NFC", v) if v is not None else None for v in s],
                dtype=pl.String,
            ),
            return_dtype=pl.String,
        )

    def _truncate_overflow_row(self, s: str) -> str:
        """Byte-slice a single string that's already known to exceed the budget.
        Only called for the minority of rows that need it, see _add_truncated_column.

        Escaped separators ([JOIN_ESC], 10 bytes) are swapped for _ESC_MARKER (6
        bytes, matching the [JOIN] they unmask to) before slicing: byte-slicing
        the escaped form directly both under-budgets real content (10 bytes spent
        per token that becomes 6) and can cut a [JOIN_ESC] token in half, leaking
        a mangled fragment. The marker is byte-length-matched so the budget math
        stays correct, and being built from a repeated multibyte codepoint, a cut
        landing inside it always hits an invalid UTF-8 boundary that
        `.decode(errors="ignore")` drops cleanly instead of leaking a fragment.
        """
        budget: int = self.cfg.max_length - 1
        sep_str: str = self._SEP.decode()
        sep_esc: str = self._SEP_ESC.decode()

        marked = s.replace(self._ESC_MARKER, "").replace(sep_esc, self._ESC_MARKER)
        raw: bytes = marked.encode("utf-8")
        sep_idx: int = raw.find(self._SEP)
        if sep_idx == -1 or sep_idx >= budget:
            result = raw[:budget].decode("utf-8", errors="ignore")
        else:
            part1: bytes = raw[:sep_idx]
            part2: bytes = raw[sep_idx + len(self._SEP) :]
            remaining: int = budget - len(part1) - 1
            if remaining <= 0:
                result = part1.decode("utf-8", errors="ignore")
            elif remaining >= len(part2):
                result = (part1 + b" " + part2).decode("utf-8", errors="ignore")
            else:
                head_len: int = remaining // 2
                tail_len: int = remaining - head_len
                truncated_part2: bytes = part2[:head_len] + part2[len(part2) - tail_len :]
                result = (part1 + b" " + truncated_part2).decode("utf-8", errors="ignore")
        # sep_str -> space first (any leftover real boundary), *then* unmask the
        # marker back to sep_str - reversing this order would turn the just
        # restored escaped separators into spaces too.
        return result.replace(sep_str, " ").replace(self._ESC_MARKER, sep_str)

    def _add_truncated_column(
        self, lf: pl.LazyFrame, src_col: str, dst_col: str = "truncated"
    ) -> pl.LazyFrame:
        """
        Add `dst_col`: `src_col` truncated to max_length-1 UTF-8 bytes.
        Uses [JOIN] as a subject/body boundary: subject is kept whole, body is
        head+tail trimmed to fill the remaining budget.
        Any [JOIN_ESC] tokens (separator masked by normalize) are unmasked after
        truncation so the original text is restored in the output.

        Split into a vectorized fast path (rows already under budget: the common
        case) and a Python slow path (rows that need byte-accurate truncation) so
        the per-row UDF only runs on the minority of rows that actually need it.
        Polars has no lossy utf-8 decode for Binary-sliced data (`.cast(String)`
        hard-errors on a slice landing mid-multibyte-character), so the slow path
        itself can't be vectorized further without changing truncation semantics.
        """
        budget: int = self.cfg.max_length - 1
        sep_str: str = self._SEP.decode()
        sep_esc: str = self._SEP_ESC.decode()

        lf = lf.with_row_index("_trunc_ord")
        # fill_null(False): null src_col rows route to the fast path, where
        # str.replace_all leaves them null - matching the original `if s is None:
        # return s` short-circuit. Without this, `null > budget` is null (not
        # False), so a naive over_budget mask would silently drop null rows from
        # *both* filter branches.
        over_budget = (pl.col(src_col).str.len_bytes() > budget).fill_null(False)

        fast = lf.filter(~over_budget).with_columns(
            pl.col(src_col)
            .str.replace_all(sep_str, " ", literal=True)
            .str.replace_all(sep_esc, sep_str, literal=True)
            .alias(dst_col)
        )
        slow = lf.filter(over_budget).with_columns(
            pl.col(src_col)
            .map_batches(
                lambda s: pl.Series(
                    s.name, [self._truncate_overflow_row(v) for v in s], dtype=pl.String
                ),
                return_dtype=pl.String,
            )
            .alias(dst_col)
        )
        return pl.concat([fast, slow]).sort("_trunc_ord").drop("_trunc_ord")

    # ── Label helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _encode_labels_join(lf: pl.LazyFrame, col_name: str) -> pl.LazyFrame:
        """Map string labels to integer codes via a join against a distinct/sorted
        vocab frame: `.replace()` against a large unique-sorted lookup array
        regressed at scale (benchmarked); a hash join doesn't. Nulls in `col_name`
        find no vocab match and stay null in `{col_name}_encoded`, matching the
        prior `.replace()` behavior of leaving unmapped/null values untouched."""
        vocab = (
            lf.select(pl.col(col_name))
            .filter(pl.col(col_name).is_not_null())
            .unique()
            .sort(col_name)
            .with_row_index(col_name + "_encoded")
            .with_columns(pl.col(col_name + "_encoded").cast(pl.Int32))
        )
        return lf.join(vocab, on=col_name, how="left")

    def _build_vocab(self, df: pl.DataFrame, col_name: str) -> Dict[int, str]:
        """{class_id: label} for `col_name` in sorted order. Matches the ids
        _encode_labels_join assigns only while the column has no nulls: a null would take id 0
        here (sorted first) but get no id there. The ABSENT_LABEL filter never removes
        anything from these string columns."""
        classes = df[col_name].unique().sort().to_list()
        classes = [c for c in classes if c != self._MASK]
        return dict(enumerate(classes))

    # ── Public API ────────────────────────────────────────────────────────────

    def transform(
        self,
        lf: pl.LazyFrame,
        *,
        spec: CorpusSpec,
        input_col: str = "raw_text",
        prio_col: str = "priority",
        label_col: str = "label",
    ) -> Tuple[pl.DataFrame, Dict[str, Dict]]:
        """
        Apply the full pipeline to a Polars LazyFrame.
        Expects input to be a concatenated string with <ISO-Language> as prefix, which is
        kept in front of `full` and `truncated` when cfg.keep_language_tag (before
        2026-10-18 the markup rule removed it).
        Utilize [JOIN] separators for clean split of otherwise truncated strings.

        Args:
            lf: Deduplicated normalized rows: `input_col` ("<xx> subject[JOIN]body"),
                `prio_col`, `label_col` (queue, or "L1[CONCAT]L2" for a hierarchical
                corpus), the language column and, when the corpus has one, the type column.
            spec: The corpus's CorpusSpec (which label columns exist).
            input_col / prio_col / label_col: Source column names.

        Returns:
            (df, vocabs). `df` has the String columns `full` (cleaned text) and `truncated`
            (byte-trimmed to max_length - 1; the subject is kept whole when it fits the
            budget, else cut itself) plus Int32 `<col>_encoded`
            columns for priority, label, type and the hierarchy levels (ABSENT_LABEL where
            the corpus lacks them) and `language_encoded` (GLOBAL_LANG_TO_ID). Rows with a
            null input are dropped. `vocabs` maps each `<col>_encoded` to {id: label}.
        """
        type_col = spec.type_col
        hierarchical_cols = spec.hierarchical_cols
        lang_col = spec.language_col
        lang_default = spec.language_default

        sep_str: str = self._SEP.decode()
        sep_esc: str = self._SEP_ESC.decode()
        log.info(
            "transform() — input_col='%s', label_col='%s', type_col='%s', prio_col='%s'",
            input_col,
            label_col,
            type_col or "None (will mask)",
            prio_col,
        )
        # lang_col is encoded separately via the fixed GLOBAL_LANG_TO_ID mapping
        # (below), not the generic per-corpus ordinal _encode_labels - every
        # corpus must agree on the same int for the same language.
        encoded: List[str] = (
            [prio_col, label_col]
            + ([type_col] if type_col else [])
            + (hierarchical_cols if hierarchical_cols else [])
        )
        # The leading language tag is split off before _clean (whose markup rule would remove
        # it) and put back in front of the cleaned text, so that both `full` and `truncated`
        # start with it and truncation's byte budget counts it.
        q: pl.LazyFrame = (
            lf.lazy()
            .drop_nulls(subset=[input_col])
            .with_columns(
                pl.col(input_col).str.extract(LANGUAGE_TAG_PATTERN, 1).alias("_lang_tag"),
                pl.col(input_col).str.replace(LANGUAGE_TAG_PATTERN, "").alias(input_col),
            )
            .with_columns(
                self._clean(pl.col(input_col)).alias(input_col),
                pl.coalesce(
                    [
                        cs.by_name(lang_col, require_all=False),
                        pl.lit(lang_default),
                    ]
                ).alias(lang_col),
            )
            .with_columns(
                self._nfc_normalize(pl.col(input_col)).alias("_nfc"),
            )
        )
        if self.cfg.keep_language_tag:
            q = q.with_columns(
                pl.when(pl.col("_lang_tag").is_not_null())
                .then(pl.col("_lang_tag") + pl.lit(" ") + pl.col("_nfc"))
                .otherwise(pl.col("_nfc"))
                .alias("_nfc")
            )
        q = q.drop(input_col, "_lang_tag")

        # For hierarchical corpora the label column stores "L1[CONCAT]L2"; split
        # it into separate columns before encoding so _encode_labels can find them.
        if hierarchical_cols:
            _concat_sep = HIERARCHICAL_CONCATENATION.decode()
            _split = pl.col(label_col).str.splitn(_concat_sep, len(hierarchical_cols))
            q = q.with_columns(
                *(
                    _split.struct.field(f"field_{i}").alias(col)
                    for i, col in enumerate(hierarchical_cols)
                )
            )

        q = self._add_truncated_column(q, "_nfc", "truncated")
        q = q.with_columns(
            pl.col("_nfc")
            .str.replace_all(sep_str, " ", literal=True)
            .str.replace_all(sep_esc, sep_str, literal=True)
            .alias("full"),
            pl.col(lang_col)
            .replace_strict(GLOBAL_LANG_TO_ID, default=None, return_dtype=pl.Int32)
            .alias(f"{lang_col}_encoded"),
            *(
                [pl.lit(self._MASK).cast(pl.Int32).alias(f"{c}_encoded") for c in _UNION_TYPE_COLS]
                if type_col is None
                else []
            ),
            *(
                [pl.lit(self._MASK).cast(pl.Int32).alias(f"{c}_encoded") for c in _UNION_HIER_COLS]
                if hierarchical_cols is None
                else []
            ),
        ).drop("_nfc")
        for c in encoded:
            q = self._encode_labels_join(q, c)
        log.debug("transform() query plan:\n%s", q.explain())

        collected: pl.DataFrame = q.collect()

        n_input = lf.select(pl.len()).collect().item()
        dropped = n_input - len(collected)
        if dropped:
            log.warning("Dropped %d null rows (%d → %d)", dropped, n_input, len(collected))

        n_trunc = int(
            (collected["truncated"].str.len_bytes() < collected["full"].str.len_bytes()).sum()
        )
        if n_trunc:
            log.warning(
                "Truncated %d / %d sequences to %d bytes",
                n_trunc,
                len(collected),
                self.cfg.max_length - 1,
            )

        # Vocab is built for the human-readable string columns only.
        # hierarchical_cols (label_l1, label_l2) are also included so callers
        # can decode integer predictions back to product/component names.
        # lang_col uses the fixed GLOBAL_LANG_VOCAB, not a per-corpus rebuild,
        # so every corpus's language_encoded_vocab.json is identical.
        vocab_cols = (
            [prio_col, label_col]
            + ([type_col] if type_col else [])
            + (hierarchical_cols if hierarchical_cols else [])
        )
        vocabs: Dict[str, Dict] = {
            f"{col}_encoded": self._build_vocab(collected, col) for col in vocab_cols
        }
        vocabs[f"{lang_col}_encoded"] = dict(GLOBAL_LANG_VOCAB)

        log.info(
            "transform() done — %d rows | %s",
            len(collected),
            "  ".join(f"{k}={len(v)}" for k, v in vocabs.items()),
        )
        return (
            collected.select(
                cs.ends_with("_encoded") | cs.ends_with("full") | cs.ends_with("truncated")
            ),
            vocabs,
        )

    def split(
        self,
        df: pl.DataFrame,
        test_frac: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """
        Stratified into combined train and val split with test-set keeping label distribution.
        Returns (train_df, test_df).

        `df` is `transform`'s output. Rows are shuffled with `seed`, then within each
        `label_encoded` class the first `test_frac` share goes to test (at least one row, so
        a single-row class lands only in test). Classes of the other targets that end up
        absent from test are logged as warnings.
        Every validation set is cut later from train (per-trial splits in the HPO stages, the
        fixed phase-four slice in src/evaluation/scoring.py), never from test. Defaults come from
        CleanConfig.
        """
        test_frac = test_frac if test_frac is not None else self.cfg.test_frac
        seed = seed if seed is not None else self.cfg.seed
        if test_frac >= 1.0:
            log.warning("test_frac=%.2f — leaves no training data", test_frac)

        log.info(
            "split() — %d rows, train=%.0f%% test=%.0f%% seed=%d",
            len(df),
            (1 - test_frac) * 100,
            test_frac * 100,
            seed,
        )
        q: pl.LazyFrame = (
            df.sample(fraction=1.0, shuffle=True, seed=seed)
            .lazy()
            .with_columns(
                (
                    pl.int_range(pl.len()).over("label_encoded") / pl.len().over("label_encoded")
                ).alias("_rank")
            )
            .with_columns(
                pl.when(pl.col("_rank") < test_frac)
                .then(pl.lit("test"))
                .otherwise(pl.lit("train"))
                .alias("_split")
            )
        )
        log.debug("split() query plan:\n%s", q.explain())

        train, test = pl.collect_all(
            [
                q.filter(pl.col("_split") == "train").drop("_rank", "_split"),
                q.filter(pl.col("_split") == "test").drop("_rank", "_split"),
            ]
        )

        log.info("split() done — train: %d, test: %d", len(train), len(test))

        if log.isEnabledFor(10):
            available_targets = [c for c in q.collect_schema().names() if c.endswith("_encoded")]
            split_df = q.select(["_split"] + available_targets).collect()
            coverage = (
                split_df.unpivot(
                    index="_split",
                    on=available_targets,
                    variable_name="target",
                    value_name="class",
                )
                .group_by(["target", "class", "_split"])
                .agg(pl.len().alias("n"))
                .sort(["target", "class", "_split"])
                .group_by(["target", "class"], maintain_order=True)
                .agg(
                    pl.col("_split").alias("splits_present"),
                    (pl.col("_split") + pl.lit("=") + pl.col("n").cast(pl.String)).alias(
                        "split_counts"
                    ),
                )
                .with_columns(
                    pl.col("splits_present").list.contains("test").alias("in_test"),
                    pl.col("split_counts").list.join(", ").alias("_class_dist"),
                )
                .with_columns(
                    (
                        pl.col("class").cast(pl.String)
                        + pl.lit(" [")
                        + pl.col("_class_dist")
                        + pl.lit("]")
                    ).alias("class_dist_entry")
                )
                .group_by("target", maintain_order=True)
                .agg(
                    pl.len().alias("n_total"),
                    pl.col("in_test").sum().alias("n_test"),
                    pl.col("class").filter(~pl.col("in_test")).alias("missing_test"),
                    pl.col("class_dist_entry").alias("class_dist_entries"),
                )
                .sort("target")
                .with_columns(
                    (
                        pl.lit("split() ")
                        + pl.col("target")
                        + pl.lit(" coverage — total: ")
                        + pl.col("n_total").cast(pl.String)
                        + pl.lit(" | test: ")
                        + pl.col("n_test").cast(pl.String)
                        + pl.lit(" (missing ")
                        + (pl.col("n_total") - pl.col("n_test")).cast(pl.String)
                        + pl.lit(")\n    ")
                        + pl.col("class_dist_entries").list.join("\n    ")
                    ).alias("_dbg_msg"),
                    pl.when(pl.col("missing_test").list.len() > 0)
                    .then(
                        pl.lit("split() ")
                        + pl.col("target")
                        + pl.lit(" — classes absent from test: ")
                        + pl.col("missing_test")
                        .list.sort()
                        .list.eval(pl.element().cast(pl.String))
                        .list.join(", ")
                    )
                    .otherwise(pl.lit(None))
                    .alias("_warn_msg"),
                )
            )
            for msg in coverage["_dbg_msg"].to_list():
                log.debug(msg)
            for msg in coverage["_warn_msg"].drop_nulls().to_list():
                log.warning(msg)

        return train, test


def build_parser() -> argparse.ArgumentParser:
    """CLI arg parser for this script, see module docstring for usage."""
    parser = argparse.ArgumentParser(
        description=(
            "Clean and split normalised CSV files into train/test parquet splits. "
            "Processes files whose stem contains 'multi_lang' or 'linux'."
        )
    )
    # ── data ──────────────────────────────────────────────────────────────────
    data = parser.add_argument_group("data")
    data.add_argument("--in-dir", type=Path, default=NORMALIZED_DATA)
    data.add_argument("--out-dir", type=Path, default=CLEANED_DATA)

    # ── cleaning ──────────────────────────────────────────────────────────────
    clean = parser.add_argument_group("cleaning")
    clean.add_argument("--max-length", type=int, default=CleanConfig.max_length)
    clean.add_argument("--test-frac", type=float, default=CleanConfig.test_frac)
    clean.add_argument("--seed", type=int, default=CleanConfig.seed)
    clean.add_argument(
        "--drop-language-tag",
        action="store_true",
        help="Remove the leading <xx> language tag, as every run before 2026-10-18 did "
        "(reproduces the data of the reported models). Recorded in cleaning_meta.json.",
    )

    # ── deduplication ─────────────────────────────────────────────────────────
    dedup = parser.add_argument_group("deduplication")
    dedup.add_argument("--n-perm", type=int, default=DedupeConfig.n_perm)
    dedup.add_argument("--n-bands", type=int, default=DedupeConfig.n_bands)
    dedup.add_argument("--band-rows", type=int, default=DedupeConfig.band_rows)
    dedup.add_argument("--threshold", type=float, default=DedupeConfig.threshold)

    return parser


def main(args: argparse.Namespace) -> None:
    """Clean+deduplicate every normalized file in args.in_dir matching a
    'multi'/'linux' corpus marker, writing results to args.out_dir (default CLEANED_DATA)."""
    target_files = [
        fp
        for fp in args.in_dir.iterdir()
        if fp.suffix == ".csv" and any(marker in fp.stem for marker in ("multi", "linux"))
    ]
    if not target_files:
        log.warning(
            "No matching files found in %s — expected 'multi' or 'linux' in stem",
            args.in_dir,
        )
        return
    log.info(
        "Found %d files to process: %s",
        len(target_files),
        [fp.name for fp in target_files],
    )

    deduplicator = Deduplicator(
        DedupeConfig(
            n_perm=args.n_perm,
            n_bands=args.n_bands,
            band_rows=args.band_rows,
            threshold=args.threshold,
            seed=args.seed,
        )
    )
    cleaner = DataCleaner(
        CleanConfig(
            max_length=args.max_length,
            test_frac=args.test_frac,
            seed=args.seed,
            keep_language_tag=not args.drop_language_tag,
        )
    )

    for fp in target_files:
        log.info("Processing %s", fp.name)
        lf_raw = pl.scan_csv(fp)
        n_before = lf_raw.select(pl.len()).collect().item()
        lf_dedup = deduplicator.run(lf_raw, input_col="raw_text")
        n_after = lf_dedup.select(pl.len()).collect().item()
        log.info(
            "%s — %d → %d rows (dropped %d)",
            fp.name,
            n_before,
            n_after,
            n_before - n_after,
        )
        spec = corpus_spec_for(fp.stem)
        df_clean, vocabs = cleaner.transform(lf_dedup, spec=spec)
        train_df, test_df = cleaner.split(df_clean)

        out_dir = args.out_dir / fp.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        for col, vocab in vocabs.items():
            (out_dir / f"{col}_vocab.json").write_text(
                json.dumps(vocab, indent=4), encoding="utf-8"
            )

        train_df.write_parquet(out_dir / "train.parquet")
        test_df.write_parquet(out_dir / "test.parquet")
        write_cleaning_meta(out_dir, {"language_tag": cleaner.cfg.keep_language_tag})

        log.info(
            "Saved splits to %s — train: %d, test: %d",
            out_dir,
            len(train_df),
            len(test_df),
        )


if __name__ == "__main__":
    main(build_parser().parse_args())
