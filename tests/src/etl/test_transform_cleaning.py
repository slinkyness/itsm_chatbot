"""Unit tests for src/etl/transform_cleaning.py.

One test function per production callable, each collecting every failure into a
`violations` list and raising once at the end, see tests/README_TESTS.md.

Expected values are derived from production constants (`CleanConfig`, `DedupeConfig`,
`BODY_SUBJECT_SEPARATOR`, `ABSENT_LABEL`, `CORPUS_SPECS`) rather than restated as
literals, so a change to the pipeline's vocabulary breaks these tests instead of
silently drifting past them.
"""

import logging
import unicodedata

import polars as pl

from src.config.etl import (
    ABSENT_LABEL,
    BODY_SUBJECT_SEPARATOR,
    BODY_SUBJECT_SEPARATOR_ESCAPED,
    CORPUS_SPECS,
    HIERARCHICAL_CONCATENATION,
    CorpusSpec,
)
from src.etl.transform_cleaning import CleanConfig, DataCleaner, build_parser, main
from src.etl.transform_deduplication import DedupeConfig
from tests.conftest import checked
from tests.src.etl.conftest import build_cleaner, clean_texts, nfc_texts, truncate_texts

SEP = BODY_SUBJECT_SEPARATOR.decode()
SEP_ESC = BODY_SUBJECT_SEPARATOR_ESCAPED.decode()

# How many bytes the escaped form costs over the real separator. `_truncate` computes
# its byte budget on the escaped text but emits the unescaped text, so this is the
# per-token difference between "bytes budgeted" and "bytes delivered".
ESCAPE_DELTA = len(BODY_SUBJECT_SEPARATOR_ESCAPED) - len(BODY_SUBJECT_SEPARATOR)

# Fragments that can only appear if a byte cut landed inside a [JOIN_ESC] token.
# Derived from the constant so a change to the escape spelling keeps these honest.
_ESC_HEAD_FRAGMENT = SEP_ESC[: len(SEP) + 1]  # "[JOIN_"
_ESC_TAIL_FRAGMENT = SEP_ESC[len(SEP) - 1 :]  # "_ESC]"


# ── _clean ─────────────────────────────────────────────────────────────────────


def test_clean(cleaner):
    violations: list[str] = []

    with checked(violations, "replacements"):
        for label, text, present, absent in [
            ("html", "<b>hello</b>", None, "<b>"),
            ("url", "visit https://example.com now", "[URL]", None),
            ("email", "contact user@example.com", "[EMAIL]", None),
            ("errcode", "Error: AB-1234", "[ERRCODE]", None),
            ("num", "order 12345678 confirmed", "[NUM]", None),
            ("addr", "at address 0xdeadbeef", "[ADDR]", None),
            ("newlines", "a\n\n\n\nb", None, "\n\n\n"),
        ]:
            result = clean_texts(cleaner, [text])[0]
            if present is not None and present not in result:
                violations.append(
                    f"replacements/{label}: {present} mask missing — {text!r} cleaned to {result!r}"
                )
            if absent is not None and absent in result:
                violations.append(
                    f"replacements/{label}: {absent!r} must be stripped — "
                    f"{text!r} cleaned to {result!r}"
                )

    with checked(violations, "control_chars"):
        for cp in range(0x01, 0x09):
            result = clean_texts(cleaner, [f"ok{chr(cp)}text"])[0]
            if chr(cp) in result:
                violations.append(
                    f"control_chars: U+{cp:04X} must be stripped, survived in {result!r}"
                )
        for label, text, banned in [
            ("null", "before\x00after", "\x00"),
            ("rtl_override", "normal‮ignored", "‮"),
            ("ltr_embedding", "text‪embedded", "‪"),
        ]:
            result = clean_texts(cleaner, [text])[0]
            if banned in result:
                violations.append(
                    f"control_chars/{label}: bidi/control char must be stripped, got {result!r}"
                )

    with checked(violations, "unusual_input"):
        for label, text in [
            ("replacement_char", "bad�bytes"),
            ("private_use_area", "tag\U000f0000marker"),
        ]:
            result = clean_texts(cleaner, [text])[0]
            if not isinstance(result, str):
                violations.append(
                    f"unusual_input/{label}: must clean to a str, got {type(result).__name__}"
                )

    with checked(violations, "regex_boundaries"):
        for label, text, leaked in [
            ("arabic_digits", "code AB-٠١٢٣", "[ERRCODE]"),
            ("zwj_email", "user‍@example.com", "user@example.com"),
            ("zwsp_url", "https://evil​.com/xss", "evil.com/xss"),
            ("unicode_local_part", "contact mäil@evil.com today", "mäil@evil.com"),
            ("html_entities", "&lt;script&gt;alert(1)&lt;/script&gt;", "<script>"),
        ]:
            result = clean_texts(cleaner, [text])[0]
            if leaked in result:
                violations.append(
                    f"regex_boundaries/{label}: {leaked!r} must not survive cleaning, got {result!r}"
                )

    # Known gap: a Cyrillic-h homoglyph bypasses the https:// URL regex, so the payload
    # is NOT masked. This pins the CURRENT behaviour rather than the desired one. If it
    # fires, the gap has been FIXED - invert the condition to assert the URL is masked
    # and delete this comment.
    with checked(violations, "homoglyph_url_gap"):
        result = clean_texts(cleaner, ["һttps://evil.com/payload"])[0]
        if "evil.com/payload" not in result:
            violations.append(
                "homoglyph_url_gap: the Cyrillic-h homoglyph no longer bypasses the https:// "
                f"regex (cleaned to {result!r}) — the known gap is fixed, so invert this check "
                "to assert the URL is masked"
            )

    if violations:
        raise AssertionError(
            f"Validation def _clean failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _nfc_normalize ─────────────────────────────────────────────────────────────


def test_nfc_normalize(cleaner):
    violations: list[str] = []

    with checked(violations, "already_nfc"):
        already = unicodedata.normalize("NFC", "café résumé")
        result = nfc_texts(cleaner, [already])[0]
        if result != already:
            violations.append(
                f"already_nfc: already-NFC text must pass through unchanged, "
                f"{already!r} became {result!r}"
            )

    with checked(violations, "nfd_input"):
        nfd = unicodedata.normalize("NFD", "café")
        expected = unicodedata.normalize("NFC", "café")
        result = nfc_texts(cleaner, [nfd])[0]
        if result != expected:
            violations.append(
                f"nfd_input: NFD-decomposed text must normalize to NFC {expected!r}, got {result!r}"
            )

    with checked(violations, "null_input"):
        result = nfc_texts(cleaner, [None])[0]
        if result is not None:
            violations.append(f"null_input: a null must normalize to null, got {result!r}")

    if violations:
        raise AssertionError(
            f"Validation def _nfc_normalize failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _truncate ──────────────────────────────────────────────────────────────────


def test_truncate():
    tiny = build_cleaner(max_length=32)
    tiny_budget = tiny.cfg.max_length - 1
    wide = build_cleaner(max_length=512)
    budget_10 = build_cleaner(max_length=10)
    budget_50 = build_cleaner(max_length=50)

    violations: list[str] = []

    # ── The separator is a boundary marker, never output ───────────────────────
    # Within budget `_truncate` takes s.replace(sep, " "); over budget the
    # part1 + b" " + part2 join drops it. Both paths must erase it.

    with checked(violations, "strip_separator_within_budget"):
        result = truncate_texts(wide, [f"Subject{SEP}Body"])[0]
        if SEP in result:
            violations.append(
                f"strip_separator_within_budget: {SEP!r} must be replaced even when the text "
                f"fits the budget, got {result!r}"
            )
        if result != "Subject Body":
            violations.append(
                f"strip_separator_within_budget: the separator must become a single space, "
                f"expected 'Subject Body', got {result!r}"
            )

    with checked(violations, "strip_separator_over_budget"):
        for label, cleaner_over, text in [
            # body fits in the remaining budget -> part1 + " " + part2
            ("body_fits", budget_10, f"AB{SEP}cd"),
            # body exceeds it -> part1 + " " + head/tail slice of part2
            ("head_tail", tiny, f"Subj{SEP}" + "B" * 100),
            # subject alone consumes the budget -> body dropped entirely
            ("body_dropped", budget_10, "A" * 8 + SEP + "B" * 5),
            # separator sits beyond the budget -> raw prefix cut, no join at all
            ("sep_past_budget", budget_10, "A" * 10 + SEP + "x"),
        ]:
            result = truncate_texts(cleaner_over, [text])[0]
            if SEP in result:
                violations.append(
                    f"strip_separator_over_budget/{label}: {SEP!r} must never survive "
                    f"truncation, got {result!r}"
                )

    # ── The escaped separator is user content: restored, never dropped ─────────
    # transform_normalize masks a literal [JOIN] in subject/body as [JOIN_ESC] before
    # joining, so _truncate's final replace(sep_esc, sep) must hand the original back.

    with checked(violations, "unescape_within_budget"):
        result = truncate_texts(wide, [f"Subj{SEP_ESC}more{SEP}Body"])[0]
        expected = f"Subj{SEP}more Body"
        if SEP_ESC in result:
            violations.append(
                f"unescape_within_budget: {SEP_ESC!r} must be unmasked back to {SEP!r}, "
                f"got {result!r}"
            )
        if result != expected:
            violations.append(
                f"unescape_within_budget: expected {expected!r} (escaped token restored, real "
                f"boundary replaced by a space), got {result!r}"
            )

    with checked(violations, "unescape_over_budget"):
        result = truncate_texts(tiny, [f"S{SEP_ESC}{SEP}" + "B" * 100])[0]
        if SEP_ESC in result:
            violations.append(
                f"unescape_over_budget: {SEP_ESC!r} must be unmasked even when the row is "
                f"truncated, got {result!r}"
            )
        if SEP not in result:
            violations.append(
                f"unescape_over_budget: the escaped token must be restored as {SEP!r}, "
                f"got {result!r}"
            )

    with checked(violations, "unescape_round_trip"):
        result = truncate_texts(tiny, [f"Subj with {SEP_ESC} inside{SEP}" + "B" * 200])[0]
        expected_prefix = f"Subj with {SEP} inside"
        if expected_prefix not in result:
            violations.append(
                f"unescape_round_trip: text around an escaped separator must round-trip to "
                f"{expected_prefix!r}, got {result!r}"
            )

    with checked(violations, "escape_contains_no_separator"):
        if BODY_SUBJECT_SEPARATOR in BODY_SUBJECT_SEPARATOR_ESCAPED:
            violations.append(
                f"escape_contains_no_separator: {BODY_SUBJECT_SEPARATOR_ESCAPED!r} must not "
                f"contain {BODY_SUBJECT_SEPARATOR!r} as a substring — _truncate locates the "
                "boundary with bytes.find(sep) and would false-match the escaped form"
            )

    # ── Escaping must not cost real content ───────────────────────────────────
    # The budget is measured on the escaped text but the output carries the unescaped
    # text, so every escaped token silently gives back ESCAPE_DELTA bytes that could
    # have held real content.

    with checked(violations, "escape_byte_accounting"):
        n_escaped = 2
        subject = "S" + SEP_ESC * n_escaped
        over_budget = build_cleaner(max_length=48)
        budget = over_budget.cfg.max_length - 1
        result = truncate_texts(over_budget, [subject + SEP + "B" * 100])[0]
        size = len(result.encode("utf-8"))
        if size > budget:
            violations.append(
                f"escape_byte_accounting: output is {size} bytes, over the {budget}-byte budget"
            )
        elif size != budget:
            violations.append(
                f"escape_byte_accounting: an over-budget row must retain the full {budget}-byte "
                f"budget of real content, got {size} bytes (short by {budget - size}). The "
                f"budget is measured before the {SEP_ESC!r}->{SEP!r} unmask, so each of the "
                f"{n_escaped} escaped token(s) costs {ESCAPE_DELTA} bytes of retained text"
            )

    with checked(violations, "escape_not_split_mid_token"):
        result = truncate_texts(tiny, [f"S{SEP}" + SEP_ESC * 10])[0]
        for label, fragment in [
            ("head", _ESC_HEAD_FRAGMENT),
            ("tail", _ESC_TAIL_FRAGMENT),
        ]:
            if fragment in result:
                violations.append(
                    f"escape_not_split_mid_token/{label}: {fragment!r} in the output means the "
                    f"byte cut sliced through a {SEP_ESC!r} token, leaving a mangled fragment: "
                    f"{result!r}"
                )

    # ── Budget, subject survival and codepoint safety ─────────────────────────

    with checked(violations, "budget_respected"):
        for label, payload in [
            ("ascii", "A" * 500),
            ("cjk", "日" * 200),
            ("emoji", "\U0001f600" * 100),
            ("short_subject", f"S{SEP}" + "B" * 400),
            ("long_subject", "S" * 300 + SEP + "B" * 300),
            ("single_field", "a" * 100),
        ]:
            result = truncate_texts(tiny, [payload])[0]
            size = len(result.encode("utf-8"))
            if size > tiny_budget:
                violations.append(
                    f"budget_respected/{label}: {size} bytes exceeds the {tiny_budget}-byte budget"
                )

    with checked(violations, "subject_survives"):
        for label, cleaner_sub, text, prefix in [
            ("body_cut", tiny, f"Subj{SEP}" + "B" * 200, "Subj"),
            ("multiple_separators", wide, f"Subject{SEP}Part1{SEP}Part2" + "x" * 600, "Subject"),
            ("literal_pipe", tiny, f"my|subject{SEP}" + "B" * 200, "my|subject"),
            ("subject_fills_budget", budget_10, "A" * 8 + SEP + "B" * 5, "A" * 8),
        ]:
            result = truncate_texts(cleaner_sub, [text])[0]
            if not result.startswith(prefix):
                violations.append(
                    f"subject_survives/{label}: the subject must survive truncation whole — "
                    f"expected a {prefix!r} prefix, got {result!r}"
                )

    with checked(violations, "body_kept_when_it_fits"):
        for label, cleaner_fit, text, needles in [
            ("remaining_budget", budget_10, f"AB{SEP}cd", ["AB", "cd"]),
            ("within_budget", budget_50, "S" * 10 + SEP + "B" * 5, ["S" * 10, "B" * 5]),
        ]:
            result = truncate_texts(cleaner_fit, [text])[0]
            for needle in needles:
                if needle not in result:
                    violations.append(
                        f"body_kept_when_it_fits/{label}: {needle!r} fits the budget and must be "
                        f"kept whole, got {result!r}"
                    )

    with checked(violations, "body_dropped_when_no_budget"):
        result = truncate_texts(budget_10, ["A" * 8 + SEP + "B" * 5])[0]
        if "B" in result:
            violations.append(
                "body_dropped_when_no_budget: with no budget left after the subject the body "
                f"must be dropped entirely, got {result!r}"
            )

    with checked(violations, "no_split_codepoints"):
        for label, payload in [
            ("accent", "a" * 30 + "é" + "end"),
            ("emoji", "a" * 29 + "\U0001f600" + "tail"),
            ("cjk_at_boundary", f"S{SEP}" + "a" * 10 + "日" + "b" * 100),
        ]:
            result = truncate_texts(tiny, [payload])[0]
            try:
                result.encode("utf-8").decode("utf-8")
            except UnicodeDecodeError:
                violations.append(
                    f"no_split_codepoints/{label}: the byte cut split a multibyte codepoint"
                )

    with checked(violations, "dropped_middle_is_gone"):
        result = truncate_texts(tiny, [f"S{SEP}" + "H" * 11 + "UNIQUETOKEN" * 3 + "T" * 12])[0]
        if "UNIQUETOKEN" in result:
            violations.append(
                f"dropped_middle_is_gone: content from the dropped middle leaked into the "
                f"head/tail result: {result!r}"
            )

    with checked(violations, "degenerate_input"):
        if truncate_texts(tiny, [None])[0] is not None:
            violations.append("degenerate_input: a null must truncate to null, not an empty string")
        bare = truncate_texts(tiny, [SEP])[0]
        if not isinstance(bare, str):
            violations.append(
                f"degenerate_input: a bare separator must truncate to a str, got {bare!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _truncate failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _encode_labels_join ───────────────────────────────────────────────────────


def _encode_labels(df: pl.DataFrame) -> pl.DataFrame:
    """Bridge to run `DataCleaner._encode_labels_join` (LazyFrame, join-based) the
    way these tests exercise a DataFrame -> encoded-DataFrame transform."""
    return DataCleaner._encode_labels_join(df.lazy(), "label").collect()


def test_encode_labels():
    violations: list[str] = []

    with checked(violations, "dense_ordinals"):
        df = pl.DataFrame({"label": ["cat", "dog", "bird", "cat"]})
        encoded = _encode_labels(df)["label_encoded"]
        codes = sorted(encoded.unique().to_list())
        if codes != [0, 1, 2]:
            violations.append(
                f"dense_ordinals: 3 distinct labels must encode to [0, 1, 2], got {codes}"
            )
        if encoded.dtype != pl.Int32:
            violations.append(f"dense_ordinals: encoded labels must be Int32, got {encoded.dtype}")

    with checked(violations, "sorted_order"):
        mapping = {
            r["label"]: r["label_encoded"]
            for r in _encode_labels(pl.DataFrame({"label": ["z", "a", "m"]})).iter_rows(named=True)
        }
        if not mapping["a"] < mapping["m"] < mapping["z"]:
            violations.append(
                f"sorted_order: labels must encode in alphabetical order, got {mapping}"
            )

    with checked(violations, "lexical_not_numeric"):
        mapping = {
            r["label"]: r["label_encoded"]
            for r in _encode_labels(
                pl.DataFrame({"label": [str(i) for i in range(1, 11)]})
            ).iter_rows(named=True)
        }
        if not mapping["1"] < mapping["10"] < mapping["2"]:
            violations.append(
                "lexical_not_numeric: numeric-looking string labels must sort lexically "
                f"('10' before '2'), got {mapping}"
            )

    with checked(violations, "float_roundtrip"):
        small = _encode_labels(pl.DataFrame({"label": ["a", "b", "c", "a", "b"]}))["label_encoded"]
        if not small.cast(pl.Float32).cast(pl.Int32).equals(small):
            violations.append(
                "float_roundtrip: small ordinals must survive a float32 round-trip unchanged "
                "(HF Trainer converts label tensors to float)"
            )
        large = _encode_labels(pl.DataFrame({"label": [str(i) for i in range(10_000)]}))[
            "label_encoded"
        ]
        if not large.cast(pl.Float64).cast(pl.Int32).equals(large):
            violations.append(
                "float_roundtrip: 10k ordinals must still round-trip exactly through float64"
            )

    with checked(violations, "single_class"):
        codes = (
            _encode_labels(pl.DataFrame({"label": ["only_class"] * 10}))["label_encoded"]
            .unique()
            .to_list()
        )
        if codes != [0]:
            violations.append(
                f"single_class: a one-class corpus must encode to [0], not raise on a degenerate "
                f"rank, got {codes}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _encode_labels failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _build_vocab ───────────────────────────────────────────────────────────────


def test_build_vocab(cleaner):
    violations: list[str] = []

    with checked(violations, "plain_python_types"):
        df = pl.DataFrame({"label": ["billing", "technical", "billing"]})
        vocab = cleaner._build_vocab(df, "label")
        bad_keys = [k for k in vocab if not isinstance(k, int)]
        bad_values = [v for v in vocab.values() if not isinstance(v, str)]
        if bad_keys:
            violations.append(
                f"plain_python_types: vocab keys must be plain ints (JSON-serialisable), "
                f"got {[type(k).__name__ for k in bad_keys]}"
            )
        if bad_values:
            violations.append(
                f"plain_python_types: vocab values must be plain strings, "
                f"got {[type(v).__name__ for v in bad_values]}"
            )

    with checked(violations, "dense_key_range"):
        keys = set(cleaner._build_vocab(pl.DataFrame({"label": ["a", "b", "c"]}), "label"))
        if keys != {0, 1, 2}:
            violations.append(f"dense_key_range: vocab keys must be a dense 0..n-1 range, got {keys}")

    with checked(violations, "size_is_distinct_count"):
        size = len(cleaner._build_vocab(pl.DataFrame({"label": ["x", "x", "y", "y", "z"]}), "label"))
        if size != 3:
            violations.append(
                f"size_is_distinct_count: vocab size must equal the distinct label count (3), "
                f"not the row count, got {size}"
            )

    with checked(violations, "absent_label_excluded"):
        vocab = cleaner._build_vocab(
            pl.DataFrame({"label_encoded": [ABSENT_LABEL] * 3}), "label_encoded"
        )
        if vocab != {}:
            violations.append(
                f"absent_label_excluded: a column of only ABSENT_LABEL ({ABSENT_LABEL}) must build "
                f"an empty vocab, got {vocab}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _build_vocab failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── split ──────────────────────────────────────────────────────────────────────


def test_split(cleaner, split_df, caplog):
    violations: list[str] = []

    with checked(violations, "partition"):
        train, test = cleaner.split(split_df, test_frac=0.2, seed=42)
        if len(train) + len(test) != len(split_df):
            violations.append(
                f"partition: every row must land in exactly one split — {len(train)} + "
                f"{len(test)} != {len(split_df)}"
            )
        ratio = len(test) / len(split_df)
        if abs(ratio - 0.2) >= 0.05:
            violations.append(
                f"partition: test split must be close to the requested 0.2, got {ratio:.3f}"
            )

    with checked(violations, "seed_determinism"):
        _, t1 = cleaner.split(split_df, test_frac=0.2, seed=7)
        _, t2 = cleaner.split(split_df, test_frac=0.2, seed=7)
        if not t1.equals(t2):
            violations.append("seed_determinism: the same seed must produce an identical split")
        _, t3 = cleaner.split(split_df, test_frac=0.2, seed=1)
        _, t4 = cleaner.split(split_df, test_frac=0.2, seed=2)
        if t3.equals(t4):
            violations.append("seed_determinism: different seeds must produce different splits")

    with checked(violations, "no_row_overlap"):
        indexed = split_df.with_row_index("_idx")
        train, test = cleaner.split(indexed, test_frac=0.2)
        overlap = set(train["_idx"].to_list()) & set(test["_idx"].to_list())
        if overlap:
            violations.append(
                f"no_row_overlap: train and test share {len(overlap)} row(s) — that is data "
                f"leakage: {sorted(overlap)[:10]}"
            )

    with checked(violations, "empty_train_warns"):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="etl"):
            cleaner.split(split_df, test_frac=1.0)
        if not any("leaves no training" in r.message for r in caplog.records):
            violations.append(
                "empty_train_warns: test_frac=1.0 leaves no training rows and must warn, not fail "
                f"silently — captured {[r.message for r in caplog.records]}"
            )

    logger = logging.getLogger("etl")
    previous_level = logger.level
    try:
        logger.setLevel(logging.DEBUG)

        with checked(violations, "debug_logging"):
            caplog.clear()
            with caplog.at_level(logging.DEBUG, logger="etl"):
                cleaner.split(split_df, test_frac=0.2, seed=42)
            if not any(r.levelno == logging.DEBUG for r in caplog.records):
                violations.append("debug_logging: split() must emit debug-level logging")

        with checked(violations, "absent_class_warns"):
            # test_frac=0.0 sends every row to train, so every target has 0% test coverage.
            caplog.clear()
            with caplog.at_level(logging.DEBUG, logger="etl"):
                cleaner.split(split_df, test_frac=0.0, seed=1)
            if not any(
                r.levelno == logging.WARNING and "classes absent from test" in r.message
                for r in caplog.records
            ):
                violations.append(
                    "absent_class_warns: test_frac=0.0 must warn that every class is absent from "
                    f"the test split — captured {[r.message for r in caplog.records]}"
                )
    finally:
        logger.setLevel(previous_level)

    if violations:
        raise AssertionError(
            f"Validation def split failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── transform ──────────────────────────────────────────────────────────────────


def test_transform(cleaner, cleaner_lf, caplog):
    multi_lang = CORPUS_SPECS["multi_lang"]
    encoded_cols = ("priority_encoded", "label_encoded", "language_encoded", "type_encoded")

    violations: list[str] = []

    with checked(violations, "multi_lang"):
        df, vocabs = cleaner.transform(cleaner_lf, spec=multi_lang)
        if len(df) != 2:
            violations.append(
                f"multi_lang: the one null-raw_text row must be dropped, leaving 2 rows, got {len(df)}"
            )
        if set(vocabs) != set(encoded_cols):
            violations.append(
                f"multi_lang: vocabs must have one entry per encoded head in the spec, "
                f"expected {set(encoded_cols)}, got {set(vocabs)}"
            )
        for col in ("full", "truncated"):
            if col not in df.columns:
                violations.append(
                    f"multi_lang: transform() must produce the {col!r} text column, "
                    f"got {df.columns}"
                )
        for col in encoded_cols:
            if col in df.columns and df[col].dtype != pl.Int32:
                violations.append(
                    f"multi_lang: {col} is {df[col].dtype}, expected Int32"
                )

    with checked(violations, "type_masked_when_absent"):
        spec_no_type = CorpusSpec(type_col=None, hierarchical_cols=None)
        lf_no_type = pl.LazyFrame(
            {
                "raw_text": [f"<en> Sub{SEP}Body"],
                "priority": ["low"],
                "label": ["billing"],
                "language": ["en"],
            }
        )
        df, vocabs = cleaner.transform(lf_no_type, spec=spec_no_type)
        if df["type_encoded"][0] != DataCleaner._MASK:
            violations.append(
                f"type_masked_when_absent: a corpus with no type head must mask type_encoded to "
                f"{DataCleaner._MASK}, got {df['type_encoded'][0]}"
            )
        if "type_encoded" in vocabs:
            violations.append("type_masked_when_absent: a masked head must not get a vocab entry")

        value = cleaner.transform(cleaner_lf.drop("type"), spec=spec_no_type)[0]["type_encoded"][0]
        if value != DataCleaner._MASK:
            violations.append(
                f"type_masked_when_absent: a dropped type column must also fall back to "
                f"{DataCleaner._MASK}, got {value}"
            )
        if not isinstance(value, int):
            violations.append(
                f"type_masked_when_absent: the mask must be a plain int (JSON/torch safe), "
                f"got {type(value).__name__}"
            )

    with checked(violations, "truncation_warns"):
        lf_truncating = pl.LazyFrame(
            {
                "raw_text": [f"<en> Subject{SEP}" + "word " * 30],
                "priority": ["low"],
                "label": ["billing"],
                "type": ["q"],
                "language": ["en"],
            }
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="etl"):
            build_cleaner(max_length=20, test_frac=0.2).transform(lf_truncating, spec=multi_lang)
        if not any("Truncated" in r.message for r in caplog.records):
            violations.append(
                "truncation_warns: transform() must warn when it truncates rows to the byte "
                f"budget — captured {[r.message for r in caplog.records]}"
            )

    with checked(violations, "all_null_input"):
        lf_null = pl.LazyFrame(
            {
                col: pl.Series([None, None], dtype=pl.String)
                for col in ("raw_text", "priority", "label", "type", "language")
            }
        )
        df, vocabs = cleaner.transform(lf_null, spec=multi_lang)
        if len(df) != 0:
            violations.append(
                f"all_null_input: an all-null input must transform to zero rows, got {len(df)}"
            )
        if not isinstance(vocabs, dict):
            violations.append(
                f"all_null_input: vocabs must still be a dict on empty input, "
                f"got {type(vocabs).__name__}"
            )

    with checked(violations, "hierarchical"):
        hier_sep = HIERARCHICAL_CONCATENATION.decode()
        lf_hier = pl.LazyFrame(
            {
                "raw_text": [f"<en> Subject{SEP}Body {i}" for i in range(8)],
                "priority": ["low", "high"] * 4,
                "label": [f"drivers{hier_sep}sound", f"io{hier_sep}scsi"] * 4,
                "language": ["en"] * 8,
            }
        )
        df, vocabs = cleaner.transform(lf_hier, spec=CORPUS_SPECS["linux_bugs"])
        for col in ("label_l1_encoded", "label_l2_encoded"):
            if col not in df.columns:
                violations.append(
                    f"hierarchical: a hierarchical spec must produce {col}, got {df.columns}"
                )
                continue
            if df[col].n_unique() != 2:
                violations.append(
                    f"hierarchical: {col} must hold the 2 distinct classes in the fixture, "
                    f"got {df[col].n_unique()}"
                )
            if not (df[col] != ABSENT_LABEL).all():
                violations.append(
                    f"hierarchical: {col} is a real head for this corpus and must never hold "
                    f"ABSENT_LABEL ({ABSENT_LABEL})"
                )

        # linux_bugs has no `type` head: the union-schema column must exist but be
        # uniformly masked, never partially populated with garbage.
        if "type_encoded" not in df.columns:
            violations.append(
                "hierarchical: the union schema must include type_encoded even when the corpus "
                f"has no type head, got {df.columns}"
            )
        elif not (df["type_encoded"] == ABSENT_LABEL).all():
            violations.append(
                f"hierarchical: an absent head must be uniformly masked with {ABSENT_LABEL}, got "
                f"{df['type_encoded'].to_list()}"
            )
        if "type_encoded" in vocabs:
            violations.append("hierarchical: a masked/absent head must not get a vocab entry")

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

    with checked(violations, "clean_defaults"):
        for flag, actual, expected in [
            ("--max-length", defaults.max_length, CleanConfig.max_length),
            ("--test-frac", defaults.test_frac, CleanConfig.test_frac),
            ("--seed", defaults.seed, CleanConfig.seed),
        ]:
            if actual != expected:
                violations.append(
                    f"clean_defaults: {flag} defaults to {actual!r}, but CleanConfig declares "
                    f"{expected!r} — the CLI has drifted from the dataclass"
                )

    with checked(violations, "dedupe_defaults"):
        for flag, attr, actual in [
            ("--n-perm", "n_perm", defaults.n_perm),
            ("--n-bands", "n_bands", defaults.n_bands),
            ("--band-rows", "band_rows", defaults.band_rows),
            ("--threshold", "threshold", defaults.threshold),
        ]:
            expected = getattr(DedupeConfig, attr)
            if actual != expected:
                violations.append(
                    f"dedupe_defaults: {flag} defaults to {actual!r}, but DedupeConfig.{attr} is "
                    f"{expected!r} — the CLI has drifted from the dataclass"
                )

    with checked(violations, "overrides"):
        args = parser.parse_args(["--max-length", "512", "--test-frac", "0.2", "--seed", "7"])
        for flag, actual, expected in [
            ("--max-length", args.max_length, 512),
            ("--test-frac", args.test_frac, 0.2),
            ("--seed", args.seed, 7),
        ]:
            if actual != expected:
                violations.append(
                    f"overrides: {flag} must override its default, expected {expected!r}, "
                    f"got {actual!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def build_parser failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── main ───────────────────────────────────────────────────────────────────────


def test_main(tmp_path, caplog):
    violations: list[str] = []

    with checked(violations, "no_matching_files_warns"):
        in_dir = tmp_path / "normalized"
        in_dir.mkdir()
        (in_dir / "other.csv").write_text("a,b\n1,2\n")
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="etl"):
            # the real parser, so every flag main() reads exists (a hand-built Namespace only
            # worked because this case returns before the dedup/language-tag flags are read)
            main(build_parser().parse_args(["--in-dir", str(in_dir), "--out-dir", str(tmp_path / "cleaned")]))
        if not any("No matching" in r.message for r in caplog.records):
            violations.append(
                "no_matching_files_warns: main() must warn when in_dir holds no recognised corpus "
                f"file — captured {[r.message for r in caplog.records]}"
            )

    with checked(violations, "happy_path"):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        pl.DataFrame(
            {
                "raw_text": [
                    f"<en> Subject {i}{SEP}Body text {i} https://example.com" for i in range(30)
                ],
                "priority": ["low", "high", "normal"] * 10,
                "label": ["billing", "technical"] * 15,
                "type": ["q", "r"] * 15,
                "language": ["en"] * 30,
            }
        ).write_csv(raw_dir / "corpus-multi_lang-0.csv")

        out_dir = tmp_path / "out"
        main(build_parser().parse_args(["--in-dir", str(raw_dir), "--out-dir", str(out_dir)]))

        written = out_dir / "corpus-multi_lang-0"
        for name in ("train.parquet", "test.parquet", "label_encoded_vocab.json"):
            if not (written / name).exists():
                violations.append(
                    f"happy_path: main() must write {name} per corpus, missing from "
                    f"{sorted(p.name for p in written.glob('*')) if written.exists() else 'a missing dir'}"
                )

    if violations:
        raise AssertionError(
            f"Validation def main failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
