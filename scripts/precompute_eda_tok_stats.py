"""Offline precompute for eda/eda.py's mBERT/XLM-R tokenizer-derived data.

`transformers` cannot be declared as a WASM dependency of eda.py at all --
confirmed via an actual `marimo export html-wasm --execute` + browser run:
marimo's WASM bootstrap installs every declared top-level dependency
unconditionally before any cell runs (ignoring `sys_platform` markers), and
`transformers`' `safetensors` dependency has no pure-Python wheel, so merely
declaring it breaks the page on load. This script runs the real tokenization
ONCE, outside marimo's own --execute sandbox, in a normal environment that
has transformers installed, and freezes the results as a plain-data Python
module (eda/_eda_precomputed_tok_stats.py) that eda.py reads directly --
never importing transformers itself.

Frozen at eda.py's own default widget settings (dataset_selector = Multi-
Language + Linux, analysis_sample_size = 3000, sample_full = False, seed=42)
-- i.e. exactly what the notebook shows on first load with no interaction.
Re-run this script (no manual edits needed -- paths/defaults are read from
the same source eda.py itself uses) whenever the underlying data or
tokenizers change enough that the frozen numbers should be refreshed.

The same constraint (no tokenizers in the browser build) applies to eda/data_statistics.py's
input-length coverage section, so this script also writes its precomputed input,
eda/public/data/length_coverage.json: per corpus and subword family, the median token length,
the share of tickets over each length on a 16-step grid (every row of both cleaned splits,
`full` text, special tokens included), and the subword length whose median ticket coverage
matches ByT5's at 256 bytes.

On request (`--only length_report`, never by default) it also writes the corpus length report,
docs/results/corpus_length_stats_<date>.md: for both cleaned corpora (every row of train + test,
`full` text as the models read it), the share of texts the cleaning stage truncated (`full` !=
`truncated`, the 1,023-byte variant of Section 4.4), the share over each searched ByT5 byte length
(one position per byte plus the end-of-sequence token) and over each searched mBERT and XLM-R token
length (special tokens included). The coverage JSON and the report share one loader, so their
counts agree.

Usage: python -m scripts.precompute_eda_tok_stats [--only tok_stats|length_coverage|length_report] [--out PATH]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import warnings
from collections import Counter
from pathlib import Path

import polars as pl

from src.config.model import ALL_CORPORA, FAMILY_KIND, SEQUENCE_LENGTHS, SUPPORTED_BACKBONES
from src.schema.display_names import FAMILY_LABELS
from utils.paths import CLEANED_DATA, NORMALIZED_DATA, ROOT_DIR

# eda.py's own ticket parser, imported from its sibling helper file rather than copied, so
# the frozen numbers are computed on exactly the text the notebook shows.
if str(ROOT_DIR / "eda") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "eda"))
from _eda_helpers import parse_ticket_columns  # noqa: E402  pylint: disable=wrong-import-position,import-error

logging.getLogger("transformers").setLevel(logging.ERROR)

# Mirrors eda.py's dataset_selector default ["Multi-Language", "Linux"] and
# each dataset's own path widget default.
DATASETS: dict[str, Path] = {
    "multi_lang": NORMALIZED_DATA / "multi_lang.csv",
    "linux": NORMALIZED_DATA / "linux_bugs.csv",
}
RAW_TEXT_COL = "raw_text"  # eda.py's raw_text_col widget default
ANALYSIS_SAMPLE_SIZE = 3_000  # eda.py's analysis_sample_size widget default
SAMPLE_SEED = 42  # matches eda.py's enriched = _df.sample(..., seed=42)

OUT_PATH = ROOT_DIR / "eda" / "_eda_precomputed_tok_stats.py"
LENGTH_COVERAGE_PATH = ROOT_DIR / "eda" / "public" / "data" / "length_coverage.json"
LENGTH_GRID = list(range(0, 1025, 16))
BYT5_REFERENCE_BYTES = 256  # the ByT5 max_seq_length the subword lengths are matched against
SUBWORD_FAMILIES = tuple(f for f, kind in FAMILY_KIND.items() if kind == "subword")
_LENGTH_BATCH = 512  # texts per tokenizer call: keeps host RAM flat beside training


def _texts(corpus: str) -> pl.DataFrame:
    """`full` and `truncated` of every row of the corpus's cleaned train and test splits."""
    return pl.concat([
        pl.read_parquet(CLEANED_DATA / corpus / f"{split}.parquet").select("full", "truncated")
        for split in ("train", "test")
    ])


def _token_lengths(tok, texts: list[str]) -> list[int]:
    """Token count per text, special tokens included, in batches of _LENGTH_BATCH (tokenising
    all ~40k bug reports in one call held ~6 GB, more than the shared WSL host can spare)."""
    lengths: list[int] = []
    for start in range(0, len(texts), _LENGTH_BATCH):
        ids = tok(texts[start : start + _LENGTH_BATCH], add_special_tokens=True)["input_ids"]
        lengths.extend(len(x) for x in ids)
    return lengths


def tok_stats_wp(tok, texts: list[str], batch: int = 256) -> dict:
    """WordPiece fragmentation stats (mBERT-style tokenizers, "##" continuation
    marker): total words, split words, total pieces, and a per-word-start
    fragmentation Counter (max pieces any occurrence of that word-start split
    into)."""
    cont_wp = "##"
    _total = _split = _pieces = 0
    _frag: Counter[str] = Counter()
    for _i in range(0, len(texts), batch):
        _enc = tok(
            texts[_i : _i + batch], add_special_tokens=False, truncation=True, max_length=512
        )
        for _ids in _enc["input_ids"]:
            _toks = tok.convert_ids_to_tokens(_ids)
            _j = 0
            while _j < len(_toks):
                if _toks[_j].startswith(cont_wp):
                    _j += 1
                    continue
                _wp = 1
                _ws = _toks[_j]
                _k = _j + 1
                while _k < len(_toks) and _toks[_k].startswith(cont_wp):
                    _wp += 1
                    _k += 1
                _total += 1
                _pieces += _wp
                if _wp > 1:
                    _split += 1
                    _frag[_ws] = max(_frag[_ws], _wp)
                _j = _k
    return {"total": _total, "split": _split, "pieces": _pieces, "frag": _frag}


def tok_stats_spm(tok, texts: list[str], batch: int = 256) -> dict:
    """SentencePiece fragmentation stats (XLM-R-style tokenizers, word-initial
    pieces carry the "▁" marker): same return shape as `tok_stats_wp`."""
    cont_spm = "▁"
    _total = _split = _pieces = 0
    _frag: Counter[str] = Counter()
    for _i in range(0, len(texts), batch):
        _enc = tok(
            texts[_i : _i + batch], add_special_tokens=False, truncation=True, max_length=512
        )
        for _ids in _enc["input_ids"]:
            _toks = tok.convert_ids_to_tokens(_ids)
            if not _toks:
                continue
            _wp = 1
            _ws = _toks[0].lstrip(cont_spm)
            for _t in _toks[1:]:
                if _t.startswith(cont_spm):
                    _total += 1
                    _pieces += _wp
                    if _wp > 1:
                        _split += 1
                        _frag[_ws] = max(_frag[_ws], _wp)
                    _wp = 1
                    _ws = _t.lstrip(cont_spm)
                else:
                    _wp += 1
            _total += 1
            _pieces += _wp
            if _wp > 1:
                _split += 1
                _frag[_ws] = max(_frag[_ws], _wp)
    return {"total": _total, "split": _split, "pieces": _pieces, "frag": _frag}


def tok_count_per_text(tok, texts: list[str], batch: int = 256) -> list[int]:
    """Subword token counts per text (with special tokens). truncation=False is
    intentional: this measures the real length, including how many texts
    exceed the model's cap; the transformers sequence-length warning is
    suppressed since exceeding 512 is exactly what's being measured."""
    counts: list[int] = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*longer than.*maximum sequence length.*")
        for _i in range(0, len(texts), batch):
            _enc = tok(texts[_i : _i + batch], add_special_tokens=True, truncation=False)
            counts.extend(len(ids) for ids in _enc["input_ids"])
    return counts


def _enriched_text_lang(path: Path) -> tuple[list[str], list[str | None]]:
    """Replicate eda.py's enriched["_text"]/["_language"] derivation exactly
    (same parse_ticket_columns call, same default sample size/seed)."""
    df = pl.read_csv(path, infer_schema_length=1000)
    df = parse_ticket_columns(df, RAW_TEXT_COL)
    if len(df) > ANALYSIS_SAMPLE_SIZE:
        df = df.sample(ANALYSIS_SAMPLE_SIZE, seed=SAMPLE_SEED)
    sub = df.filter(pl.col("_text").is_not_null() & (pl.col("_text").str.strip_chars() != ""))
    has_lang = "_language" in sub.columns and sub["_language"].drop_nulls().n_unique() > 1
    langs = sub["_language"].to_list() if has_lang else [None] * len(sub)
    return sub["_text"].to_list(), langs


def _tok_counts(tok_mbert, tok_xlmr, texts: list[str], langs: list[str | None]) -> list[dict]:
    rows = []
    for mname, tok in [("mBERT", tok_mbert), ("XLM-R", tok_xlmr)]:
        for lc, n_tok in zip(langs, tok_count_per_text(tok, texts)):
            rows.append({"model": mname, "language": lc, "tokens": n_tok})
    return rows


def _oov_stats(tok_mbert, tok_xlmr, texts: list[str], langs: list[str | None]) -> dict:
    lang_slices: dict[str, list[str]] = {}
    if any(l is not None for l in langs):
        for lc in sorted({l for l in langs if l is not None}):
            lang_slices[lc] = [t for t, l in zip(texts, langs) if l == lc]

    stats: dict[str, dict] = {}
    for mname, tok, fn in [("mBERT", tok_mbert, tok_stats_wp), ("XLM-R", tok_xlmr, tok_stats_spm)]:
        def _freeze(res: dict) -> dict:
            return {
                "total": res["total"],
                "split": res["split"],
                "pieces": res["pieces"],
                # Counter -> a fully pre-sorted [token, count] list, so eda.py
                # only ever slices a plain list (no Counter needed downstream).
                "frag": [list(pair) for pair in res["frag"].most_common()],
            }
        stats[mname] = {"overall": _freeze(fn(tok, texts)),
                         **{lc: _freeze(fn(tok, txts)) for lc, txts in lang_slices.items()}}
    return stats


def _subword_tokenizers() -> dict:
    """family -> its tokenizer (AutoTokenizer over the local copy), for the length measures."""
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    from src.config.model import ensure_local_model  # pylint: disable=import-outside-toplevel

    return {f: AutoTokenizer.from_pretrained(ensure_local_model(f)) for f in SUBWORD_FAMILIES}


def write_length_coverage() -> None:
    """Writes eda/public/data/length_coverage.json for eda/data_statistics.py (section 5)."""
    import numpy as np  # pylint: disable=import-outside-toplevel

    tokenizers = _subword_tokenizers()
    out: dict = {"grid": LENGTH_GRID, "families": {}}
    for corpus in ALL_CORPORA:
        df = _texts(corpus)
        texts = df["full"].to_list()
        n_bytes = (df["full"].str.len_bytes() + 1).to_numpy()  # + end-of-sequence position
        out["families"][corpus] = {"n": len(texts)}
        for fam, tok in tokenizers.items():
            lens = np.asarray(_token_lengths(tok, texts))
            cov = float(np.median(np.minimum(1.0, BYT5_REFERENCE_BYTES / n_bytes)))
            matching = next(t for t in range(1, 2049) if float(np.median(np.minimum(1.0, t / lens))) >= cov)
            out["families"][corpus][fam] = {
                "median_tokens": float(np.median(lens)),
                "median_bytes": float(np.median(n_bytes)),
                "median_bytes_per_token": float(np.median(n_bytes / lens)),
                "share_over": [float((lens > g).mean()) for g in LENGTH_GRID],
                "byt5_256_median_coverage": cov,
                "matching_tokens": matching,
            }
            print(f"  {corpus}/{fam}: median {np.median(lens):.0f} tokens, matching length {matching}")
    LENGTH_COVERAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    LENGTH_COVERAGE_PATH.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {LENGTH_COVERAGE_PATH}")


def _share(mask: pl.Series) -> str:
    return f"{mask.mean() * 100:.1f}%"


def write_length_report(out_path: Path) -> None:
    """The corpus length report: per corpus, the share of cleaned train and test rows truncated by
    cleaning, over each searched ByT5 byte length, and over each searched mBERT and XLM-R token
    length (SEQUENCE_LENGTHS). Loads both tokenizers."""
    tokenizers = _subword_tokenizers()
    rows: dict[str, dict[str, str]] = {}
    counts: dict[str, int] = {}
    for corpus in ALL_CORPORA:
        df = _texts(corpus)
        counts[corpus] = df.height
        full = df["full"]
        n_bytes = full.str.len_bytes() + 1  # + end-of-sequence token
        col = rows.setdefault(corpus, {})
        col["Truncated by cleaning (1,023 bytes)"] = _share(full != df["truncated"])
        for limit in SEQUENCE_LENGTHS["byt5"]:
            col[f"Over {limit} bytes (ByT5)"] = _share(n_bytes > limit)
        texts = full.to_list()
        for fam, tok in tokenizers.items():
            lengths = pl.Series(_token_lengths(tok, texts))
            for limit in SEQUENCE_LENGTHS[fam]:
                col[f"Over {limit} tokens ({FAMILY_LABELS[fam]})"] = _share(lengths > limit)

    measures = list(next(iter(rows.values())).keys())
    lines = [
        f"# Corpus length against the input budgets ({dt.date.today().isoformat()})",
        "",
        "Generated by `scripts/precompute_eda_tok_stats.py --only length_report` over every row of the cleaned",
        f"train and test splits (helpdesk {counts['multi_lang']:,}, bug reports {counts['linux_bugs']:,}), on the "
        "`full` text.",
        "Byte counts include the end-of-sequence position; token counts include the special tokens.",
        "",
        "| Measure | Helpdesk corpus | Bug-report corpus |",
        "|---|---|---|",
        *[f"| {m} | {rows['multi_lang'][m]} | {rows['linux_bugs'][m]} |" for m in measures],
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


def write_tok_stats() -> None:
    """Tokenise eda.py's default sample of each corpus in DATASETS (ANALYSIS_SAMPLE_SIZE = 3,000
    seeded rows, non-empty text) with the mBERT and XLM-R tokenizers and write TOK_COUNTS and
    OOV_STATS as the generated module eda/_eda_precomputed_tok_stats.py (OUT_PATH), so the
    notebook needs no tokenizer. Fetches the tokenizers from the Hugging Face hub unless cached."""
    from transformers import BertTokenizer, XLMRobertaTokenizer

    tok_mbert = BertTokenizer.from_pretrained(SUPPORTED_BACKBONES["mbert"])
    tok_xlmr = XLMRobertaTokenizer.from_pretrained(SUPPORTED_BACKBONES["xlmr"])

    tok_counts: dict[str, list[dict]] = {}
    oov_stats: dict[str, dict] = {}
    for name, path in DATASETS.items():
        print(f"Tokenizing {name} ({path})...")
        texts, langs = _enriched_text_lang(path)
        print(f"  {len(texts):,} rows after sampling/filtering")
        tok_counts[name] = _tok_counts(tok_mbert, tok_xlmr, texts, langs)
        oov_stats[name] = _oov_stats(tok_mbert, tok_xlmr, texts, langs)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(
            '"""Frozen mBERT/XLM-R tokenizer-derived data for eda/eda.py -- generated by\n'
            "scripts/precompute_eda_tok_stats.py, do not edit by hand. See that script's\n"
            'docstring for why this exists and how to regenerate it.\n"""\n\n'
            "from __future__ import annotations\n\n"
            f"TOK_COUNTS: dict[str, list[dict]] = {tok_counts!r}\n\n"
            f"OOV_STATS: dict[str, dict] = {oov_stats!r}\n"
        )
    print(f"Wrote {OUT_PATH}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only", choices=("tok_stats", "length_coverage", "length_report"),
        help="run just one output (default: tok_stats and length_coverage; length_report only when named)",
    )
    parser.add_argument(
        "--out", type=Path,
        default=ROOT_DIR / "docs" / "results" / f"corpus_length_stats_{dt.date.today().isoformat()}.md",
        help="length_report: where to write the report",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Write the notebook outputs (both, or the one named by --only), or the length report."""
    args = _parse_args(argv)
    if args.only == "length_report":
        write_length_report(args.out)
        return
    if args.only in (None, "tok_stats"):
        write_tok_stats()
    if args.only in (None, "length_coverage"):
        write_length_coverage()


if __name__ == "__main__":
    main()
