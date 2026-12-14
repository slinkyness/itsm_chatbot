"""src/etl/load_model.py: pre-tokenizes cleaned corpus data for a given model_key/tokenizer and
writes the result to PROCESSED_DATA, so training doesn't re-tokenize on every run.

Input: data/cleaned/<corpus>/{train,test}.parquet. Output: one cache dir per (family, sequence
length, input column), data/processed/<corpus>/<family>_<len>_<input>/{train,test}.pt, each a
torch dict {"input_ids": Long (N, len), "attention_mask": Long (N, len), "labels": {head: Long
(N,), "language_encoded": Long (N,)}} plus a copy of cleaning_meta.json. Read back by
src/schema/data_models_transformers.ProcessedDataset.load. Existing files are kept unless
--force (a stale cache missing a head is refused at load time).

Usage: python -m src.etl.load_model [--family mbert ...] [--corpus multi_lang ...]
[--seq-len 1024 ...] [--input full ...] [--force]. Without --seq-len every searched length is
built; with it only the listed lengths, for the families that accept them
(ACCEPTED_SEQUENCE_LENGTHS). --input likewise restricts the input columns.
byt5 goes through the same HF AutoTokenizer path as every subword family (ByT5Tokenizer,
resolved automatically), so there is no byt5-only code path.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Needed below sys.path.insert so this still resolves when run standalone from
# a relative path (e.g. Colab's %cd /content/ITSM) - see module docstring.
from src.config.etl import (  # pylint: disable=wrong-import-position
    ABSENT_LABEL,
    CORPUS_SPECS,
    read_cleaning_meta,
    write_cleaning_meta,
)
from src.config.model import (  # pylint: disable=wrong-import-position
    ACCEPTED_SEQUENCE_LENGTHS,
    CORPUS_HEAD_MAP,
    CORPUS_INPUT_MAP,
    SEQUENCE_LENGTHS,
    SUPPORTED_BACKBONES,
    ensure_local_tokenizer,
    heads_for_corpus,
)
from utils.logging_setup import pipeline_logger as log  # pylint: disable=wrong-import-position
from utils.paths import CLEANED_DATA, PROCESSED_DATA  # pylint: disable=wrong-import-position


class PreTokenizer:
    """Tokenises cleaned splits for one backbone (`model_key`: "mbert" | "xlmr" | "byt5")
    with its HF tokenizer, `batch_size` texts per tokenizer call, and writes the caches."""

    BATCH_SIZE = 1024

    def __init__(
        self,
        model_key: str,
        tokenizer: AutoTokenizer,
        batch_size: int = BATCH_SIZE,
        cleaned_dir: Path = CLEANED_DATA,
    ) -> None:
        self.model_key = model_key
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        # Where the corpus's cleaning_meta.json is read from, to stamp each cache dir.
        self.cleaned_dir = cleaned_dir

    @staticmethod
    def _extract_labels(df: pl.DataFrame, corpus: str) -> dict[str, torch.Tensor]:
        """{head: Long (N,)} for every head of `corpus` (ABSENT_LABEL-filled when its column
        is missing) plus "language_encoded" (zeros when missing), from a cleaned split."""
        # Some CORPUS_HEAD_MAP heads deliberately share one underlying column (e.g.
        # "queue" and "flattened" both map to "label_encoded" - see that map's
        # docstring), so this must go through heads_for_corpus(corpus) and dedupe
        # column names before selecting, or a corpus using both heads would ask
        # Polars to select "label_encoded" twice and raise DuplicateError.
        heads = heads_for_corpus(corpus)
        has_lang = "language_encoded" in df.columns
        needed_cols = list(
            dict.fromkeys(
                CORPUS_HEAD_MAP[head] for head in heads if CORPUS_HEAD_MAP[head] in df.columns
            )
        )
        if has_lang:
            needed_cols = needed_cols + ["language_encoded"]

        labels: dict[str, torch.Tensor] = {}
        col_to_idx: dict[str, int] = {}
        data: np.ndarray | None = None
        if needed_cols:
            # to_numpy() has no `dtype` kwarg in this Polars version - cast after.
            data = df.select(needed_cols).to_numpy().astype(np.int64)
            col_to_idx = {col: i for i, col in enumerate(needed_cols)}

        for head in heads:
            col = CORPUS_HEAD_MAP[head]
            if col in col_to_idx:
                assert data is not None
                labels[head] = torch.from_numpy(data[:, col_to_idx[col]]).to(torch.long)
            else:
                labels[head] = torch.full((len(df),), ABSENT_LABEL, dtype=torch.long)
                log.warning("Column %s not found, padding with %s Tensor", col, ABSENT_LABEL)

        if has_lang:
            assert data is not None
            labels["language_encoded"] = torch.from_numpy(
                data[:, col_to_idx["language_encoded"]]
            ).to(torch.long)
        else:
            labels["language_encoded"] = torch.zeros(len(df), dtype=torch.long)

        return labels

    def _tokenize_split(
        self,
        df: pl.DataFrame,
        input_col: str,
        max_length: int,
        corpus: str,
    ) -> dict[str, Any]:
        """Tokenise `df[input_col]` ("full" | "truncated") padded and truncated to
        `max_length`: {"input_ids": Long (N, max_length), "attention_mask": Long (N,
        max_length), "labels": `_extract_labels`}."""
        texts: list[str] = df[input_col].to_list()
        n = len(texts)

        all_ids = torch.empty(size=(n, max_length), dtype=torch.long)
        all_mask = torch.empty(size=(n, max_length), dtype=torch.long)

        log_checkpoint = max(1, -(-n // self.batch_size) // 3)

        for start in range(0, n, self.batch_size):
            chunk = texts[start : start + self.batch_size]
            enc = self.tokenizer(
                chunk,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
                return_token_type_ids=False,
            )
            all_ids[start : start + len(chunk)] = enc["input_ids"]
            all_mask[start : start + len(chunk)] = enc["attention_mask"]
            if (start // self.batch_size) % log_checkpoint == 0:
                log.debug(" %d / %d tokenised", min(start + self.batch_size, n), n)

        if all_ids.numel() == 0:
            empty = torch.zeros(0, max_length, dtype=torch.long)
            return {
                "input_ids": empty,
                "attention_mask": empty,
                "labels": self._extract_labels(df, corpus),
            }
        return {
            "input_ids": all_ids,
            "attention_mask": all_mask,
            "labels": self._extract_labels(df, corpus),
        }

    def _tokenize_split_tiers(
        self,
        df: pl.DataFrame,
        input_col: str,
        seq_lens: list[int],
        corpus: str,
    ) -> dict[int, dict[str, Any]]:
        """Tokenize `df` once at max(seq_lens), then derive every smaller tier from
        that single pass instead of re-running the tokenizer once per tier.

        Not a plain slice: HF tokenizers reserve room for special tokens (e.g.
        [SEP]) *within* max_length, so a row that's truncated at a smaller tier
        would get [SEP] at a different position than in the max-length encoding,
        slicing columns down would drop/misplace it for any row long enough to be
        truncated at that tier. So only rows whose real (un-truncated) token count
        fits within a given smaller tier are sliced from the max-length encoding;
        rows that would still be truncated at that tier are re-tokenized directly
        at that tier's max_length (the minority: texts long enough to be
        truncated even at the largest configured seq_len).
        """
        if len(seq_lens) == 1:
            return {
                length: self._tokenize_split(df, input_col, length, corpus) for length in seq_lens
            }

        max_len = max(seq_lens)
        base = self._tokenize_split(df, input_col, max_len, corpus)
        real_len = base["attention_mask"].sum(dim=1)

        tiers: dict[int, dict[str, object]] = {max_len: base}
        for length in seq_lens:
            if length == max_len:
                continue
            fits = real_len <= length
            ids = base["input_ids"][:, :length].clone()
            mask = base["attention_mask"][:, :length].clone()
            overflow = (~fits).nonzero(as_tuple=True)[0]
            if len(overflow) > 0:
                re_enc = self._tokenize_split(df[overflow.tolist()], input_col, length, corpus)
                ids[overflow] = re_enc["input_ids"]
                mask[overflow] = re_enc["attention_mask"]
            tiers[length] = {
                "input_ids": ids,
                "attention_mask": mask,
                "labels": base["labels"],
            }
        return tiers

    def process_cache(
        self,
        cache_dir: Path,
        dfs: dict[str, dict[str, pl.DataFrame]],
        force: bool,
    ) -> str:
        """Write {split}.pt for every split of one cache dir and stamp cleaning_meta.json.

        `cache_dir` is <out>/<corpus>/<family>_<len>_<input>; corpus, length and input column
        are parsed from it. `dfs` maps corpus -> {"train" | "test": cleaned split}. Existing
        files are skipped unless `force`. Returns a one-line progress message."""
        corpus = cache_dir.parent.name
        _, seq_str, inp_key = cache_dir.name.split("_")
        max_length = int(seq_str)
        splits = dfs[corpus]

        for split_name, df in splits.items():
            dst = cache_dir / f"{split_name}.pt"
            if dst.exists() and not force:
                continue
            data = self._tokenize_split(df, inp_key, max_length, corpus)
            torch.save(data, dst)
        write_cleaning_meta(cache_dir, read_cleaning_meta(self.cleaned_dir / corpus))

        return f"Done {cache_dir.relative_to(cache_dir.parent.parent.parent)}"

    def process_cache_tiers(
        self,
        cache_dirs: list[Path],
        dfs: dict[str, dict[str, pl.DataFrame]],
        force: bool,
    ) -> str:
        """Like process_cache, but for a group of cache dirs that share the same
        (corpus, model, input_col) and differ only in seq_len: tokenizes each
        split once via _tokenize_split_tiers instead of once per cache dir. `dfs` has
        process_cache's shape; the result is identical to calling it per dir."""
        first = cache_dirs[0]
        corpus = first.parent.name
        _, _, inp_key = first.name.split("_")
        seq_lens = [int(d.name.split("_")[1]) for d in cache_dirs]
        dir_by_len = dict(zip(seq_lens, cache_dirs))
        splits = dfs[corpus]

        for split_name, df in splits.items():
            pending_lens = [
                length
                for length in seq_lens
                if force or not (dir_by_len[length] / f"{split_name}.pt").exists()
            ]
            if not pending_lens:
                continue
            tiers = self._tokenize_split_tiers(df, inp_key, pending_lens, corpus)
            for length in pending_lens:
                torch.save(tiers[length], dir_by_len[length] / f"{split_name}.pt")
        meta = read_cleaning_meta(self.cleaned_dir / corpus)
        for cache_dir in cache_dirs:
            write_cleaning_meta(cache_dir, meta)

        return f"Done {corpus}/{{{','.join(str(s) for s in seq_lens)}}}_{inp_key}"


def _load_splits(data_dir: Path, corpus_name: list[str]) -> dict[str, dict[str, pl.DataFrame]]:
    """Read train/test parquet splits for every corpus sub-directory."""
    dfs: dict[str, dict[str, pl.DataFrame]] = {}
    for corpus_dir in data_dir.iterdir():
        if not corpus_dir.is_dir() or corpus_dir.name.startswith("."):
            continue  # skip junk like .ipynb_checkpoints (Jupyter/Drive)
        if corpus_dir.name in corpus_name:
            if not (corpus_dir / "train.parquet").exists():
                log.warning("Skipping %s — no train.parquet", corpus_dir.name)
                continue
            if not (corpus_dir / "test.parquet").exists():
                log.warning("Skipping %s — no test.parquet", corpus_dir.name)
                continue
            log.info("Loading %s …", corpus_dir.name)
            dfs[corpus_dir.name] = {
                "train": pl.read_parquet(corpus_dir / "train.parquet"),
                "test": pl.read_parquet(corpus_dir / "test.parquet"),
            }
    return dfs


def _cache_lengths(model: str, seq_lens: list[int] | None) -> list[int]:
    """The lengths built for `model`: its searched SEQUENCE_LENGTHS by default, else the
    requested `seq_lens` that the family accepts (ACCEPTED_SEQUENCE_LENGTHS), so a request
    such as 1024 builds only the byt5 cache and skips the subword families."""
    if seq_lens is None:
        return list(SEQUENCE_LENGTHS[model])
    return [seq for seq in seq_lens if seq in ACCEPTED_SEQUENCE_LENGTHS[model]]


def _build_cache_dirs(
    dfs: dict[str, dict[str, pl.DataFrame]],
    out_dir: Path,
    families: list[str] | None = None,
    seq_lens: list[int] | None = None,
    inputs: list[str] | None = None,
) -> list[Path]:
    """Enumerate every (corpus × model × seq_len × input_col) cache directory; `seq_lens`
    restricts the lengths (see _cache_lengths), `inputs` the input columns."""
    return [
        out_dir / corpus / f"{model}_{seq}_{inp}"
        for corpus in dfs
        for model in (families or SUPPORTED_BACKBONES)
        for seq in _cache_lengths(model, seq_lens)
        for inp in (inputs or CORPUS_INPUT_MAP)
    ]


def _filter_pending(
    cache_dirs: list[Path], force: bool, cleaned_dir: Path = CLEANED_DATA
) -> list[Path]:
    """Return only directories that still need tokenisation, creating them as needed. A
    complete cache whose cleaning_meta stamp differs from its cleaned corpus's (e.g. tokenised
    before the language tag was kept) is reported, never deleted or rebuilt here: rebuilding
    is a deliberate `--force` decision. Note: ProcessedDataset.load does not refuse such a
    cache; it only rejects one missing a head (`_assert_fresh`)."""
    pending: list[Path] = []
    for cache_dir in cache_dirs:
        if not cache_dir.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            complete = len(list(cache_dir.glob("*.pt"))) == 2
            current = read_cleaning_meta(cleaned_dir / cache_dir.parent.name)
            if complete and not force and read_cleaning_meta(cache_dir) != current:
                log.warning(
                    "Stale cache %s: cleaned corpus has %s, cache has %s. Not rebuilt; "
                    "run with --force to re-tokenise.",
                    cache_dir,
                    current,
                    read_cleaning_meta(cache_dir),
                )
            if not force and complete:
                log.debug("Skip (complete): %s", cache_dir.name)
                continue
        except PermissionError:
            continue
        pending.append(cache_dir)
    return pending


def main(args: argparse.Namespace) -> None:
    """Load each requested corpus's splits, pre-tokenize with each requested
    family's tokenizer via PreTokenizer, and write results to PROCESSED_DATA. Uses args.in_dir,
    args.corpus, args.family, args.seq_len (None = every searched length; a length no requested
    family accepts raises ValueError), args.input (None = every input column) and args.force;
    note that args.out_dir (--out-dir) is parsed but
    ignored, the caches always go to PROCESSED_DATA."""
    dfs = _load_splits(args.in_dir, args.corpus)
    if not dfs:
        log.warning("No corpus dirs found in %s", args.in_dir)
        return

    unknown = sorted(set(args.corpus) - set(dfs))
    if unknown:
        log.warning("Unknown corpora %s — available: %s", unknown, sorted(dfs))

    family = args.family
    log.info("Loading tokenizers …")

    tokenizers: dict[str, PreTokenizer] = {}
    for key in family:
        tok = AutoTokenizer.from_pretrained(ensure_local_tokenizer(key))
        tokenizers[key] = PreTokenizer(key, tok, cleaned_dir=args.in_dir)

    seq_lens = getattr(args, "seq_len", None)
    if seq_lens is not None:
        unaccepted = sorted(
            seq for seq in seq_lens if not any(seq in ACCEPTED_SEQUENCE_LENGTHS[m] for m in family)
        )
        if unaccepted:
            raise ValueError(
                f"--seq-len {unaccepted} is accepted by none of {family}: "
                f"{ {m: ACCEPTED_SEQUENCE_LENGTHS[m] for m in family} }"
            )
    pending = _filter_pending(
        _build_cache_dirs(dfs, PROCESSED_DATA, family, seq_lens, getattr(args, "input", None)),
        args.force,
        cleaned_dir=args.in_dir,
    )
    if not pending:
        log.info("Cache dirs are up to date — nothing to do.")
        return

    log.info("%d cache dirs need processing.", len(pending))
    for model_key, pre_tok in tokenizers.items():
        model_dirs = [c for c in pending if c.name.startswith(f"{model_key}_")]
        # Group by (corpus, input_col): dirs differing only in seq_len share one
        # tokenize pass via process_cache_tiers instead of one full pass each.
        groups: dict[tuple[str, str], list[Path]] = {}
        for cfg in model_dirs:
            _, _, inp_key = cfg.name.split("_")
            groups.setdefault((cfg.parent.name, inp_key), []).append(cfg)
        for (corpus, inp_key), group_dirs in groups.items():
            log.info(
                "  [%s] %s_{%s}_%s",
                corpus,
                model_key,
                ",".join(d.name.split("_")[1] for d in group_dirs),
                inp_key,
            )
            pre_tok.process_cache_tiers(group_dirs, dfs, args.force)

    log.info("Preprocessing complete — %d dir(s) written.", len(pending))


def build_parser() -> argparse.ArgumentParser:
    """CLI arg parser for this script, see module docstring for usage."""
    parser = argparse.ArgumentParser(
        description=(
            "Pre-tokenise all (corpus × model × seq_len × input_col) combinations. "
            "Existing complete cache dirs are skipped unless --force is passed."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    d = parser.add_argument_group("data")
    d.add_argument("--in-dir", type=Path, default=CLEANED_DATA)
    d.add_argument("--out-dir", type=Path, default=PROCESSED_DATA)

    o = parser.add_argument_group("options")
    o.add_argument(
        "--force",
        action="store_true",
        help="Re-tokenise and overwrite all existing .pt files",
    )
    o.add_argument(
        "--family",
        nargs="+",
        choices=list(SUPPORTED_BACKBONES),
        default=list(SUPPORTED_BACKBONES),
        help="Specify backbone families (default: byt5,. mbert, xlmr)",
    )
    o.add_argument(
        "--seq-len",
        "--seq_len",
        dest="seq_len",
        nargs="+",
        type=int,
        default=None,
        help="Build only these lengths, for the families that accept them (e.g. 1024 builds "
        "byt5_1024_* only); default: every searched length of each family",
    )
    o.add_argument(
        "--input",
        nargs="+",
        choices=list(CORPUS_INPUT_MAP),
        default=None,
        help="Build only these input columns (e.g. full); default: every input column",
    )
    o.add_argument(
        "--corpus",
        nargs="+",
        choices=list(CORPUS_SPECS.keys()),
        default=list(CORPUS_SPECS.keys()),
        help="Specify corpora (default: linux_bugs and multi_lang)",
    )
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
