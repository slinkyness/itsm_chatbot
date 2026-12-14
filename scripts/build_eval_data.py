"""
scripts/build_eval_data.py
──────────────────────────
Builds the evaluation files that are derived from the cleaned splits (data/cleaned/<corpus>/):

  scenarios                 data/agent_eval/scenarios.jsonl for src/evaluation/agent_kpi.py (the KPI
                            harness's scenario set)
  raw-test                  data/cleaned/<corpus>/test_raw.parquet, an UNCLEANED twin of the test
                            split, and its token caches, for src/evaluation/model_raw_test.py
  system-one-descriptions   a descriptions file for the System One classifier
                            (src/model/system_one_descriptions.py)

scenarios: samples rows from the corpus's TEST split by default (TFIDFDataset.load(...,
split="test") reads data/cleaned/<corpus>/test.parquet, the same file model HPO's held-out
evaluation uses), stratified across (language, queue) so no one combination dominates the sample;
on linux_bugs across (language, pair), the product-and-component pair being the routing target
there (src/schema/agent_eval.py::kpi_group_label). Gold labels cover the corpus's KPI targets
(kpi_heads: type/priority/queue, or priority/l1/l2) and are decoded to the same label strings
agent/state.py's `predictions` dict holds, via the corpus's own *_vocab.json files (the decode
agent/replay.py::sample_corpus_rows uses). --split val / es draw from the train split instead (see
build_scenarios). The output path is covered by the repo's `**/data/` .gitignore rule: re-run to
regenerate it.

raw-test: why matching and not a replay: data/cleaned/<corpus>/test.parquet (2026-08-12) predates
the current data/normalized/*.csv (2026-08-23); replaying dedup+split on the current CSV yields a
different test set (~10% row overlap). So the stored test rows are the ground truth and are matched
back to their raw text instead: the pipeline's own cleaning is applied to every normalized row and
joined on the cleaned `full` string. Row order, labels and the cleaned columns of test.parquet are
kept exactly. Output columns = test.parquet's columns, with the text columns replaced:
  full       raw text: language prefix (`<en> `) removed, matching the cleaned splits of
             2026-08-12, whose cleaning stripped it (data/cleaned/<corpus>/cleaning_meta.json:
             language_tag false); `[JOIN]` -> single space,
             `[JOIN_ESC]` -> `[JOIN]` (same separator handling as the cleaned `full`).
             No HTML / URL / path / whitespace cleaning.
  truncated  the same raw text cut to the same byte budget with the same subject-kept /
             body head+tail rule (DataCleaner._add_truncated_column).
Read-only with respect to src/; test.parquet itself is never written, test_raw.parquet is rewritten
on every run. Then the twin is tokenised for the transformer families with the ETL's own
PreTokenizer (src/etl/load_model.py, unchanged) and every (family, seq_len, input) the ETL caches:
data/raw_test/processed/<corpus>/<family>_<len>_<input>/test.pt, the layout of data/processed/
under a root of its own (utils.paths.RAW_TEST_PROCESSED_DATA). Existing caches are kept unless
--force.

system-one-descriptions: for every class of every head the classifier asks, a few example tickets
from the training split, without the fixed validation slice and without any ticket whose text also
occurs in the validation slice or in the test split. Test labels are not read. The draw is fixed by
--seed. Which product a component exists under (the limit a label hierarchy puts on an answer) is
not written here: the classifier reads it from the label vocabulary whenever a descriptions file is
in use, so --examples-per-label 0 gives the arm that states that limit and shows no ticket. Pass the
file to src/evaluation/agent_system_one.py with --descriptions, on --split val first.

Run:
    python -m scripts.build_eval_data scenarios [--n 200] [--seed 0] [--corpus multi_lang]
        [--split test|val|es] [--es-trial TRIAL_SEED DATA_SEED SAMPLE_N VAL_FRAC] [--out PATH]
    python -m scripts.build_eval_data raw-test [--corpus multi_lang linux_bugs] [--family xlmr ...]
        [--no-tokenize] [--force] [--seq-len 1024]
    python -m scripts.build_eval_data system-one-descriptions --corpus linux_bugs --name k1 \\
        [--examples-per-label 1] [--example-chars 200] [--seed 0] [--out DIR]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Optional

import polars as pl

from src.config.etl import CORPUS_SPECS, GLOBAL_LANG_VOCAB
from src.config.model import (
    ACCEPTED_SEQUENCE_LENGTHS,
    ALL_CORPORA,
    CORPUS_HEAD_MAP,
    CORPUS_INPUT_MAP,
    SEQUENCE_LENGTHS,
    SUPPORTED_BACKBONES,
    ensure_local_tokenizer,
    heads_for_corpus,
)
from src.etl.transform_cleaning import CleanConfig, DataCleaner
from src.schema.agent_eval import AgentScenario, kpi_group_heads, kpi_group_label, kpi_heads
from src.schema.data_models_tfidf import TFIDFDataset
from utils.logging_setup import load_all_vocabs
from utils.paths import CLEANED_DATA, DATA_DIR, NORMALIZED_DATA, RAW_TEST_PROCESSED_DATA

SCENARIOS_OUT_PATH = DATA_DIR / "agent_eval" / "scenarios.jsonl"
DESCRIPTIONS_OUT_DIR = DATA_DIR / "system_one_descriptions"
_LANG_PREFIX = r"^\s*<[A-Za-z_\-]{2,8}>\s*"


# ── scenarios ────────────────────────────────────────────────────────────────


def _stratified_indices(keys: list[tuple[str, str]], n: int, seed: int) -> list[int]:
    """Round-robin deterministic sample across the distinct (language, queue)
    groups present in `keys`, so a large group can't crowd out a small one.
    Each group's own rows are shuffled first (seeded), then groups are drawn
    from in turn until `n` indices are collected or every group is
    exhausted."""
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, key in enumerate(keys):
        groups.setdefault(key, []).append(idx)

    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)

    # Shuffled, not sorted: a stable alphabetical group order would bias a
    # small n (e.g. the 10-scenario fixture in
    # the KPI harness's acceptance
    # criteria) toward whichever language/queue combo happens to sort first,
    # since round-robin only completes one full pass through every group
    # once n >= len(groups).
    ordered_group_keys = sorted(groups.keys())
    rng.shuffle(ordered_group_keys)
    selected: list[int] = []
    cursor = {key: 0 for key in ordered_group_keys}
    while len(selected) < n:
        progressed = False
        for key in ordered_group_keys:
            if len(selected) >= n:
                break
            pos = cursor[key]
            if pos < len(groups[key]):
                selected.append(groups[key][pos])
                cursor[key] = pos + 1
                progressed = True
        if not progressed:
            break  # every group exhausted before reaching n
    return selected


def build_scenarios(
    corpus: str = "multi_lang",
    n: int = 200,
    seed: int = 0,
    split: str = "test",
    es_trial: Optional[tuple[int, Optional[int], int, float]] = None,
) -> list[AgentScenario]:
    """split "test": the KPI scenarios (evaluation only). split "val": tickets of the fixed
    validation slice of the train split (src/evaluation/scoring.py::validation_row_ids); the
    phase-four classifier trained on about 90% of them, so they suit design decisions compared
    under the same classifier, not threshold values. split "es": the early-stopping subset of
    the training trial behind the served classifier (es_trial), held-out training tickets
    used only for early stopping and model selection; for threshold values. Ids read "<corpus>-val-<row>" / "<corpus>-es-<row>"
    (train-split rows)."""
    heads = kpi_heads(corpus)
    if set(heads) - set(heads_for_corpus(corpus)):
        raise ValueError(f"corpus {corpus!r} does not declare all of its KPI targets {heads}")

    if split not in ("test", "val", "es"):
        raise ValueError(f"split must be 'test', 'val' or 'es', got {split!r}")
    dataset = TFIDFDataset.load(corpus=corpus, inp_key="full", split="test" if split == "test" else "train")
    if split == "val":
        from src.evaluation.scoring import validation_row_ids  # pylint: disable=import-outside-toplevel

        rows = validation_row_ids(corpus).tolist()
    elif split == "es":
        if es_trial is None:
            raise ValueError("split 'es' needs es_trial = (trial_seed, data_seed, sample_n, val_frac)")
        # The training code's own split (torch import, so only here): the same rows the trial
        # held out for early stopping.
        from src.model.transformer_worker import _split_indices  # pylint: disable=import-outside-toplevel

        trial_seed, data_seed, sample_n, val_frac = es_trial
        _, es_idx = _split_indices(
            dataset, CORPUS_SPECS[corpus].strat_col, sample_n, trial_seed, data_seed, val_frac
        )
        rows = sorted(int(i) for i in es_idx)
    else:
        rows = list(range(len(dataset.texts)))
    vocab = load_all_vocabs(CLEANED_DATA / corpus)
    head_vocabs = {head: vocab.get(CORPUS_HEAD_MAP[head], {}) for head in heads}

    languages = [GLOBAL_LANG_VOCAB.get(int(lang_id), str(int(lang_id))) for lang_id in dataset.lang_ids]
    group_heads = kpi_group_heads(corpus)
    group_labels = [
        kpi_group_label(corpus, {h: head_vocabs[h].get(int(dataset.labels[h][i]), str(int(dataset.labels[h][i])))
                                 for h in group_heads})
        for i in range(len(dataset.texts))
    ]

    keys = [(languages[i], group_labels[i]) for i in rows]
    selected = [rows[i] for i in _stratified_indices(keys, n=n, seed=seed)]
    prefix = corpus if split == "test" else f"{corpus}-{split}"

    scenarios: list[AgentScenario] = []
    for idx in selected:
        gold = {
            head: head_vocabs[head].get(int(dataset.labels[head][idx]), str(int(dataset.labels[head][idx])))
            for head in heads
        }
        scenarios.append(
            AgentScenario(
                scenario_id=f"{prefix}-{idx}",
                corpus=corpus,
                language=languages[idx],
                text=dataset.texts[idx],
                gold=gold,
            )
        )
    return scenarios


def write_scenarios(scenarios: list[AgentScenario], out_path: Path) -> None:
    """Write `scenarios` to `out_path` as JSON lines (one AgentScenario per line), creating the
    directory; an existing file is overwritten."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for scenario in scenarios:
            f.write(scenario.model_dump_json() + "\n")


# ── raw-test ─────────────────────────────────────────────────────────────────


def build_raw_test(corpus: str, out_name: str = "test_raw.parquet") -> Path:
    """Match every row of data/cleaned/<corpus>/test.parquet to its raw text in
    data/normalized/<corpus>.csv (by re-cleaning each raw row and joining on `full`) and
    write the raw twin to data/cleaned/<corpus>/<out_name>; returns that path.

    Asserts that every test row found a raw counterpart and that the *_encoded label columns
    are unchanged; prints match statistics and three sample rows."""
    out_dir = CLEANED_DATA / corpus
    existing = pl.read_parquet(out_dir / "test.parquet")
    cleaner = DataCleaner(CleanConfig())
    sep, sep_esc = cleaner._SEP.decode(), cleaner._SEP_ESC.decode()

    norm = pl.read_csv(NORMALIZED_DATA / f"{corpus}.csv").drop_nulls("raw_text")
    keyed = norm.select(
        pl.col("raw_text").alias("_raw"),
        cleaner._nfc_normalize(cleaner._clean(pl.col("raw_text")))
        .str.replace_all(sep, " ", literal=True)
        .str.replace_all(sep_esc, sep, literal=True)
        .alias("_key"),
    )
    # Several raw rows can clean to the same string; keep the first and report how many were
    # ambiguous (cleaned-away differences only, by construction).
    n_amb = int(keyed.group_by("_key").len().filter(pl.col("len") > 1)["_key"].is_in(
        existing["full"].to_list()).sum())
    keyed = keyed.unique("_key", keep="first", maintain_order=True)

    joined = existing.with_row_index("_ord").join(
        keyed, left_on="full", right_on="_key", how="left"
    ).sort("_ord")
    n_miss = int(joined["_raw"].null_count())
    assert n_miss == 0, f"{n_miss} test rows have no raw counterpart"
    assert len(joined) == len(existing)

    raw = joined["_raw"].str.replace(_LANG_PREFIX, "")
    lf = joined.drop("_raw").with_columns(raw.alias("_nfc")).lazy()
    lf = cleaner._add_truncated_column(lf, "_nfc", "_trunc_raw")
    t = lf.collect()
    out = t.with_columns(
        t["_nfc"].str.replace_all(sep, " ", literal=True)
        .str.replace_all(sep_esc, sep, literal=True)
        .alias("full"),
        t["_trunc_raw"].alias("truncated"),
    ).select(existing.columns)

    label_cols = [c for c in existing.columns if c.endswith("_encoded")]
    assert out.select(label_cols).equals(existing.select(label_cols)), "label columns changed"

    path = out_dir / out_name
    out.write_parquet(path)
    n_changed = int((out["full"] != existing["full"]).sum())
    print(f"{corpus}: {len(out)} rows -> {path}")
    print(f"  matched all rows; labels identical; rows whose text differs from cleaned: "
          f"{n_changed}; test keys with >1 raw candidate: {n_amb}")
    for i in (0, len(out) // 2, len(out) - 1):
        print(f"  [{i}] RAW    : {out['full'][i][:200]!r}")
        print(f"  [{i}] CLEANED: {existing['full'][i][:200]!r}")
    return path


def tokenize_raw_test(
    corpus: str, families: list[str], force: bool, seq_lens: list[int] | None = None
) -> None:
    """Tokenise test_raw.parquet into RAW_TEST_PROCESSED_DATA as `test.pt`, one pass per
    (family, input) shared by its sequence-length tiers, exactly as load_model.main does.
    `seq_lens` replaces the searched tiers (SEQUENCE_LENGTHS), e.g. [1024] for the pinned-only
    ByT5 length; each must be in ACCEPTED_SEQUENCE_LENGTHS of every family."""
    # Imported here: torch/transformers are only needed for this step.
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    from src.etl.load_model import PreTokenizer  # pylint: disable=import-outside-toplevel

    tiers = {family: seq_len_tiers(family, seq_lens) for family in families}
    dfs = {corpus: {"test": pl.read_parquet(CLEANED_DATA / corpus / "test_raw.parquet")}}
    for family in families:
        pre_tok = PreTokenizer(
            family, AutoTokenizer.from_pretrained(ensure_local_tokenizer(family))
        )
        for inp in CORPUS_INPUT_MAP:
            dirs = [
                RAW_TEST_PROCESSED_DATA / corpus / f"{family}_{length}_{inp}"
                for length in tiers[family]
            ]
            for d in dirs:
                d.mkdir(parents=True, exist_ok=True)
            print(f"  {family}: {pre_tok.process_cache_tiers(dirs, dfs, force)}")


def seq_len_tiers(family: str, seq_lens: list[int] | None) -> list[int]:
    """The lengths to cache for `family`: its searched tiers, or `seq_lens` when given (refused
    unless every one is in ACCEPTED_SEQUENCE_LENGTHS[family])."""
    if seq_lens is None:
        return list(SEQUENCE_LENGTHS[family])
    bad = [n for n in seq_lens if n not in ACCEPTED_SEQUENCE_LENGTHS[family]]
    if bad:
        raise ValueError(
            f"{family} takes no sequence length {bad}; accepted: {ACCEPTED_SEQUENCE_LENGTHS[family]}"
        )
    return list(seq_lens)


# ── system-one-descriptions ──────────────────────────────────────────────────


def write_system_one_descriptions(
    corpus: str, name: str, examples_per_label: int, example_chars: int, seed: int, out_dir: Path
) -> Path:
    """Write the class descriptions for `corpus`: for every head that is not derived, up to
    `examples_per_label` example tickets per class from the train split, drawn only from rows
    outside the validation slice whose text occurs neither in the slice nor in test
    (example_pool), each cut to `example_chars`. Writes <out_dir>/<corpus>/<name>.json with its
    provenance, prints per head how many classes got examples, and returns the path."""
    # pylint: disable=import-outside-toplevel
    from src.evaluation.scoring import VALIDATION_FRAC, VALIDATION_SEED, validation_row_ids
    from src.model.system_one_classifier import DERIVED_HEADS
    from src.model.system_one_descriptions import (
        build_descriptions,
        example_pool,
        load_descriptions,
        write_descriptions,
    )

    train = TFIDFDataset.load(corpus=corpus, split="train")
    test = TFIDFDataset.load(corpus=corpus, split="test")
    validation = validation_row_ids(corpus)
    pool = example_pool(train.texts, validation, test.texts)

    vocab = load_all_vocabs(CLEANED_DATA / corpus)
    heads = [head for head in CORPUS_SPECS[corpus].head_names if head not in DERIVED_HEADS]
    classes = {head: sorted(vocab[CORPUS_HEAD_MAP[head]]) for head in heads}

    described, row_ids = build_descriptions(
        train.texts,
        train.labels,
        pool,
        classes,
        examples_per_label=examples_per_label,
        example_chars=example_chars,
        seed=seed,
    )
    path = write_descriptions(
        out_dir / corpus / f"{name}.json",
        corpus=corpus,
        name=name,
        heads=described,
        example_row_ids=row_ids,
        source={
            "split": "train",
            "excluded": "validation slice rows; texts that also occur in the validation "
            "slice or the test split; repeated texts",
            "validation_frac": VALIDATION_FRAC,
            "validation_seed": VALIDATION_SEED,
            "train_rows": len(train),
            "pool_rows": int(len(pool)),
            "seed": seed,
            "examples_per_label": examples_per_label,
            "example_chars": example_chars,
        },
    )

    written = load_descriptions(path)
    print(f"{corpus}: {len(pool)} of {len(train)} train rows may serve as an example")
    for head in heads:
        with_examples = len(described.get(head, {}))
        characters = sum(
            len(example)
            for fields in described.get(head, {}).values()
            for example in fields["examples"]
        )
        print(
            f"  {head:<10} {with_examples}/{len(classes[head])} classes with examples, "
            f"{characters} characters in all"
        )
    print(f"Wrote {path} (sha256 {written.sha256[:8]})")
    return path


# ── CLI ──────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """CLI with one sub-command per output: scenarios, raw-test, system-one-descriptions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    builds = parser.add_subparsers(dest="build", required=True)

    sc = builds.add_parser("scenarios", help="the KPI harness's scenario set")
    sc.add_argument("--corpus", default="multi_lang", choices=ALL_CORPORA)
    sc.add_argument("--n", type=int, default=200)
    sc.add_argument("--seed", type=int, default=0)
    sc.add_argument("--split", choices=["test", "val", "es"], default="test")
    sc.add_argument(
        "--es-trial",
        nargs=4,
        metavar=("TRIAL_SEED", "DATA_SEED", "SAMPLE_N", "VAL_FRAC"),
        help="for --split es: the training trial's trial seed, data seed ('none' if unset), "
        "sample_n and val_frac (MLflow params trial__seed, data_seed, sample_abs, val_frac)",
    )
    sc.add_argument("--out", type=Path, default=SCENARIOS_OUT_PATH)

    rt = builds.add_parser("raw-test", help="the uncleaned test twin and its token caches")
    rt.add_argument("--corpus", nargs="+", default=list(ALL_CORPORA), choices=ALL_CORPORA)
    rt.add_argument(
        "--family", nargs="+", choices=list(SUPPORTED_BACKBONES), default=list(SUPPORTED_BACKBONES)
    )
    rt.add_argument("--no-tokenize", action="store_true", help="write test_raw.parquet only")
    rt.add_argument("--force", action="store_true", help="re-tokenise existing test.pt caches")
    rt.add_argument(
        "--seq-len",
        nargs="+",
        type=int,
        help="cache these lengths instead of the searched ones (e.g. --family byt5 --seq-len 1024)",
    )

    sd = builds.add_parser("system-one-descriptions", help="example tickets per class for System One")
    sd.add_argument("--corpus", required=True, choices=ALL_CORPORA)
    sd.add_argument("--name", required=True, help="File name without extension; also names the runs.")
    sd.add_argument("--examples-per-label", type=int, default=2)
    sd.add_argument(
        "--example-chars",
        type=int,
        default=300,
        help="Longest example, in characters; a longer ticket is cut at a word boundary.",
    )
    sd.add_argument("--seed", type=int, default=0)
    sd.add_argument("--out", type=Path, default=DESCRIPTIONS_OUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run one build. scenarios: a DATA_SEED of "none" in --es-trial becomes None. raw-test: per
    --corpus, test_raw.parquet, then unless --no-tokenize the token caches per --family (a bad
    --seq-len is refused before the slow build)."""
    args = build_parser().parse_args(argv)
    if args.build == "scenarios":
        es_trial = None
        if args.es_trial:
            t, d, n_, f = args.es_trial
            es_trial = (int(t), None if d.lower() == "none" else int(d), int(n_), float(f))
        scenarios = build_scenarios(
            corpus=args.corpus, n=args.n, seed=args.seed, split=args.split, es_trial=es_trial
        )
        write_scenarios(scenarios, args.out)
        print(f"Wrote {len(scenarios)} scenarios to {args.out}")
    elif args.build == "raw-test":
        for family in args.family:
            seq_len_tiers(family, args.seq_len)
        for corpus in args.corpus:
            build_raw_test(corpus)
            if not args.no_tokenize:
                tokenize_raw_test(corpus, args.family, args.force, args.seq_len)
    else:
        write_system_one_descriptions(
            args.corpus, args.name, args.examples_per_label, args.example_chars, args.seed, args.out
        )


if __name__ == "__main__":
    main()