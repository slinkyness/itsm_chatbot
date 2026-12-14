"""Unit tests for src/etl/load_model.py.

One test function per production callable, each collecting every failure into a
`violations` list and raising once at the end, see tests/README_TESTS.md.
"""

import argparse
from unittest.mock import MagicMock, patch

import polars as pl
import torch

from src.config.etl import ABSENT_LABEL, CORPUS_SPECS
from src.config.model import (
    CORPUS_HEAD_MAP,
    CORPUS_INPUT_MAP,
    PINNED_ONLY_SEQUENCE_LENGTHS,
    SEQUENCE_LENGTHS,
    SUPPORTED_BACKBONES,
    heads_for_corpus,
)
from src.etl.load_model import (
    PreTokenizer,
    _build_cache_dirs,
    _cache_lengths,
    _filter_pending,
    _load_splits,
    build_parser,
    main,
)
from tests.conftest import checked
from tests.src.etl.conftest import _make_df, _mock_tok

# ── _extract_labels ────────────────────────────────────────────────────────────


def test_extract_labels(sample_df_small):
    # sample_df_small is a session-scoped polars DataFrame shared with other tests
    # and the bench suite - with_columns() builds a new frame rather than mutating it
    # in place (polars has .clone(), not .copy(), and rejects str __setitem__ anyway).
    df_regular = sample_df_small.with_columns(
        pl.Series("language_encoded", range(len(sample_df_small)))
    )
    df_one = pl.DataFrame({"input": ["x"] * 6, CORPUS_HEAD_MAP["priority"]: list(range(6))})
    df_empty = pl.DataFrame({"input": ["a", "b", "c"]})

    expected_keys = set(heads_for_corpus("multi_lang")) | {"language_encoded"}

    violations: list[str] = []

    def _check_common(case: str, labels: dict, n: int) -> None:
        for k, v in labels.items():
            if v.dtype != torch.long:
                violations.append(f"{case}: tensor {k!r} dtype is {v.dtype}, expected torch.long")
            if v.shape != (n,):
                violations.append(f"{case}: tensor {k!r} shape is {v.shape}, expected ({n},)")

    with checked(violations, "regular_df"):
        labels = PreTokenizer._extract_labels(df_regular, "multi_lang")
        if set(labels.keys()) != expected_keys:
            missing = expected_keys - set(labels.keys())
            extra = set(labels.keys()) - expected_keys
            violations.append(
                f"regular_df: key mismatch — missing {missing or 'none'}, extra {extra or 'none'}"
            )
        for k, v in labels.items():
            col = CORPUS_HEAD_MAP.get(k, "language_encoded")
            expected_tensor = torch.tensor(df_regular[col].to_list(), dtype=torch.long)
            if not torch.equal(v, expected_tensor):
                violations.append(
                    f"regular_df: tensor {k!r} data mismatch — expected "
                    f"{expected_tensor.tolist()}, got {v.tolist()}"
                )
        _check_common("regular_df", labels, len(df_regular))

    with checked(violations, "partial_df"):
        # df_one only has the "priority" head column; every other head and
        # language_encoded must fall back to their respective defaults.
        labels = PreTokenizer._extract_labels(df_one, "multi_lang")
        for k, v in labels.items():
            if k == "priority":
                if not torch.all(v >= 0):
                    violations.append(f"partial_df: present head {k!r} has negative values: {v.tolist()}")
            elif k == "language_encoded":
                if not torch.all(v == 0):
                    violations.append(
                        f"partial_df: language_encoded must default to 0 when absent, got {v.tolist()}"
                    )
            else:
                if not torch.all(v == ABSENT_LABEL):
                    violations.append(
                        f"partial_df: absent head {k!r} must default to ABSENT_LABEL "
                        f"({ABSENT_LABEL}), got {v.tolist()}"
                    )
        _check_common("partial_df", labels, len(df_one))

    with checked(violations, "empty_df"):
        labels = PreTokenizer._extract_labels(df_empty, "multi_lang")
        for k, v in labels.items():
            if k == "language_encoded":
                if not torch.all(v == 0):
                    violations.append(f"empty_df: language_encoded must default to 0, got {v.tolist()}")
            elif not torch.all(v == ABSENT_LABEL):
                violations.append(
                    f"empty_df: head {k!r} must default to ABSENT_LABEL ({ABSENT_LABEL}), "
                    f"got {v.tolist()}"
                )
        _check_common("empty_df", labels, len(df_empty))

    if violations:
        raise AssertionError(
            f"Validation def _extract_labels failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _tokenize_split ────────────────────────────────────────────────────────────


def test_tokenize_split(pre_tok, sample_df_small):
    violations: list[str] = []

    with checked(violations, "basic_output"):
        result = pre_tok._tokenize_split(sample_df_small, "full", 32, "multi_lang")
        n = len(sample_df_small)
        if not {"input_ids", "attention_mask", "labels"} <= set(result.keys()):
            violations.append(
                f"basic_output: must include input_ids/attention_mask/labels, got {set(result.keys())}"
            )
        if result["input_ids"].shape != (n, 32):
            violations.append(
                f"basic_output: input_ids shape is {result['input_ids'].shape}, expected ({n}, 32)"
            )
        if result["attention_mask"].shape != (n, 32):
            violations.append(
                f"basic_output: attention_mask shape is {result['attention_mask'].shape}, "
                f"expected ({n}, 32)"
            )
        expected_label_keys = set(heads_for_corpus("multi_lang")) | {"language_encoded"}
        if set(result["labels"].keys()) != expected_label_keys:
            violations.append(
                f"basic_output: labels must cover every head plus language_encoded, "
                f"expected {expected_label_keys}, got {set(result['labels'].keys())}"
            )
        for head, t in result["labels"].items():
            if t.shape != (n,):
                violations.append(f"basic_output: label {head!r} shape is {t.shape}, expected ({n},)")

    with checked(violations, "batch_boundary"):
        # A batch crossing PreTokenizer.BATCH_SIZE must still return every row.
        n = PreTokenizer.BATCH_SIZE + 3
        result = pre_tok._tokenize_split(_make_df(n), "full", 8, "multi_lang")
        if result["input_ids"].shape[0] != n:
            violations.append(
                f"batch_boundary: output row count {result['input_ids'].shape[0]} != input "
                f"row count {n} across a BATCH_SIZE boundary"
            )

    with checked(violations, "empty_dataframe"):
        result = pre_tok._tokenize_split(_make_df(0), "full", 16, "multi_lang")
        if result["input_ids"].shape != (0, 16):
            violations.append(
                f"empty_dataframe: input_ids shape is {result['input_ids'].shape}, expected (0, 16)"
            )
        if result["attention_mask"].shape != (0, 16):
            violations.append(
                f"empty_dataframe: attention_mask shape is {result['attention_mask'].shape}, "
                f"expected (0, 16)"
            )

    with checked(violations, "byt5_empty_dataframe"):
        # An empty dataframe must short-circuit before ever calling the tokenizer, for any
        # family - not byt5-specific (the fast path this used to guard against not needing a
        # real tokenizer for was removed; production always loads a real one now, see
        # src/etl/load_model.py's main()), so `None` here just proves the tokenizer is genuinely
        # unreached on this path rather than standing in for a real HF instance.
        result = PreTokenizer("byt5", None)._tokenize_split(_make_df(0), "full", 16, "multi_lang")
        if result["input_ids"].shape != (0, 16):
            violations.append(
                f"byt5_empty_dataframe: input_ids shape is {result['input_ids'].shape}, "
                "expected (0, 16)"
            )
        if result["attention_mask"].shape != (0, 16):
            violations.append(
                f"byt5_empty_dataframe: attention_mask shape is {result['attention_mask'].shape}, "
                "expected (0, 16)"
            )

    if violations:
        raise AssertionError(
            f"Validation def _tokenize_split failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── process_cache ──────────────────────────────────────────────────────────────


def test_process_cache(cache_setup):
    cache_dir, dfs, pt = cache_setup

    violations: list[str] = []

    with checked(violations, "writes_cache_files"):
        result = pt.process_cache(cache_dir, dfs, force=False)
        if not (cache_dir / "train.pt").exists():
            violations.append("writes_cache_files: process_cache must write train.pt")
        if not (cache_dir / "test.pt").exists():
            violations.append("writes_cache_files: process_cache must write test.pt")
        data = torch.load(cache_dir / "train.pt", weights_only=True)
        if not {"input_ids", "attention_mask", "labels"} <= set(data.keys()):
            violations.append(
                f"writes_cache_files: cache file must hold tokenized fields, got {set(data.keys())}"
            )
        if not isinstance(result, str):
            violations.append(
                f"writes_cache_files: must return a status string, got {type(result).__name__}"
            )
        elif "mbert_8_full" not in result:
            violations.append(
                f"writes_cache_files: return value must identify the cache dir, got {result!r}"
            )

    with checked(violations, "force_false_skips_existing"):
        (cache_dir / "train.pt").write_bytes(b"sentinel")
        (cache_dir / "test.pt").write_bytes(b"sentinel")
        pt.process_cache(cache_dir, dfs, force=False)
        if (cache_dir / "train.pt").read_bytes() != b"sentinel":
            violations.append(
                "force_false_skips_existing: force=False must skip an already-cached split, "
                "not overwrite it"
            )

    with checked(violations, "force_true_overwrites"):
        pt.process_cache(cache_dir, dfs, force=True)
        data = torch.load(cache_dir / "train.pt", weights_only=True)
        if "input_ids" not in data:
            violations.append(
                "force_true_overwrites: force=True must overwrite the sentinel with real "
                "tokenized data"
            )

    if violations:
        raise AssertionError(
            f"Validation def process_cache failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── build_parser ───────────────────────────────────────────────────────────────


def test_build_parser():
    parser = build_parser()
    defaults = parser.parse_args([])

    violations: list[str] = []

    with checked(violations, "defaults"):
        if defaults.force is not False:
            violations.append(f"defaults: --force must default to False, got {defaults.force}")
        if defaults.family != list(SUPPORTED_BACKBONES):
            violations.append(
                f"defaults: --family must default to every SUPPORTED_BACKBONES entry, "
                f"expected {list(SUPPORTED_BACKBONES)}, got {defaults.family}"
            )
        if defaults.corpus != list(CORPUS_SPECS):
            violations.append(
                f"defaults: --corpus must default to every registered CORPUS_SPECS entry, "
                f"expected {list(CORPUS_SPECS)}, got {defaults.corpus}"
            )

    with checked(violations, "overrides"):
        if parser.parse_args(["--force"]).force is not True:
            violations.append("overrides: --force must set force=True")
        if parser.parse_args(["--family", "byt5"]).family != ["byt5"]:
            violations.append("overrides: a single --family value must be respected")
        if parser.parse_args(["--family", "byt5", "mbert"]).family != ["byt5", "mbert"]:
            violations.append("overrides: multiple --family values must all be captured")
        if parser.parse_args(["--corpus", "linux_bugs"]).corpus != ["linux_bugs"]:
            violations.append("overrides: a single --corpus value must be respected")

    with checked(violations, "rejects_unknown_family"):
        try:
            parser.parse_args(["--family", "nonsense"])
            violations.append("rejects_unknown_family: an unrecognised --family value must exit, not parse")
        except SystemExit:
            pass

    if violations:
        raise AssertionError(
            f"Validation def build_parser failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _load_splits ───────────────────────────────────────────────────────────────


def test_load_splits(tmp_path):
    corpus_names = ("bugzilla", "kaggle")
    (tmp_path / "not_a_dir.parquet").write_bytes(b"")
    (tmp_path / ".ipynb_checkpoints").mkdir()
    (tmp_path / "one_parquet_only").mkdir()
    df = _make_df(4)
    df.write_parquet(tmp_path / "one_parquet_only" / "train.parquet")
    for corpus in corpus_names:
        d = tmp_path / corpus
        d.mkdir()
        df.write_parquet(d / "train.parquet")
        df.write_parquet(d / "test.parquet")

    result = _load_splits(
        tmp_path,
        ["bugzilla", "kaggle", "not_a_dir.parquet", "one_parquet_only", ".ipynb_checkpoints"],
    )

    violations: list[str] = []

    with checked(violations, "valid_corpora_loaded"):
        if set(result.keys()) != set(corpus_names):
            violations.append(
                f"valid_corpora_loaded: expected {set(corpus_names)}, got {set(result.keys())}"
            )
        for name in corpus_names:
            splits = result.get(name, {})
            if set(splits.keys()) != {"train", "test"}:
                violations.append(
                    f"valid_corpora_loaded: {name} must expose train and test, got {set(splits.keys())}"
                )
            for split_name, frame in splits.items():
                if not isinstance(frame, pl.DataFrame):
                    violations.append(
                        f"valid_corpora_loaded: {name}/{split_name} must be a DataFrame, "
                        f"got {type(frame).__name__}"
                    )

    with checked(violations, "invalid_entries_excluded"):
        for name, why in [
            ("not_a_dir.parquet", "a file, not a directory, must never be treated as a corpus"),
            (".ipynb_checkpoints", "hidden directories (starting with '.') must be skipped"),
            ("one_parquet_only", "a corpus missing train or test parquet must be skipped"),
            ("real", "a corpus that was never requested must not appear"),
        ]:
            if name in result:
                violations.append(f"invalid_entries_excluded: {why} — {name!r} was in the result")

    if violations:
        raise AssertionError(
            f"Validation def _load_splits failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _build_cache_dirs ──────────────────────────────────────────────────────────


def test_build_cache_dirs(tmp_path):
    violations: list[str] = []

    with checked(violations, "single_family_filter"):
        dirs = _build_cache_dirs({"c1": {}}, tmp_path, families=["byt5"])
        expected = len(SEQUENCE_LENGTHS["byt5"]) * len(CORPUS_INPUT_MAP)
        if len(dirs) != expected:
            violations.append(
                f"single_family_filter: expected {expected} dirs (seq_lens × input cols), got {len(dirs)}"
            )
        if not all(d.name.startswith("byt5_") for d in dirs):
            violations.append("single_family_filter: every dir name must be prefixed with the filtered family")

    with checked(violations, "multi_family_filter"):
        dirs = _build_cache_dirs({"c1": {}}, tmp_path, families=["mbert", "xlmr"])
        expected = len(SEQUENCE_LENGTHS["mbert"]) * len(CORPUS_INPUT_MAP) * 2
        if len(dirs) != expected:
            violations.append(
                f"multi_family_filter: expected {expected} dirs, got {len(dirs)}"
            )
        if not all(d.name.startswith(("mbert_", "xlmr")) for d in dirs):
            violations.append("multi_family_filter: every dir name must be prefixed with its family")

    with checked(violations, "no_filter_expands_all_families"):
        dfs = {"bugzilla": {}, "kaggle": {}}
        total_seq = sum(len(SEQUENCE_LENGTHS[m]) for m in SUPPORTED_BACKBONES)
        dirs = _build_cache_dirs(dfs, tmp_path)
        expected = len(dfs) * total_seq * len(CORPUS_INPUT_MAP)
        if len(dirs) != expected:
            violations.append(
                f"no_filter_expands_all_families: expected corpora × total seq configs × input "
                f"cols = {expected}, got {len(dirs)}"
            )

    with checked(violations, "nested_under_out_dir_by_corpus"):
        dirs = _build_cache_dirs({"multi_lang": {}}, tmp_path)
        if not all(str(d).startswith(str(tmp_path)) for d in dirs):
            violations.append("nested_under_out_dir_by_corpus: every cache dir must be nested under out_dir")
        if not all(d.parent.name == "multi_lang" for d in dirs):
            violations.append("nested_under_out_dir_by_corpus: cache dirs must be grouped by corpus name")

    with checked(violations, "seq_lens_restrict_to_accepting_families"):
        pinned = PINNED_ONLY_SEQUENCE_LENGTHS["byt5"][0]
        dirs = _build_cache_dirs({"c1": {}}, tmp_path, seq_lens=[pinned])
        names = {d.name for d in dirs}
        expected = {f"byt5_{pinned}_{inp}" for inp in CORPUS_INPUT_MAP}
        if names != expected:
            violations.append(
                f"seq_lens_restrict_to_accepting_families: seq_lens=[{pinned}] must build only "
                f"{sorted(expected)} (no subword family accepts it), got {sorted(names)}"
            )

    with checked(violations, "inputs_restrict_input_columns"):
        one_input = list(CORPUS_INPUT_MAP)[0]
        dirs = _build_cache_dirs({"c1": {}}, tmp_path, families=["byt5"], inputs=[one_input])
        expected = len(SEQUENCE_LENGTHS["byt5"])
        if len(dirs) != expected or not all(d.name.endswith(f"_{one_input}") for d in dirs):
            violations.append(
                f"inputs_restrict_input_columns: inputs=[{one_input!r}] must give {expected} dirs "
                f"ending in _{one_input}, got {sorted(d.name for d in dirs)}"
            )

    with checked(violations, "default_never_builds_pinned_only_lengths"):
        dirs = _build_cache_dirs({"c1": {}}, tmp_path)
        pinned_names = [
            d.name
            for d in dirs
            for fam, lens in PINNED_ONLY_SEQUENCE_LENGTHS.items()
            if d.name.startswith(f"{fam}_") and int(d.name.split("_")[1]) in lens
        ]
        if pinned_names:
            violations.append(
                "default_never_builds_pinned_only_lengths: without seq_lens no pinned-only "
                f"length may be built, got {pinned_names}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _build_cache_dirs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _cache_lengths ─────────────────────────────────────────────────────────────


def test_cache_lengths():
    violations: list[str] = []

    for model in SUPPORTED_BACKBONES:
        with checked(violations, f"default_is_search_space[{model}]"):
            got = _cache_lengths(model, None)
            if got != list(SEQUENCE_LENGTHS[model]):
                violations.append(
                    f"default_is_search_space[{model}]: expected {SEQUENCE_LENGTHS[model]}, "
                    f"got {got}"
                )

    with checked(violations, "unaccepted_length_dropped"):
        searched = SEQUENCE_LENGTHS["mbert"][0]
        pinned = PINNED_ONLY_SEQUENCE_LENGTHS["byt5"][0]
        got = _cache_lengths("mbert", [searched, pinned])
        if got != [searched]:
            violations.append(
                f"unaccepted_length_dropped: mbert must keep only {searched} of "
                f"[{searched}, {pinned}], got {got}"
            )

    with checked(violations, "pinned_only_length_kept_for_its_family"):
        pinned = PINNED_ONLY_SEQUENCE_LENGTHS["byt5"][0]
        got = _cache_lengths("byt5", [pinned])
        if got != [pinned]:
            violations.append(
                f"pinned_only_length_kept_for_its_family: byt5 must keep [{pinned}], got {got}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _cache_lengths failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _filter_pending ────────────────────────────────────────────────────────────


def test_filter_pending(tmp_path):
    violations: list[str] = []

    with checked(violations, "missing_dirs_created_and_pending"):
        dirs = [tmp_path / f"d{i}" for i in range(3)]
        pending = _filter_pending(dirs, force=False)
        if not all(d.exists() for d in dirs):
            violations.append("missing_dirs_created_and_pending: _filter_pending must create missing cache dirs")
        if pending != dirs:
            violations.append(
                f"missing_dirs_created_and_pending: a dir with no .pt files must be pending, got {pending}"
            )

    with checked(violations, "complete_dir_skipped_unless_forced"):
        complete = tmp_path / "complete"
        complete.mkdir()
        (complete / "train.pt").write_bytes(b"")
        (complete / "test.pt").write_bytes(b"")
        incomplete = tmp_path / "incomplete"
        incomplete.mkdir()
        (incomplete / "train.pt").write_bytes(b"")

        pending = _filter_pending([complete, incomplete], force=False)
        if pending != [incomplete]:
            violations.append(
                f"complete_dir_skipped_unless_forced: expected only the incomplete dir pending, "
                f"got {pending}"
            )

        pending = _filter_pending([complete], force=True)
        if pending != [complete]:
            violations.append(
                "complete_dir_skipped_unless_forced: force=True must re-include an already-"
                f"complete dir as pending, got {pending}"
            )

    with checked(violations, "permission_error_treated_as_not_pending"):
        locked = tmp_path / "locked"
        locked.mkdir()
        with patch.object(type(locked), "glob", side_effect=PermissionError("access denied")):
            pending = _filter_pending([locked], force=False)
        if pending != []:
            violations.append(
                f"permission_error_treated_as_not_pending: a dir that can't be listed must be "
                f"excluded, not raise — got {pending}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _filter_pending failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── main() ─────────────────────────────────────────────────────────────────────


def _write_multi_lang_corpus(cleaned_dir, n=4, truncated_equals_full=False):
    corpus_dir = cleaned_dir / "multi_lang"
    corpus_dir.mkdir(parents=True)
    df = _make_df(n)
    if truncated_equals_full:
        df = df.with_columns(pl.col("full").alias("truncated"))
    df.write_parquet(corpus_dir / "train.parquet")
    df.write_parquet(corpus_dir / "test.parquet")
    return corpus_dir


def test_main(tmp_path, monkeypatch):
    violations: list[str] = []

    with checked(violations, "no_corpus_dirs_warns"):
        # Must run before any other phase populates tmp_path - _load_splits iterdir()s
        # in_dir directly and raises on a missing path, so this needs an empty-but-real dir.
        log_mock = MagicMock()
        monkeypatch.setattr("src.etl.load_model.log", log_mock)
        main(argparse.Namespace(force=False, in_dir=tmp_path, corpus=list(CORPUS_SPECS), family=[]))
        if log_mock.warning.call_count != 1:
            violations.append(
                f"no_corpus_dirs_warns: expected exactly one warning ('No corpus dirs found'), "
                f"got {log_mock.warning.call_count} call(s)"
            )

    with checked(violations, "unknown_corpus_warns"):
        cleaned = tmp_path / "unknown_corpus" / "cleaned"
        # The known corpus really gets processed, so it needs the columns a
        # processing run reads and a scratch output dir (not the repo's data/).
        _write_multi_lang_corpus(cleaned, truncated_equals_full=True)
        monkeypatch.setattr(
            "src.etl.load_model.PROCESSED_DATA", tmp_path / "unknown_corpus" / "processed"
        )
        log_mock = MagicMock()
        monkeypatch.setattr("src.etl.load_model.log", log_mock)
        with (
            patch("src.etl.load_model.ensure_local_tokenizer", return_value="local-path"),
            patch("src.etl.load_model.AutoTokenizer") as tok_cls,
        ):
            tok_cls.from_pretrained.return_value = MagicMock(side_effect=_mock_tok)
            main(
                argparse.Namespace(
                    force=False,
                    in_dir=cleaned,
                    corpus=["multi_lang", "does_not_exist"],
                    family=["mbert"],
                )
            )
        warned_unknown = any(
            call.args and "does_not_exist" in str(call.args)
            for call in log_mock.warning.call_args_list
        )
        if not warned_unknown:
            violations.append(
                "unknown_corpus_warns: main() must log a warning naming an unrecognised corpus "
                f"— captured {log_mock.warning.call_args_list}"
            )

    with checked(violations, "up_to_date_skips_processing"):
        cleaned = tmp_path / "up_to_date" / "cleaned"
        processed = tmp_path / "up_to_date" / "processed"
        _write_multi_lang_corpus(cleaned)
        monkeypatch.setattr("src.etl.load_model.PROCESSED_DATA", processed)

        dfs = _load_splits(cleaned, ["multi_lang"])
        for d in _build_cache_dirs(dfs, processed):
            d.mkdir(parents=True, exist_ok=True)
            (d / "train.pt").write_bytes(b"")
            (d / "test.pt").write_bytes(b"")

        log_mock = MagicMock()
        monkeypatch.setattr("src.etl.load_model.log", log_mock)
        with (
            patch("src.etl.load_model.ensure_local_tokenizer", return_value="local-path"),
            patch("src.etl.load_model.AutoTokenizer") as tok_cls,
        ):
            tok_cls.from_pretrained.return_value = MagicMock(side_effect=_mock_tok)
            main(
                argparse.Namespace(
                    force=False, in_dir=cleaned, corpus=["multi_lang"], family=list(SUPPORTED_BACKBONES)
                )
            )
        if not any(
            call.args == ("Cache dirs are up to date — nothing to do.",)
            for call in log_mock.info.call_args_list
        ):
            violations.append(
                "up_to_date_skips_processing: main() must report nothing-to-do when every cache "
                "dir is already complete"
            )

    with checked(violations, "writes_pending_cache_dirs"):
        cleaned = tmp_path / "writes_pending" / "cleaned"
        processed = tmp_path / "writes_pending" / "processed"
        _write_multi_lang_corpus(cleaned, n=2, truncated_equals_full=True)
        monkeypatch.setattr("src.etl.load_model.PROCESSED_DATA", processed)

        with (
            patch("src.etl.load_model.ensure_local_tokenizer", return_value="local-path"),
            patch("src.etl.load_model.AutoTokenizer") as tok_cls,
        ):
            tok_cls.from_pretrained.return_value = MagicMock(side_effect=_mock_tok)
            main(
                argparse.Namespace(
                    force=False, in_dir=cleaned, corpus=["multi_lang"], family=list(SUPPORTED_BACKBONES)
                )
            )

        written = list(processed.rglob("*.pt"))
        if not written:
            violations.append("writes_pending_cache_dirs: main() must write cache files for pending dirs")
        if not all(p.name in ("train.pt", "test.pt") for p in written):
            violations.append(
                f"writes_pending_cache_dirs: only train.pt/test.pt should be written, "
                f"got {[p.name for p in written]}"
            )

    with checked(violations, "byt5_uses_same_tokenizer_path_as_every_family"):
        # byt5 used to skip AutoTokenizer entirely (a hand-rolled byte-offset fast
        # path) - removed since the machine running this pre-tokenization pass
        # already needs the full transformers/HF stack for every other family, so
        # there was no dependency-avoidance case for keeping it. byt5 now goes
        # through ensure_local_tokenizer/AutoTokenizer.from_pretrained exactly like
        # mbert/xlmr - this asserts that, not its old absence.
        cleaned = tmp_path / "byt5_only" / "cleaned"
        processed = tmp_path / "byt5_only" / "processed"
        _write_multi_lang_corpus(cleaned, n=2, truncated_equals_full=True)
        monkeypatch.setattr("src.etl.load_model.PROCESSED_DATA", processed)

        with (
            patch("src.etl.load_model.ensure_local_tokenizer", return_value="local-path"),
            patch("src.etl.load_model.AutoTokenizer") as tok_cls,
        ):
            tok_cls.from_pretrained.return_value = MagicMock(side_effect=_mock_tok)
            main(argparse.Namespace(force=False, in_dir=cleaned, family=["byt5"], corpus=["multi_lang"]))

        if not tok_cls.from_pretrained.called:
            violations.append(
                "byt5_uses_same_tokenizer_path_as_every_family: byt5 must load a real tokenizer "
                "via AutoTokenizer.from_pretrained, same as every other family"
            )
        dirs = {p.parent.name for p in processed.rglob("*.pt")}
        if not dirs:
            violations.append(
                "byt5_uses_same_tokenizer_path_as_every_family: family=['byt5'] must still write "
                "at least one cache dir"
            )
        elif not all(d.startswith("byt5_") for d in dirs):
            violations.append(
                f"byt5_uses_same_tokenizer_path_as_every_family: only byt5 cache dirs must be "
                f"written when family is filtered, got {dirs}"
            )

    if violations:
        raise AssertionError(
            f"Validation def main failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _tokenize_split_tiers ────────────────────────────────────────────────────
#
# Fix 8 (process_cache seq-len redundancy): tokenizes once at max(seq_lens) and
# derives smaller tiers by slicing rows that don't need re-truncation there,
# re-tokenizing only rows that do. This must be byte-for-byte identical to
# calling _tokenize_split independently per tier - a fake tokenizer that
# actually reserves room for specials and truncates (unlike _mock_tok, which
# ignores input length entirely) is needed to exercise that boundary.

_CLS_ID = 101
_SEP_ID = 102
_PAD_ID = 0


def _specials_aware_tok(texts, **kwargs):
    """Stand-in for a real subword tokenizer: one 'token' per word, truncated to
    max_length - 2 to leave room for a leading [CLS] and trailing [SEP], then
    padded: mirrors HF's actual truncate-then-add-specials-then-pad behavior
    closely enough to exercise _tokenize_split_tiers' boundary logic."""
    max_length = kwargs["max_length"]
    ids = torch.full((len(texts), max_length), _PAD_ID, dtype=torch.long)
    mask = torch.zeros(len(texts), max_length, dtype=torch.long)
    for i, text in enumerate(texts):
        words = text.split()
        budget = max_length - 2
        toks = [(hash(w) % 29000) + 1000 for w in words[:budget]]
        seq = [_CLS_ID] + toks + [_SEP_ID]
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, : len(seq)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def test_tokenize_split_tiers_matches_independent_tiers():
    """Synthetic random corpus spanning every length regime relative to a
    multi-tier seq_len set (fits every tier untruncated, fits only larger
    tiers, truncated at every tier, empty strings): asserts the tiered/sliced
    path is exactly equal (not just close) to tokenizing each tier independently."""
    import random

    rng = random.Random(20260823)
    seq_lens = [8, 16, 32]
    vocab = [f"tok{i}" for i in range(60)] + ["日本語テスト", "héllo", "wörld"]

    texts: list[str] = [""]  # empty string edge case
    for target_word_count in (0, 1, 2, 5, 6, 10, 14, 20, 29, 30, 40, 100):
        for _ in range(4):
            texts.append(" ".join(rng.choice(vocab) for _ in range(target_word_count)))
    rng.shuffle(texts)

    df = pl.DataFrame({"full": texts, CORPUS_HEAD_MAP["priority"]: [0] * len(texts)})
    pt = PreTokenizer("mbert", MagicMock(side_effect=_specials_aware_tok))

    tiered = pt._tokenize_split_tiers(df, "full", seq_lens, "multi_lang")
    independent = {
        length: pt._tokenize_split(df, "full", length, "multi_lang") for length in seq_lens
    }

    violations: list[str] = []
    for length in seq_lens:
        with checked(violations, f"seq_len_{length}"):
            if not torch.equal(tiered[length]["input_ids"], independent[length]["input_ids"]):
                mismatched_rows = (
                    (tiered[length]["input_ids"] != independent[length]["input_ids"])
                    .any(dim=1)
                    .nonzero(as_tuple=True)[0]
                    .tolist()
                )
                violations.append(
                    f"seq_len_{length}: input_ids mismatch on rows {mismatched_rows[:10]} "
                    f"(of {len(mismatched_rows)} total) — tiered path diverged from tokenizing "
                    f"this tier independently"
                )
            if not torch.equal(
                tiered[length]["attention_mask"], independent[length]["attention_mask"]
            ):
                violations.append(f"seq_len_{length}: attention_mask mismatch")

    if violations:
        raise AssertionError(
            f"Validation def _tokenize_split_tiers failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
