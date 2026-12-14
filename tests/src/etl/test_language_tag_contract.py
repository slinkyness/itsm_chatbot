"""Contract: the `<xx> ` language tag written by normalisation reaches the model input.

Normalisation (src/etl/transform_normalize.py) writes `<en> ` / `<de> ` before every text,
following Xue et al. (2022, section 4.4: one multilingual model per task "with a prefix
indicating the language"). Until 2026-10-18 the cleaning stage's markup rule (`<[^>]+>`)
removed the tag again and no test noticed: fixtures fed `<en> ...` into the cleaner, but only
the removal of `<b>` was asserted. These tests own the normalise -> clean -> pre-tokenise
boundary, so the tag cannot silently disappear again.
"""

import json
from pathlib import Path

import polars as pl
import pytest

from src.config.etl import (
    CLEANING_META_FILE,
    CORPUS_SPECS,
    TAG_LANGUAGE_SOURCES,
    read_cleaning_meta,
    write_cleaning_meta,
)
from src.etl.transform_cleaning import CleanConfig, DataCleaner
from src.etl.transform_normalize import _process
from tests.conftest import checked

# The two fixture rows' tags, in row order (en ticket first, de ticket second).
TAGS = ("<en> ", "<de> ")


def _normalised(tmp_path: Path, bodies=("Cannot sign in since the update", "Der Drucker druckt nicht")) -> pl.LazyFrame:
    raw = tmp_path / "multi_lang_raw.csv"
    pl.DataFrame(
        {
            "subject": ["Login fails", "Drucker defekt"],
            "body": list(bodies),
            "priority": ["high", "low"],
            "queue": ["IT Support", "Hardware"],
            "language": ["en", "de"],
            "type": ["Incident", "Incident"],
        }
    ).write_csv(raw)
    return _process(raw)


def _clean(lf: pl.LazyFrame, **cfg) -> pl.DataFrame:
    df, _ = DataCleaner(CleanConfig(**cfg)).transform(lf, spec=CORPUS_SPECS["multi_lang"])
    return df


def test_normalisation_writes_the_tag(tmp_path):
    violations: list[str] = []
    texts = _normalised(tmp_path).collect()["raw_text"].to_list()
    for row, tag in enumerate(TAGS):
        with checked(violations, f"row{row}_{tag.strip()}"):
            if not texts[row].startswith(tag):
                violations.append(
                    f"row{row}_{tag.strip()}: normalisation must prefix the ticket's language tag {tag!r}, "
                    f"got {texts[row][:20]!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def _process failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_tag_survives_cleaning_in_full_and_truncated(tmp_path):
    violations: list[str] = []
    df = _clean(_normalised(tmp_path))
    for col in ("full", "truncated"):
        with checked(violations, col):
            starts = sorted(t[:5] for t in df[col].to_list())
            if starts != sorted(TAGS):
                violations.append(f"{col}: cleaning must keep the language tag in front, got {df[col].to_list()!r}")

    if violations:
        raise AssertionError(
            f"Validation def DataCleaner.transform failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_markup_is_still_removed_but_the_tag_is_kept(tmp_path):
    violations: list[str] = []
    df = _clean(_normalised(tmp_path, bodies=("See <b>this</b> error", "Siehe <i>Fehler</i>")))
    for row, text in enumerate(df["full"].to_list()):
        with checked(violations, f"row{row}"):
            if text[:5] not in TAGS:
                violations.append(f"row{row}: the language tag must survive the markup rule, got {text!r}")
            if "<b>" in text or "</b>" in text or "<i>" in text:
                violations.append(f"row{row}: real markup must still be removed, got {text!r}")

    if violations:
        raise AssertionError(
            f"Validation def DataCleaner.transform (markup) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_truncation_budget_counts_the_tag(tmp_path):
    violations: list[str] = []
    max_length = 64
    long_body = "word " * 200
    df = _clean(_normalised(tmp_path, bodies=(long_body, long_body)), max_length=max_length)
    for row, text in enumerate(df["truncated"].to_list()):
        with checked(violations, f"row{row}"):
            if text[:5] not in TAGS:
                violations.append(f"row{row}: truncation must keep the language tag, got {text[:20]!r}")
            n_bytes = len(text.encode("utf-8"))
            if n_bytes > max_length - 1:
                violations.append(
                    f"row{row}: the tag counts against the byte budget, so the text must stay within "
                    f"max_length - 1 = {max_length - 1} bytes, got {n_bytes}"
                )

    if violations:
        raise AssertionError(
            f"Validation def DataCleaner._truncate (tag budget) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tag_can_be_switched_off_for_reproducing_the_reported_runs(tmp_path):
    df = _clean(_normalised(tmp_path), keep_language_tag=False)
    texts = df["full"].to_list()
    assert not any(t.startswith("<") for t in texts), (
        f"keep_language_tag=False must strip the tag, as in the runs reported before the fix, got {texts!r}"
    )


def test_cleaning_meta_round_trip_and_default(tmp_path):
    violations: list[str] = []

    with checked(violations, "missing_sidecar_means_untagged"):
        got = read_cleaning_meta(tmp_path)
        if got != {"language_tag": False}:
            violations.append(
                f"missing_sidecar_means_untagged: no sidecar = data cleaned before the fix, got {got!r}"
            )

    with checked(violations, "write_persists_json"):
        write_cleaning_meta(tmp_path, {"language_tag": True})
        got = json.loads((tmp_path / CLEANING_META_FILE).read_text())
        if got != {"language_tag": True}:
            violations.append(f"write_persists_json: the sidecar must hold exactly the written stamp, got {got!r}")

    with checked(violations, "read_returns_written"):
        got = read_cleaning_meta(tmp_path)
        if got != {"language_tag": True}:
            violations.append(f"read_returns_written: reading back must return the written stamp, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def read_cleaning_meta/write_cleaning_meta failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_byt5_input_ids_begin_with_the_tag_bytes(tmp_path):
    try:
        from transformers import AutoTokenizer

        from src.config.model import ensure_local_tokenizer

        tok = AutoTokenizer.from_pretrained(ensure_local_tokenizer("byt5"))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        pytest.skip(f"ByT5 tokenizer not available offline: {exc}")
    violations: list[str] = []
    df = _clean(_normalised(tmp_path))
    for row, text in enumerate(df["full"].to_list()):
        with checked(violations, f"row{row}"):
            if text[:5] not in TAGS:
                violations.append(f"row{row}: no language tag to tokenise: {text!r}")
                continue
            ids = tok(text)["input_ids"]
            tag = text[:5].encode("utf-8")
            if ids[: len(tag)] != [b + 3 for b in tag]:
                violations.append(
                    f"row{row}: ByT5 ids are UTF-8 bytes + 3 special tokens, so the input must begin with "
                    f"the tag's bytes, got {ids[: len(tag)]!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def ByT5 tokenisation of the tag failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tag_can_come_from_the_detected_language(tmp_path):
    """--tag-language detected: an English ticket labelled German gets <en>, while the
    language column keeps the dataset's label for the per-language metrics."""
    violations: list[str] = []
    raw = tmp_path / "multi_lang_raw.csv"
    pl.DataFrame(
        {
            "subject": ["Printer broken"],
            "body": ["The office printer stopped working this morning and shows a paper jam error."],
            "priority": ["low"],
            "queue": ["Hardware"],
            "language": ["de"],
            "type": ["Incident"],
        }
    ).write_csv(raw)

    with checked(violations, "label_source_uses_dataset_label"):
        labelled = _process(raw).collect()
        if not labelled["raw_text"][0].startswith("<de> "):
            violations.append(
                f"label_source_uses_dataset_label: the default source tags with the dataset's label, "
                f"got {labelled['raw_text'][0][:20]!r}"
            )

    with checked(violations, "detected_source_uses_detected_language"):
        detected = _process(raw, "detected").collect()
        if not detected["raw_text"][0].startswith("<en> "):
            violations.append(
                f"detected_source_uses_detected_language: an English ticket labelled German must get <en>, "
                f"got {detected['raw_text'][0][:20]!r}"
            )
        if detected["language"][0] != "de":
            violations.append(
                f"detected_source_uses_detected_language: the language column must keep the dataset's "
                f"label for the per-language metrics, got {detected['language'][0]!r}"
            )

    with checked(violations, "unknown_source_raises"):
        bad = "guess"
        if bad in TAG_LANGUAGE_SOURCES:
            violations.append(f"unknown_source_raises: the probe value {bad!r} must not be a real tag source")
        try:
            _process(raw, bad)
        except ValueError:
            pass
        else:
            violations.append(
                f"unknown_source_raises: a tag source outside {TAG_LANGUAGE_SOURCES!r} must raise ValueError"
            )

    if violations:
        raise AssertionError(
            f"Validation def _process (tag_language) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _stale_cache(tmp_path):
    cleaned, processed = tmp_path / "cleaned", tmp_path / "processed"
    write_cleaning_meta(cleaned / "multi_lang", {"language_tag": True})
    cache = processed / "multi_lang" / "xlmr_256_full"
    cache.mkdir(parents=True)
    for split in ("train", "test"):
        (cache / f"{split}.pt").write_bytes(b"x")
    write_cleaning_meta(cache, {"language_tag": False})
    return cleaned, cache


def test_stale_cache_is_reported_not_deleted_or_rebuilt(tmp_path):
    from src.etl.load_model import _filter_pending

    violations: list[str] = []
    cleaned, cache = _stale_cache(tmp_path)

    with checked(violations, "stale_cache_not_pending"):
        got = _filter_pending([cache], force=False, cleaned_dir=cleaned)
        if got != []:
            violations.append(
                f"stale_cache_not_pending: a cache stamped differently from its cleaned data is reported, "
                f"not rebuilt, without --force, got {got!r}"
            )

    with checked(violations, "stale_cache_not_deleted"):
        n = len(list(cache.glob("*.pt")))
        if n != 2:
            violations.append(f"stale_cache_not_deleted: a stale cache must not be deleted, {n} of 2 .pt files left")

    with checked(violations, "force_rebuilds"):
        got = _filter_pending([cache], force=True, cleaned_dir=cleaned)
        if got != [cache]:
            violations.append(f"force_rebuilds: --force must queue the stale cache for rebuilding, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _filter_pending failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_datasets_report_the_stamp_next_to_their_own_files(tmp_path, monkeypatch):
    """Each dataset reads cleaning_meta.json from beside its own files, so a trial logs what
    its data actually was: the cleaned parquet for TF-IDF, the tokenised cache for
    transformers, the embedding cache for the combiner."""
    import torch

    import src.schema.data_models_tfidf as tfidf_mod
    import src.schema.data_models_transformers as tr_mod

    violations: list[str] = []

    with checked(violations, "tfidf_dataset"):
        cleaned = tmp_path / "cleaned"
        (cleaned / "multi_lang").mkdir(parents=True)
        _clean(_normalised(tmp_path)).write_parquet(cleaned / "multi_lang" / "train.parquet")
        monkeypatch.setattr(tfidf_mod, "CLEANED_DATA", cleaned)
        got = tfidf_mod.TFIDFDataset.load("multi_lang", split="train").language_tag
        if got is not False:
            violations.append(f"tfidf_dataset: no sidecar beside the parquet must read as untagged, got {got!r}")
        write_cleaning_meta(cleaned / "multi_lang", {"language_tag": True})
        ds = tfidf_mod.TFIDFDataset.load("multi_lang", split="train")
        if ds.language_tag is not True:
            violations.append(f"tfidf_dataset: the parquet's sidecar stamp must be read, got {ds.language_tag!r}")
        filtered = ds.filter(ds.lang_ids >= 0).language_tag
        if filtered is not True:
            violations.append(f"tfidf_dataset: filter() must carry the stamp over, got {filtered!r}")

    with checked(violations, "processed_dataset"):
        processed = tmp_path / "processed"
        cache = processed / "multi_lang" / "xlmr_256_full"
        cache.mkdir(parents=True)
        torch.save(
            {"input_ids": torch.zeros((2, 4), dtype=torch.long), "attention_mask": torch.ones((2, 4), dtype=torch.long),
             "labels": {}},
            cache / "train.pt",
        )
        monkeypatch.setattr(tr_mod, "PROCESSED_DATA", processed)
        monkeypatch.setattr(tr_mod.ProcessedDataset, "_assert_fresh", staticmethod(lambda *a: None))
        got = tr_mod.ProcessedDataset.load("multi_lang", "xlmr", 256, "full").language_tag
        if got is not False:
            violations.append(f"processed_dataset: no sidecar beside the cache must read as untagged, got {got!r}")
        write_cleaning_meta(cache, {"language_tag": True})
        got = tr_mod.ProcessedDataset.load("multi_lang", "xlmr", 256, "full").language_tag
        if got is not True:
            violations.append(f"processed_dataset: the tokenised cache's sidecar stamp must be read, got {got!r}")

    with checked(violations, "ensemble_embedding_dataset"):
        ens = tmp_path / "ensemble" / "multi_lang" / "xlmr"
        ens.mkdir(parents=True)
        torch.save({"embeddings": {}, "labels": {}}, ens / "train.pt")
        got = tr_mod.EnsembleEmbeddingDataset.load("multi_lang", "xlmr", root=tmp_path / "ensemble").language_tag
        if got is not False:
            violations.append(
                f"ensemble_embedding_dataset: an unstamped embedding cache must read as untagged, got {got!r}"
            )
        torch.save({"embeddings": {}, "labels": {}, "language_tag": True}, ens / "train.pt")
        got = tr_mod.EnsembleEmbeddingDataset.load("multi_lang", "xlmr", root=tmp_path / "ensemble").language_tag
        if got is not True:
            violations.append(
                f"ensemble_embedding_dataset: the embedding cache's own stamp must be read, got {got!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def dataset language_tag stamps failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
