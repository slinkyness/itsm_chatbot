import numpy as np
import polars as pl
import pytest
import torch

from src.config.etl import ABSENT_LABEL
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.data_models_transformers import (
    EnsembleEmbeddingDataset,
    ProcessedDataset,
    torch_collate_fn,
)
from tests.conftest import checked

# ── ProcessedDataset: valid_indices / is_trainable ──────────────────────────


def _pd(labels: dict) -> ProcessedDataset:
    n = len(next(iter(labels.values())))
    return ProcessedDataset(
        input_ids=torch.zeros(n, 4, dtype=torch.long),
        attention_mask=torch.ones(n, 4, dtype=torch.long),
        labels={k: torch.tensor(v, dtype=torch.long) for k, v in labels.items()},
    )


def test_processed_dataset_is_trainable_true_for_multi_class_false_for_single_class():
    violations: list[str] = []
    cases = [
        ("multi_class", [0, 1, 2, 1], True, "a head with multiple distinct classes must be trainable"),
        ("single_class", [1, 1, 1], False, "a head with only one distinct class present must not be trainable"),
    ]
    for label, labels, want, invariant in cases:
        with checked(violations, label):
            got = _pd({"type": labels}).is_trainable("type")
            if got is not want:
                violations.append(f"{label}: {invariant}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def ProcessedDataset.is_trainable failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_processed_dataset_is_trainable_all_absent():
    violations: list[str] = []
    ds = _pd({"type": [ABSENT_LABEL, ABSENT_LABEL]})
    with checked(violations, "head_with_only_absent_label_rows_not"):
        if not (ds.is_trainable("type") is False):
            violations.append("head_with_only_absent_label_rows_not: a head with only ABSENT_LABEL rows must not be trainable")
    idx, labels = ds.valid_indices("type")
    with checked(violations, "all_absent_head_yield_no_valid_indices"):
        if not (len(idx) == 0):
            violations.append("all_absent_head_yield_no_valid_indices: an all-absent head must yield no valid indices")
    with checked(violations, "all_absent_head_yield_no_valid_labels"):
        if not (len(labels) == 0):
            violations.append("all_absent_head_yield_no_valid_labels: an all-absent head must yield no valid labels")

    if violations:
        raise AssertionError(
            f"Validation def processed_dataset_is_trainable_all_absent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_processed_dataset_valid_indices_mixed():
    violations: list[str] = []
    ds = _pd({"type": [0, ABSENT_LABEL, 1, ABSENT_LABEL]})
    idx, labels = ds.valid_indices("type")
    with checked(violations, "valid_indices_return_only_positions_non"):
        if not (list(idx) == [0, 2]):
            violations.append("valid_indices_return_only_positions_non: valid_indices must return only the positions of non-absent rows")
    with checked(violations, "valid_indices_return_labels_aligned"):
        if not (list(labels) == [0, 1]):
            violations.append("valid_indices_return_labels_aligned: valid_indices must return the labels aligned to those same positions")

    if violations:
        raise AssertionError(
            f"Validation def processed_dataset_valid_indices_mixed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_processed_dataset_len_and_getitem():
    violations: list[str] = []
    ds = _pd({"type": [0, 1], "priority": [1, 0]})
    with checked(violations, "dataset_length_equal_number_rows"):
        if not (len(ds) == 2):
            violations.append("dataset_length_equal_number_rows: dataset length must equal the number of rows in the underlying labels")
    item = ds[0]
    with checked(violations, "getitem_expose_input_ids_attention_mask"):
        if not (set(item.keys()) == {"input_ids", "attention_mask", "label_type", "label_priority"}):
            violations.append("getitem_expose_input_ids_attention_mask: __getitem__ must expose input_ids/attention_mask plus a label_<head> key per head")
    with checked(violations, "label_type_for_row_0_match_source_labels"):
        if not (item["label_type"].item() == 0):
            violations.append("label_type_for_row_0_match_source_labels: label_type for row 0 must match the source labels")
    with checked(violations, "label_priority_for_row_0_match_source"):
        if not (item["label_priority"].item() == 1):
            violations.append("label_priority_for_row_0_match_source: label_priority for row 0 must match the source labels")

    if violations:
        raise AssertionError(
            f"Validation def processed_dataset_len_and_getitem failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_processed_dataset_load_happy_path(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr("src.schema.data_models_transformers.PROCESSED_DATA", tmp_path)
    cache_dir = tmp_path / "multi_lang" / "mbert_64_full"
    cache_dir.mkdir(parents=True)
    torch.save(
        {
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "attention_mask": torch.ones(2, 4, dtype=torch.long),
            # multi_lang declares 3 heads (CORPUS_SPECS["multi_lang"].head_classes) --
            # _assert_fresh rejects a cache missing any of them as stale, so all 3
            # must be present here even though the test only inspects "type".
            "labels": {
                "type": torch.tensor([0, 1]),
                "priority": torch.tensor([0, 1]),
                "queue": torch.tensor([0, 1]),
            },
        },
        cache_dir / "train.pt",
    )

    ds = ProcessedDataset.load("multi_lang", "mbert", 64, "full", split="train")
    with checked(violations, "load_restore_dataset_with_as_many_rows"):
        if not (len(ds) == 2):
            violations.append("load_restore_dataset_with_as_many_rows: load() must restore a dataset with as many rows as were cached")
    with checked(violations, "load_restore_cached_labels_unchanged"):
        if not (ds.labels["type"].tolist() == [0, 1]):
            violations.append("load_restore_cached_labels_unchanged: load() must restore the cached labels unchanged")

    if violations:
        raise AssertionError(
            f"Validation def processed_dataset_load_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_processed_dataset_load_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("src.schema.data_models_transformers.PROCESSED_DATA", tmp_path)
    with pytest.raises(FileNotFoundError, match="src.etl.load_model --force"):
        ProcessedDataset.load("multi_lang", "mbert", 64, "full", split="train")


def test_torch_collate_fn():
    violations: list[str] = []

    with checked(violations, "stacks_batch"):
        batch = [
            {"input_ids": torch.tensor([1, 2]), "label_type": torch.tensor(0)},
            {"input_ids": torch.tensor([3, 4]), "label_type": torch.tensor(1)},
        ]
        collated = torch_collate_fn(batch)
        if collated["input_ids"].shape != (2, 2):
            violations.append(
                f"stacks_batch: per-sample tensors must stack into a batch dimension, "
                f"got shape {tuple(collated['input_ids'].shape)!r}"
            )
        if collated["label_type"].tolist() != [0, 1]:
            violations.append(
                f"stacks_batch: per-sample label order must be preserved when stacking, "
                f"got {collated['label_type'].tolist()!r}"
            )

    with checked(violations, "single_sample_batch"):
        collated = torch_collate_fn([{"input_ids": torch.tensor([1, 2])}])
        if collated["input_ids"].shape != (1, 2):
            violations.append(
                f"single_sample_batch: a batch of size 1 must still gain a leading batch dimension, "
                f"got shape {tuple(collated['input_ids'].shape)!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def torch_collate_fn failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── TFIDFDataset ─────────────────────────────────────────────────────────────


def _tfidf(labels: dict, texts=None, lang_ids=None) -> TFIDFDataset:
    n = len(next(iter(labels.values())))
    return TFIDFDataset(
        texts=texts if texts is not None else [f"t{i}" for i in range(n)],
        labels={k: np.array(v, dtype=np.int64) for k, v in labels.items()},
        lang_ids=np.array(lang_ids if lang_ids is not None else [0] * n, dtype=np.int64),
    )


_IS_TRAINABLE_CASES = [
    ("multi_class", [0, 1, 2], True, "a head with multiple distinct classes must be trainable"),
    ("all_absent", [ABSENT_LABEL, ABSENT_LABEL], False, "a head with only ABSENT_LABEL rows must not be trainable"),
    ("single_class", [1, 1], False, "a head with only one distinct class present must not be trainable"),
]


def test_tfidf_dataset_is_trainable_and_valid_indices():
    violations: list[str] = []
    for label, labels, want, invariant in _IS_TRAINABLE_CASES:
        with checked(violations, label):
            got = _tfidf({"queue": labels}).is_trainable("queue")
            if got is not want:
                violations.append(f"{label}: {invariant}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def TFIDFDataset.is_trainable failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tfidf_dataset_len():
    assert len(_tfidf({"queue": [0, 1, 2]})) == 3, "dataset length must equal the number of rows in labels"


def test_tfidf_dataset_class_counts_for():
    violations: list[str] = []

    with checked(violations, "counts_in_requested_order"):
        counts = _tfidf({"queue": [0, 1, 1, 2]}).class_counts_for("queue", [1, 2, 3])
        if counts.tolist() != [0, 2, 1]:
            violations.append(
                f"counts_in_requested_order: class_counts_for must count occurrences per requested "
                f"class, in requested order, got {counts.tolist()!r}"
            )

    with checked(violations, "entirely_absent_classes_yield_empty"):
        empty_counts = _tfidf({"queue": [0, ABSENT_LABEL, ABSENT_LABEL]}).class_counts_for("queue", [1, 2])
        if empty_counts.shape != (0,):
            violations.append(
                f"entirely_absent_classes_yield_empty: requesting classes that are entirely absent "
                f"must yield an empty counts array, not zeros, got {empty_counts!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def TFIDFDataset.class_counts_for failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tfidf_dataset_filter():
    violations: list[str] = []
    ds = _tfidf({"queue": [0, 1, 2]}, texts=["a", "b", "c"], lang_ids=[0, 1, 0])

    with checked(violations, "keeps_true_positions_aligned"):
        filtered = ds.filter(np.array([True, False, True]))
        if filtered.texts != ["a", "c"]:
            violations.append(
                f"keeps_true_positions_aligned: filter() must keep only the texts at True mask "
                f"positions, got {filtered.texts!r}"
            )
        if filtered.labels["queue"].tolist() != [0, 2]:
            violations.append(
                f"keeps_true_positions_aligned: labels must stay aligned with the kept texts, "
                f"got {filtered.labels['queue'].tolist()!r}"
            )
        if filtered.lang_ids.tolist() != [0, 0]:
            violations.append(
                f"keeps_true_positions_aligned: lang_ids must stay aligned with the kept texts, "
                f"got {filtered.lang_ids.tolist()!r}"
            )

    with checked(violations, "all_false_mask_yields_empty"):
        zero_filtered = ds.filter(np.array([False, False, False]))
        if zero_filtered.texts != []:
            violations.append(
                f"all_false_mask_yields_empty: an all-False mask must filter down to zero texts, "
                f"got {zero_filtered.texts!r}"
            )
        if len(zero_filtered) != 0:
            violations.append(
                f"all_false_mask_yields_empty: an all-False mask must give a zero-length dataset, "
                f"got len {len(zero_filtered)}"
            )

    if violations:
        raise AssertionError(
            f"Validation def TFIDFDataset.filter failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_tfidf_dataset_filter_language():
    ds = _tfidf({"queue": [0, 1, 2]}, texts=["a", "b", "c"], lang_ids=[0, 1, 0])
    filtered = ds.filter_language(0)
    assert filtered.texts == ["a", "c"], "filter_language must keep only rows matching the requested language id"


def test_tfidf_dataset_load_happy_path(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr("src.schema.data_models_tfidf.CLEANED_DATA", tmp_path)
    corpus_dir = tmp_path / "multi_lang"
    corpus_dir.mkdir(parents=True)
    df = pl.DataFrame(
        {
            "truncated": ["a", "b"],
            "label_encoded": [0, 1],
            "priority_encoded": [1, 0],
            "type_encoded": [0, 0],
            "language_encoded": [0, 1],
        }
    )
    df.write_parquet(corpus_dir / "train.parquet")

    ds = TFIDFDataset.load("multi_lang", inp_key="truncated", split="train")
    with checked(violations, "load_restore_text_column_verbatim"):
        if not (ds.texts == ["a", "b"]):
            violations.append("load_restore_text_column_verbatim: load() must restore the text column verbatim")
    with checked(violations, "load_map_label_encoded_queue_head"):
        if not (ds.labels["queue"].tolist() == [0, 1]):
            violations.append("load_map_label_encoded_queue_head: load() must map label_encoded to the 'queue' head")
    with checked(violations, "load_restore_language_encoded_as_lang"):
        if not (ds.lang_ids.tolist() == [0, 1]):
            violations.append("load_restore_language_encoded_as_lang: load() must restore language_encoded as lang_ids")

    if violations:
        raise AssertionError(
            f"Validation def tfidf_dataset_load_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tfidf_dataset_load_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("src.schema.data_models_tfidf.CLEANED_DATA", tmp_path)
    with pytest.raises(FileNotFoundError, match="Cleaned parquet not found"):
        TFIDFDataset.load("multi_lang", split="train")


def test_tfidf_dataset_load_missing_head_column_falls_back_to_absent(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr("src.schema.data_models_tfidf.CLEANED_DATA", tmp_path)
    corpus_dir = tmp_path / "linux_bugs"
    corpus_dir.mkdir(parents=True)
    # No label columns present at all -- every head should fall back to ABSENT_LABEL.
    df = pl.DataFrame({"truncated": ["a", "b", "c"]})
    df.write_parquet(corpus_dir / "train.parquet")

    ds = TFIDFDataset.load("linux_bugs", inp_key="truncated", split="train")
    with checked(violations, "corpus_with_no_l1_label_column_fall_back"):
        if not (ds.labels["l1"].tolist() == [ABSENT_LABEL] * 3):
            violations.append("corpus_with_no_l1_label_column_fall_back: a corpus with no l1 label column must fall back to ABSENT_LABEL for every row")
    with checked(violations, "corpus_with_no_l2_label_column_fall_back"):
        if not (ds.labels["l2"].tolist() == [ABSENT_LABEL] * 3):
            violations.append("corpus_with_no_l2_label_column_fall_back: a corpus with no l2 label column must fall back to ABSENT_LABEL for every row")

    if violations:
        raise AssertionError(
            f"Validation def tfidf_dataset_load_missing_head_column_falls_back_to_absent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── EnsembleEmbeddingDataset ─────────────────────────────────────────────────


def _eed(labels: dict, n=None, h=4) -> EnsembleEmbeddingDataset:
    n = n if n is not None else len(next(iter(labels.values())))
    return EnsembleEmbeddingDataset(
        embeddings={"l1": torch.zeros(n, h), "l2": torch.ones(n, h)},
        labels={k: torch.tensor(v, dtype=torch.long) for k, v in labels.items()},
    )


def test_ensemble_embedding_dataset_len_and_getitem():
    violations: list[str] = []
    ds = _eed({"l1": [0, 1], "l2": [2, 3]})
    with checked(violations, "dataset_length_equal_number_rows_labels"):
        if not (len(ds) == 2):
            violations.append("dataset_length_equal_number_rows_labels: dataset length must equal the number of rows in labels")
    item = ds[0]
    with checked(violations, "getitem_expose_emb_head_label_head_key"):
        if not (set(item.keys()) == {"emb_l1", "emb_l2", "label_l1", "label_l2"}):
            violations.append("getitem_expose_emb_head_label_head_key: __getitem__ must expose an emb_<head> and label_<head> key per head")
    with checked(violations, "label_l1_for_row_0_match_source_labels"):
        if not (item["label_l1"].item() == 0):
            violations.append("label_l1_for_row_0_match_source_labels: label_l1 for row 0 must match the source labels")
    with checked(violations, "label_l2_for_row_0_match_source_labels"):
        if not (item["label_l2"].item() == 2):
            violations.append("label_l2_for_row_0_match_source_labels: label_l2 for row 0 must match the source labels")
    with checked(violations, "emb_l1_for_row_0_match_source_embeddings"):
        if not (torch.equal(item["emb_l1"], torch.zeros(4))):
            violations.append("emb_l1_for_row_0_match_source_embeddings: emb_l1 for row 0 must match the source embeddings")
    with checked(violations, "emb_l2_for_row_0_match_source_embeddings"):
        if not (torch.equal(item["emb_l2"], torch.ones(4))):
            violations.append("emb_l2_for_row_0_match_source_embeddings: emb_l2 for row 0 must match the source embeddings")

    if violations:
        raise AssertionError(
            f"Validation def ensemble_embedding_dataset_len_and_getitem failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_embedding_dataset_is_trainable_and_valid_indices():
    violations: list[str] = []
    for label, labels, want, invariant in _IS_TRAINABLE_CASES:
        with checked(violations, label):
            got = _eed({"l1": labels}).is_trainable("l1")
            if got is not want:
                violations.append(f"{label}: {invariant}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def EnsembleEmbeddingDataset.is_trainable failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_embedding_dataset_class_counts_for():
    violations: list[str] = []

    with checked(violations, "counts_in_requested_order"):
        counts = _eed({"l1": [0, 1, 1, 2]}).class_counts_for("l1", [1, 2, 3])
        if counts.tolist() != [0, 2, 1]:
            violations.append(
                f"counts_in_requested_order: class_counts_for must count occurrences per requested "
                f"class, in requested order, got {counts.tolist()!r}"
            )

    with checked(violations, "entirely_absent_classes_yield_empty"):
        empty_counts = _eed({"l1": [0, ABSENT_LABEL, ABSENT_LABEL]}).class_counts_for("l1", [1, 2])
        if empty_counts.numel() != 0:
            violations.append(
                f"entirely_absent_classes_yield_empty: requesting classes that are entirely absent "
                f"must yield an empty counts tensor, not zeros, got {empty_counts!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def EnsembleEmbeddingDataset.class_counts_for failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


def test_ensemble_embedding_dataset_load_happy_path(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr("src.schema.data_models_transformers.ENSEMBLE_DATA", tmp_path)
    cache_dir = tmp_path / "linux_bugs" / "mbert"
    cache_dir.mkdir(parents=True)
    torch.save(
        {
            "embeddings": {"l1": torch.zeros(2, 4), "l2": torch.ones(2, 4)},
            "labels": {"l1": torch.tensor([0, 1]), "l2": torch.tensor([2, 3])},
        },
        cache_dir / "train.pt",
    )

    ds = EnsembleEmbeddingDataset.load("linux_bugs", "mbert", split="train")
    with checked(violations, "load_restore_dataset_with_as_many_rows"):
        if not (len(ds) == 2):
            violations.append("load_restore_dataset_with_as_many_rows: load() must restore a dataset with as many rows as were cached")
    with checked(violations, "load_restore_cached_labels_unchanged"):
        if not (ds.labels["l1"].tolist() == [0, 1]):
            violations.append("load_restore_cached_labels_unchanged: load() must restore the cached labels unchanged")
    with checked(violations, "load_restore_cached_embedding_shape"):
        if not (ds.embeddings["l1"].shape == (2, 4)):
            violations.append("load_restore_cached_embedding_shape: load() must restore the cached embedding shape")

    if violations:
        raise AssertionError(
            f"Validation def ensemble_embedding_dataset_load_happy_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_embedding_dataset_load_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("src.schema.data_models_transformers.ENSEMBLE_DATA", tmp_path)
    with pytest.raises(FileNotFoundError, match="build_embedding_cache"):
        EnsembleEmbeddingDataset.load("linux_bugs", "mbert", split="train")


def test_tfidf_dataset_load_malformed_parquet_raises_clear_error(tmp_path, monkeypatch):
    """A truncated/garbage file with a .parquet extension must fail with
    polars' own clear parse error, not an obscure downstream AttributeError/
    IndexError from treating garbage bytes as a DataFrame."""
    monkeypatch.setattr("src.schema.data_models_tfidf.CLEANED_DATA", tmp_path)
    corpus_dir = tmp_path / "multi_lang"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "train.parquet").write_bytes(b"not a real parquet file" * 50)

    with pytest.raises(pl.exceptions.ComputeError):
        TFIDFDataset.load("multi_lang", inp_key="truncated", split="train")


def test_tfidf_dataset_class_counts_for_negative_non_absent_label_raises():
    """Contract: only ABSENT_LABEL (-1) is treated as "missing" and excluded
    from bincounting (_bincount_excluding_absent). Any other negative label
    value is not a documented/supported input -- it flows straight into
    np.bincount, which raises ValueError for a negative minlength/negative
    values rather than silently producing wrong counts."""
    ds = _tfidf({"queue": [-5, -5, -5]})
    with pytest.raises(ValueError):
        ds.class_counts_for("queue", [0, 1, 2])


def test_tfidf_dataset_load_missing_language_encoded_defaults_to_zero(tmp_path, monkeypatch):
    monkeypatch.setattr("src.schema.data_models_tfidf.CLEANED_DATA", tmp_path)
    corpus_dir = tmp_path / "multi_lang"
    corpus_dir.mkdir(parents=True)
    df = pl.DataFrame({"truncated": ["a", "b"], "label_encoded": [0, 1]})
    df.write_parquet(corpus_dir / "train.parquet")

    ds = TFIDFDataset.load("multi_lang", inp_key="truncated", split="train")
    assert ds.lang_ids.tolist() == [0, 0], (
        "a corpus with no language_encoded column must default every row's lang_id to 0"
    )
