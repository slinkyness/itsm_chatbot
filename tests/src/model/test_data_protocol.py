"""
Tests for the data protocol of transformer trials (2026-10-14): the seed that draws a trial's
subsample and validation subset is separable from the weight seed (`TrainRuntime.data_seed`),
the validation share is configurable (`TrainRuntime.val_frac`), and the uh2/uh3 combiner never
reads the test split, validating instead on training rows no specialist was trained on.

Covered here, against src/model/transformer_worker.py:
  - `_split_indices` (shared by `_split_datasets` and the combiner's unseen-row replay):
    legacy reproduction, shared data seed, validation share, disjointness.
  - `_seen_by_specialists`: union of every specialist's training rows; None without provenance.
  - `_combiner_split`: blend / unseen_val / in_sample modes and their row sets.
  - `_padded_class_counts`: weight vector as long as the class count.
  - `run_ensemble_trial`: never loads `split="test"`, logs `train__combiner_val`.
And src/schema/cohort.py + hpo_report_prepare._regime_factors: a missing train__data_seed is the
`per_trial` level, a missing train__val_frac is the legacy 0.1.
"""

import numpy as np
import polars as pl
import pytest
import torch
from sklearn.model_selection import StratifiedShuffleSplit

from src.evaluation.hpo_report_prepare import _regime_factors
from src.model.transformer_worker import (
    COMBINER_VAL_BLEND,
    COMBINER_VAL_IN_SAMPLE,
    COMBINER_VAL_UNSEEN,
    _combiner_split,
    _padded_class_counts,
    _seen_by_specialists,
    _split_indices,
    _stratified_sample,
    run_ensemble_trial,
)
from src.schema.cohort import ADJUST, CohortPolicy
from src.schema.data_models_transformers import EnsembleEmbeddingDataset
from src.schema.training import TrainRuntime
from tests.conftest import checked
from tests.src.model.conftest import build_trial_request


class _FakeData:
    """The two things `_split_indices` reads from a ProcessedDataset."""

    def __init__(self, labels: np.ndarray):
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def valid_indices(self, head: str):
        idx = np.where(self.labels >= 0)[0]
        return idx, self.labels[idx]


def _data(n: int = 600, k: int = 4, seed: int = 0) -> _FakeData:
    labels = np.random.default_rng(seed).integers(0, k, size=n)
    labels[::37] = -1  # absent rows, excluded by valid_indices
    return _FakeData(labels)


def _legacy_split(data: _FakeData, sample_n: int, trial_seed: int):
    """The pre-2026-10-14 _split_datasets body, inlined: one seed for both draws, 10% val."""
    valid_idx, valid_labels = data.valid_indices("x")
    sample_idx, sample_labels = _stratified_sample(valid_idx, valid_labels, sample_n, trial_seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=trial_seed)
    rel_train, rel_val = next(sss.split(sample_idx, sample_labels))
    return sample_idx[rel_train], sample_idx[rel_val]


@pytest.mark.parametrize("trial_seed", [0, 7, 123456])
def test_legacy_split_is_reproduced_exactly(trial_seed):
    data = _data()
    old_train, old_val = _legacy_split(data, 300, trial_seed)
    new_train, new_val = _split_indices(data, "x", 300, trial_seed)
    assert np.array_equal(old_train, new_train) and np.array_equal(old_val, new_val), (
        "data_seed=None, val_frac=0.1 must reproduce every legacy trial's split bit for bit"
    )


def test_shared_data_seed_fixes_the_rows_whatever_the_trial_seed():
    violations: list[str] = []
    data = _data()
    a_train, a_val = _split_indices(data, "x", 300, trial_seed=1, data_seed=99)
    b_train, b_val = _split_indices(data, "x", 300, trial_seed=2, data_seed=99)
    with checked(violations, "two_trials_with_one_data_seed_train"):
        if not (np.array_equal(a_train, b_train) and np.array_equal(a_val, b_val)):
            violations.append("two_trials_with_one_data_seed_train: two trials with one data seed must train and validate on the same rows")
    c_train, _ = _split_indices(data, "x", 300, trial_seed=1, data_seed=100)
    with checked(violations, "different_data_seed_draw_different_rows"):
        if not (not np.array_equal(a_train, c_train)):
            violations.append("different_data_seed_draw_different_rows: a different data seed must draw different rows")

    if violations:
        raise AssertionError(
            f"Validation def shared_data_seed_fixes_the_rows_whatever_the_trial_seed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize("val_frac", [0.1, 0.2])
def test_validation_share_and_disjointness(val_frac):
    violations: list[str] = []
    data = _data()
    train, val = _split_indices(data, "x", 400, trial_seed=3, data_seed=5, val_frac=val_frac)
    with checked(violations, "training_validation_rows_disjoint"):
        if not (not set(train) & set(val)):
            violations.append("training_validation_rows_disjoint: training and validation rows must be disjoint")
    with checked(violations, "validation_val_frac_sampled_rows_2"):
        if not (len(val) == pytest.approx(val_frac * (len(train) + len(val)), abs=2)):
            violations.append(f"validation_val_frac_sampled_rows_2: validation must be val_frac of the sampled rows (+-2), got {len(val)} of {len(train) + len(val)}")
    with checked(violations, "absent_rows_never_drawn"):
        if not (all(data.labels[i] >= 0 for i in np.concatenate([train, val]))):
            violations.append("absent_rows_never_drawn: absent rows never drawn")

    if violations:
        raise AssertionError(
            f"Validation def validation_share_and_disjointness failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_seen_by_specialists_is_the_union_of_their_training_rows():
    violations: list[str] = []
    data = _data()
    prov = {
        "a": {"trial_seed": 1, "data_seed": None, "sample_n": 200, "val_frac": 0.1, "strat_col": "x"},
        "b": {"trial_seed": 2, "data_seed": None, "sample_n": 200, "val_frac": 0.2, "strat_col": "x"},
    }
    seen = _seen_by_specialists(data, prov)
    expected = np.zeros(len(data), dtype=bool)
    for p in prov.values():
        tr, _ = _split_indices(data, "x", p["sample_n"], p["trial_seed"], val_frac=p["val_frac"])
        expected[tr] = True
    with checked(violations, "seen_by_specialists_exactly_union_each"):
        if not (seen is not None and np.array_equal(seen.numpy(), expected)):
            violations.append("seen_by_specialists_exactly_union_each: seen-by-specialists must be exactly the union of each specialist's training rows")
    with checked(violations, "one_specialist_without_provenance_make"):
        if not (_seen_by_specialists(data, {**prov, "c": None}) is None):
            violations.append("one_specialist_without_provenance_make: one specialist without provenance must make the whole mask unknown")

    if violations:
        raise AssertionError(
            f"Validation def seen_by_specialists_is_the_union_of_their_training_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _cache(n: int, seen: np.ndarray | None, k: int = 4) -> EnsembleEmbeddingDataset:
    labels = torch.tensor([i % k for i in range(n)])
    return EnsembleEmbeddingDataset(
        embeddings={"queue": torch.randn(n, 3)},
        labels={"queue": labels, "language_encoded": torch.zeros(n, dtype=torch.long)},
        seen_by_specialist=None if seen is None else torch.from_numpy(seen),
    )


def test_combiner_split_modes():
    violations: list[str] = []
    n = 2000

    with checked(violations, "1000_unseen_rows_enough_blend"):
        seen = np.zeros(n, dtype=bool)
        seen[:1000] = True  # 1000 unseen rows: enough to blend
        train, val, mode = _combiner_split(_cache(n, seen), "queue", seed=0)
        if mode != COMBINER_VAL_BLEND:
            violations.append(f"1000_unseen_rows_enough_blend: 1000 unseen rows must be enough to blend, got mode {mode!r}")
        if seen[train].any() or seen[val].any():
            violations.append("blend: blending must use rows no specialist trained on only")
        if set(train) & set(val):
            violations.append("blend: the combiner's train and val rows must be disjoint")

    with checked(violations, "250_unseen_rows_used_for_validation_only"):
        seen_most = np.ones(n, dtype=bool)
        seen_most[:250] = False  # 250 unseen: too few to split, enough to validate on
        train, val, mode = _combiner_split(_cache(n, seen_most), "queue", seed=0)
        if mode != COMBINER_VAL_UNSEEN:
            violations.append(f"250_unseen_rows_used_for_validation_only: 250 unseen rows must be used for validation only, got {mode!r}")
        if not (set(val) == set(np.flatnonzero(~seen_most)) and seen_most[train].all()):
            violations.append(
                "unseen_validation: val must be exactly the unseen rows and train only the seen ones"
            )

    with checked(violations, "in_sample"):
        train, val, mode = _combiner_split(_cache(n, None), "queue", seed=0)
        if not (mode == COMBINER_VAL_IN_SAMPLE and not set(train) & set(val)):
            violations.append(
                f"in_sample: without seen-row info the split must be an in-sample disjoint split, got {mode!r}"
            )
        if len(train) + len(val) != n:
            violations.append(f"in_sample: every row must be used once, got {len(train)} + {len(val)} of {n}")

    if violations:
        raise AssertionError(
            f"Validation def _combiner_split failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_padded_class_counts_cover_every_class():
    ds = _cache(40, None, k=5)
    rows = np.array([i for i in range(40) if i % 5 != 4])  # class 4 missing from the subset
    counts = _padded_class_counts(ds, "queue", rows)
    assert counts.numel() == 5 and counts[4] == 0, (
        f"counts must cover every class, with 0 for one missing from the subset, got {counts.tolist()}"
    )


def test_run_ensemble_trial_never_reads_the_test_split(monkeypatch):
    violations: list[str] = []
    n = 400
    labels = {
        "type": torch.tensor([i % 4 for i in range(n)]),
        "priority": torch.tensor([i % 3 for i in range(n)]),
        "queue": torch.tensor([i % 10 for i in range(n)]),
        "language_encoded": torch.tensor([i % 2 for i in range(n)]),
    }
    seen = np.zeros(n, dtype=bool)
    seen[: n // 2] = True
    ds = EnsembleEmbeddingDataset(
        embeddings={h: torch.randn(n, 4) for h in ("type", "priority", "queue")},
        labels=labels,
        seen_by_specialist=torch.from_numpy(seen),
    )
    splits: list[str] = []

    def fake_load(corpus, family, split="train", root=None):
        splits.append(split)
        return ds

    monkeypatch.setattr("src.model.transformer_worker.EnsembleEmbeddingDataset.load", fake_load)
    monkeypatch.setattr("src.model.transformer_worker._MIN_COMBINER_ROWS", 20)
    request = build_trial_request(
        {"combiner_arch": "linear", "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 8},
        family="mbert",
        corpus="multi_lang",
        runtime=TrainRuntime(data_seed=11),
    )
    outcome = run_ensemble_trial(request)
    with checked(violations, "combiner_never_load_test_split_loaded"):
        if not ("test" not in splits):
            violations.append(f"combiner_never_load_test_split_loaded: the combiner must never load the test split, loaded {splits}")
    with checked(violations, "combiner_validate_on_blended_unseen"):
        if not (outcome.params.get("train__combiner_val") == COMBINER_VAL_BLEND):
            violations.append(f"combiner_validate_on_blended_unseen: the combiner must validate on blended unseen train rows, never the test split, got {outcome.params.get('train__combiner_val')!r}")

    if violations:
        raise AssertionError(
            f"Validation def run_ensemble_trial_never_reads_the_test_split failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_missing_protocol_params_read_as_their_legacy_meaning():
    violations: list[str] = []
    dm = pl.DataFrame(
        {
            "train__data_seed": [None, None, "7", "7"],
            "train__val_frac": [None, "0.2", "0.2", None],
        }
    )
    out, axes, _ = _regime_factors(dm, CohortPolicy(ADJUST))
    with checked(violations, "both_protocol_params_treated_as_regime"):
        if not (set(axes) == {"data_seed", "val_frac"}):
            violations.append(f"both_protocol_params_treated_as_regime: both protocol params must be treated as regime axes, got {sorted(axes)}")
    with checked(violations, "missing_data_seed_read_as_legacy_per"):
        if not (out["blk__data_seed"].to_list() == ["per_trial", "per_trial", "7", "7"]):
            violations.append(f"missing_data_seed_read_as_legacy_per: a missing data_seed must read as the legacy per-trial draw, got {out['blk__data_seed'].to_list()}")
    with checked(violations, "missing_val_frac_read_as_legacy_0_1"):
        if not (out["blk__val_frac"].to_list() == ["0.1", "0.2", "0.2", "0.1"]):
            violations.append(f"missing_val_frac_read_as_legacy_0_1: a missing val_frac must read as the legacy 0.1, got {out['blk__val_frac'].to_list()}")

    if violations:
        raise AssertionError(
            f"Validation def missing_protocol_params_read_as_their_legacy_meaning failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
