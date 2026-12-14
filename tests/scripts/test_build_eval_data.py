"""
tests/scripts/test_build_eval_data.py
──────────────────────────────────────
scripts/build_eval_data.py. scenarios: _stratified_indices as pure-function unit tests (no
parquet/corpus dependency), and build_scenarios on a small in-memory split for the bug-report
corpus. raw-test: the sequence lengths its token caches are built for, the searched tiers by
default and a pinned-only length (ByT5 at 1,024 bytes) on request.
"""

import re
import sys
import types

from scripts.build_eval_data import _stratified_indices, seq_len_tiers
from src.config.model import ACCEPTED_SEQUENCE_LENGTHS, PINNED_ONLY_SEQUENCE_LENGTHS, SEQUENCE_LENGTHS
from tests.conftest import checked


def test_deterministic_for_same_seed():
    keys = [("en", "q1")] * 5 + [("de", "q1")] * 5 + [("es", "q2")] * 5
    first = _stratified_indices(keys, n=8, seed=0)
    second = _stratified_indices(keys, n=8, seed=0)
    assert first == second, "same input + seed must produce the identical sample"


def test_different_seed_can_change_the_sample():
    keys = [("en", "q1")] * 20 + [("de", "q1")] * 20
    a = _stratified_indices(keys, n=10, seed=0)
    b = _stratified_indices(keys, n=10, seed=1)
    assert a != b, "a different seed should (almost always) change which indices are picked"


def test_small_n_still_covers_every_group_when_possible():
    # 5 groups, n=5 -- round-robin must pick exactly one from each group,
    # not exhaust one group before touching the others.
    keys = [("en", "q1")] * 10 + [("de", "q1")] * 10 + [("es", "q1")] * 10 + [("fr", "q1")] * 10 + [
        ("pt", "q1")
    ] * 10
    selected = _stratified_indices(keys, n=5, seed=0)
    picked_groups = {keys[i] for i in selected}
    assert len(picked_groups) == 5, f"expected one pick per group, got groups {picked_groups}"


def test_returns_fewer_than_n_when_pool_is_smaller():
    keys = [("en", "q1")] * 3
    selected = _stratified_indices(keys, n=10, seed=0)
    assert len(selected) == 3, "must not fabricate indices beyond the available pool"


def test_no_duplicate_indices():
    keys = [("en", "q1")] * 4 + [("de", "q1")] * 4
    selected = _stratified_indices(keys, n=8, seed=0)
    assert len(selected) == len(set(selected)), "every original index must be selected at most once"


# ── build_scenarios on the bug-report corpus, over a small in-memory split ──

_PRODUCTS = {0: "ACPI", 1: "Drivers"}
_COMPONENTS = {0: "EC", 1: "USB"}
_PRIORITIES = {0: "P1", 1: "P3"}


def _bug_split(monkeypatch):
    """Six English rows: products 0,0,0,0,1,1 with components 0,0,0,1,0,0, so three pairs, one
    of them rare (a three-row sample shows stratification by pair, not by product), and the
    vocabularies they decode with."""
    import numpy as np

    import scripts.build_eval_data as builder
    from src.config.etl import GLOBAL_LANG_VOCAB
    from src.config.model import CORPUS_HEAD_MAP

    en_id = next(k for k, v in GLOBAL_LANG_VOCAB.items() if v == "en")
    l1 = np.array([0, 0, 0, 0, 1, 1])
    dataset = types.SimpleNamespace(
        texts=[f"bug report {i}." for i in range(len(l1))],
        labels={"priority": l1 % 2, "l1": l1, "l2": np.array([0, 0, 0, 1, 0, 0]), "flattened": l1 + 10},
        lang_ids=np.full(len(l1), en_id),
    )
    vocabs = {
        CORPUS_HEAD_MAP["priority"]: _PRIORITIES,
        CORPUS_HEAD_MAP["l1"]: _PRODUCTS,
        CORPUS_HEAD_MAP["l2"]: _COMPONENTS,
    }
    loaded = []
    monkeypatch.setattr(builder, "TFIDFDataset", types.SimpleNamespace(load=lambda **kw: loaded.append(kw) or dataset))
    monkeypatch.setattr(builder, "load_all_vocabs", lambda path: vocabs)
    return builder, dataset, loaded


def test_bug_report_scenarios_carry_their_targets_and_stratify_by_pair(monkeypatch):
    violations: list[str] = []
    from src.schema.agent_eval import kpi_group_label, kpi_heads

    builder, dataset, loaded = _bug_split(monkeypatch)
    scenarios = builder.build_scenarios(corpus="linux_bugs", n=3, seed=0)
    with checked(violations, "test_split"):
        if [kw.get("split") for kw in loaded] != ["test"]:
            violations.append(f"test_split: the KPI scenarios must come from the test split, got {loaded}")
    with checked(violations, "gold_targets"):
        bad = [s.scenario_id for s in scenarios if tuple(s.gold) != kpi_heads("linux_bugs")]
        if bad:
            violations.append(f"gold_targets: gold must hold {kpi_heads('linux_bugs')} only, wrong in {bad}")
    with checked(violations, "decoded"):
        for s in scenarios:
            row = int(s.scenario_id.rsplit("-", 1)[1])
            want = {"priority": _PRIORITIES[int(dataset.labels["priority"][row])],
                    "l1": _PRODUCTS[int(dataset.labels["l1"][row])],
                    "l2": _COMPONENTS[int(dataset.labels["l2"][row])]}
            if s.gold != want or s.text != dataset.texts[row]:
                violations.append(f"decoded: {s.scenario_id} must carry row {row}'s labels and text, got {s.gold}")
    with checked(violations, "ids"):
        bad = [s.scenario_id for s in scenarios if not re.fullmatch(r"linux_bugs-\d+", s.scenario_id)]
        if bad:
            violations.append(f"ids: test-split ids read linux_bugs-<row>, got {bad}")
    with checked(violations, "stratified_by_pair"):
        pairs = {kpi_group_label("linux_bugs", s.gold) for s in scenarios}
        every = {kpi_group_label("linux_bugs", {"l1": _PRODUCTS[int(a)], "l2": _COMPONENTS[int(b)]})
                 for a, b in zip(dataset.labels["l1"], dataset.labels["l2"])}
        if pairs != every:
            violations.append(f"stratified_by_pair: three rows must cover the three pairs {every}, got {pairs}")

    if violations:
        raise AssertionError(
            f"Validation def bug_report_scenarios_carry_their_targets_and_stratify_by_pair failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_bug_report_es_split_uses_the_corpus_stratification_column(monkeypatch):
    violations: list[str] = []
    from src.config.etl import CORPUS_SPECS

    builder, _, loaded = _bug_split(monkeypatch)
    seen = []

    def _split_indices(dataset, strat_col, sample_n, trial_seed, data_seed, val_frac):
        seen.append(strat_col)
        return [0, 1, 2, 3], [5, 4]

    # The training code's split imports torch; the fake stands in for the module.
    monkeypatch.setitem(sys.modules, "src.model.transformer_worker", types.SimpleNamespace(_split_indices=_split_indices))
    scenarios = builder.build_scenarios(corpus="linux_bugs", n=10, seed=0, split="es", es_trial=(1, None, 100, 0.1))
    with checked(violations, "train_split"):
        if [kw.get("split") for kw in loaded] != ["train"]:
            violations.append(f"train_split: the es rows are training rows, got {loaded}")
    with checked(violations, "strat_col"):
        if seen != [CORPUS_SPECS["linux_bugs"].strat_col]:
            violations.append(f"strat_col: the split must stratify on the corpus's strat_col, got {seen}")
    with checked(violations, "es_rows_and_ids"):
        ids = sorted(s.scenario_id for s in scenarios)
        if ids != ["linux_bugs-es-4", "linux_bugs-es-5"]:
            violations.append(f"es_rows_and_ids: only the held-out rows, as linux_bugs-es-<row>, got {ids}")

    if violations:
        raise AssertionError(
            f"Validation def bug_report_es_split_uses_the_corpus_stratification_column failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_seq_len_tiers():
    violations: list[str] = []

    with checked(violations, "default_is_searched_tiers"):
        for family, lengths in SEQUENCE_LENGTHS.items():
            if seq_len_tiers(family, None) != list(lengths):
                violations.append(
                    f"default_is_searched_tiers: {family} must default to {lengths}, "
                    f"got {seq_len_tiers(family, None)}"
                )

    with checked(violations, "pinned_only_length_accepted"):
        for family, lengths in PINNED_ONLY_SEQUENCE_LENGTHS.items():
            if seq_len_tiers(family, list(lengths)) != list(lengths):
                violations.append(
                    f"pinned_only_length_accepted: {family} must cache {lengths} on request"
                )

    with checked(violations, "unaccepted_length_refused"):
        family = next(iter(SEQUENCE_LENGTHS))
        bad = max(ACCEPTED_SEQUENCE_LENGTHS[family]) + 1
        try:
            seq_len_tiers(family, [bad])
        except ValueError:
            pass
        else:
            violations.append(f"unaccepted_length_refused: {family} at {bad} must be refused")

    if violations:
        raise AssertionError(
            f"Validation def seq_len_tiers failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
