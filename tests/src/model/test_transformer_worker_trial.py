"""
Tests for src/model/transformer_worker.py::run_trial and its helpers
(_update_pool/_pool_admits, _stratified_sample, _cpu_snapshot/_restore_snapshot).

Rather than mocking PyTorch itself, tiny real tensors and a minimal fake
nn.Module (see tests/src/model/conftest.py) are used so train_epoch/evaluate/loss
functions run for real on toy data -- this is both simpler and higher-signal
than mocking torch internals. Only the expensive/external calls are mocked:
ensure_local_model, AutoConfig.from_pretrained, SubwordEncoder/ByT5Classifier/
HierarchicalHead constructors, and ProcessedDataset.load (returns an
in-memory tiny dataset built directly, not loaded from disk).

Fail-complete convention: every group of test functions that exercised
different scenarios of the SAME production callable is merged into one test
function collecting every failure into `violations` (see tests/README_TESTS.md
and tests/src/etl/test_transform_cleaning.py for the reference shape). A
callable covered by only one scenario in this file stays a plain `assert`.

Known limitations
------------------
run_trial/run_specialist_trial/run_ensemble_trial were rewritten to take a
single ``TrialRequest`` (see src/schema/trial_request.py) instead of 8-10
individual positional/keyword args, and to return a ``TrialOutcome`` dataclass
instead of a bare ``(metrics, loss_curve)`` tuple -- every call site below was
rewritten to build a TrialRequest via tests/src/model/conftest.py's
``build_trial_request``/``build_trial_context`` and to read
``outcome.metrics``/``outcome.loss_curve`` off the result. This is a pure
call-site fix; no test's actual scenario or assertion changed.

The old module-global TrainRuntime (`set_train_runtime`) is also gone --
early_stop/lr_sched/oom_rollback are now passed explicitly as a `TrainRuntime`
instance via `build_trial_context(runtime=TrainRuntime(...))`, and the LR
schedule's peak is a plain `TrialContext.lr_sched_peak` field (not re-resolved
per trial from a global).

`_checkpoint_if_competitive`/`MultiHeadPoolEntry` no longer exist -- both
sh-stage's joint-encoder pool and uh1/uh3's per-head/combiner pools now share
one function, `_update_pool` (+ `PoolEntry`, `_pool_admits`), called directly
by run_trial/run_specialist_trial/run_ensemble_trial with their own
filename_prefix/tag_axes. The pool-mechanics tests below were retargeted at
`_update_pool` using run_trial's own call shape
(filename_prefix="best", tag_axes=("learning_rate", "unfrozen_layers")); the
per-head aggregate key is genuinely "global" now (MetricKey's own head name),
not the old "mean" sentinel -- `_sh_per_head_val` (which derives per_head_val
from a trial's raw metrics dict) is covered directly for that mapping.
"""

import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.config.etl import CORPUS_SPECS
from src.model.model_helpers import hierarchical_head_loss
from src.model.transformer_worker import (
    PoolEntry,
    _build_family_config,
    _cpu_snapshot,
    _restore_snapshot,
    _sh_per_head_val,
    _stratified_sample,
    _update_pool,
    run_trial,
)
from src.schema.mlflow_naming import ORACLE_PARENT_METRIC_PREFIX, MetricKey, OracleParentMetricKey
from src.schema.training import TrainRuntime
from src.tracking.mlflow_logging import _validate_trial_metrics
from tests.conftest import checked
from tests.src.model.conftest import (
    HIER_TRAIN_N,
    base_hp,
    build_trial_request,
    byt5_hp,
    small_processed_dataset,
)

_TAG_AXES = ("learning_rate", "unfrozen_layers")


def _hp_for_tag(learning_rate=1e-5, unfrozen_layers=2):
    return {"learning_rate": learning_rate, "unfrozen_layers": unfrozen_layers}


# ── _sh_per_head_val ─────────────────────────────────────────────────────────


def test_sh_per_head_val():
    violations: list[str] = []

    with checked(violations, "extracts_every_global_head"):
        result = _sh_per_head_val(
            {"f1__global__all__m": 0.7, "f1__type__all__m": 0.5, "f1__priority__all__m": 0.9}
        )
        if result != {"global": 0.7, "type": 0.5, "priority": 0.9}:
            violations.append(
                f"extracts_every_global_head: expected the canonical head names verbatim "
                f"(including 'global' for the aggregate), got {result!r}"
            )

    with checked(violations, "skips_per_language_keys"):
        result = _sh_per_head_val({"f1_langde_priority": 0.99})
        if result != {}:
            violations.append(
                f"skips_per_language_keys: a non-canonical (pre-__ format) metric key must "
                f"never be treated as a checkpointable head, got {result!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _sh_per_head_val failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _update_pool / _pool_admits (run_trial's own call shape) ────────────────


def test_update_pool(tmp_path):
    """Each case gets its own subdirectory -- these cases share one merged
    function but must not see each other's checkpoint files via tmp_path.glob."""
    violations: list[str] = []

    with checked(violations, "saves_one_file_for_a_multi_head_qualifier"):
        case_dir = tmp_path / "saves_one_file"
        case_dir.mkdir()
        model = torch.nn.Linear(2, 2)
        pool: list[PoolEntry] = []
        per_head_val = {"global": 0.7, "type": 0.5, "priority": 0.9}
        entry = _update_pool(
            model.state_dict, per_head_val, _hp_for_tag(), {}, pool, case_dir, "best", _TAG_AXES
        )
        if len(pool) != 1:
            violations.append(
                f"saves_one_file_for_a_multi_head_qualifier: an empty pool must admit the first trial "
                f"regardless of its scores, got pool size {len(pool)}"
            )
        if entry is None or pool[0] is not entry:
            violations.append(
                "saves_one_file_for_a_multi_head_qualifier: _update_pool must return the entry it just added"
            )
        elif pool[0].per_head_val != per_head_val:
            violations.append(
                f"saves_one_file_for_a_multi_head_qualifier: the pool entry must carry every head's score, "
                f"not just the one that admitted it, got {pool[0].per_head_val!r}"
            )
        saved = list(case_dir.glob("best__*.pt"))
        if len(saved) != 1:
            violations.append(
                f"saves_one_file_for_a_multi_head_qualifier: one trial must produce exactly one saved file, "
                f"not one per head, got {len(saved)} files"
            )
        elif saved[0] != pool[0].path:
            violations.append(
                "saves_one_file_for_a_multi_head_qualifier: the saved file must match the pool entry's own path"
            )

    with checked(violations, "skips_lang_keys_via_sh_per_head_val"):
        # A per-language metric key never reaches _update_pool as a head in the first
        # place -- _sh_per_head_val (run_trial's own per_head_val builder) drops it,
        # so an empty per_head_val means nothing is ever admitted.
        case_dir = tmp_path / "skips_lang_keys"
        case_dir.mkdir()
        model = torch.nn.Linear(2, 2)
        pool = []
        per_head_val = _sh_per_head_val({"f1_langde_priority": 0.99})
        entry = _update_pool(
            model.state_dict, per_head_val, _hp_for_tag(), {}, pool, case_dir, "best", _TAG_AXES
        )
        if entry is not None:
            violations.append("skips_lang_keys_via_sh_per_head_val: an empty per_head_val must admit nothing")
        if pool != []:
            violations.append(
                "skips_lang_keys_via_sh_per_head_val: a per-language metric key must never be treated as a "
                "checkpointable head"
            )
        if list(case_dir.glob("*.pt")) != []:
            violations.append(
                "skips_lang_keys_via_sh_per_head_val: a per-language metric key must not produce a saved checkpoint"
            )

    with checked(violations, "not_saved_when_uncompetitive_on_every_head"):
        # A trial that doesn't crack the top-_POOL_SIZE for ANY head must be skipped
        # entirely -- not saved and not added to the pool.
        case_dir = tmp_path / "not_saved"
        case_dir.mkdir()
        model = torch.nn.Linear(2, 2)
        pool = [
            PoolEntry(
                path=case_dir / f"existing_{i}.pt",
                per_head_val={"global": 0.9},
                hp={},
                metrics={},
                timestamp="x",
            )
            for i in range(3)  # _POOL_SIZE
        ]
        entry = _update_pool(
            model.state_dict, {"global": 0.5}, _hp_for_tag(), {}, pool, case_dir, "best", _TAG_AXES
        )
        if entry is not None:
            violations.append(
                "not_saved_when_uncompetitive_on_every_head: a trial that beats no head's pool worst by the "
                "eviction margin must not be added"
            )
        if len(pool) != 3:
            violations.append(
                f"not_saved_when_uncompetitive_on_every_head: the pool must stay at its existing size, got {len(pool)}"
            )
        if list(case_dir.glob("best__*.pt")) != []:
            violations.append(
                "not_saved_when_uncompetitive_on_every_head: a non-competitive trial must not write a new "
                "checkpoint file"
            )

    with checked(violations, "retains_head_specific_winner_past_mean_winner"):
        # The exact scenario this mechanism exists for: a trial that only wins on one
        # hard head (not the global aggregate) must survive a later trial that wins on
        # the aggregate but loses on that head -- both stay in the pool, as two
        # distinct files.
        case_dir = tmp_path / "retains_head_specific"
        case_dir.mkdir()
        pool = []
        # Trial A: the best "queue" trial, mediocre global aggregate.
        _update_pool(
            torch.nn.Linear(2, 2).state_dict,
            {"global": 0.60, "queue": 0.90},
            _hp_for_tag(1e-5, 2),
            {},
            pool,
            case_dir,
            "best",
            _TAG_AXES,
        )
        # Trial B: the best global aggregate, mediocre "queue".
        _update_pool(
            torch.nn.Linear(2, 2).state_dict,
            {"global": 0.85, "queue": 0.50},
            _hp_for_tag(2e-5, 4),
            {},
            pool,
            case_dir,
            "best",
            _TAG_AXES,
        )
        if len(pool) != 2:
            violations.append(
                f"retains_head_specific_winner_past_mean_winner: trial A (queue's own best) must survive trial "
                f"B's aggregate win -- it is still competitive on 'queue', just not on 'global', got pool size {len(pool)}"
            )
        paths = {e.path for e in pool}
        if len(paths) != 2:
            violations.append(
                f"retains_head_specific_winner_past_mean_winner: two distinct trials must produce two distinct "
                f"files, got {len(paths)} distinct path(s)"
            )

    if violations:
        raise AssertionError(
            f"Validation def _update_pool failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _stratified_sample ────────────────────────────────────────────────────────


def test_stratified_sample():
    violations: list[str] = []

    with checked(violations, "no_op_when_sample_n_covers_all"):
        idx = np.arange(10)
        labels = np.array([0, 1] * 5)
        out_idx, out_labels = _stratified_sample(idx, labels, sample_n=20, seed=0)
        if not np.array_equal(out_idx, idx):
            violations.append(
                f"no_op_when_sample_n_covers_all: sample_n >= len(idx) must return every index unchanged, "
                f"not subsample, got {out_idx!r}"
            )
        if not np.array_equal(out_labels, labels):
            violations.append(
                f"no_op_when_sample_n_covers_all: sample_n >= len(idx) must return every label unchanged, "
                f"not subsample, got {out_labels!r}"
            )

    with checked(violations, "returns_exact_subset_size"):
        idx = np.arange(20)
        labels = np.array([0, 1] * 10)
        out_idx, out_labels = _stratified_sample(idx, labels, sample_n=8, seed=0)
        if len(out_idx) != 8:
            violations.append(
                f"returns_exact_subset_size: stratified sampling must return exactly sample_n indices, got {len(out_idx)}"
            )
        if len(out_labels) != 8:
            violations.append(
                f"returns_exact_subset_size: stratified sampling must return exactly sample_n labels, matching "
                f"the index subset, got {len(out_labels)}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _stratified_sample failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _cpu_snapshot / _restore_snapshot ─────────────────────────────────────────


def test_cpu_snapshot_restore_roundtrip():
    violations: list[str] = []
    model = torch.nn.Linear(2, 2)
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.1)

    x = torch.randn(4, 2)
    y = torch.randn(4, 2)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimiser.step()
    optimiser.zero_grad()

    snap = _cpu_snapshot(model, optimiser)
    original_weight = model.weight.detach().clone()

    with torch.no_grad():
        model.weight.add_(1.0)
    with checked(violations, "sanity_mutating_weight_place_actually"):
        if not (not torch.equal(model.weight, original_weight)):
            violations.append("sanity_mutating_weight_place_actually: sanity: mutating the weight in-place must actually change it before restoring")

    _restore_snapshot(model, optimiser, torch.device("cpu"), snap)
    with checked(violations, "restore_snapshot_roll_model_weight_back"):
        if not (torch.equal(model.weight, original_weight)):
            violations.append("restore_snapshot_roll_model_weight_back: _restore_snapshot must roll the model weight back to its pre-mutation state")

    if violations:
        raise AssertionError(
            f"Validation def cpu_snapshot_restore_roundtrip failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _build_family_config ──────────────────────────────────────────────────────


def test_build_family_config_none_child_weight_on_hierarchical_corpus():
    """sh2 pins child_weight=None for EVERY corpus (SH2_HARDCODED_OVERRIDES) and
    uh1 inherits that config wholesale, so a hierarchical corpus can see a
    present-but-None child_weight. dict.get's default doesn't fire for a present
    key, so float(None) used to raise TypeError on every linux_bugs trial."""
    violations: list[str] = []
    request = build_trial_request(base_hp(child_weight=None), corpus="linux_bugs")
    cfg, _ = _build_family_config(request)
    with checked(violations, "sanity_linux_bugs_hierarchical_corpus"):
        if not (cfg.levels):
            violations.append("sanity_linux_bugs_hierarchical_corpus: sanity: linux_bugs must be the hierarchical corpus for this test to bite")
    with checked(violations, "none_child_weight_stay_none_rather_than"):
        if not (cfg.child_weight is None):
            violations.append("none_child_weight_stay_none_rather_than: a None child_weight must stay None rather than being coerced — resolved_weights owns the default")
    with checked(violations, "resolved_weights_default_none_child"):
        if not (cfg.resolved_weights[1] == [1.0] * (len(cfg.levels) - 1)):
            violations.append("resolved_weights_default_none_child: resolved_weights must default a None child_weight to one unweighted entry per hierarchy edge")

    if violations:
        raise AssertionError(
            f"Validation def build_family_config_none_child_weight_on_hierarchical_corpus failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_family_config_child_weight_reaches_the_loss_weights():
    """6173fb9 dropped the block that copied sh3's swept child_weight into the config, so every
    hierarchical sh3 trial trained with an effective weight of 1.0 whatever it sampled (logged
    model__cascade_weight 0.25-2.0 was fiction). Two requests that differ only in child_weight
    must resolve to different loss weights."""
    violations: list[str] = []

    with checked(violations, "hierarchical_weight_reaches_resolved_weights"):
        n_edges = None
        resolved = {}
        for w in (0.25, 2.0):
            cfg, _ = _build_family_config(build_trial_request(base_hp(child_weight=w), corpus="linux_bugs"))
            n_edges = len(cfg.levels) - 1
            resolved[w] = cfg.resolved_weights[1]
        if not n_edges:
            violations.append("hierarchical_weight_reaches_resolved_weights: linux_bugs must have >= 1 cascade edge")
        for w, got in resolved.items():
            if got != [w] * n_edges:
                violations.append(
                    f"hierarchical_weight_reaches_resolved_weights: child_weight={w} must resolve to "
                    f"{[w] * n_edges!r} (one entry per non-root level), got {got!r}"
                )

    with checked(violations, "flat_corpus_ignores_a_float_weight"):
        cfg, _ = _build_family_config(build_trial_request(base_hp(child_weight=2.0), corpus="multi_lang"))
        if cfg.levels:
            violations.append("flat_corpus_ignores_a_float_weight: sanity: multi_lang must be the flat corpus")
        if cfg.child_weight is not None or cfg.resolved_weights != ([], []):
            violations.append(
                f"flat_corpus_ignores_a_float_weight: a flat corpus has no cascade edge, so a float child_weight "
                f"must leave child_weight None and resolve to ([], []), got {cfg.child_weight!r} / {cfg.resolved_weights!r}"
            )

    with checked(violations, "child_weight_scales_the_child_level_loss"):
        torch.manual_seed(0)
        logits = {"l1": torch.randn(6, 3), "l2": torch.randn(6, 5)}
        labels = {"l1": torch.randint(0, 3, (6,)), "l2": torch.randint(0, 5, (6,))}
        levels = ["l1", "l2"]
        base = hierarchical_head_loss(logits, labels, levels, None, [1.0])
        scaled = hierarchical_head_loss(logits, labels, levels, None, [2.0])
        if not torch.isclose(scaled["l2"], 2.0 * base["l2"]):
            violations.append(
                f"child_weight_scales_the_child_level_loss: weight 2.0 must double the child-level loss "
                f"({base['l2'].item():.4f} -> {scaled['l2'].item():.4f})"
            )
        if not torch.isclose(scaled["l1"], base["l1"]):
            violations.append("child_weight_scales_the_child_level_loss: the root level must not be scaled")

    if violations:
        raise AssertionError(
            f"Validation def _build_family_config(child_weight) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_family_config_val_bs_cap():
    """_run_family_trial validates at min(2 * batch_size, val_bs_cap). This cap is the only static
    batch-size limit left: the VRAM-scaled cap on training batches was removed on 2026-09-13, and
    training batches now shrink only through OOM halving. ByT5 costs more per token, so it
    validates at 32 and every subword family at 64."""
    violations: list[str] = []

    with checked(violations, "subword_cap_64"):
        _, val_bs_cap = _build_family_config(build_trial_request(base_hp()))
        if val_bs_cap != 64:
            violations.append(f"subword_cap_64: subword families must cap the val batch size at 64, got {val_bs_cap}")

    with checked(violations, "byt5_cap_32"):
        _, val_bs_cap = _build_family_config(build_trial_request(byt5_hp(), family="byt5"))
        if val_bs_cap != 32:
            violations.append(f"byt5_cap_32: byt5 must cap the val batch size at 32 (heavier per-token cost), got {val_bs_cap}")

    if violations:
        raise AssertionError(
            f"Validation def _build_family_config's val_bs_cap failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── run_trial: the teacher-forcing variant (TrainRuntime.teacher_forcing) ────


def test_run_trial_teacher_forcing_scores_own_and_true_parent(patch_subword_encoder):
    """A teacher-forcing trial keeps the standard keys (own parent prediction) and adds the
    same performance keys under oracle_parent__ (true parent fed in), all accepted by the
    MLflow validator; a plain trial adds none; and a trial with no hard parent signal to
    feed (soft cascade, flat corpus) fails before any data is loaded."""
    violations: list[str] = []
    hier_corpus = next(c for c, spec in CORPUS_SPECS.items() if spec.cascade)
    flat_corpus = next(c for c, spec in CORPUS_SPECS.items() if not spec.cascade)
    hard = base_hp(cascade_mode="hard", fusion_point="pre")

    with checked(violations, "oracle_keys_beside_standard"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            hard, corpus=hier_corpus, sample_n=HIER_TRAIN_N, runtime=TrainRuntime(teacher_forcing=True)
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        standard = {k for k in outcome.metrics if MetricKey.parse(k) is not None}
        oracle = {k for k in outcome.metrics if OracleParentMetricKey.parse(k) is not None}
        expected = {str(OracleParentMetricKey(MetricKey.parse(k))) for k in standard}
        if not standard or oracle != expected:
            violations.append(
                f"oracle_keys_beside_standard: every standard performance key needs its oracle twin and "
                f"nothing else, missing {sorted(expected - oracle)}, extra {sorted(oracle - expected)}"
            )
        if any(k.startswith(ORACLE_PARENT_METRIC_PREFIX) for k in outcome.distribution):
            violations.append("oracle_keys_beside_standard: no oracle key may land among the dist__ keys")
        _validate_trial_metrics(outcome.metrics)

    with checked(violations, "plain_trial_has_no_oracle_keys"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(hard, corpus=hier_corpus, sample_n=HIER_TRAIN_N)
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        if any(OracleParentMetricKey.parse(k) for k in outcome.metrics):
            violations.append("plain_trial_has_no_oracle_keys: a trial without teacher forcing must log no oracle keys")

    refusals = {
        "soft_cascade_refused": (base_hp(cascade_mode="soft"), hier_corpus, "cascade_mode"),
        "flat_corpus_refused": (hard, flat_corpus, flat_corpus),
    }
    for label, (hp, corpus, needle) in refusals.items():
        with checked(violations, label):
            request = build_trial_request(hp, corpus=corpus, runtime=TrainRuntime(teacher_forcing=True))
            with patch("src.model.transformer_worker.ProcessedDataset.load") as load:
                try:
                    run_trial(request)
                    violations.append(f"{label}: run_trial must raise ValueError")
                except ValueError as exc:
                    if needle not in str(exc):
                        violations.append(f"{label}: the error must name {needle!r}, got {exc}")
                if load.called:
                    violations.append(f"{label}: the refusal must come before any data is loaded")

    if violations:
        raise AssertionError(
            f"Validation def run_trial teacher forcing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_run_trial_applies_the_trial_seed_to_training(patch_subword_encoder):
    """The trial seed fixes what training draws at random (head initialisation, dropout masks,
    batch order): two trials on the same data with the same seed score identically, and a
    different seed gives a different score."""
    violations: list[str] = []
    ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
    hier_corpus = next(c for c, spec in CORPUS_SPECS.items() if spec.cascade)
    runtime = TrainRuntime(data_seed=0)  # same rows for every trial: only the trial seed varies

    def _scores(trial_seed: int) -> dict:
        request = build_trial_request(
            base_hp(), trial_seed=trial_seed, corpus=hier_corpus, sample_n=HIER_TRAIN_N, runtime=runtime
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        return {k: v for k, v in outcome.metrics.items() if MetricKey.parse(k) is not None}

    first, repeat, other = _scores(11), _scores(11), _scores(12)

    with checked(violations, "same_seed_same_scores"):
        differing = sorted(k for k in first if first[k] != repeat.get(k))
        if not first or differing:
            violations.append(
                f"same_seed_same_scores: two trials with one trial seed and one data seed must score "
                f"identically, differing keys {differing[:5]} of {len(first)}"
            )
    with checked(violations, "other_seed_other_scores"):
        if first == other:
            violations.append(
                "other_seed_other_scores: a different trial seed must change the training draws, "
                "but every score equals that of the first seed"
            )

    if violations:
        raise AssertionError(
            f"Validation def run_trial trial seed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── run_trial (both families, OOM, checkpointing, LR schedule, routing) ──────


def test_run_trial(patch_subword_encoder, patch_byt5_classifier, tmp_path):
    violations: list[str] = []

    with checked(violations, "subword_flat_corpus_happy_path"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(build_trial_request(base_hp()))
        if "f1__global__all__m" not in outcome.metrics:
            violations.append(
                "subword_flat_corpus_happy_path: a completed subword run_trial must report the aggregate "
                "f1__global__all__m metric"
            )
        if len(outcome.loss_curve) != 1:
            violations.append(
                f"subword_flat_corpus_happy_path: n_epochs=1 must produce exactly one loss_curve entry, "
                f"got {len(outcome.loss_curve)}"
            )

    with checked(violations, "subword_hierarchical_corpus_happy_path"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(base_hp(), corpus="linux_bugs", sample_n=HIER_TRAIN_N)
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        if "f1__global__all__m" not in outcome.metrics:
            violations.append(
                "subword_hierarchical_corpus_happy_path: a hierarchical (linux_bugs) subword run_trial must "
                "also report the aggregate metric"
            )

    with checked(violations, "subword_none_child_weight_hierarchical"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            base_hp(child_weight=None), corpus="linux_bugs", sample_n=HIER_TRAIN_N
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        if "f1__global__all__m" not in outcome.metrics:
            violations.append(
                "subword_none_child_weight_hierarchical: a hierarchical trial inheriting child_weight=None "
                "must still complete"
            )

    with checked(violations, "subword_early_stopping_stops_early"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(
            base_hp(), n_epochs=5, runtime=TrainRuntime(early_stop=True, early_stop_min_epochs=1)
        )
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker.EarlyStopper") as mock_stopper_cls,
        ):
            mock_stopper_cls.return_value.step.return_value = True  # stop after first epoch
            outcome = run_trial(request)
        if len(outcome.loss_curve) != 1:
            violations.append(
                f"subword_early_stopping_stops_early: early_stopping must stop after the first epoch when "
                f"EarlyStopper.step() returns True, despite n_epochs=5, got {len(outcome.loss_curve)} entries"
            )

    with checked(violations, "subword_checkpoint_invoked"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(base_hp(), checkpoint_dir=tmp_path / "checkpoint_invoked")
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker._update_pool") as mock_ckpt,
        ):
            run_trial(request, pool=[])
        if mock_ckpt.call_count != 1:
            violations.append(
                f"subword_checkpoint_invoked: run_trial with checkpoint_dir/pool set must call _update_pool "
                f"exactly once, got {mock_ckpt.call_count} calls"
            )

    with checked(violations, "subword_train_epoch_exception_propagates"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(base_hp())
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker.train_epoch", side_effect=RuntimeError("boom")),
        ):
            try:
                run_trial(request)
            except RuntimeError as exc:
                if "boom" not in str(exc):
                    violations.append(
                        f"subword_train_epoch_exception_propagates: expected 'boom' in the propagated "
                        f"RuntimeError, got {exc!r}"
                    )
            else:
                violations.append(
                    "subword_train_epoch_exception_propagates: expected a RuntimeError to propagate out of "
                    "run_trial, none was raised"
                )

    with checked(violations, "subword_oom_halves_and_continues"):
        # Universal OOM recovery - previously a subword CUDA OOM killed the trial.
        ds = small_processed_dataset(n=40, hierarchical=False)
        call_count = {"n": 0}

        def _train_epoch_side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            return 0.5

        request = build_trial_request(base_hp(batch_size=8))
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker.train_epoch", side_effect=_train_epoch_side_effect),
            # OOM recovery calls torch.cuda.empty_cache()/synchronize() unconditionally
            # (real GPU code - only reached because CUDA raised the OOM in the first
            # place); on a CPU-only test machine those calls themselves raise, so
            # they're no-op'd here to isolate the halve-and-retry logic under test.
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.synchronize"),
        ):
            outcome = run_trial(request)
        if call_count["n"] != 2:
            violations.append(
                f"subword_oom_halves_and_continues: an OOM on the first attempt must trigger exactly one "
                f"retry, not abort or loop, got {call_count['n']} attempts"
            )
        if outcome.loss_curve[0]["batch_size"] != 4:
            violations.append(
                f"subword_oom_halves_and_continues: OOM recovery must halve the batch size (8 -> 4) for the "
                f"retried epoch, got {outcome.loss_curve[0]['batch_size']}"
            )
        if outcome.metrics["batch_size_effective"] != 4.0:
            violations.append(
                f"subword_oom_halves_and_continues: the reported effective batch size must reflect the "
                f"halved (post-OOM) value, not the original, got {outcome.metrics['batch_size_effective']}"
            )

    with checked(violations, "default_takes_no_snapshots"):
        # oom_rollback=False (default) must never pay the CPU-snapshot cost.
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(base_hp(), n_epochs=2)
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker._cpu_snapshot") as mock_snap,
        ):
            run_trial(request)
        if mock_snap.called:
            violations.append(
                "default_takes_no_snapshots: oom_rollback=False (default) must never pay the CPU-snapshot cost"
            )

    with checked(violations, "snapshot_mode_snapshots_each_epoch"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(base_hp(), n_epochs=2, runtime=TrainRuntime(oom_rollback=True))
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch(
                "src.model.transformer_worker._cpu_snapshot", return_value={"model": {}, "optim": {}}
            ) as mock_snap,
        ):
            run_trial(request)
        # one initial snapshot + one per completed epoch
        if mock_snap.call_count != 3:
            violations.append(
                f"snapshot_mode_snapshots_each_epoch: oom_rollback=True must take one initial snapshot plus "
                f"one per completed epoch (2 epochs -> 3 total), got {mock_snap.call_count}"
            )

    with checked(violations, "lr_sched_off_by_default_no_lr_curve"):
        # Backward compatibility: a run_trial call with lr_sched off (TrainRuntime's
        # own default) must stay byte-identical to pre-scheduler behavior -- no
        # schedule, no batch-lr curve. TrialOutcome.batch_series (not metrics) is
        # where a batch-level curve now lives.
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(base_hp())
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        if "lr" in outcome.batch_series:
            violations.append(
                "lr_sched_off_by_default_no_lr_curve: omitting lr_sched must produce no batch-level LR curve at all"
            )
        if outcome.loss_curve[0]["lr"] != float(base_hp()["learning_rate"]):
            violations.append(
                f"lr_sched_off_by_default_no_lr_curve: with the schedule off, the logged per-epoch lr must be "
                f"the trial's own constant hp learning_rate, got {outcome.loss_curve[0]['lr']}"
            )

    with checked(violations, "lr_sched_produces_non_increasing_loss_curve_lr"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(
            base_hp(),
            n_epochs=3,
            runtime=TrainRuntime(lr_sched=True, lr_sched_warmup_ratio=0.0),
            lr_sched_peak=1e-3,
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        lrs = [entry["lr"] for entry in outcome.loss_curve]
        if lrs != sorted(lrs, reverse=True):
            violations.append(
                f"lr_sched_produces_non_increasing_loss_curve_lr: with warmup disabled, per-epoch LR must be "
                f"non-increasing under cosine decay, got {lrs}"
            )
        if "lr" not in outcome.batch_series:
            violations.append(
                "lr_sched_produces_non_increasing_loss_curve_lr: the LR schedule must produce a batch-level "
                "LR curve when on"
            )
        elif len(outcome.batch_series["lr"]) != len(outcome.batch_series["loss"]):
            violations.append(
                f"lr_sched_produces_non_increasing_loss_curve_lr: the batch-level LR curve must have exactly "
                f"one point per batch, same as the loss curve, got "
                f"{len(outcome.batch_series['lr'])} vs {len(outcome.batch_series['loss'])}"
            )

    with checked(violations, "lr_sched_replanned_after_oom_halving"):
        # The cosine must still span all n_epochs after the batch halves (steps/epoch
        # doubles) and must not count the failed attempt's partial steps.
        ds = small_processed_dataset(n=40, hierarchical=False)
        calls = {"n": 0}

        def _stepping_train_epoch(model, loader, *args, scheduler=None, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                scheduler.step()  # partial progress before the OOM
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            for _ in range(len(loader)):
                scheduler.step()
            return 0.5

        peak = 1e-3
        request = build_trial_request(
            base_hp(batch_size=8),
            n_epochs=3,
            runtime=TrainRuntime(lr_sched=True, lr_sched_warmup_ratio=0.0),
            lr_sched_peak=peak,
        )
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker.train_epoch", side_effect=_stepping_train_epoch),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.synchronize"),
        ):
            outcome = run_trial(request)
        lrs = [entry["lr"] for entry in outcome.loss_curve]
        if not lrs[1] > 0.1 * peak:
            violations.append(
                f"lr_sched_replanned_after_oom_halving: after the batch halved, the cosine must "
                f"still be mid-decay at epoch 2 of 3 (expected ~0.25 x peak), got {lrs}"
            )

    with checked(violations, "byt5_happy_path_multi_lang"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(byt5_hp(), family="byt5")
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        if "val_loss" not in outcome.metrics:
            violations.append(
                "byt5_happy_path_multi_lang: a completed byt5 run_trial must report a val_loss metric"
            )
        if len(outcome.loss_curve) != 1:
            violations.append(
                f"byt5_happy_path_multi_lang: n_epochs=1 must produce exactly one loss_curve entry, "
                f"got {len(outcome.loss_curve)}"
            )

    with checked(violations, "byt5_hierarchical_corpus_happy_path"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            byt5_hp(), family="byt5", corpus="linux_bugs", sample_n=HIER_TRAIN_N
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        if "val_loss" not in outcome.metrics:
            violations.append(
                "byt5_hierarchical_corpus_happy_path: a hierarchical (linux_bugs) byt5 run_trial must also "
                "report a val_loss metric"
            )

    with checked(violations, "byt5_oom_retry_succeeds_with_halved_batch_size"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        call_count = {"n": 0}

        def _train_epoch_side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            return 0.5

        request = build_trial_request(byt5_hp(batch_size=8), family="byt5")
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker.train_epoch", side_effect=_train_epoch_side_effect),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.synchronize"),
        ):
            outcome = run_trial(request)
        if call_count["n"] != 2:
            violations.append(
                f"byt5_oom_retry_succeeds_with_halved_batch_size: an OOM on the first attempt must trigger "
                f"exactly one retry, not abort or loop, got {call_count['n']} attempts"
            )
        if outcome.loss_curve[0]["batch_size"] != 4:
            violations.append(
                f"byt5_oom_retry_succeeds_with_halved_batch_size: OOM recovery must halve the batch size "
                f"(8 -> 4) for the retried epoch, got {outcome.loss_curve[0]['batch_size']}"
            )

    with checked(violations, "byt5_oom_exhausted_reraises"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(byt5_hp(batch_size=4), family="byt5")
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch(
                "src.model.transformer_worker.train_epoch",
                side_effect=torch.cuda.OutOfMemoryError("always OOM"),
            ),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.synchronize"),
        ):
            try:
                run_trial(request)
            except torch.cuda.OutOfMemoryError:
                pass
            else:
                violations.append(
                    "byt5_oom_exhausted_reraises: expected torch.cuda.OutOfMemoryError to propagate once "
                    "OOM-halving is exhausted, none was raised"
                )

    with checked(violations, "byt5_family_never_builds_subword_encoder"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(byt5_hp(), family="byt5")
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker.SubwordEncoder") as mock_subword,
        ):
            run_trial(request)
        if mock_subword.called:
            violations.append(
                "byt5_family_never_builds_subword_encoder: a byt5-family run_trial must never construct a "
                "SubwordEncoder"
            )

    with checked(violations, "cpu_device_logs_no_vram_metrics"):
        # L1 (peak VRAM logging) is CUDA-only -- a CPU-only test machine (and any
        # real CPU trial, e.g. TF-IDF's device but also a CPU-forced transformer
        # trial) must neither crash nor fabricate a VRAM reading.
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(base_hp())
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_trial(request)
        if "peak_vram_mb" in outcome.metrics or "peak_vram_reserved_mb" in outcome.metrics:
            violations.append(
                "cpu_device_logs_no_vram_metrics: a CPU-device trial must not log peak_vram_mb/"
                f"peak_vram_reserved_mb, got metrics keys {sorted(outcome.metrics)}"
            )

    with checked(violations, "subword_family_never_builds_byt5_classifier"):
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(base_hp())
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker.ByT5Classifier") as mock_byt5,
        ):
            run_trial(request)
        if mock_byt5.called:
            violations.append(
                "subword_family_never_builds_byt5_classifier: a subword-family run_trial must never construct "
                "a ByT5Classifier"
            )

    if violations:
        raise AssertionError(
            f"Validation def run_trial failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── LR schedule vs batch halving (reactive OOM + between-epoch VRAM guard) ───

_N_EPOCHS = 3
_PEAK = 1e-3


def _cosine(progress: float, peak: float, floor: float) -> float:
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def _run_scheduled_trial(*, oom_at: dict[int, int] | None = None, pressure_after: int | None = None):
    """run_trial with the LR schedule on (no warmup) and a train_epoch stub that
    steps the scheduler once per batch like the real one. `oom_at` maps epoch index
    -> how many OOMs to raise (each after one partial step) before that epoch
    succeeds; `pressure_after` fakes VRAM pressure at the end of that epoch index.
    Returns (outcome, loader_len per successful epoch)."""
    oom_left = dict(oom_at or {})
    state = {"epoch": 0}
    loader_lens: list[int] = []

    def _train(model, loader, *args, scheduler=None, **kwargs):
        if oom_left.get(state["epoch"], 0) > 0:
            oom_left[state["epoch"]] -= 1
            scheduler.step()  # partial progress before the OOM
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        for _ in range(len(loader)):
            scheduler.step()
        loader_lens.append(len(loader))
        state["epoch"] += 1
        return 0.5

    def _pressure(_device):
        # state["epoch"] already counts the epoch that just finished
        return (95, 100) if state["epoch"] - 1 == pressure_after else None

    ds = small_processed_dataset(n=40, hierarchical=False)
    request = build_trial_request(
        base_hp(batch_size=8),
        n_epochs=_N_EPOCHS,
        runtime=TrainRuntime(lr_sched=True, lr_sched_warmup_ratio=0.0),
        lr_sched_peak=_PEAK,
    )
    with (
        patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
        patch("src.model.transformer_worker.train_epoch", side_effect=_train),
        patch("src.model.transformer_worker._vram_pressure", side_effect=_pressure),
        patch("torch.cuda.empty_cache"),
        patch("torch.cuda.synchronize"),
    ):
        outcome = run_trial(request)
    return outcome, loader_lens


def _assert_on_planned_cosine(outcome, loader_lens) -> list[str]:
    """Epoch-end LR must sit exactly where a schedule planned over n_epochs x the
    epoch's own steps/epoch puts it: step e*L-1 of n*L. A schedule that was not
    re-based after a halving (cosine spent in half the epochs) fails this."""
    floor = _PEAK * TrainRuntime().lr_sched_floor_ratio
    problems = []
    for e, (entry, length) in enumerate(zip(outcome.loss_curve, loader_lens), start=1):
        want = _cosine((e * length - 1) / (_N_EPOCHS * length), _PEAK, floor)
        if not math.isclose(entry["lr"], want, rel_tol=1e-9):
            problems.append(f"epoch {e}: lr {entry['lr']:.6g}, expected {want:.6g} (L={length})")
    return problems


def test_run_trial_lr_schedule_tracks_batch_halving(patch_subword_encoder):
    violations: list[str] = []

    with checked(violations, "no_halving_reference_follows_planned_cosine"):
        outcome, lens = _run_scheduled_trial()
        if problems := _assert_on_planned_cosine(outcome, lens):
            violations.append("no_halving_reference_follows_planned_cosine: " + "; ".join(problems))

    with checked(violations, "oom_at_first_epoch_keeps_full_horizon"):
        outcome, lens = _run_scheduled_trial(oom_at={0: 1})
        if lens[0] <= _run_scheduled_trial()[1][0]:
            violations.append(
                f"oom_at_first_epoch_keeps_full_horizon: the halved batch must give more steps "
                f"per epoch than the reference run, got loader lengths {lens}"
            )
        if problems := _assert_on_planned_cosine(outcome, lens):
            violations.append("oom_at_first_epoch_keeps_full_horizon: " + "; ".join(problems))

    with checked(violations, "oom_mid_run_keeps_full_horizon"):
        outcome, lens = _run_scheduled_trial(oom_at={1: 1})
        if lens[1] <= lens[0]:
            violations.append(
                f"oom_mid_run_keeps_full_horizon: the halved epoch must have more steps than the "
                f"first, got loader lengths {lens}"
            )
        if problems := _assert_on_planned_cosine(outcome, lens):
            violations.append("oom_mid_run_keeps_full_horizon: " + "; ".join(problems))

    with checked(violations, "two_halvings_in_one_epoch"):
        outcome, lens = _run_scheduled_trial(oom_at={0: 2})
        if outcome.metrics["batch_size_effective"] != 2.0:
            violations.append(
                f"two_halvings_in_one_epoch: 8 -> 4 -> 2 expected, got "
                f"{outcome.metrics['batch_size_effective']}"
            )
        if problems := _assert_on_planned_cosine(outcome, lens):
            violations.append("two_halvings_in_one_epoch: " + "; ".join(problems))

    with checked(violations, "vram_guard_halving_replans_schedule"):
        outcome, lens = _run_scheduled_trial(pressure_after=0)
        sizes = [entry["batch_size"] for entry in outcome.loss_curve]
        if sizes != [8, 4, 4]:
            violations.append(
                f"vram_guard_halving_replans_schedule: the guard should halve once, after epoch 1, "
                f"got per-epoch batch sizes {sizes}"
            )
        if problems := _assert_on_planned_cosine(outcome, lens):
            violations.append("vram_guard_halving_replans_schedule: " + "; ".join(problems))

    with checked(violations, "vram_guard_skipped_after_final_epoch"):
        outcome, _ = _run_scheduled_trial(pressure_after=_N_EPOCHS - 1)
        if "batch_size_effective" in outcome.metrics:
            violations.append(
                "vram_guard_skipped_after_final_epoch: pressure after the last epoch must not halve "
                f"anything, got batch_size_effective={outcome.metrics['batch_size_effective']}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _fit LR schedule vs batch halving failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── run_trial's hardcoded task_names vs CorpusSpec.head_classes ─────────────


def test_run_trial_task_names_vs_head_classes():
    """
    build_label_batch (src/model/training_loop.py) derives labels from
    CorpusSpec.head_classes directly: head names must match both
    ByT5Classifier.forward()'s logits keys and run_trial's hardcoded
    task_names exactly, or a head silently never receives gradient (see
    byt5_label_map's removal: it was a second, independently-maintained
    {head: batch_column} map that could (and did) drift out of sync with
    head_classes; now there is only one source of truth).
    """
    violations: list[str] = []

    with checked(violations, "multi_lang"):
        head_keys = set(CORPUS_SPECS["multi_lang"].head_classes)
        task_names = {"type", "priority", "queue"}
        if head_keys != task_names:
            violations.append(
                f"multi_lang: head_classes keys must exactly match run_trial's hardcoded task_names, or a "
                f"head silently gets no gradient — head_classes={sorted(head_keys)}, task_names={sorted(task_names)}"
            )

    with checked(violations, "linux_bugs"):
        head_keys = set(CORPUS_SPECS["linux_bugs"].head_classes)
        task_names = {"priority", "l1", "l2", "flattened"}
        if head_keys != task_names:
            violations.append(
                f"linux_bugs: head_classes keys must exactly match run_trial's hardcoded task_names, or a "
                f"head silently gets no gradient — head_classes={sorted(head_keys)}, task_names={sorted(task_names)}"
            )

    if violations:
        raise AssertionError(
            f"Validation def run_trial task_names/head_classes consistency failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )
