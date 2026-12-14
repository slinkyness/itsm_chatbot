"""
Tests for src/model/transformer_worker.py::run_specialist_trial, _update_pool
(specialist namespace), and build_embedding_cache -- the Option A
specialist-training and embedding-cache-building pipeline.

Same testing approach as tests/src/model/test_transformer_worker_trial.py: real
tiny tensors/ProcessedDataset instances and a minimal fake nn.Module (see
tests/src/model/conftest.py) rather than mocked torch internals, with only
expensive/external calls (ensure_local_model, AutoConfig.from_pretrained,
SubwordEncoder/ByT5Classifier constructors, checkpoint loaders,
ProcessedDataset.load) mocked.

Fail-complete convention: every group of test functions that exercised
different scenarios of the SAME production callable is merged into one test
function collecting every failure into `violations` (see tests/README_TESTS.md
and tests/src/etl/test_transform_cleaning.py for the reference shape). Each
merged case that touches the filesystem gets its own tmp_path subdirectory so
cases can't see each other's checkpoint files via glob.

Known limitations
------------------
- `_save_specialist_if_best`/`_checkpoint_if_competitive` no longer exist --
  every checkpoint pool (sh-stage's joint encoder, uh1's per-head specialists,
  uh3's combiner) now shares one function, `_update_pool` (+ `PoolEntry`), each
  call site supplying its own filename_prefix/tag_axes. The pool-mechanics
  tests below call `_update_pool` directly with run_specialist_trial's own
  shape (`filename_prefix=f"specialist_{head}"`,
  `tag_axes=("learning_rate", "unfrozen_layers")`) rather than duplicating the
  full margin-eviction mechanics already covered against `_update_pool` in
  test_transformer_worker_trial.py -- only the "distinct namespace" case keeps
  the sh-stage/specialist cross-check, since that is specific to this pair of
  call sites.
- run_specialist_trial takes a single `TrialRequest`/returns a `TrialOutcome`
  now (see src/schema/trial_request.py) instead of 8+ positional args and a
  bare tuple -- every call site was rewritten to use
  tests/src/model/conftest.py's `build_trial_request`.
- The old module-global `set_train_runtime`/family-evidence-table LR-peak
  override machinery is gone. The `lr_sched_peak_context_reaches_schedule`
  case is retargeted at `TrialContext.lr_sched_peak` directly (the field
  run_specialist_trial's `_fit` call actually reads) rather than at a
  (family, head) CLI-override resolution step that now lives upstream, in
  transformer_hpo.py/hpo_stage_transformer.py, not in transformer_worker.py.
"""

import weakref
from unittest.mock import patch

import torch

from src.model.transformer_worker import (
    PoolEntry,
    _update_pool,
    build_embedding_cache,
    run_specialist_trial,
)
from src.schema.mlflow_naming import metric_key
from src.schema.training import TrainRuntime
from tests.conftest import checked
from tests.src.model.conftest import (
    HIER_TRAIN_N,
    base_hp,
    build_trial_request,
    byt5_hp,
    small_processed_dataset,
)

_TAG_AXES = ("learning_rate", "unfrozen_layers")


# ── _update_pool (uh1 specialist namespace) ──────────────────────────────────


def _specialist_hp(learning_rate=2e-5, unfrozen_layers=3):
    """Every real hp dict at uh1 carries these two: _update_pool tags each pool
    entry's filename by them (see src/model/transformer_worker.py's _pool_tag)."""
    return {"learning_rate": learning_rate, "unfrozen_layers": unfrozen_layers}


def test_update_pool_specialist(tmp_path):
    violations: list[str] = []

    with checked(violations, "saves_below_pool_size_regardless_of_value"):
        # Below _POOL_SIZE, every trial is saved unconditionally - there's no
        # "worst" to compare against yet, so a pool that isn't full can't reject
        # a trial for being low.
        case_dir = tmp_path / "saves_below_pool_size"
        case_dir.mkdir()
        model = torch.nn.Linear(2, 2)
        pool: list[PoolEntry] = []
        _update_pool(
            model.state_dict, {"l1": 0.1}, _specialist_hp(), {}, pool, case_dir, "specialist_l1", _TAG_AXES
        )
        if len(pool) != 1:
            violations.append(
                f"saves_below_pool_size_regardless_of_value: the first trial must always be added to an "
                f"empty pool, got pool size {len(pool)}"
            )
        if not list(case_dir.glob("specialist_l1__*.pt")):
            violations.append(
                "saves_below_pool_size_regardless_of_value: a saved pool entry must produce a "
                "specialist_l1__*.pt file"
            )

    with checked(violations, "evicts_worst_when_full_and_improved"):
        # Once the pool is at _POOL_SIZE, a new trial must beat the current worst
        # by more than the eviction margin to be kept - and the worst's file must
        # be deleted.
        case_dir = tmp_path / "evicts_worst"
        case_dir.mkdir()
        model = torch.nn.Linear(2, 2)
        pool = []
        for val in (0.3, 0.4, 0.5):  # fills the pool to _POOL_SIZE=3
            _update_pool(
                model.state_dict, {"l1": val}, _specialist_hp(), {}, pool, case_dir, "specialist_l1", _TAG_AXES
            )
        worst_path = min(pool, key=lambda e: e.per_head_val["l1"]).path

        _update_pool(
            model.state_dict, {"l1": 0.9}, _specialist_hp(), {}, pool, case_dir, "specialist_l1", _TAG_AXES
        )

        if len(pool) != 3:
            violations.append(
                f"evicts_worst_when_full_and_improved: the pool must stay bounded at _POOL_SIZE after an "
                f"eviction, got {len(pool)}"
            )
        vals = [e.per_head_val["l1"] for e in pool]
        if 0.9 not in vals:
            violations.append("evicts_worst_when_full_and_improved: a confidently-better trial (0.9) must be added")
        if 0.3 in vals:
            violations.append("evicts_worst_when_full_and_improved: the pool's worst entry (0.3) must be evicted to make room")
        if worst_path.exists():
            violations.append(
                "evicts_worst_when_full_and_improved: an evicted pool entry's checkpoint file must be "
                "deleted, not just forgotten"
            )

    with checked(violations, "no_save_when_full_and_within_margin"):
        # A new trial that doesn't clear the eviction margin over the pool's
        # current worst must not be saved - the pool and its files stay exactly
        # as they were.
        case_dir = tmp_path / "no_save_within_margin"
        case_dir.mkdir()
        model = torch.nn.Linear(2, 2)
        pool = []
        for val in (0.3, 0.4, 0.5):
            _update_pool(
                model.state_dict, {"l1": val}, _specialist_hp(), {}, pool, case_dir, "specialist_l1", _TAG_AXES
            )
        files_before = set(case_dir.glob("specialist_l1__*.pt"))

        _update_pool(
            model.state_dict, {"l1": 0.30001}, _specialist_hp(), {}, pool, case_dir, "specialist_l1", _TAG_AXES
        )

        if [e.per_head_val["l1"] for e in pool] != [0.3, 0.4, 0.5]:
            violations.append(
                "no_save_when_full_and_within_margin: a trial barely inside the eviction margin must not "
                "displace the pool"
            )
        if set(case_dir.glob("specialist_l1__*.pt")) != files_before:
            violations.append(
                "no_save_when_full_and_within_margin: no new file may be written when the pool rejects the trial"
            )

    with checked(violations, "distinct_namespace_from_sh_pool"):
        # specialist_l1__*.pt (a genuine single-task specialist, uh1) must not
        # collide with best__*.pt (a shared joint-encoder snapshot, sh-stage's
        # own _update_pool call) - different models, different namespaces,
        # sharing the same directory.
        case_dir = tmp_path / "distinct_namespace"
        case_dir.mkdir()
        model = torch.nn.Linear(2, 2)
        sh_pool: list[PoolEntry] = []
        _update_pool(model.state_dict, {"l1": 0.5}, {}, {}, sh_pool, case_dir, "best", ())
        _update_pool(
            model.state_dict, {"l1": 0.5}, _specialist_hp(), {}, [], case_dir, "specialist_l1", _TAG_AXES
        )
        if not list(case_dir.glob("best__*.pt")):
            violations.append(
                "distinct_namespace_from_sh_pool: sh-stage's _update_pool call must write its own "
                "best__*.pt namespace"
            )
        if not list(case_dir.glob("specialist_l1__*.pt")):
            violations.append(
                "distinct_namespace_from_sh_pool: run_specialist_trial's _update_pool call must write a "
                "separate specialist_l1__*.pt, not collide with the joint-model checkpoint"
            )

    if violations:
        raise AssertionError(
            f"Validation def _update_pool (specialist namespace) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── run_specialist_trial (both families) ────────────────────────────────────


def test_run_specialist_trial(patch_subword_encoder, patch_byt5_classifier, tmp_path):
    violations: list[str] = []

    with checked(violations, "subword_l1_happy_path"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            base_hp(), corpus="linux_bugs", target_head="l1", sample_n=HIER_TRAIN_N
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_specialist_trial(request)
        if metric_key("f1", "l1") not in outcome.metrics:
            violations.append("subword_l1_happy_path: an l1 specialist trial must report the f1_l1 metric")
        if metric_key("f1", "l2") in outcome.metrics:
            violations.append(
                "subword_l1_happy_path: active_heads must restrict reported metrics to the target head -- "
                "l2 must not leak in"
            )
        if metric_key("f1", "priority") in outcome.metrics:
            violations.append(
                "subword_l1_happy_path: active_heads must restrict reported metrics to the target head -- "
                "priority must not leak in"
            )
        if len(outcome.loss_curve) != 1:
            violations.append(
                f"subword_l1_happy_path: n_epochs=1 must produce exactly one loss_curve entry, "
                f"got {len(outcome.loss_curve)}"
            )

    with checked(violations, "lr_sched_peak_context_reaches_schedule"):
        # TrialContext.lr_sched_peak -- resolved upstream (transformer_hpo.py /
        # hpo_stage_transformer.py, not in transformer_worker.py) and threaded
        # straight through to _fit's WarmupCosinePlateauScheduler -- must reach
        # the schedule run_specialist_trial actually runs: a higher configured
        # peak must produce a higher first-epoch LR than a lower one.
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)

        def _first_epoch_lr(peak: float) -> float:
            request = build_trial_request(
                base_hp(),
                corpus="linux_bugs",
                target_head="l1",
                sample_n=HIER_TRAIN_N,
                runtime=TrainRuntime(lr_sched=True, lr_sched_warmup_ratio=0.0),
                lr_sched_peak=peak,
            )
            with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
                outcome = run_specialist_trial(request)
            return outcome.loss_curve[0]["lr"]

        default_lr = _first_epoch_lr(3e-5)
        overridden_lr = _first_epoch_lr(9e-5)
        if overridden_lr <= default_lr:
            violations.append(
                f"lr_sched_peak_context_reaches_schedule: a higher context.lr_sched_peak (9e-5) must produce "
                f"a higher first-epoch scheduled LR than a lower one (3e-5), got {overridden_lr} <= {default_lr}"
            )

    with checked(violations, "subword_l2_happy_path"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            base_hp(), corpus="linux_bugs", target_head="l2", sample_n=HIER_TRAIN_N
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_specialist_trial(request)
        if metric_key("f1", "l2") not in outcome.metrics:
            violations.append("subword_l2_happy_path: an l2 specialist trial must report the f1_l2 metric")
        if metric_key("f1", "l1") in outcome.metrics:
            violations.append(
                "subword_l2_happy_path: active_heads must restrict reported metrics to the target head -- "
                "l1 must not leak in"
            )

    with checked(violations, "subword_invalid_target_head_raises"):
        request = build_trial_request(base_hp(), corpus="linux_bugs", target_head="bogus", sample_n=40)
        try:
            run_specialist_trial(request)
        except AssertionError as exc:
            if "target_head" not in str(exc):
                violations.append(
                    f"subword_invalid_target_head_raises: expected 'target_head' named in the error, got {exc!r}"
                )
        else:
            violations.append(
                "subword_invalid_target_head_raises: expected an AssertionError for a head not in the "
                "corpus's ensemble heads, none was raised"
            )

    with checked(violations, "subword_multi_lang_queue_happy_path"):
        # multi_lang is now a valid corpus for Option A - one specialist per
        # head in CORPUS_ENSEMBLE_HEADS['multi_lang'] (type/priority/queue),
        # same as linux_bugs' l1/l2/priority.
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(base_hp(), corpus="multi_lang", target_head="queue")
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_specialist_trial(request)
        if metric_key("f1", "queue") not in outcome.metrics:
            violations.append(
                "subword_multi_lang_queue_happy_path: a queue specialist trial (multi_lang) must report "
                "the f1_queue metric"
            )
        if metric_key("f1", "type") in outcome.metrics:
            violations.append(
                "subword_multi_lang_queue_happy_path: active_heads must restrict reported metrics to the "
                "target head -- type must not leak in"
            )
        if metric_key("f1", "priority") in outcome.metrics:
            violations.append(
                "subword_multi_lang_queue_happy_path: active_heads must restrict reported metrics to the "
                "target head -- priority must not leak in"
            )

    with checked(violations, "subword_multi_lang_invalid_target_head_raises"):
        # 'l1' is a linux_bugs head, not a multi_lang one - must be rejected here.
        request = build_trial_request(base_hp(), corpus="multi_lang", target_head="l1")
        try:
            run_specialist_trial(request)
        except AssertionError as exc:
            if "target_head" not in str(exc):
                violations.append(
                    f"subword_multi_lang_invalid_target_head_raises: expected 'target_head' named in the "
                    f"error, got {exc!r}"
                )
        else:
            violations.append(
                "subword_multi_lang_invalid_target_head_raises: expected an AssertionError for a "
                "linux_bugs-only head on multi_lang, none was raised"
            )

    with checked(violations, "subword_linux_bugs_priority_happy_path"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            base_hp(), corpus="linux_bugs", target_head="priority", sample_n=HIER_TRAIN_N
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_specialist_trial(request)
        if metric_key("f1", "priority") not in outcome.metrics:
            violations.append(
                "subword_linux_bugs_priority_happy_path: a priority specialist trial (linux_bugs) must "
                "report the f1_priority metric"
            )
        if metric_key("f1", "l1") in outcome.metrics:
            violations.append(
                "subword_linux_bugs_priority_happy_path: active_heads must restrict reported metrics to "
                "the target head -- l1 must not leak in"
            )
        if metric_key("f1", "l2") in outcome.metrics:
            violations.append(
                "subword_linux_bugs_priority_happy_path: active_heads must restrict reported metrics to "
                "the target head -- l2 must not leak in"
            )

    with checked(violations, "subword_checkpoint_uses_specialist_namespace"):
        case_dir = tmp_path / "checkpoint_namespace"
        case_dir.mkdir()
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            base_hp(unfrozen_layers=3),  # _update_pool's pool tag needs this
            corpus="linux_bugs",
            target_head="l1",
            sample_n=HIER_TRAIN_N,
            checkpoint_dir=case_dir,
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            run_specialist_trial(request, pool=[])
        if not list(case_dir.glob("specialist_l1__*.pt")):
            violations.append(
                "subword_checkpoint_uses_specialist_namespace: run_specialist_trial must checkpoint into "
                "the specialist_ namespace, not the joint-model best_ namespace"
            )
        if (case_dir / "best_l1.pt").exists():
            violations.append(
                "subword_checkpoint_uses_specialist_namespace: run_specialist_trial must not also write a "
                "best_l1.pt joint-model checkpoint"
            )

    with checked(violations, "byt5_l2_happy_path"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            byt5_hp(), family="byt5", corpus="linux_bugs", target_head="l2", sample_n=HIER_TRAIN_N
        )
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_specialist_trial(request)
        if "val_loss" not in outcome.metrics:
            violations.append("byt5_l2_happy_path: a byt5 l2 specialist trial must report a val_loss metric")
        if len(outcome.loss_curve) != 1:
            violations.append(
                f"byt5_l2_happy_path: n_epochs=1 must produce exactly one loss_curve entry, "
                f"got {len(outcome.loss_curve)}"
            )

    with checked(violations, "byt5_multi_lang_queue_happy_path"):
        # Regression guard for the byt5_label_map fix (utils/test_etl.py):
        # multi_lang's queue task name must match ByT5Classifier's own logits
        # key ("queue", not the old "label" alias), or this specialist gets no
        # gradient.
        ds = small_processed_dataset(n=40, hierarchical=False)
        request = build_trial_request(byt5_hp(), family="byt5", corpus="multi_lang", target_head="queue")
        with patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds):
            outcome = run_specialist_trial(request)
        if "val_loss" not in outcome.metrics:
            violations.append(
                "byt5_multi_lang_queue_happy_path: the byt5 queue specialist (multi_lang) must report a "
                "val_loss metric -- a task-name mismatch would silently give it no gradient"
            )

    with checked(violations, "byt5_never_builds_subword_encoder"):
        ds = small_processed_dataset(n=HIER_TRAIN_N, hierarchical=True)
        request = build_trial_request(
            byt5_hp(), family="byt5", corpus="linux_bugs", target_head="l1", sample_n=HIER_TRAIN_N
        )
        with (
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
            patch("src.model.transformer_worker.SubwordEncoder") as mock_subword,
        ):
            run_specialist_trial(request)
        if mock_subword.called:
            violations.append(
                "byt5_never_builds_subword_encoder: a byt5-family run_specialist_trial must never "
                "construct a SubwordEncoder"
            )

    if violations:
        raise AssertionError(
            f"Validation def run_specialist_trial failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── build_embedding_cache (Option A SE1/SE2 prerequisite) ───────────────────


class _FakeSpecialist:
    """Minimal stand-in exposing .to()/.eval()/.encode() like a real specialist."""

    def __init__(self, h=4):
        self.h = h

    def to(self, _device):
        return self

    def eval(self):
        return self

    def encode(self, ids, _mask, _ttids=None):
        return torch.randn(ids.size(0), self.h)


class _RowSpecialist(_FakeSpecialist):
    """A one-dimensional specialist whose embedding is the row's id sum times a scale."""

    def __init__(self, scale):
        super().__init__(h=1)
        self.scale = scale

    def encode(self, ids, _mask, _ttids=None):
        return ids.float().sum(dim=1, keepdim=True) * self.scale


def _save_specialist_checkpoints(ckpt_dir, heads, hp):
    for h in heads:
        torch.save({"state_dict": {}, "metrics": {}, "hp": hp}, ckpt_dir / f"specialist_{h}.pt")


def test_build_embedding_cache(tmp_path, monkeypatch):
    violations: list[str] = []

    with checked(violations, "missing_checkpoints_raises"):
        case_dir = tmp_path / "missing_checkpoints"
        case_dir.mkdir()
        try:
            build_embedding_cache("linux_bugs", "mbert", torch.device("cpu"), checkpoint_dir=case_dir)
        except FileNotFoundError as exc:
            if "Specialist checkpoints not found" not in str(exc):
                violations.append(
                    f"missing_checkpoints_raises: expected 'Specialist checkpoints not found' in the "
                    f"error, got {exc!r}"
                )
        else:
            violations.append(
                "missing_checkpoints_raises: expected FileNotFoundError when no specialist checkpoints "
                "exist, none was raised"
            )

    with checked(violations, "missing_one_of_three_raises"):
        # linux_bugs now has 4 specialists (l1/l2/priority/flattened) - missing
        # any one of them must fail, not just when all are absent.
        case_dir = tmp_path / "missing_one_of_three"
        case_dir.mkdir()
        hp = {"model_name": "mbert", "max_seq_length": 64, "input": "full"}
        _save_specialist_checkpoints(case_dir, ("l1", "l2", "flattened"), hp)  # priority missing
        try:
            build_embedding_cache("linux_bugs", "mbert", torch.device("cpu"), checkpoint_dir=case_dir)
        except FileNotFoundError as exc:
            if "priority" not in str(exc):
                violations.append(f"missing_one_of_three_raises: expected 'priority' named in the error, got {exc!r}")
        else:
            violations.append(
                "missing_one_of_three_raises: expected FileNotFoundError when one specialist checkpoint "
                "is missing, none was raised"
            )

    with checked(violations, "writes_train_and_test"):
        case_root = tmp_path / "writes_train_and_test"
        ckpt_dir = case_root / "ckpts"
        ckpt_dir.mkdir(parents=True)
        hp = {"model_name": "mbert", "max_seq_length": 64, "input": "full"}
        _save_specialist_checkpoints(ckpt_dir, ("l1", "l2", "priority", "flattened"), hp)

        out_dir = case_root / "ensemble_out"
        monkeypatch.setattr("src.model.transformer_worker.ENSEMBLE_DATA", out_dir)

        ds = small_processed_dataset(n=8, hierarchical=True, seq_len=6)
        with (
            patch(
                "src.model.transformer_worker.load_transformer_checkpoint",
                return_value=_FakeSpecialist(),
            ),
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
        ):
            build_embedding_cache("linux_bugs", "mbert", torch.device("cpu"), checkpoint_dir=ckpt_dir)

        train_path = out_dir / "linux_bugs" / "mbert" / "train.pt"
        test_path = out_dir / "linux_bugs" / "mbert" / "test.pt"
        if not (train_path.exists() and test_path.exists()):
            violations.append(
                "writes_train_and_test: build_embedding_cache must write both a train.pt and a test.pt "
                "cache file"
            )
        else:
            loaded = torch.load(train_path, weights_only=True)
            for head in ("l1", "l2", "priority", "flattened"):
                if loaded["embeddings"][head].shape != (8, 4):
                    violations.append(
                        f"writes_train_and_test: the cached {head} embeddings must have one row per input "
                        f"example and the specialist's hidden size, got {loaded['embeddings'][head].shape}"
                    )
            if "priority" not in loaded["labels"]:
                violations.append(
                    "writes_train_and_test: the cache must retain the priority labels alongside the "
                    "embeddings for downstream ensemble training"
                )

    with checked(violations, "multi_lang_writes_three_heads"):
        # multi_lang's three specialists are type/priority/queue, not l1/l2/priority.
        case_root = tmp_path / "multi_lang_writes_three_heads"
        ckpt_dir = case_root / "ckpts"
        ckpt_dir.mkdir(parents=True)
        hp = {"model_name": "mbert", "max_seq_length": 64, "input": "full"}
        _save_specialist_checkpoints(ckpt_dir, ("type", "priority", "queue"), hp)

        out_dir = case_root / "ensemble_out"
        monkeypatch.setattr("src.model.transformer_worker.ENSEMBLE_DATA", out_dir)

        ds = small_processed_dataset(n=8, hierarchical=False, seq_len=6)
        with (
            patch(
                "src.model.transformer_worker.load_transformer_checkpoint",
                return_value=_FakeSpecialist(),
            ),
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
        ):
            build_embedding_cache("multi_lang", "mbert", torch.device("cpu"), checkpoint_dir=ckpt_dir)

        loaded = torch.load(out_dir / "multi_lang" / "mbert" / "train.pt", weights_only=True)
        if set(loaded["embeddings"]) != {"type", "priority", "queue"}:
            violations.append(
                f"multi_lang_writes_three_heads: multi_lang's embedding cache must contain exactly its "
                f"three flat heads (type/priority/queue), not linux_bugs' l1/l2, got {set(loaded['embeddings'])}"
            )

    with checked(violations, "skips_existing_unless_force"):
        case_root = tmp_path / "skips_existing_unless_force"
        ckpt_dir = case_root / "ckpts"
        ckpt_dir.mkdir(parents=True)
        hp = {"model_name": "mbert", "max_seq_length": 64, "input": "full"}
        _save_specialist_checkpoints(ckpt_dir, ("l1", "l2", "priority", "flattened"), hp)

        out_dir = case_root / "ensemble_out"
        (out_dir / "linux_bugs" / "mbert").mkdir(parents=True)
        (out_dir / "linux_bugs" / "mbert" / "train.pt").write_bytes(b"stub")
        (out_dir / "linux_bugs" / "mbert" / "test.pt").write_bytes(b"stub")
        monkeypatch.setattr("src.model.transformer_worker.ENSEMBLE_DATA", out_dir)

        with (
            patch(
                "src.model.transformer_worker.load_transformer_checkpoint",
                return_value=_FakeSpecialist(),
            ),
            patch("src.model.transformer_worker.ProcessedDataset.load") as mock_pd,
        ):
            build_embedding_cache("linux_bugs", "mbert", torch.device("cpu"), checkpoint_dir=ckpt_dir)
        if mock_pd.called:  # both splits already cached - must be skipped entirely
            violations.append(
                "skips_existing_unless_force: existing train.pt/test.pt caches must be skipped without "
                "reloading ProcessedDataset"
            )

    with checked(violations, "calls_load_transformer_checkpoint_once_per_head"):
        # `load_transformer_checkpoint` (src/model/training_loop.py) now takes only a
        # `path` -- it derives family (via cfg.is_byt5, read back off the
        # checkpoint's own stored hp) and corpus (via path.parent.parts) from the
        # checkpoint blob itself; there is no separate family/corpus argument for
        # build_embedding_cache to thread through anymore. What build_embedding_cache
        # is still responsible for at this call site is calling the loader once
        # per head, with that head's own specialist_{head}.pt path.
        case_root = tmp_path / "load_checkpoint_once_per_head"
        ckpt_dir = case_root / "ckpts"
        ckpt_dir.mkdir(parents=True)
        hp = {"model_name": "byt5", "max_seq_length": 128, "input": "full"}
        heads = ("l1", "l2", "priority", "flattened")
        _save_specialist_checkpoints(ckpt_dir, heads, hp)
        out_dir = case_root / "ensemble_out"
        monkeypatch.setattr("src.model.transformer_worker.ENSEMBLE_DATA", out_dir)
        ds = small_processed_dataset(n=4, hierarchical=True, seq_len=6)
        seen_paths = []

        def _fake_loader(path):
            seen_paths.append(path)
            return _FakeSpecialist()

        with (
            patch(
                "src.model.transformer_worker.load_transformer_checkpoint",
                side_effect=_fake_loader,
            ),
            patch(
                "src.model.transformer_worker.ProcessedDataset.load",
                return_value=ds,
            ),
        ):
            build_embedding_cache("linux_bugs", "byt5", torch.device("cpu"), checkpoint_dir=ckpt_dir)
        seen_names = {p.name for p in seen_paths}
        expected_names = {f"specialist_{h}.pt" for h in heads}
        if seen_names != expected_names:
            violations.append(
                f"calls_load_transformer_checkpoint_once_per_head: build_embedding_cache must call "
                f"load_transformer_checkpoint exactly once per head, each time with that head's own "
                f"checkpoint path, got {seen_names!r} expected {expected_names!r}"
            )

    with checked(violations, "mixed_family_uses_per_head_checkpoint_dirs"):
        # Mixed-family ensembles (after Zangari et al., 2023): a
        # deliberately mixed-family ensemble (registered via
        # src.config.model.CORPUS_ENSEMBLE_HEAD_FAMILIES) must load each
        # head's specialist from its OWN family's checkpoint directory and its
        # OWN family's tokenization, and write the combined cache under the
        # sorted '+'-joined family key -- not one shared directory/tokenization
        # for every head, which is what today's uniform-family default assumes.
        from src.config.model import CORPUS_ENSEMBLE_HEAD_FAMILIES

        override = {"l1": "mbert", "l2": "byt5", "priority": "mbert", "flattened": "byt5"}
        monkeypatch.setitem(CORPUS_ENSEMBLE_HEAD_FAMILIES, "linux_bugs", override)

        case_root = tmp_path / "mixed_family"
        ckpt_root = case_root / "ckpts"
        out_dir = case_root / "ensemble_out"
        monkeypatch.setattr("src.model.transformer_worker.CHECKPOINTS_DIR", ckpt_root)
        monkeypatch.setattr("src.model.transformer_worker.ENSEMBLE_DATA", out_dir)

        mbert_dir = ckpt_root / "linux_bugs" / "mbert"
        byt5_dir = ckpt_root / "linux_bugs" / "byt5"
        mbert_dir.mkdir(parents=True)
        byt5_dir.mkdir(parents=True)
        _save_specialist_checkpoints(
            mbert_dir, ("l1", "priority"), {"model_name": "mbert", "max_seq_length": 64, "input": "full"}
        )
        _save_specialist_checkpoints(
            byt5_dir, ("l2", "flattened"), {"model_name": "byt5", "max_seq_length": 128, "input": "full"}
        )

        mbert_ds = small_processed_dataset(n=8, hierarchical=True, seq_len=6)
        byt5_ds = small_processed_dataset(n=8, hierarchical=True, seq_len=6)
        seen_model_keys = []

        def _fake_load(corpus, model_key, split, max_len, inp_key, root=None):
            seen_model_keys.append(model_key)
            return mbert_ds if model_key == "mbert" else byt5_ds

        with (
            patch("src.model.transformer_worker.load_transformer_checkpoint", return_value=_FakeSpecialist()),
            patch("src.model.transformer_worker.ProcessedDataset.load", side_effect=_fake_load),
        ):
            build_embedding_cache("linux_bugs", "mbert", torch.device("cpu"))

        if set(seen_model_keys) != {"mbert", "byt5"}:
            violations.append(
                f"mixed_family_uses_per_head_checkpoint_dirs: each distinct family present must get its "
                f"own ProcessedDataset.load call with its own model_key, got {set(seen_model_keys)!r}"
            )
        out_path = out_dir / "linux_bugs" / "byt5+mbert" / "train.pt"
        if not out_path.exists():
            violations.append(
                "mixed_family_uses_per_head_checkpoint_dirs: a mixed-family cache must be written under "
                "the sorted '+'-joined family key directory, not a directory named after the single "
                "`family` argument"
            )
        else:
            loaded = torch.load(out_path, weights_only=True)
            if set(loaded["embeddings"]) != {"l1", "l2", "priority", "flattened"}:
                violations.append(
                    f"mixed_family_uses_per_head_checkpoint_dirs: the mixed-family cache must contain "
                    f"embeddings for every head regardless of which family produced them, got "
                    f"{set(loaded['embeddings'])!r}"
                )

    with checked(violations, "one_specialist_resident_at_a_time"):
        # Three fp32 xlmr specialists plus a batch-128 forward pass overrun a 6 GB card, so
        # each specialist is loaded, run over every split and freed before the next one loads.
        case_root = tmp_path / "one_specialist_resident"
        ckpt_dir = case_root / "ckpts"
        ckpt_dir.mkdir(parents=True)
        heads = ("type", "priority", "queue")
        _save_specialist_checkpoints(ckpt_dir, heads, {"model_name": "mbert", "max_seq_length": 64, "input": "full"})
        out_dir = case_root / "ensemble_out"
        monkeypatch.setattr("src.model.transformer_worker.ENSEMBLE_DATA", out_dir)
        ds = small_processed_dataset(n=8, hierarchical=False, seq_len=6)
        factor = {h: float(i + 1) for i, h in enumerate(heads)}
        alive: list[weakref.ref] = []
        alive_at_load: list[int] = []
        loaded_names: list[str] = []

        def _tracking_loader(path):
            alive_at_load.append(sum(ref() is not None for ref in alive))
            loaded_names.append(path.name)
            head = path.stem.removeprefix("specialist_")
            model = _RowSpecialist(factor[head])
            alive.append(weakref.ref(model))
            return model

        with (
            patch("src.model.transformer_worker.load_transformer_checkpoint", side_effect=_tracking_loader),
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
        ):
            built = build_embedding_cache(
                "multi_lang", "mbert", torch.device("cpu"), checkpoint_dir=ckpt_dir, batch_size=3
            )

        if built != ["train", "test"]:
            violations.append(
                f"one_specialist_resident_at_a_time: the build must return the splits it wrote, got {built}"
            )
        if any(n > 0 for n in alive_at_load):
            violations.append(
                f"one_specialist_resident_at_a_time: a specialist must be freed before the next one "
                f"loads, live specialists at each load were {alive_at_load}"
            )
        if sorted(loaded_names) != sorted(f"specialist_{h}.pt" for h in heads):
            violations.append(
                f"one_specialist_resident_at_a_time: each specialist must load exactly once for both "
                f"splits, got {loaded_names}"
            )
        row_sums = ds.input_ids.float().sum(dim=1, keepdim=True)
        for split in ("train", "test"):
            cache = torch.load(out_dir / "multi_lang" / "mbert" / f"{split}.pt", weights_only=True)
            for h in heads:
                if not torch.equal(cache["embeddings"][h], row_sums * factor[h]):
                    violations.append(
                        f"one_specialist_resident_at_a_time: {split} {h} embeddings must keep the input "
                        f"row order and come from that head's own specialist"
                    )

        loaded_names.clear()
        with (
            patch("src.model.transformer_worker.load_transformer_checkpoint", side_effect=_tracking_loader),
            patch("src.model.transformer_worker.ProcessedDataset.load", return_value=ds),
        ):
            built = build_embedding_cache("multi_lang", "mbert", torch.device("cpu"), checkpoint_dir=ckpt_dir)
        if built:
            violations.append(
                f"one_specialist_resident_at_a_time: with every split cached the build must return no "
                f"splits, got {built}"
            )
        if loaded_names:
            violations.append(
                f"one_specialist_resident_at_a_time: with every split cached no specialist may be "
                f"loaded, got {loaded_names}"
            )

    if violations:
        raise AssertionError(
            f"Validation def build_embedding_cache failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
