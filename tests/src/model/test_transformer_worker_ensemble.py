"""
Tests for src/model/transformer_worker.py::run_ensemble_trial, _update_pool
(combiner namespace), load_ensemble_checkpoint, and evaluate_ensemble_on_test --
the Option A ensemble-combiner training/scoring layer that consumes cached
specialist embeddings
(see tests/src/model/test_transformer_worker_specialist.py::build_embedding_cache).

Fail-complete convention: every group of test functions that exercised
different scenarios of the SAME production callable is merged into one test
function collecting every failure into `violations` (see tests/README_TESTS.md
and tests/src/etl/test_transform_cleaning.py for the reference shape). A
callable covered by only one scenario in this file (load_ensemble_checkpoint,
evaluate_ensemble_on_test) stays a plain `assert`.

Known limitations
------------------
- `_save_ensemble_if_best` no longer exists -- every checkpoint pool (sh-stage's
  joint encoder, uh1's per-head specialists, uh3's combiner) now shares one
  function, `_update_pool` (+ `PoolEntry`), each call site supplying its own
  filename_prefix/tag_axes. The pool-mechanics tests below call `_update_pool`
  directly with run_ensemble_trial's own shape (`filename_prefix="best_mean"`,
  `tag_axes=("dropout", "batch_size")`, sentinel key `"mean"` in per_head_val --
  there is no per-head axis for a single combiner score) rather than
  duplicating the full margin-eviction mechanics already covered against
  `_update_pool` in test_transformer_worker_trial.py.
- run_ensemble_trial takes a single `TrialRequest`/returns a `TrialOutcome` now
  (see src/schema/trial_request.py) instead of 6+ positional args and a bare
  tuple -- every call site was rewritten to use
  tests/src/model/conftest.py's `build_trial_request`. The `family` positional
  arg the old API took (which embedding cache to read, e.g. "mbert"/"byt5") is
  now `TrialContext.family`, passed via `build_trial_request(..., family=...)`
  -- distinct from `TrialHyperparams.model_name`, which run_ensemble_trial
  never reads (the combiner has no backbone of its own).
- `PoolEntry.val` doesn't exist -- the shared `PoolEntry.per_head_val` dict is
  keyed by the sentinel `"mean"` for a combiner trial (there's no natural
  per-head split for one combiner score), so pool assertions read
  `entry.per_head_val["mean"]`.
- run_ensemble_trial trains only on cached embeddings (EnsembleHierarchicalHead)
  and never touches `_run_family_trial`/a real encoder forward pass, so it does
  NOT hit the `encode_pooled` "last"-pooling bug documented in
  test_transformer_worker_trial.py's module docstring -- these tests run for
  real, unlike run_trial/run_specialist_trial's happy-path tests.
"""

from unittest.mock import patch

import torch

from src.config.etl import ABSENT_LABEL
from src.evaluation.model_test_scoring import evaluate_ensemble_on_test
from src.model.ensemble_base import EnsembleHierarchicalHead
from src.model.transformer_worker import PoolEntry, _update_pool, load_ensemble_checkpoint, run_ensemble_trial
from src.schema.data_models_transformers import EnsembleEmbeddingDataset
from src.schema.mlflow_naming import LANG_ALL, MetricKey
from src.schema.training import EnsembleHeadConfig
from tests.conftest import checked
from tests.src.model.conftest import build_trial_request

# ── run_ensemble_trial (Option A SE1/SE2) ────────────────────────────────────

# EnsembleHeadConfig(corpus="linux_bugs") builds net_l1/net_l2 sized to the real
# corpus vocab (CORPUS_SPECS["linux_bugs"].head_classes - see
# tests/src/model/test_subword_model.py::test_config_valid_linux_bugs), not whatever
# n_classes a fake label set happens to use. class_counts_for() sizes its weight
# tensor to (max(labels_seen) + 1), so the *training* split's labels must reach
# the true max class index at least once, or class_weighted_loss's weight tensor
# ends up shorter than the model's actual output dimension and cross_entropy
# raises. Validation labels have no such constraint (never used to build weights).
_LINUX_BUGS_NUM_L1 = 17
_LINUX_BUGS_NUM_L2 = 73
_LINUX_BUGS_NUM_PRIORITY = 5
_LINUX_BUGS_NUM_FLATTENED = 83


def _small_ensemble_dataset(n=20, h=4, n_classes=3) -> EnsembleEmbeddingDataset:
    return EnsembleEmbeddingDataset(
        embeddings={
            "l1": torch.randn(n, h),
            "l2": torch.randn(n, h),
            "priority": torch.randn(n, h),
            "flattened": torch.randn(n, h),
        },
        labels={
            "l1": torch.tensor([i % n_classes for i in range(n)]),
            "l2": torch.tensor([i % n_classes for i in range(n)]),
            "priority": torch.tensor([i % n_classes for i in range(n)]),
            "flattened": torch.tensor([i % n_classes for i in range(n)]),
            "language_encoded": torch.tensor([i % 2 for i in range(n)]),
        },
    )


def _train_ensemble_dataset(n=100, h=4) -> EnsembleEmbeddingDataset:
    """Full-class-coverage variant for the *training* split, see comment above."""
    return EnsembleEmbeddingDataset(
        embeddings={
            "l1": torch.randn(n, h),
            "l2": torch.randn(n, h),
            "priority": torch.randn(n, h),
            "flattened": torch.randn(n, h),
        },
        labels={
            "l1": torch.tensor([i % _LINUX_BUGS_NUM_L1 for i in range(n)]),
            "l2": torch.tensor([i % _LINUX_BUGS_NUM_L2 for i in range(n)]),
            "priority": torch.tensor([i % _LINUX_BUGS_NUM_PRIORITY for i in range(n)]),
            "flattened": torch.tensor([i % _LINUX_BUGS_NUM_FLATTENED for i in range(n)]),
            "language_encoded": torch.tensor([i % 2 for i in range(n)]),
        },
    )


def test_run_ensemble_trial(tmp_path):
    violations: list[str] = []

    with checked(violations, "linear_arch_happy_path"):
        train_ds, val_ds = _train_ensemble_dataset(), _small_ensemble_dataset(n=10)
        request = build_trial_request(
            {"combiner_arch": "linear", "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 4},
            family="mbert",
            corpus="linux_bugs",
        )
        with patch(
            "src.model.transformer_worker.EnsembleEmbeddingDataset.load",
            side_effect=lambda corpus, family, split, root=None: train_ds if split == "train" else val_ds,
        ):
            outcome = run_ensemble_trial(request)
        for head in ("l1", "l2", "priority", "flattened"):
            if f"f1__{head}__all__m" not in outcome.metrics:
                violations.append(
                    f"linear_arch_happy_path: a linear-combiner ensemble trial on linux_bugs must report "
                    f"f1 for head {head!r}"
                )
        if len(outcome.loss_curve) != 1:
            violations.append(
                f"linear_arch_happy_path: n_epochs=1 must produce exactly one loss_curve entry, "
                f"got {len(outcome.loss_curve)}"
            )

    with checked(violations, "mlp_arch_happy_path"):
        train_ds, val_ds = _train_ensemble_dataset(), _small_ensemble_dataset(n=10)
        request = build_trial_request(
            {
                "combiner_arch": "mlp",
                "combiner_hidden_dim": 16,
                "dropout": 0.1,
                "learning_rate": 1e-3,
                "batch_size": 4,
            },
            family="byt5",
            corpus="linux_bugs",
        )
        with patch(
            "src.model.transformer_worker.EnsembleEmbeddingDataset.load",
            side_effect=lambda corpus, family, split, root=None: train_ds if split == "train" else val_ds,
        ):
            outcome = run_ensemble_trial(request)
        if "f1__l1__all__m" not in outcome.metrics or "f1__l2__all__m" not in outcome.metrics:
            violations.append(
                "mlp_arch_happy_path: an mlp-combiner ensemble trial (byt5) must report f1 for both l1 and l2 heads"
            )

    with checked(violations, "hard_cascade_happy_path"):
        train_ds, val_ds = _train_ensemble_dataset(), _small_ensemble_dataset(n=10)
        request = build_trial_request(
            {
                "combiner_arch": "linear",
                "dropout": 0.1,
                "learning_rate": 1e-3,
                "batch_size": 4,
                "cascade_mode": "hard",
            },
            family="mbert",
            corpus="linux_bugs",
        )
        with patch(
            "src.model.transformer_worker.EnsembleEmbeddingDataset.load",
            side_effect=lambda corpus, family, split, root=None: train_ds if split == "train" else val_ds,
        ):
            outcome = run_ensemble_trial(request)
        if "f1__l1__all__m" not in outcome.metrics or "f1__l2__all__m" not in outcome.metrics:
            violations.append(
                "hard_cascade_happy_path: a hard-cascade ensemble trial must still report f1 for both l1 and l2 heads"
            )

    with checked(violations, "soft_cascade_happy_path"):
        train_ds, val_ds = _train_ensemble_dataset(), _small_ensemble_dataset(n=10)
        request = build_trial_request(
            {
                "combiner_arch": "linear",
                "dropout": 0.1,
                "learning_rate": 1e-3,
                "batch_size": 4,
                "cascade_mode": "soft",
            },
            family="mbert",
            corpus="linux_bugs",
        )
        with patch(
            "src.model.transformer_worker.EnsembleEmbeddingDataset.load",
            side_effect=lambda corpus, family, split, root=None: train_ds if split == "train" else val_ds,
        ):
            outcome = run_ensemble_trial(request)
        if "f1__l1__all__m" not in outcome.metrics or "f1__l2__all__m" not in outcome.metrics:
            violations.append(
                "soft_cascade_happy_path: a soft-cascade ensemble trial must still report f1 for both l1 and l2 heads"
            )

    with checked(violations, "absent_label_excluded_from_metrics"):
        # The combiner validates on training rows no specialist saw (never on the test split):
        # rows 80-99 are unseen here and carry no l1 label, so validation has none for l1.
        train_ds = _train_ensemble_dataset()
        seen = torch.ones(len(train_ds), dtype=torch.bool)
        seen[80:] = False
        train_ds.seen_by_specialist = seen
        train_ds.labels["l1"][80:] = ABSENT_LABEL
        request = build_trial_request(
            {"combiner_arch": "linear", "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 4},
            family="mbert",
            corpus="linux_bugs",
        )
        with (
            patch("src.model.transformer_worker._MIN_COMBINER_ROWS", 10),
            patch(
                "src.model.transformer_worker.EnsembleEmbeddingDataset.load",
                side_effect=lambda corpus, family, split, root=None: train_ds,
            ),
        ):
            outcome = run_ensemble_trial(request)
        if "f1__l1__all__m" in outcome.metrics:
            violations.append(
                "absent_label_excluded_from_metrics: a head with ABSENT_LABEL on every validation row must "
                "be excluded from the reported metrics, not scored on garbage"
            )
        if "f1__l2__all__m" not in outcome.metrics:
            violations.append(
                "absent_label_excluded_from_metrics: an unaffected head (l2) must still report its f1 "
                "metric normally"
            )

    with checked(violations, "saves_checkpoint_when_improved"):
        case_dir = tmp_path / "saves_checkpoint_when_improved"
        case_dir.mkdir()
        train_ds, val_ds = _train_ensemble_dataset(), _small_ensemble_dataset(n=10)
        pool: list[PoolEntry] = []
        request = build_trial_request(
            {"combiner_arch": "linear", "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 4},
            family="mbert",
            corpus="linux_bugs",
            checkpoint_dir=case_dir,
        )
        with patch(
            "src.model.transformer_worker.EnsembleEmbeddingDataset.load",
            side_effect=lambda corpus, family, split, root=None: train_ds if split == "train" else val_ds,
        ):
            run_ensemble_trial(request, pool=pool)
        if not list(case_dir.glob("best_mean__*.pt")):
            violations.append(
                "saves_checkpoint_when_improved: an ensemble trial with checkpoint_dir/pool set and an "
                "empty pool must save a best_mean__*.pt checkpoint"
            )
        if not pool or pool[0].per_head_val["mean"] <= -1.0:
            violations.append(
                "saves_checkpoint_when_improved: the pool must record a real f1 score, not the "
                "sentinel/absent state"
            )

    with checked(violations, "multi_lang_uses_flat_heads"):
        # multi_lang's combiner predicts type/priority/queue, not l1/l2.
        n = 20
        ds = EnsembleEmbeddingDataset(
            embeddings={h: torch.randn(n, 4) for h in ("type", "priority", "queue")},
            labels={
                "type": torch.tensor([i % 4 for i in range(n)]),
                "priority": torch.tensor([i % 3 for i in range(n)]),
                "queue": torch.tensor([i % 10 for i in range(n)]),
            },
        )
        request = build_trial_request(
            {"combiner_arch": "linear", "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 4},
            family="mbert",
            corpus="multi_lang",
        )
        with patch(
            "src.model.transformer_worker.EnsembleEmbeddingDataset.load",
            return_value=ds,
        ):
            outcome = run_ensemble_trial(request)
        # Per-head f1 keys only - excludes the global aggregate and the
        # per-language breakdown accumulate_lang_metrics also contributes
        # ("f1__{head}__{code}__m", e.g. "f1__type__de__m"), which is
        # intentional (see that function's own docstring), not part of what
        # this case is checking (the head set itself).
        heads = {
            mk.head
            for k in outcome.metrics
            if (mk := MetricKey.parse(k)) is not None
            and mk.base == "f1"
            and mk.lang == LANG_ALL
            and mk.head != "global"
        }
        if heads != {"type", "priority", "queue"}:
            violations.append(
                f"multi_lang_uses_flat_heads: multi_lang's combiner must predict exactly the flat heads "
                f"(type/priority/queue), not linux_bugs' hierarchical l1/l2, got {heads!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def run_ensemble_trial failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _update_pool (uh3 combiner namespace) ────────────────────────────────────


def _combiner_hp(dropout=0.1, batch_size=4):
    """Every real hp dict at uh3 carries these two: _update_pool tags each pool
    entry's filename by them (see src/model/transformer_worker.py's _pool_tag)."""
    return {"combiner_arch": "linear", "dropout": dropout, "batch_size": batch_size}


_COMBINER_TAG_AXES = ("dropout", "batch_size")


def test_update_pool_combiner(tmp_path):
    violations: list[str] = []

    with checked(violations, "saves_below_pool_size_regardless_of_value"):
        # Below _POOL_SIZE, every trial is saved unconditionally - see the
        # matching specialist-pool test for why (no "worst" to compare against yet).
        case_dir = tmp_path / "saves_below_pool_size"
        case_dir.mkdir()
        head = torch.nn.Linear(2, 2)
        pool: list[PoolEntry] = []
        _update_pool(
            head.state_dict, {"mean": 0.1}, _combiner_hp(), {}, pool, case_dir, "best_mean", _COMBINER_TAG_AXES
        )
        if len(pool) != 1:
            violations.append(
                f"saves_below_pool_size_regardless_of_value: the first trial must always be added to an "
                f"empty pool, got pool size {len(pool)}"
            )
        if not list(case_dir.glob("best_mean__*.pt")):
            violations.append(
                "saves_below_pool_size_regardless_of_value: a saved pool entry must produce a "
                "best_mean__*.pt file"
            )

    with checked(violations, "evicts_worst_when_full_and_improved"):
        case_dir = tmp_path / "evicts_worst"
        case_dir.mkdir()
        head = torch.nn.Linear(2, 2)
        pool = []
        for val in (0.3, 0.4, 0.5):  # fills the pool to _POOL_SIZE=3
            _update_pool(
                head.state_dict, {"mean": val}, _combiner_hp(), {}, pool, case_dir, "best_mean", _COMBINER_TAG_AXES
            )
        worst_path = min(pool, key=lambda e: e.per_head_val["mean"]).path

        _update_pool(
            head.state_dict, {"mean": 0.9}, _combiner_hp(), {}, pool, case_dir, "best_mean", _COMBINER_TAG_AXES
        )

        if len(pool) != 3:
            violations.append(
                f"evicts_worst_when_full_and_improved: the pool must stay bounded at _POOL_SIZE after an "
                f"eviction, got {len(pool)}"
            )
        vals = [e.per_head_val["mean"] for e in pool]
        if 0.9 not in vals:
            violations.append("evicts_worst_when_full_and_improved: a confidently-better trial (0.9) must be added")
        if 0.3 in vals:
            violations.append(
                "evicts_worst_when_full_and_improved: the pool's worst entry (0.3) must be evicted to make room"
            )
        if worst_path.exists():
            violations.append(
                "evicts_worst_when_full_and_improved: an evicted pool entry's checkpoint file must be "
                "deleted, not just forgotten"
            )

    with checked(violations, "no_save_when_full_and_within_margin"):
        case_dir = tmp_path / "no_save_within_margin"
        case_dir.mkdir()
        head = torch.nn.Linear(2, 2)
        pool = []
        for val in (0.3, 0.4, 0.5):
            _update_pool(
                head.state_dict, {"mean": val}, _combiner_hp(), {}, pool, case_dir, "best_mean", _COMBINER_TAG_AXES
            )
        files_before = set(case_dir.glob("best_mean__*.pt"))

        _update_pool(
            head.state_dict, {"mean": 0.30001}, _combiner_hp(), {}, pool, case_dir, "best_mean", _COMBINER_TAG_AXES
        )

        if [e.per_head_val["mean"] for e in pool] != [0.3, 0.4, 0.5]:
            violations.append(
                "no_save_when_full_and_within_margin: a trial barely inside the eviction margin must not "
                "displace the pool"
            )
        if set(case_dir.glob("best_mean__*.pt")) != files_before:
            violations.append(
                "no_save_when_full_and_within_margin: no new file may be written when the pool rejects the trial"
            )

    if violations:
        raise AssertionError(
            f"Validation def _update_pool (combiner namespace) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── load_ensemble_checkpoint / evaluate_ensemble_on_test ─────────────────────


def test_load_ensemble_checkpoint_round_trips_state_dict(tmp_path):
    cfg = EnsembleHeadConfig(corpus="linux_bugs", combiner_arch="linear")
    head = EnsembleHierarchicalHead(hidden_sizes=4, cfg=cfg)
    head.eval()  # dropout(p=0.1) is on by default in train() mode - two
    # separate forward() calls (original vs. reloaded) would then differ from
    # independent dropout masks alone, unrelated to what this test checks
    # (state_dict round-trip fidelity).
    hp = {"combiner_arch": "linear", "combiner_hidden_dim": 256, "dropout": 0.1}
    ckpt = tmp_path / "best_mean.pt"
    torch.save({"state_dict": head.state_dict(), "metrics": {}, "hp": hp}, ckpt)

    loaded = load_ensemble_checkpoint(ckpt, corpus="linux_bugs", hidden_size=4)
    loaded.eval()
    embs = {h: torch.randn(2, 4) for h in ("l1", "l2", "priority", "flattened")}
    out_original = head(embs)
    out_loaded = loaded(embs)
    assert torch.allclose(out_original["l2"], out_loaded["l2"]), "a reloaded checkpoint's state_dict must reproduce the original head's forward output exactly"


def test_evaluate_ensemble_on_test_scores_cached_test_split(tmp_path, monkeypatch):
    cfg = EnsembleHeadConfig(corpus="linux_bugs", combiner_arch="linear")
    head = EnsembleHierarchicalHead(hidden_sizes=4, cfg=cfg)
    hp = {"combiner_arch": "linear", "combiner_hidden_dim": 256, "dropout": 0.1}
    ckpt = tmp_path / "best_mean.pt"
    torch.save({"state_dict": head.state_dict(), "metrics": {}, "hp": hp}, ckpt)

    test_ds = _small_ensemble_dataset(n=8, h=4)
    with (
        patch("src.model.transformer_worker.build_embedding_cache"),
        patch(
            "src.model.transformer_worker.EnsembleEmbeddingDataset.load",
            return_value=test_ds,
        ),
    ):
        metrics = evaluate_ensemble_on_test("mbert", "linux_bugs", ckpt, torch.device("cpu"))
    assert (
        "f1__l1__all__m" in metrics
        and "f1__l2__all__m" in metrics
        and "f1__priority__all__m" in metrics
        and "f1__flattened__all__m" in metrics
    ), "scoring the cached test split must report f1 for all four linux_bugs heads (l1, l2, priority, flattened)"
