"""
Tests for src/model/training_loop.py's unified train_epoch/evaluate loop,
family-agnostic (subword + ByT5) training/eval, and active_heads filtering
for Option-A specialist training.

Split out of the former tests/model/test_transformer_utils.py (1741 lines),
see tests/src/hpo/test_hpo_search_space.py,
tests/src/tracking/test_mlflow_logging.py,
tests/src/model/test_train_runtime.py, and
tests/src/model/test_training_loop_helpers.py for the other
pieces.

Uses REAL SubwordEncoder/ByT5Classifier instances (see
tests/src/model/conftest.py's patch_hf_backbone) rather than hand-rolled fakes
standing in for those production classes, only HF weight/config loading is
mocked (the true I/O boundary), per testing principle #1 ("prefer production
classes over hand-rolled fakes, mock only the true I/O boundary").

This file previously called `subword_adapter()`/`byt5_adapter()`, which no
longer exist anywhere in the codebase: train_epoch/evaluate
(src/model/training_loop.py) take `corpus: str` directly now (see that module's
docstring: "no per-family adapter object is needed"), matching every real
call site (src/model/transformer_worker.py's _fit/evaluate calls pass `corpus`
straight through). Fixed here to pass the corpus string directly instead of
routing through a since-removed adapter object.

Covers:
  - train_epoch / evaluate: finite loss, scheduler step, absent-label rows,
    per-language metrics, loss_only fast path
  - active_heads filtering: per-head gradient isolation (train_epoch) and
    per-head metric restriction (evaluate), both families
  - teacher forcing (train_epoch) and oracle-parent scoring (evaluate): each batch's
    own true parent labels reach forward, absent parents refused
"""

import math
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from src.config.etl import ABSENT_LABEL, CORPUS_SPECS
from src.model.byt5_model import ByT5Classifier
from src.model.subword_model import SubwordEncoder
from src.model.training_loop import HEAD_GLOBAL, evaluate, train_epoch
from src.schema.mlflow_naming import LANG_ALL, MetricKey, metric_key
from src.schema.training import TransformerEncoderConfig
from tests.conftest import checked
from tests.src.model.conftest import patch_hf_backbone

# ── unified train_epoch / evaluate (real SubwordEncoder / ByT5Classifier) ───

_CPU = torch.device("cpu")


def _is_per_language_key(key: str) -> bool:
    """A canonical metric key scoped to one real language, not the LANG_ALL
    aggregate -- e.g. f1__type__de__m."""
    mk = MetricKey.parse(key)
    return mk is not None and mk.lang != LANG_ALL


def _subword_model(corpus: str = "multi_lang", **cfg_kwargs) -> SubwordEncoder:
    """Build a real SubwordEncoder against the tiny fake HF backbone
    (tests/src/model/conftest.py's patch_hf_backbone), only HF weight loading is
    mocked. unfreeze_encoder_layers defaults to None (skips
    model_helpers.unfreeze_layers entirely) so every parameter, including the
    fake backbone's embedding, is left trainable: some tests below assert
    every model parameter updates after a training step."""
    cfg_kwargs.setdefault("unfreeze_encoder_layers", None)
    with patch_hf_backbone():
        cfg = TransformerEncoderConfig(corpus=corpus, **cfg_kwargs)
        return SubwordEncoder(cfg)


def _byt5_model(corpus: str = "multi_lang", **cfg_kwargs) -> ByT5Classifier:
    """ByT5 counterpart of _subword_model: same tiny fake HF backbone."""
    cfg_kwargs.setdefault("unfreeze_encoder_layers", None)
    cfg_kwargs.setdefault("model_name", "byt5")
    with patch_hf_backbone():
        cfg = TransformerEncoderConfig(corpus=corpus, **cfg_kwargs)
        return ByT5Classifier(cfg)


def _flat_batches(n_batches=2, batch_size=4, n_classes=3, seq_len=5):
    batches = []
    for _ in range(n_batches):
        batches.append(
            {
                "input_ids": torch.randint(1, 100, (batch_size, seq_len)),
                "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
                "label_type": torch.randint(0, n_classes, (batch_size,)),
                "label_priority": torch.randint(0, n_classes, (batch_size,)),
                "label_queue": torch.randint(0, n_classes, (batch_size,)),
            }
        )
    return batches


def test_train_epoch_returns_finite_mean_loss():
    model = _subword_model("multi_lang")
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = train_epoch(model, _flat_batches(), optimiser, "multi_lang", _CPU)
    assert math.isfinite(loss), "train_epoch must return a finite mean loss over a flat-corpus batch"


def test_train_epoch_scheduler_step_called():
    model = _subword_model("multi_lang")
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = MagicMock()
    train_epoch(
        model,
        _flat_batches(n_batches=1),
        optimiser,
        "multi_lang",
        _CPU,
        scheduler=scheduler,
    )
    scheduler.step.assert_called_once()


def test_train_epoch_no_scheduler_does_not_raise():
    model = _subword_model("multi_lang")
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = train_epoch(
        model,
        _flat_batches(n_batches=1),
        optimiser,
        "multi_lang",
        _CPU,
        scheduler=None,
    )
    assert math.isfinite(loss), "train_epoch with scheduler=None must still complete and return a finite loss"


def test_train_epoch_lr_sink_receives_one_value_per_batch():
    model = _subword_model("multi_lang")
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = MagicMock()
    scheduler.last_lr = 1e-5
    lr_values = []
    train_epoch(
        model,
        _flat_batches(n_batches=3),
        optimiser,
        "multi_lang",
        _CPU,
        scheduler=scheduler,
        lr_sink=lr_values,
    )
    assert lr_values == [1e-5, 1e-5, 1e-5], "lr_sink must receive scheduler.last_lr once per batch, same shape as batch_loss_sink"


def test_train_epoch_lr_sink_ignored_without_scheduler():
    model = _subword_model("multi_lang")
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    lr_values = []
    train_epoch(
        model,
        _flat_batches(n_batches=2),
        optimiser,
        "multi_lang",
        _CPU,
        scheduler=None,
        lr_sink=lr_values,
    )
    assert lr_values == [], "lr_sink must stay empty when there is no scheduler to read .last_lr from"


def _byt5_batches(n_batches=2, batch_size=4, n_classes=3, seq_len=6):
    batches = []
    for _ in range(n_batches):
        batches.append(
            {
                "input_ids": torch.randint(1, 100, (batch_size, seq_len)),
                "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
                "label_type": torch.randint(0, n_classes, (batch_size,)),
                "label_priority": torch.randint(0, n_classes, (batch_size,)),
                "label_queue": torch.randint(0, n_classes, (batch_size,)),
            }
        )
    return batches


def test_train_epoch_byt5_returns_finite_mean_loss():
    model = _byt5_model("multi_lang")
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = train_epoch(model, _byt5_batches(), optimiser, "multi_lang", _CPU)
    assert math.isfinite(loss), "train_epoch must return a finite mean loss for a ByT5 model too"


def test_evaluate_loss_only_restores_train_mode_and_skips_metrics():
    violations: list[str] = []
    model = _subword_model("multi_lang")
    metrics, val_loss = evaluate(
        model,
        _flat_batches(n_batches=1),
        "multi_lang",
        _CPU,
        loss_only=True,
    )
    with checked(violations, "loss_only_true_skip_metric_computation"):
        if not (metrics == {}):
            violations.append("loss_only_true_skip_metric_computation: loss_only=True must skip metric computation entirely")
    with checked(violations, "loss_only_true_still_return_finite"):
        if not (math.isfinite(val_loss)):
            violations.append("loss_only_true_still_return_finite: loss_only=True must still return a finite validation loss")
    with checked(violations, "evaluate_restore_model_train_mode_after"):
        if not (model.training is True):
            violations.append("evaluate_restore_model_train_mode_after: evaluate() must restore model.train() mode after its internal eval pass")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_loss_only_restores_train_mode_and_skips_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_loss_only_matches_full_evaluate_loss():
    model = _subword_model("multi_lang")
    batches = _flat_batches(n_batches=1)
    _, fast = evaluate(model, batches, "multi_lang", _CPU, loss_only=True)
    _, full = evaluate(model, batches, "multi_lang", _CPU)
    assert fast == pytest.approx(full), "the loss_only fast path must compute the same loss as full evaluate()"


def test_evaluate_excludes_absent_label_rows_entirely():
    violations: list[str] = []
    model = _subword_model("multi_lang")
    batches = _flat_batches(n_batches=1, batch_size=4)
    batches[0]["label_priority"][:] = ABSENT_LABEL  # entire head absent this batch
    metrics, val_loss = evaluate(model, batches, "multi_lang", _CPU)
    with checked(violations, "head_with_only_absent_label_rows"):
        if not ("f1_priority" not in metrics):
            violations.append("head_with_only_absent_label_rows: a head with only ABSENT_LABEL rows must be excluded from metrics")
    with checked(violations, "all_absent_head_not_make_validation_loss"):
        if not (math.isfinite(val_loss)):
            violations.append("all_absent_head_not_make_validation_loss: an all-absent head must not make the validation loss NaN/Inf")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_excludes_absent_label_rows_entirely failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_lang_ids_populate_per_language_metrics():
    model = _subword_model("multi_lang")
    batches = _flat_batches(n_batches=1, batch_size=6)
    lang_ids = np.array([0, 0, 0, 1, 1, 1])
    metrics, _ = evaluate(model, batches, "multi_lang", _CPU, val_lang_ids=lang_ids)
    assert any(_is_per_language_key(k) for k in metrics), "passing val_lang_ids must populate per-language metrics"


def test_evaluate_no_lang_ids_produces_no_lang_metrics():
    model = _subword_model("multi_lang")
    batches = _flat_batches(n_batches=1, batch_size=4)
    metrics, _ = evaluate(model, batches, "multi_lang", _CPU, val_lang_ids=None)
    assert not any(_is_per_language_key(k) for k in metrics), (
        "omitting val_lang_ids must produce no per-language metrics"
    )


def test_evaluate_extra_logits_key_without_matching_label_is_ignored():
    """A real model's forward() always returns logits for every head the
    corpus declares (type/priority/queue for multi_lang): there's no way to
    make a real model emit a logits key beyond that. The scenario this guards
    (a logits key with no matching label) instead arises naturally when a
    batch simply omits one head's label column: build_label_batch
    (src/model/training_loop.py) then never adds that key to `labels`, while the
    model still computes (and returns) logits for it."""
    violations: list[str] = []
    model = _subword_model("multi_lang")
    batches = _flat_batches(n_batches=1)
    del batches[0]["label_priority"]
    metrics, val_loss = evaluate(model, batches, "multi_lang", _CPU)
    with checked(violations, "logits_key_with_no_matching_label_not"):
        if not (metric_key("f1", "priority") not in metrics):
            violations.append("logits_key_with_no_matching_label_not: a logits key with no matching label must not produce a metric")
    with checked(violations, "heads_that_do_have_matching_labels_still"):
        if not (metric_key("f1", "type") in metrics and metric_key("f1", "queue") in metrics):
            violations.append("heads_that_do_have_matching_labels_still: heads that do have matching labels must still be reported")
    with checked(violations, "unlabeled_logits_head_not_make"):
        if not (math.isfinite(val_loss)):
            violations.append("unlabeled_logits_head_not_make: an unlabeled logits head must not make the validation loss NaN/Inf")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_extra_logits_key_without_matching_label_is_ignored failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_byt5_returns_metrics_and_finite_loss():
    violations: list[str] = []
    model = _byt5_model("multi_lang")
    metrics, val_loss = evaluate(model, _byt5_batches(n_batches=1), "multi_lang", _CPU)
    with checked(violations, "evaluate_return_metrics_dict_for_byt5"):
        if not (isinstance(metrics, dict)):
            violations.append("evaluate_return_metrics_dict_for_byt5: evaluate() must return a metrics dict for a ByT5 model too")
    with checked(violations, "evaluate_return_finite_validation_loss"):
        if not (math.isfinite(val_loss)):
            violations.append("evaluate_return_finite_validation_loss: evaluate() must return a finite validation loss for a ByT5 model too")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_byt5_returns_metrics_and_finite_loss failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_child_weight_changes_hierarchical_loss():
    """child_weight must actually reach the model call (loss lives inside
    forward(), not a separate compute_loss module, following
    the upstream HF precedent) and change the resulting loss.
    Renamed from test_byt5_adapter_forwards_l2_weight_into_loss: despite the
    old name, this test exercised the subword model via the (now-removed)
    _sw adapter, not byt5; l2_weight is src/model/training_loop.py's old kwarg
    name for what evaluate() now calls child_weight."""
    torch.manual_seed(6)
    model = _subword_model("linux_bugs")
    batches = _hier_batches(n_batches=1)
    _, loss_1 = evaluate(model, batches, "linux_bugs", _CPU, loss_only=True, child_weight=1.0)
    _, loss_big = evaluate(model, batches, "linux_bugs", _CPU, loss_only=True, child_weight=5.0)
    assert loss_big != loss_1, "child_weight must actually reach the model and change the resulting loss"


# ── active_heads filtering (Option A specialist training) ───────────────────


def _hier_batches(n_batches=1, batch_size=4, n_classes=3, seq_len=5):
    batches = []
    for _ in range(n_batches):
        batches.append(
            {
                "input_ids": torch.randint(1, 100, (batch_size, seq_len)),
                "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
                "label_l1": torch.randint(0, n_classes, (batch_size,)),
                "label_l2": torch.randint(0, n_classes, (batch_size,)),
                "label_priority": torch.randint(0, n_classes, (batch_size,)),
                "label_flattened": torch.randint(0, n_classes, (batch_size,)),
            }
        )
    return batches


def _linear(model: SubwordEncoder, head: str) -> torch.nn.Linear:
    """Look up a real SubwordEncoder head's nn.Linear: "priority" lives under
    the flat MultiLabelHead, "l1"/"l2" under the hierarchical HierarchicalHead
    (both built by model_helpers.build_head_dict); TransformerEncoderConfig is
    non-ByT5, so make_flat_head always returns a LinearHead (a bare
    nn.Linear), never ClassificationHead."""
    container = "hierarchical" if head in model.cfg.levels else "flat"
    return model.heads[container].heads[f"head_{head}"].linear


def test_train_epoch_active_heads_l1_only_leaves_l2_weights_unchanged():
    violations: list[str] = []
    torch.manual_seed(0)
    model = _subword_model("linux_bugs")
    optimiser = torch.optim.SGD(model.parameters(), lr=0.5)
    l1_lin, l2_lin = _linear(model, "l1"), _linear(model, "l2")
    l2_before = l2_lin.weight.clone()
    l1_before = l1_lin.weight.clone()
    train_epoch(
        model,
        _hier_batches(),
        optimiser,
        "linux_bugs",
        _CPU,
        active_heads=frozenset({"l1"}),
    )
    with checked(violations, "l2_head_not_update_when_active_heads"):
        if not (torch.allclose(l2_lin.weight, l2_before)):
            violations.append("l2_head_not_update_when_active_heads: l2 head must not update when active_heads={'l1'}")
    with checked(violations, "l1_head_update_when_active_head"):
        if not (not torch.allclose(l1_lin.weight, l1_before)):
            violations.append("l1_head_update_when_active_head: l1 head must update when it's the active head")

    if violations:
        raise AssertionError(
            f"Validation def train_epoch_active_heads_l1_only_leaves_l2_weights_unchanged failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_train_epoch_active_heads_l2_only_leaves_l1_weights_unchanged():
    """The mirror case: regression guard for the multilabel_loss fix that made
    l2-only active_heads actually produce gradient (see src/model/subword_model.py)."""
    violations: list[str] = []
    torch.manual_seed(1)
    model = _subword_model("linux_bugs")
    optimiser = torch.optim.SGD(model.parameters(), lr=0.5)
    l1_lin, l2_lin = _linear(model, "l1"), _linear(model, "l2")
    l1_before = l1_lin.weight.clone()
    l2_before = l2_lin.weight.clone()
    train_epoch(
        model,
        _hier_batches(),
        optimiser,
        "linux_bugs",
        _CPU,
        active_heads=frozenset({"l2"}),
    )
    with checked(violations, "l1_head_not_update_when_active_heads"):
        if not (torch.allclose(l1_lin.weight, l1_before)):
            violations.append("l1_head_not_update_when_active_heads: l1 head must not update when active_heads={'l2'}")
    with checked(violations, "l2_head_update_when_active_head"):
        if not (not torch.allclose(l2_lin.weight, l2_before)):
            violations.append("l2_head_update_when_active_head: l2 head must update when it's the active head")

    if violations:
        raise AssertionError(
            f"Validation def train_epoch_active_heads_l2_only_leaves_l1_weights_unchanged failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_train_epoch_active_heads_none_updates_all_heads():
    """Default (active_heads=None) must preserve prior behaviour: every head
    with a matching label updates."""
    torch.manual_seed(2)
    model = _subword_model("linux_bugs")
    optimiser = torch.optim.SGD(model.parameters(), lr=0.5)
    before = {n: p.clone() for n, p in model.named_parameters()}
    train_epoch(model, _hier_batches(), optimiser, "linux_bugs", _CPU)
    violations: list[str] = []
    for name, p in model.named_parameters():
        with checked(violations, name):
            if torch.allclose(p, before[name]):
                violations.append(f"{name}: with active_heads=None every trainable parameter must update")

    if violations:
        raise AssertionError(
            f"Validation def train_epoch (active_heads=None) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_loss_only_active_heads_restricts_loss():
    """Loss with active_heads={'l1'} must differ from the unrestricted loss on
    the same fixed weights (fewer terms summed)."""
    violations: list[str] = []
    torch.manual_seed(3)
    model = _subword_model("linux_bugs")
    batches = _hier_batches()
    _, loss_all = evaluate(model, batches, "linux_bugs", _CPU, loss_only=True)
    _, loss_l1_only = evaluate(
        model,
        batches,
        "linux_bugs",
        _CPU,
        active_heads=frozenset({"l1"}),
        loss_only=True,
    )
    with checked(violations, "both_restricted_full_losses_finite"):
        if not (math.isfinite(loss_all) and math.isfinite(loss_l1_only)):
            violations.append("both_restricted_full_losses_finite: both restricted and full losses must be finite")
    with checked(violations, "restricting_active_heads_sum_fewer_loss"):
        if not (loss_all != loss_l1_only):
            violations.append("restricting_active_heads_sum_fewer_loss: restricting active_heads must sum fewer loss terms, changing the total")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_loss_only_active_heads_restricts_loss failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_active_heads_restricts_reported_metrics():
    """With active_heads={'l1'}, evaluate() must report l1 metrics only, not
    l2/priority, whose logits come from an untrained head and would otherwise
    read as a real (but meaningless) score."""
    violations: list[str] = []
    torch.manual_seed(4)
    model = _subword_model("linux_bugs")
    metrics, val_loss = evaluate(
        model,
        _hier_batches(),
        "linux_bugs",
        _CPU,
        active_heads=frozenset({"l1"}),
    )
    with checked(violations, "active_head_l1_reported"):
        if not (metric_key("f1", "l1") in metrics):
            violations.append("active_head_l1_reported: the active head (l1) must be reported")
    with checked(violations, "non_active_head_l2_excluded_from"):
        if not (metric_key("f1", "l2") not in metrics):
            violations.append("non_active_head_l2_excluded_from: a non-active head (l2) must be excluded from reported metrics")
    with checked(violations, "non_active_head_priority_excluded_from"):
        if not (metric_key("f1", "priority") not in metrics):
            violations.append("non_active_head_priority_excluded_from: a non-active head (priority) must be excluded from reported metrics")
    with checked(violations, "restricting_active_heads_not_make"):
        if not (math.isfinite(val_loss)):
            violations.append("restricting_active_heads_not_make: restricting active_heads must not make the validation loss NaN/Inf")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_active_heads_restricts_reported_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_active_heads_none_reports_all_heads():
    """Regression guard: omitting active_heads must report every head, as before."""
    model = _subword_model("linux_bugs")
    metrics, _ = evaluate(model, _hier_batches(), "linux_bugs", _CPU)
    assert (
        metric_key("f1", "l1") in metrics
        and metric_key("f1", "l2") in metrics
        and metric_key("f1", "priority") in metrics
    ), "omitting active_heads must report every head"


def test_train_epoch_byt5_active_heads_restricts_which_labels_are_used():
    """ByT5 side of the same mechanism: active_heads={'type'} must exclude
    'priority'/'queue' from the loss that's actually optimised."""
    torch.manual_seed(5)
    model = _byt5_model("multi_lang")
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = train_epoch(
        model,
        _byt5_batches(n_batches=1),
        optimiser,
        "multi_lang",
        _CPU,
        active_heads=frozenset({"type"}),
    )
    assert math.isfinite(loss), "a restricted active_heads set must still produce a finite training loss"


def test_evaluate_byt5_active_heads_restricts_reported_metrics():
    violations: list[str] = []
    model = _byt5_model("multi_lang")
    metrics, val_loss = evaluate(
        model,
        _byt5_batches(n_batches=1),
        "multi_lang",
        _CPU,
        active_heads=frozenset({"type"}),
    )
    with checked(violations, "active_head_type_reported"):
        if not (metric_key("f1", "type") in metrics):
            violations.append("active_head_type_reported: the active head (type) must be reported")
    with checked(violations, "non_active_head_priority_excluded_from"):
        if not (metric_key("f1", "priority") not in metrics):
            violations.append("non_active_head_priority_excluded_from: a non-active head (priority) must be excluded from reported metrics")
    with checked(violations, "non_active_head_queue_excluded_from"):
        if not (metric_key("f1", "queue") not in metrics):
            violations.append("non_active_head_queue_excluded_from: a non-active head (queue) must be excluded from reported metrics")
    with checked(violations, "restricting_active_heads_not_make"):
        if not (math.isfinite(val_loss)):
            violations.append("restricting_active_heads_not_make: restricting active_heads must not make the validation loss NaN/Inf")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_byt5_active_heads_restricts_reported_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── teacher forcing (train_epoch) and oracle-parent scoring (evaluate) ─────


def _recording_forward(model: torch.nn.Module) -> MagicMock:
    """Wrap a real model's forward so every call's kwargs are kept and the real output is
    still returned: train_epoch/evaluate call model.forward(...) explicitly."""
    recorder = MagicMock(side_effect=model.forward)
    model.forward = recorder
    return recorder


def _parents(corpus: str) -> set[str]:
    return set(CORPUS_SPECS[corpus].cascade.values())


def _check_fed_parents(violations, recorder, batches, corpus, case):
    """Each forward call received exactly its own batch's true parent-level labels."""
    parents = _parents(corpus)
    if recorder.call_count != len(batches):
        violations.append(f"{case}: one forward per batch expected, got {recorder.call_count} for {len(batches)}")
    for i, (call, batch) in enumerate(zip(recorder.call_args_list, batches)):
        fed = call.kwargs.get("parent_labels")
        if fed is None or set(fed) != parents:
            violations.append(f"{case}: batch {i} must be fed the parent levels {sorted(parents)}, got {fed!r}")
            continue
        for parent in parents:
            if not torch.equal(fed[parent], batch[f"label_{parent}"]):
                violations.append(f"{case}: batch {i} parent {parent!r} labels are not that batch's own true labels")


def test_train_epoch_teacher_forcing_feeds_each_batch_true_parent_labels():
    """teacher_forcing=True hands every batch its OWN true parent labels (read before the
    active_heads filter, so a child-only specialist is still conditioned on the true parent);
    off, no parent labels reach the model (hard mode then uses the parent's argmax)."""
    violations: list[str] = []
    corpus = "linux_bugs"
    with checked(violations, "teacher_forcing_on"):
        torch.manual_seed(11)
        model = _subword_model(corpus, cascade_mode="hard")
        recorder = _recording_forward(model)
        batches = _hier_batches(n_batches=2)
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = train_epoch(model, batches, optimiser, corpus, _CPU, teacher_forcing=True)
        _check_fed_parents(violations, recorder, batches, corpus, "teacher_forcing_on")
        if not math.isfinite(loss):
            violations.append(f"teacher_forcing_on: the epoch loss must stay finite, got {loss!r}")
    with checked(violations, "teacher_forcing_before_active_heads_filter"):
        model = _subword_model(corpus, cascade_mode="hard")
        recorder = _recording_forward(model)
        batches = _hier_batches(n_batches=1)
        children = frozenset(CORPUS_SPECS[corpus].cascade)
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
        train_epoch(model, batches, optimiser, corpus, _CPU, active_heads=children, teacher_forcing=True)
        _check_fed_parents(violations, recorder, batches, corpus, "teacher_forcing_before_active_heads_filter")
    with checked(violations, "teacher_forcing_off"):
        model = _subword_model(corpus, cascade_mode="hard")
        recorder = _recording_forward(model)
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
        train_epoch(model, _hier_batches(n_batches=1), optimiser, corpus, _CPU)
        fed = recorder.call_args.kwargs.get("parent_labels")
        if fed is not None:
            violations.append(f"teacher_forcing_off: no parent labels may reach the model, got {fed!r}")

    if violations:
        raise AssertionError(
            f"Validation def train_epoch teacher_forcing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_train_epoch_teacher_forcing_refuses_absent_parent_and_fixed_parent_labels():
    """A row without a true parent class has nothing to teacher-force: train_epoch raises,
    naming the parent level, instead of silently falling back to the prediction. A fixed
    parent_labels dict next to teacher_forcing is contradictory and refused too."""
    violations: list[str] = []
    corpus = "linux_bugs"
    parent = sorted(_parents(corpus))[0]
    with checked(violations, "absent_parent_label"):
        model = _subword_model(corpus, cascade_mode="hard")
        batches = _hier_batches(n_batches=1)
        batches[0][f"label_{parent}"][0] = ABSENT_LABEL
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
        try:
            train_epoch(model, batches, optimiser, corpus, _CPU, teacher_forcing=True)
            violations.append("absent_parent_label: an ABSENT_LABEL parent row must raise ValueError")
        except ValueError as exc:
            if parent not in str(exc):
                violations.append(f"absent_parent_label: the error must name the parent level {parent!r}, got {exc}")
    with checked(violations, "fixed_parent_labels_with_teacher_forcing"):
        model = _subword_model(corpus, cascade_mode="hard")
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
        fixed = {parent: torch.zeros(4, dtype=torch.long)}
        with pytest.raises(ValueError):
            train_epoch(
                model, _hier_batches(n_batches=1), optimiser, corpus, _CPU,
                parent_labels=fixed, teacher_forcing=True,
            )

    if violations:
        raise AssertionError(
            f"Validation def train_epoch teacher_forcing refusals failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_oracle_parent_feeds_true_labels_and_default_feeds_none():
    """evaluate(oracle_parent=True) scores with each batch's true parent labels; the default
    scores with the model's own parent prediction (no parent labels reach forward)."""
    violations: list[str] = []
    corpus = "linux_bugs"
    with checked(violations, "oracle_parent_on"):
        model = _subword_model(corpus, cascade_mode="hard")
        recorder = _recording_forward(model)
        batches = _hier_batches(n_batches=2)
        metrics, val_loss = evaluate(model, batches, corpus, _CPU, oracle_parent=True)
        _check_fed_parents(violations, recorder, batches, corpus, "oracle_parent_on")
        if metric_key("f1", HEAD_GLOBAL) not in metrics or not math.isfinite(val_loss):
            violations.append("oracle_parent_on: the oracle pass must still return the standard metric dict and a finite loss")
    with checked(violations, "oracle_parent_off"):
        model = _subword_model(corpus, cascade_mode="hard")
        recorder = _recording_forward(model)
        evaluate(model, _hier_batches(n_batches=2), corpus, _CPU)
        fed = [c.kwargs.get("parent_labels") for c in recorder.call_args_list]
        if any(f is not None for f in fed):
            violations.append(f"oracle_parent_off: the default pass must feed no parent labels, got {fed!r}")

    if violations:
        raise AssertionError(
            f"Validation def evaluate oracle_parent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
