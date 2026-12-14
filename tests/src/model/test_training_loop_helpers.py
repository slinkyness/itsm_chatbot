"""
Tests for src/model/training_loop.py's non-FamilyAdapter helpers: early stopping,
metric computation, and checkpoint reconstruction shared by the transformer
HPO stages.

Split out of the former tests/model/test_transformer_utils.py (1741 lines),
see tests/src/hpo/test_hpo_search_space.py,
tests/src/tracking/test_mlflow_logging.py,
tests/src/model/test_train_runtime.py, and
tests/src/model/test_training_loop_family_adapter.py (train_epoch/evaluate)
for the other pieces.

Covers:
  - EarlyStopper: improves / patience / best_loss tracking
  - _compute_head_metrics: canonical f1/accuracy/recall keys, global aggregate
  - accumulate_lang_metrics: canonical per-lang keys (f1/accuracy/recall), min_samples
                              skip, vocab label, unmapped-id error
  - load_transformer_checkpoint: reconstructs a frozen SubwordEncoder/ByT5Classifier
                              specialist
"""

from unittest.mock import MagicMock, patch

import torch

from src.config.etl import GLOBAL_LANG_VOCAB
from src.model.byt5_model import ByT5Classifier
from src.model.subword_model import SubwordEncoder
from src.model.training_loop import (
    EarlyStopper,
    _compute_head_metrics,
    accumulate_lang_metrics,
    load_transformer_checkpoint,
)
from src.schema.hp_registry import ES_DEFAULTS
from src.schema.mlflow_naming import MetricKey
from src.schema.training import TransformerEncoderConfig
from tests.conftest import checked

_MIN_DELTA = ES_DEFAULTS["subword"]["min_delta"]

# ── EarlyStopper ──────────────────────────────────────────────────────────────


def test_early_stopper_step():
    """Pins EarlyStopper.step across nine independent scenarios: first-step
    improvement, plateau tolerance within patience, stopping once patience is
    exceeded, wait reset on improvement, best_loss tracking the minimum,
    improved=False on plateau, min_epochs suppressing/allowing a trigger, and
    patience=0's immediate-stop edge case."""
    violations: list[str] = []

    with checked(violations, "improves_on_first_step"):
        stopper = EarlyStopper(patience=3, min_delta=_MIN_DELTA)
        stopped = stopper.step(1.0)
        if stopped:
            violations.append(f"improves_on_first_step: the very first step must never trigger stopping, got {stopped!r}")
        if not stopper.improved:
            violations.append("improves_on_first_step: the very first step must always count as an improvement (from inf)")

    with checked(violations, "no_stop_within_patience"):
        stopper = EarlyStopper(patience=3, min_delta=_MIN_DELTA)
        stopper.step(1.0)  # improves from inf -> wait=0
        stopped_1 = stopper.step(1.0)  # plateau -> wait=1, not stopped
        stopped_2 = stopper.step(1.0)  # plateau -> wait=2, not stopped
        if stopped_1:
            violations.append(f"no_stop_within_patience: a plateau step within patience must not stop training, got {stopped_1!r}")
        if stopped_2:
            violations.append(f"no_stop_within_patience: a second plateau step still within patience must not stop training, got {stopped_2!r}")
        if stopper.wait != 2:
            violations.append(f"no_stop_within_patience: wait must count the two plateau steps (patience=3), got {stopper.wait!r}")

    with checked(violations, "stops_after_patience_exceeded"):
        stopper = EarlyStopper(patience=2, min_delta=_MIN_DELTA)
        stopper.step(1.0)  # improves -> wait=0
        stopper.step(1.0)  # no improve -> wait=1
        stopper.step(1.0)  # no improve -> wait=2
        stopped = stopper.step(1.0)  # wait=3 -> patience=2 -> stopped at wait>=patience
        if not stopped:
            violations.append(f"stops_after_patience_exceeded: wait exceeding patience must trigger stopping, got {stopped!r}")

    with checked(violations, "resets_wait_on_improvement"):
        stopper = EarlyStopper(patience=3, min_delta=_MIN_DELTA)
        stopper.step(1.0)  # improve
        stopper.step(1.0)  # no improve -> wait=1
        stopper.step(0.5)  # big improvement -> resets
        if stopper.wait != 0:
            violations.append(f"resets_wait_on_improvement: a genuine improvement must reset wait to 0, got {stopper.wait!r}")
        if not stopper.improved:
            violations.append("resets_wait_on_improvement: a genuine improvement must set improved=True")

    with checked(violations, "best_loss_tracks_minimum"):
        stopper = EarlyStopper(patience=5, min_delta=0.0)
        stopper.step(0.9)
        stopper.step(0.7)
        stopper.step(0.8)
        if abs(stopper.best_loss - 0.7) >= 1e-9:
            violations.append(f"best_loss_tracks_minimum: best_loss must track the minimum loss seen (0.7), not the latest, got {stopper.best_loss!r}")

    with checked(violations, "improved_false_on_plateau"):
        stopper = EarlyStopper(patience=3, min_delta=_MIN_DELTA)
        stopper.step(0.5)  # improves
        stopper.step(0.5)  # plateau
        if stopper.improved:
            violations.append("improved_false_on_plateau: a plateau step must set improved=False")

    with checked(violations, "min_epochs_suppresses_early_trigger"):
        # patience=1 would normally stop on the very first plateau (2nd step) --
        # min_epochs=3 must keep training going until that many epochs have run,
        # even though wait already exceeds patience.
        stopper = EarlyStopper(patience=1, min_delta=_MIN_DELTA, min_epochs=3)
        stopper.step(1.0)  # epoch 1: improves -> wait=0
        stopped_2 = stopper.step(1.0)  # epoch 2: plateau, wait=1>=patience, but epoch<min_epochs
        if stopped_2:
            violations.append(f"min_epochs_suppresses_early_trigger: min_epochs must suppress a trigger before it's reached, got {stopped_2!r}")
        stopped_3 = stopper.step(1.0)  # epoch 3: still plateaued, epoch==min_epochs now allowed
        if not stopped_3:
            violations.append(f"min_epochs_suppresses_early_trigger: once min_epochs is reached, an already-exceeded patience must trigger stopping, got {stopped_3!r}")

    with checked(violations, "min_epochs_default_is_a_no_op"):
        # Default min_epochs=1 must reproduce pre-existing behavior exactly --
        # patience=0 still stops on the very first call.
        stopper = EarlyStopper(patience=0, min_delta=0.0)
        stopped = stopper.step(1.0)
        if not stopped:
            violations.append(f"min_epochs_default_is_a_no_op: default min_epochs=1 must not change patience=0's immediate-stop behavior, got {stopped!r}")

    with checked(violations, "patience_zero_stops_on_first_call"):
        # patience=0 means `wait >= patience` is True immediately after the first
        # non-improving step. But the very first step always improves from inf,
        # so wait stays 0 -- and 0 >= 0 = True. Training terminates after 1 step.
        stopper = EarlyStopper(patience=0, min_delta=0.0)
        stopped = stopper.step(1.0)
        if not stopped:
            violations.append(f"patience_zero_stops_on_first_call: patience=0 must stop on the very first call, got {stopped!r}")

    if violations:
        raise AssertionError(
            f"Validation def EarlyStopper.step failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _compute_head_metrics ─────────────────────────────────────────────────────


def _preds_labels_3class(n=30):
    """All-correct predictions: f1 and accuracy should be 1.0."""
    labels = [i % 3 for i in range(n)]
    return labels, labels


def test_compute_head_metrics():
    """Pins _compute_head_metrics across four independent scenarios: canonical
    keys are present and parseable, perfect predictions score 1.0, the global
    aggregate is the mean over heads, and no heads at all defaults to zero
    rather than raising or NaN."""
    violations: list[str] = []

    with checked(violations, "keys_present"):
        preds, labels = _preds_labels_3class()
        metrics = _compute_head_metrics({"queue": preds}, {"queue": labels})
        for key in ("f1__queue__all__m", "accuracy__queue__all__m", "recall__queue__all__m"):
            if key not in metrics:
                violations.append(f"keys_present: canonical key {key!r} must be present, got keys {sorted(metrics)!r}")
        if "f1__global__all__m" not in metrics:
            violations.append(
                "keys_present: the mean over heads must be scoped to the reserved 'global' "
                f"head, not a 'mean' suffix, got keys {sorted(metrics)!r}"
            )
        bad_keys = [k for k in metrics if MetricKey.parse(k) is None]
        if bad_keys:
            violations.append(
                f"keys_present: every emitted key must parse as a MetricKey -- mlflow_logging "
                f"now rejects any that does not, got unparseable keys {bad_keys!r}"
            )

    with checked(violations, "perfect_predictions"):
        preds, labels = _preds_labels_3class()
        metrics = _compute_head_metrics({"priority": preds}, {"priority": labels})
        if abs(metrics["f1__priority__all__m"] - 1.0) >= 1e-6:
            violations.append(f"perfect_predictions: all-correct predictions must score f1=1.0, got {metrics['f1__priority__all__m']!r}")
        if abs(metrics["accuracy__priority__all__m"] - 1.0) >= 1e-6:
            violations.append(f"perfect_predictions: all-correct predictions must score accuracy=1.0, got {metrics['accuracy__priority__all__m']!r}")

    with checked(violations, "f1_mean_is_average"):
        # The global f1 must be the mean of all per-head f1 scores.
        q_labels = [0, 1, 2] * 10
        p_labels = [0, 0, 0] * 10  # all class-0 predictions
        metrics = _compute_head_metrics(
            {"queue": q_labels, "priority": q_labels},
            {"queue": q_labels, "priority": p_labels},
        )
        expected_mean = (metrics["f1__queue__all__m"] + metrics["f1__priority__all__m"]) / 2
        if abs(metrics["f1__global__all__m"] - expected_mean) >= 1e-9:
            violations.append(
                f"f1_mean_is_average: f1__global__all__m must equal the average of all "
                f"per-head f1 scores ({expected_mean!r}), got {metrics['f1__global__all__m']!r}"
            )

    with checked(violations, "empty_preds_returns_zero_means"):
        metrics = _compute_head_metrics({}, {})
        for base in ("f1", "accuracy", "recall"):
            key = f"{base}__global__all__m"
            if metrics[key] != 0.0:
                violations.append(f"empty_preds_returns_zero_means: no heads at all must default {key} to 0.0, not raise or NaN, got {metrics[key]!r}")

    if violations:
        raise AssertionError(
            f"Validation def _compute_head_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── accumulate_lang_metrics ───────────────────────────────────────────────────


def _lang_data(n_per_lang=20, n_langs=2, n_classes=3):
    labels = list(range(n_classes)) * (n_per_lang * n_langs // n_classes + 1)
    labels = labels[: n_per_lang * n_langs]
    langs = [l for l in range(n_langs) for _ in range(n_per_lang)]
    return labels, labels, langs  # preds=labels (perfect)


def test_accumulate_lang_metrics():
    """Pins accumulate_lang_metrics across seven independent scenarios: canonical
    per-(head, lang) key format, recall is reported per language, an unmapped lang
    id raises naming it, lang_vocab substitutes the string label, a language below
    min_samples is skipped, a head with no lang data returns empty, and a
    single-class language slice does not crash either direction (all-correct or
    all-wrong)."""
    violations: list[str] = []

    with checked(violations, "key_format"):
        # Keys must be canonical {base}__{head}__{lang}__m for f1, accuracy AND recall.
        preds, labels, langs = _lang_data()
        result = accumulate_lang_metrics(
            {"queue": preds}, {"queue": labels}, {"queue": langs}, lang_vocab=GLOBAL_LANG_VOCAB
        )
        expected = {
            f"{base}__queue__{lang}__m"
            for base in ("f1", "accuracy", "recall")
            for lang in ("en", "de")
        }
        if set(result) != expected:
            violations.append(
                f"key_format: each (head, language) slice must produce exactly one f1, "
                f"accuracy and recall key, expected {expected!r}, got {set(result)!r}"
            )

    with checked(violations, "includes_recall"):
        # Recall is reported per language, not only per head -- the head-level and
        # language-level metric sets must cover the same bases.
        preds, labels, langs = _lang_data()
        result = accumulate_lang_metrics(
            {"queue": preds}, {"queue": labels}, {"queue": langs}, lang_vocab=GLOBAL_LANG_VOCAB
        )
        if result["recall__queue__en__m"] != 1.0:
            violations.append(f"includes_recall: perfect predictions on a language slice must score recall=1.0, got {result['recall__queue__en__m']!r}")

    with checked(violations, "unmapped_lang_id_raises"):
        # An id outside lang_vocab must raise, naming it, rather than emit a key with a
        # raw integer in the lang slot -- MetricKey would reject that downstream anyway.
        preds = [0, 1, 2] * 4
        langs = [77] * 12
        try:
            accumulate_lang_metrics(
                {"queue": preds}, {"queue": preds}, {"queue": langs}, lang_vocab=GLOBAL_LANG_VOCAB
            )
        except ValueError as exc:
            if "77" not in str(exc):
                violations.append(f"unmapped_lang_id_raises: the raised ValueError must name the unmapped id 77, got {exc!r}")
        else:
            violations.append("unmapped_lang_id_raises: an unmapped lang id must raise ValueError, but no exception was raised")

    with checked(violations, "vocab_label_in_key"):
        # Vocab maps integer lang IDs to string labels used in keys.
        preds, labels, langs = _lang_data(n_per_lang=20, n_langs=2)
        vocab = {0: "en", 1: "de"}
        result = accumulate_lang_metrics(
            {"queue": preds}, {"queue": labels}, {"queue": langs}, lang_vocab=vocab
        )
        for key in ("f1__queue__en__m", "f1__queue__de__m"):
            if key not in result:
                violations.append(f"vocab_label_in_key: lang_vocab must place the code in the key's lang slot, missing {key!r}, got keys {sorted(result)!r}")

    with checked(violations, "skips_small_language"):
        # Languages with fewer than min_samples rows must be omitted.
        preds = [0, 1, 2] * 10 + [0]
        labels = preds[:]
        # lang 1 ("de") has only 1 sample. A MAPPED id on purpose: if the skip failed,
        # this would produce a real key rather than tripping the unmapped-id guard.
        langs = [0] * 30 + [1]
        result = accumulate_lang_metrics(
            {"queue": preds}, {"queue": labels}, {"queue": langs},
            lang_vocab=GLOBAL_LANG_VOCAB, min_samples=2,
        )
        leaked = [k for k in result if "__de__" in k]
        if leaked:
            violations.append(f"skips_small_language: a language with fewer than min_samples rows must be omitted entirely, got {leaked!r}")

    with checked(violations, "no_lang_data_returns_empty"):
        # When a head has no lang data, it must be skipped silently.
        preds, labels, _ = _lang_data()
        result = accumulate_lang_metrics(
            {"queue": preds}, {"queue": labels}, {}, lang_vocab=GLOBAL_LANG_VOCAB
        )
        if result != {}:
            violations.append(f"no_lang_data_returns_empty: a head with no lang data must be silently skipped, got {result!r}")

    with checked(violations, "single_class_lang_no_crash"):
        # A language slice where all labels are one class must not raise. Unlike
        # log_per_language_f1 (which skips single-class langs), accumulate_lang_metrics
        # does not skip -- it relies on sklearn's zero_division=0 guard. Perfect
        # predictions on a single class -> F1=1.0; all-wrong -> F1=0.0.
        preds = [0] * 10
        labels = [0] * 10
        langs = [3] * 10  # "fr"
        result = accumulate_lang_metrics(
            {"queue": preds}, {"queue": labels}, {"queue": langs},
            lang_vocab=GLOBAL_LANG_VOCAB, min_samples=2,
        )
        if "f1__queue__fr__m" not in result:
            violations.append("single_class_lang_no_crash: a single-class language slice must still produce a metric, not be skipped")
        elif result["f1__queue__fr__m"] != 1.0:
            violations.append(f"single_class_lang_no_crash: perfect predictions on a single class must score f1=1.0, got {result['f1__queue__fr__m']!r}")

        preds_wrong = [1] * 10  # predicted nonexistent class 1
        result2 = accumulate_lang_metrics(
            {"queue": preds_wrong}, {"queue": labels}, {"queue": langs},
            lang_vocab=GLOBAL_LANG_VOCAB, min_samples=2,
        )
        if result2.get("f1__queue__fr__m") != 0.0:
            violations.append(f"single_class_lang_no_crash: all-wrong predictions on a single class must score f1=0.0 via zero_division=0, not raise, got {result2.get('f1__queue__fr__m')!r}")

    if violations:
        raise AssertionError(
            f"Validation def accumulate_lang_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── load_transformer_checkpoint ───────────────────────────────────────────────


def _mock_subword_hf(hidden_size=16):
    """Patch HF loading inside SubwordEncoder.__init__ (which loads via
    model_helpers.load_hf_encoder) so load_subword_checkpoint runs without
    real model files. Mirrors tests/src/model/test_subword_model.py's mock_hf fixture.
    training_loop.py itself no longer touches AutoConfig/ensure_local_model directly
    (its own hidden_size lookup was dead code, removed alongside the layer_aggregation
    axis: SubwordEncoder.__init__ already recomputes hidden_size internally)."""
    mock_encoder = MagicMock()
    mock_encoder.return_value.last_hidden_state = torch.randn(1, 4, hidden_size)
    mock_encoder.embeddings.parameters.return_value = []
    return patch.multiple(
        "src.model.model_helpers",
        ensure_local_model=MagicMock(return_value="/fake"),
        AutoConfig=MagicMock(
            from_pretrained=MagicMock(
                return_value=MagicMock(hidden_size=hidden_size, pad_token_id=0, num_hidden_layers=12)
            )
        ),
    ), patch.multiple(
        "src.model.subword_model",
        AutoModel=MagicMock(from_pretrained=MagicMock(return_value=mock_encoder)),
    )


def _mock_byt5_hf(d_model=16):
    """training_loop.py itself no longer touches ensure_local_model directly,
    see _mock_subword_hf's docstring above for why."""
    mock_encoder = MagicMock()
    mock_encoder.return_value.last_hidden_state = torch.randn(1, 4, d_model)
    mock_encoder.parameters.return_value = iter([])
    return patch.multiple(
        "src.model.model_helpers",
        ensure_local_model=MagicMock(return_value="/fake"),
        AutoConfig=MagicMock(
            from_pretrained=MagicMock(
                return_value=MagicMock(d_model=d_model, pad_token_id=0, num_layers=6)
            )
        ),
    ), patch.multiple(
        "src.model.byt5_model",
        T5EncoderModel=MagicMock(from_pretrained=MagicMock(return_value=mock_encoder)),
    )


def test_load_transformer_checkpoint(tmp_path):
    """Pins load_transformer_checkpoint across three independent scenarios: a
    flat-corpus subword checkpoint, a hierarchical-corpus subword checkpoint, and
    a byt5 checkpoint -- each reconstructing the right model class with the right
    config and exactly round-tripped parameters. load_transformer_checkpoint
    derives corpus from path.parent.parts[-2], not a kwarg, so each case builds
    its checkpoint under its own tmp_path/<corpus>/<run>/ subdirectory."""
    violations: list[str] = []

    with checked(violations, "flat_corpus_subword"):
        patch_mh, patch_sm = _mock_subword_hf()
        with patch_mh, patch_sm:
            cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="xlmr", max_seq_length=128)
            original = SubwordEncoder(cfg)
            ckpt_dir = tmp_path / "multi_lang" / "flat_run"
            ckpt_dir.mkdir(parents=True)
            ckpt_path = ckpt_dir / "specialist.pt"
            torch.save(
                {
                    "state_dict": original.state_dict(),
                    "metrics": {"f1_mean": 0.5},
                    "hp": {
                        "model_name": "xlmr", "dropout": 0.1, "pooling": "mean",
                        "max_seq_length": 128,
                    },
                },
                ckpt_path,
            )
            loaded = load_transformer_checkpoint(ckpt_path)
            if not isinstance(loaded, SubwordEncoder):
                violations.append(f"flat_corpus_subword: must reconstruct a SubwordEncoder, got {type(loaded).__name__}")
            if loaded.cfg.corpus != "multi_lang":
                violations.append(f"flat_corpus_subword: reconstructed config must match the requested corpus, got {loaded.cfg.corpus!r}")
            if loaded.cfg.layer_aggregation != "last":
                violations.append(f"flat_corpus_subword: an old-format checkpoint's hp dict (no layer_aggregation key) must default to 'last', got {loaded.cfg.layer_aggregation!r}")
            if loaded.cfg.n_layers != 1:
                violations.append(f"flat_corpus_subword: an old-format checkpoint's hp dict (no n_layers key) must default to 1, got {loaded.cfg.n_layers!r}")
            for (n1, p1), (n2, p2) in zip(original.named_parameters(), loaded.named_parameters()):
                if n1 != n2:
                    violations.append(f"flat_corpus_subword: reconstructed parameters must appear in the same order/names as the original, got {n2!r} vs {n1!r}")
                elif not torch.allclose(p1, p2):
                    violations.append(f"flat_corpus_subword: parameter {n1!r} must round-trip exactly through the checkpoint")

    with checked(violations, "hierarchical_corpus_subword"):
        patch_mh, patch_sm = _mock_subword_hf()
        with patch_mh, patch_sm:
            from src.model.model_helpers import HierarchicalHead

            # cascade_mode must match the checkpoint's hp["cascade_mode"] below --
            # HierarchicalHead.head_l2's input dim depends on it (soft/hard concat the
            # l1 signal; independent doesn't), so a mismatch here breaks load_state_dict.
            cfg = TransformerEncoderConfig(
                corpus="linux_bugs", model_name="mbert", max_seq_length=128, cascade_mode="soft"
            )
            original = SubwordEncoder(cfg)
            ckpt_dir = tmp_path / "linux_bugs" / "hier_run"
            ckpt_dir.mkdir(parents=True)
            ckpt_path = ckpt_dir / "specialist_l1.pt"
            torch.save(
                {
                    "state_dict": original.state_dict(),
                    "metrics": {"f1_l1": 0.4},
                    "hp": {
                        "model_name": "mbert", "dropout": 0.1, "pooling": "cls",
                        "max_seq_length": 128, "cascade_mode": "soft",
                    },
                },
                ckpt_path,
            )
            loaded = load_transformer_checkpoint(ckpt_path)
            if not loaded.cfg.is_hierarchical:
                violations.append("hierarchical_corpus_subword: a linux_bugs checkpoint must reconstruct with is_hierarchical=True")
            if not isinstance(loaded.heads["hierarchical"], HierarchicalHead):
                violations.append(
                    f"hierarchical_corpus_subword: a hierarchical corpus must reconstruct with "
                    f"a HierarchicalHead, not a flat head, got {type(loaded.heads['hierarchical']).__name__}"
                )

    with checked(violations, "byt5_checkpoint"):
        patch_mh, patch_bm = _mock_byt5_hf()
        with patch_mh, patch_bm:
            cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="byt5")
            original = ByT5Classifier(cfg)
            ckpt_dir = tmp_path / "multi_lang" / "byt5_run"
            ckpt_dir.mkdir(parents=True)
            ckpt_path = ckpt_dir / "specialist.pt"
            torch.save(
                {
                    "state_dict": original.state_dict(),
                    "metrics": {"f1_mean": 0.6},
                    "hp": {
                        "model_name": "byt5", "dropout": 0.1, "embedding_dim": 64,
                        "freeze_layers": 3, "gradient_checkpointing": True, "pooling": "eos",
                        # Non-default max_seq_length/input, matching ByT5's own search
                        # space (src/hpo/hpo_search_space.py BYT5_S2_SPACE/BYT5_S1_SPACE) --
                        # regression test for load_byt5_checkpoint previously ignoring
                        # both and silently reconstructing with ByT5EncoderConfig's class
                        # defaults (256/"full") instead of what was actually trained.
                        "max_seq_length": 128, "input": "truncated",
                    },
                },
                ckpt_path,
            )
            loaded = load_transformer_checkpoint(ckpt_path)
            if not isinstance(loaded, ByT5Classifier):
                violations.append(f"byt5_checkpoint: must reconstruct a ByT5Classifier, got {type(loaded).__name__}")
            if loaded.cfg.corpus != "multi_lang":
                violations.append(f"byt5_checkpoint: reconstructed config must match the requested corpus, got {loaded.cfg.corpus!r}")
            if loaded.cfg.unfreeze_encoder_layers != 3:
                violations.append(f"byt5_checkpoint: the checkpoint's freeze_layers hp must be restored as unfreeze_encoder_layers, got {loaded.cfg.unfreeze_encoder_layers!r}")
            if loaded.cfg.max_seq_length != 128:
                violations.append(
                    f"byt5_checkpoint: must restore max_seq_length from hp, not fall back to "
                    f"ByT5EncoderConfig's class default (256), got {loaded.cfg.max_seq_length!r}"
                )
            if loaded.cfg.input_key != "truncated":
                violations.append(
                    f"byt5_checkpoint: must restore input_key from hp['input'], not fall back "
                    f"to the class default ('full'), got {loaded.cfg.input_key!r}"
                )
            for (n1, p1), (n2, p2) in zip(original.named_parameters(), loaded.named_parameters()):
                if n1 != n2:
                    violations.append(f"byt5_checkpoint: reconstructed parameters must appear in the same order/names as the original, got {n2!r} vs {n1!r}")
                elif not torch.allclose(p1, p2):
                    violations.append(f"byt5_checkpoint: parameter {n1!r} must round-trip exactly through the checkpoint")

    if violations:
        raise AssertionError(
            f"Validation def load_transformer_checkpoint failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_load_transformer_checkpoint_low_memory_maps_the_file_and_round_trips(tmp_path, monkeypatch):
    """low_memory=True memory-maps the checkpoint (torch.load(mmap=True)) and still restores every
    parameter exactly; the default keeps the plain read, so callers that did not ask are unchanged."""
    violations: list[str] = []
    import src.model.training_loop as tl  # pylint: disable=import-outside-toplevel

    real_load = torch.load
    calls: list[dict] = []
    monkeypatch.setattr(tl.torch, "load", lambda *a, **kw: calls.append(kw) or real_load(*a, **kw))
    patch_mh, patch_sm = _mock_subword_hf()
    with patch_mh, patch_sm:
        cfg = TransformerEncoderConfig(corpus="multi_lang", model_name="xlmr", max_seq_length=128)
        original = SubwordEncoder(cfg)
        ckpt_dir = tmp_path / "multi_lang" / "low_memory_run"
        ckpt_dir.mkdir(parents=True)
        ckpt_path = ckpt_dir / "specialist.pt"
        torch.save(
            {"state_dict": original.state_dict(), "metrics": {},
             "hp": {"model_name": "xlmr", "dropout": 0.1, "pooling": "mean", "max_seq_length": 128}},
            ckpt_path,
        )
        loaded = load_transformer_checkpoint(ckpt_path, low_memory=True)
        default = load_transformer_checkpoint(ckpt_path)
    with checked(violations, "mmap_only_when_asked"):
        if [c.get("mmap") for c in calls] != [True, False]:
            violations.append(f"mmap_only_when_asked: expected mmap True then False, got {calls}")
    with checked(violations, "parameters_round_trip"):
        for (n1, p1), (_, p2), (_, p3) in zip(
            original.named_parameters(), loaded.named_parameters(), default.named_parameters()
        ):
            if not (torch.equal(p1, p2) and torch.equal(p1, p3)):
                violations.append(f"parameters_round_trip: {n1} differs after a low-memory load")
    if violations:
        raise AssertionError(
            f"Validation def load_transformer_checkpoint_low_memory failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
