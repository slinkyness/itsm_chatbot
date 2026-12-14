"""
Fixtures shared across tests/src/model/ only.

These are factory fixtures (return a callable) rather than fixed values,
since the tfidf_worker phase1/2/3 and tfidf_model/worker bench+test files
each need slightly different parameters (n, n_classes, seed, word list) from
what is otherwise the same synthetic-data-building logic.
"""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from sklearn.model_selection import RandomizedSearchCV

from src.config.etl import CORPUS_SPECS
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.data_models_transformers import ProcessedDataset
from src.schema.training import TFIDFRunConfig, TrainRuntime
from src.schema.trial_request import TrialContext, TrialHyperparams, TrialRequest

_WORDS = [
    "kernel",
    "crash",
    "network",
    "disk",
    "memory",
    "boot",
    "error",
    "driver",
    "timeout",
    "packet",
    "mount",
    "filesystem",
    "inode",
    "buffer",
]


def build_ticket_texts(
    n: int, n_classes: int = 5, seed: int = 0, phrase_size: int = 10, words: list[str] = _WORDS
):
    """Build (texts, labels) of synthetic short ticket-like strings.

    Default params (seed=0, phrase_size=10, _WORDS) match what the tfidf
    bench files historically used; test_tfidf_model.py overrides seed/
    phrase_size/words for its own synthetic dataset. Exposed as a plain
    function (not just a fixture) so session-scoped bench fixtures, which
    cannot depend on a function-scoped fixture: can import and call it
    directly: ``from tests.model.conftest import build_ticket_texts``.
    """
    rng = np.random.default_rng(seed)
    texts = [" ".join(rng.choice(words, size=phrase_size).tolist()) for _ in range(n)]
    labels = np.array([i % n_classes for i in range(n)])
    return texts, labels


@pytest.fixture
def make_ticket_texts():
    """Fixture wrapper around build_ticket_texts for function-scoped tests."""
    return build_ticket_texts


def build_trainable_dataset(
    n: int = 20,
    n_classes: int = 3,
    trainable: bool = True,
    texts: list[str] | None = None,
    lang_ids: np.ndarray | None = None,
) -> TFIDFDataset:
    """Build a real TFIDFDataset for worker/HPOStage tests.

    A real instance (not a MagicMock) so is_trainable()/valid_indices()/
    filter_language() behave exactly as they do in production: the HPOStage
    classes call filter_language() on the dataset they're given, which a
    MagicMock can't meaningfully fake. trainable=False produces an
    all-ABSENT_LABEL "priority" column, which is_trainable() naturally
    reports as False. Exposed as a plain function: the hpo_stage test files
    call this directly as a module-level helper, not via fixture injection,
    via ``from tests.model.conftest import build_trainable_dataset``.
    """
    texts = texts if texts is not None else [f"text {i}" for i in range(n)]
    n = len(texts)
    if trainable:
        labels = np.tile(np.arange(n_classes), n // n_classes + 1)[:n]
    else:
        labels = np.full(n, -1, dtype=np.int64)
    lang_ids = lang_ids if lang_ids is not None else np.zeros(n, dtype=np.int64)
    return TFIDFDataset(texts=texts, labels={"priority": labels}, lang_ids=lang_ids)


@pytest.fixture
def make_trainable_dataset():
    """Fixture wrapper around build_trainable_dataset for function-scoped tests."""
    return build_trainable_dataset


def configure_mlflow_run_ctx(mock_mlflow: MagicMock) -> None:
    """Configure a mocked mlflow module's start_run() as a working context
    manager (``with mlflow.start_run(...):`` needs __enter__/__exit__).

    Exposed as a plain function: call directly on whatever mock object a
    test's ``@patch``/``with patch(...) as mock_mlflow`` produced, rather
    than a fixture, since call sites patch mlflow under different decorator
    styles (stacked ``@patch`` vs. ``with patch(...) as``) and a plain
    function call is a drop-in replacement for the two-line pattern it
    replaces without touching every test's signature.
    """
    mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=MagicMock())
    mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)


@pytest.fixture
def mock_mlflow_run():
    """Fixture wrapper around configure_mlflow_run_ctx, for tests that prefer
    fixture-style dependency injection over a direct import."""
    return configure_mlflow_run_ctx


@contextmanager
def patch_lazy_mlflow():
    """Substitute for ``patch("src.tracking.mlflow_logging.mlflow")`` now that mlflow
    is imported lazily (inside the functions that use it, not at module scope)
    to keep src/tracking/mlflow_logging.py's plain string constants WASM-importable,
    see that module's docstring. There is no module-level ``mlflow`` attribute
    left for ``@patch``/``patch()`` to find and swap out.

    A bare ``import mlflow`` inside a function always resolves through
    ``sys.modules`` first, so replacing ``sys.modules["mlflow"]`` for the
    duration of the ``with`` block is intercepted the same way regardless of
    which module does the importing. ``from mlflow.entities import Metric``
    and ``from mlflow.tracking import MlflowClient`` are untouched by this,
    tests/conftest.py's own top-level ``import mlflow`` has already cached
    the real ``mlflow.entities``/``mlflow.tracking`` submodules in
    ``sys.modules`` by the time any test runs, so those from-imports resolve
    straight from that cache rather than through this mock.
    """
    mock_mlflow = MagicMock(name="mlflow")
    with patch.dict(sys.modules, {"mlflow": mock_mlflow}):
        yield mock_mlflow


def build_phase_cfg(
    model,
    cv,
    n_iter: int = 3,
    refit: bool = False,
    tag: str = "test",
    seed: int = 0,
    error_score: float = 0.0,
    scoring: str = "f1_macro",
    phase: int = 1,
) -> TFIDFRunConfig:
    """RandomizedSearchCV + PhaseConfig factory for run_phase() tests/benchmarks
    - the CV-object scaffolding that test_tfidf_model.py's three run_phase tests
    and bench_tfidf_model.py's/bench_tfidf_sampling.py's own local _phase_cfg-style
    helpers each independently hand-rolled, six near-duplicate builders total
    across three files.

    `cv` is a parameter, not built in here: bench_tfidf_sampling.py's own
    _phase_cfg used StratifiedShuffleSplit while the other two use
    StratifiedKFold: a real difference in what each file measures, not
    incidental duplication, so it stays the caller's choice. This factory only
    removes the RandomizedSearchCV(...)/PhaseConfig(...) construction around
    whichever cv a caller builds. tag/done_label are also left to the caller,
    this doesn't touch PhaseConfig's own tag-format convention, which has
    exactly one production call site
    (src/hpo/tfidf_stage_base.py::TfidfHPOStage._run_phase_search) and no
    duplication of it to consolidate here."""
    search = RandomizedSearchCV(
        model.build(),
        model.param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        refit=refit,
        random_state=seed,
        n_jobs=1,
        error_score=error_score,
    )
    return TFIDFRunConfig(search=search, tag=tag, phase=phase, seed=seed)


def track_run_nesting_depth(mock_mlflow: MagicMock) -> list:
    """Wrap a mocked mlflow module's start_run() to track how deep
    ``nested=True`` calls stack while a test's `.run()` call executes, and
    return the ``[current_depth, max_depth_seen]`` pair the caller reads
    afterward.

    Every tf-idf HPO stage's own run tree is documented as exactly two levels
    deep: one dedicated (corpus, head, model) parent, created fresh per pair
    (see src/hpo/tfidf_stage_base.py's module docstring), with at most one
    layer of nested=True children under it (trial__NNN candidate children via
    log_candidate_trials, or TF4's promote__{head}). This is the direct
    regression guard for that invariant: a THIRD level would mean some run
    nested a further nested=True call inside an already-open one, which the
    two-level design never intends, and which TF3Stage used to risk before its
    now-removed trial__eval middle layer was folded away.

    The outer `mlflow.start_run(run_id=parent_run_id)` calls that (re)open a
    stage's own top-level parent are siblings, not children, of each other,
    they pass no `nested=True` and so don't count toward this depth; only
    actual nested=True calls do. configure_mlflow_run_ctx (above) gives every
    start_run() call the same static context regardless of nesting; this adds
    depth bookkeeping specifically for nested=True calls on top of that same
    shape.
    """
    depth = [0, 0]  # [current, max]

    def _start_run(*_args, nested: bool = False, **_kwargs):
        ctx = MagicMock()
        if nested:
            def _enter(_self=None, _depth=depth):
                _depth[0] += 1
                _depth[1] = max(_depth[1], _depth[0])
                return MagicMock()

            def _exit(*_a, _depth=depth):
                _depth[0] -= 1
                return False

            ctx.__enter__ = _enter
            ctx.__exit__ = _exit
        else:
            ctx.__enter__ = MagicMock(return_value=MagicMock())
            ctx.__exit__ = MagicMock(return_value=False)
        return ctx

    mock_mlflow.start_run.side_effect = _start_run
    return depth


# ── src/model/transformer_worker.py test support ────────────────────────────────
#
# Shared by tests/src/model/test_transformer_worker_trial.py,
# tests/src/model/test_transformer_worker_specialist.py, and
# tests/src/model/test_training_loop_family_adapter.py, all of which build
# run_trial/run_specialist_trial/train_epoch/evaluate inputs against real
# ProcessedDataset instances and REAL SubwordEncoder/ByT5Classifier instances
# (see patch_hf_backbone above) so train_epoch/evaluate/loss functions run for
# real on toy data. Only the true I/O boundary (HF weight/config loading) is
# mocked.
#
# Label values are drawn from each head's REAL class count (CORPUS_SPECS
# head_classes), not an arbitrary small n_classes - class_weighted_loss
# (src/model/model_helpers.py) builds an inverse-frequency weight tensor sized to
# the model's actual per-head output dimension, so a synthetic label range
# smaller than that (as the old n_classes=3-for-everything fake data did,
# harmless only because the old fake model's own output dim matched it) makes
# torch's cross_entropy raise a weight/logits shape mismatch against a real
# head. build_embedding_cache tests (test_transformer_worker_specialist.py),
# which never run a real forward/loss pass, are unaffected by this and keep
# passing small n values.


def small_processed_dataset(n=40, hierarchical=False, seq_len=6, with_lang=True):
    input_ids = torch.randint(1, 100, (n, seq_len))
    attention_mask = torch.ones(n, seq_len, dtype=torch.long)
    corpus = "linux_bugs" if hierarchical else "multi_lang"
    head_classes = CORPUS_SPECS[corpus].head_classes
    labels = {"priority": torch.tensor([i % head_classes["priority"] for i in range(n)])}
    if hierarchical:
        labels["l1"] = torch.tensor([i % head_classes["l1"] for i in range(n)])
        labels["l2"] = torch.tensor([i % head_classes["l2"] for i in range(n)])
        labels["flattened"] = torch.tensor([i % head_classes["flattened"] for i in range(n)])
    else:
        labels["type"] = torch.tensor([i % head_classes["type"] for i in range(n)])
        labels["queue"] = torch.tensor([i % head_classes["queue"] for i in range(n)])
    if with_lang:
        labels["language_encoded"] = torch.tensor([i % 2 for i in range(n)])
    return ProcessedDataset(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


# n large enough that every class of linux_bugs' largest head (l2, 73 classes)
# appears ~8x in the dataset, so it reliably survives both the (no-op, since
# sample_n == this n) stratified subsample and the 90/10 train/val split with
# negligible probability of any class vanishing entirely from the train split
# - which would otherwise make class_weighted_loss's weight tensor shorter
# than the real l2 head's 73-class output dimension.  See docstring above.
HIER_TRAIN_N = 600


class _FakeHFBackbone(torch.nn.Module):
    """Tiny stand-in for the real HF encoder body (BertModel / XLM-RobertaModel /
    T5EncoderModel) that AutoModel.from_pretrained / T5EncoderModel.from_pretrained
    would normally return: the true I/O boundary being mocked here (network +
    disk weight loading). A real nn.Module (Embedding lookup) so SubwordEncoder's
    / ByT5Classifier's own forward() (pooling, heads, loss) all run for real on
    its output, instead of a hand-rolled fake standing in for those production
    classes themselves (testing principle #1).

    output_hidden_states=True returns num_layers+1 tensors (embeddings + one per
    encoder layer, mirroring real HF output shape) so layer_aggregation="avg_h"/
    "concat_h" can be exercised end-to-end. Each layer i adds a distinct +i offset
    on top of the shared embedding lookup so tests can tell layers apart by value,
    not just by shape."""

    def __init__(self, hidden_size: int, vocab_size: int = 200, num_layers: int = 4):
        super().__init__()
        self.embeddings = torch.nn.Embedding(vocab_size, hidden_size)
        self.num_layers = num_layers

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, output_hidden_states=False):
        ids = input_ids.clamp(min=0, max=self.embeddings.num_embeddings - 1)
        last = self.embeddings(ids)
        if output_hidden_states:
            hidden_states = tuple(last + i for i in range(self.num_layers + 1))
            return SimpleNamespace(last_hidden_state=last, hidden_states=hidden_states)
        return SimpleNamespace(last_hidden_state=last)

    def gradient_checkpointing_enable(self):
        pass


@contextmanager
def patch_hf_backbone(hidden_size: int = 8, num_layers: int = 4):
    """Context manager mocking exactly the I/O boundary model_helpers.load_hf_encoder
    crosses: ensure_local_model, AutoConfig.from_pretrained (model_helpers.py),
    and AutoModel.from_pretrained / T5EncoderModel.from_pretrained (subword_model.py /
    byt5_model.py), so real SubwordEncoder(cfg) / ByT5Classifier(cfg) construction
    and forward() run end-to-end against a tiny fake HF backbone instead of hitting
    the network/disk. Shared by patch_subword_encoder/patch_byt5_classifier below and
    by tests/src/model/test_training_loop_family_adapter.py, which builds the same
    real models directly rather than duplicating this mocking."""
    fake_hf_cfg = SimpleNamespace(
        hidden_size=hidden_size,
        d_model=hidden_size,
        pad_token_id=0,
        num_hidden_layers=num_layers,
        num_layers=num_layers,
    )
    with (
        patch("src.model.model_helpers.ensure_local_model", return_value="dummy-path"),
        patch("src.model.model_helpers.AutoConfig") as mock_autoconfig,
        patch("src.model.subword_model.AutoModel") as mock_automodel,
        patch("src.model.byt5_model.T5EncoderModel") as mock_t5,
    ):
        mock_autoconfig.from_pretrained.return_value = fake_hf_cfg
        mock_automodel.from_pretrained.return_value = _FakeHFBackbone(hidden_size, num_layers=num_layers)
        mock_t5.from_pretrained.return_value = _FakeHFBackbone(hidden_size, num_layers=num_layers)
        yield


def base_hp(**overrides):
    hp = dict(
        model_name="mbert",
        dropout=0.1,
        pooling="mean",
        input="full",
        freeze_layers=0,
        max_seq_length=64,
        cascade_mode="soft",
        batch_size=4,
        learning_rate=1e-3,
        l2_weight=1.0,
    )
    hp.update(overrides)
    return hp


@pytest.fixture()
def patch_subword_encoder():
    """src.model.transformer_worker.SubwordEncoder is the real class (never patched
    itself), only its HF weight loading is mocked, via patch_hf_backbone."""
    with patch_hf_backbone():
        yield


def byt5_hp(**overrides):
    hp = dict(
        model_name="byt5",
        dropout=0.1,
        freeze_layers=0,
        gradient_checkpointing=True,
        batch_size=4,
        learning_rate=1e-3,
        max_seq_length=128,
        cascade_mode="soft",
        pooling="eos",
    )
    hp.update(overrides)
    return hp


@pytest.fixture()
def patch_byt5_classifier():
    """ByT5 counterpart of patch_subword_encoder: same real ByT5Classifier,
    same HF-weight-loading-only mock via patch_hf_backbone."""
    with patch_hf_backbone():
        yield


# ── TrialContext / TrialRequest builders ────────────────────────────────────
#
# Fixes src/model/transformer_worker.py's post-refactor run_trial/run_specialist_trial/
# run_ensemble_trial signature -- (request: TrialRequest, pool=None) -- rather than
# the pre-refactor 8-10 individual positional/keyword args
# (family, hp, corpus, n_epochs=..., sample_n=..., strat_col=..., device=...,
# trial_seed=..., ...) these test files used to call with directly. base_hp()/
# byt5_hp() above stay raw-dict builders: TrialHyperparams.from_dict is "the one
# conversion boundary" per its own docstring (src/schema/trial_request.py), so a
# raw dict goes through it rather than being hand-assembled into TrialHyperparams.


def build_trial_context(**overrides) -> TrialContext:
    """TrialContext with defaults for a single-trial CPU test: family='mbert',
    corpus='multi_lang', a fresh default TrainRuntime() (fp32, no early_stop, no
    lr_sched, grad_ckpt/oom_rollback off), device=cpu, no checkpointing. Any
    field can be overridden directly, e.g.
    build_trial_context(corpus="linux_bugs", runtime=TrainRuntime(lr_sched=True))."""
    defaults = dict(
        family="mbert",
        corpus="multi_lang",
        n_epochs=1,
        sample_n=40,
        strat_col="priority",
        device=torch.device("cpu"),
        runtime=TrainRuntime(),
        lr_sched_peak=1e-6,
        checkpoint_dir=None,
        swept=(),
        target_head=None,
    )
    defaults.update(overrides)
    return TrialContext(**defaults)


def build_trial_request(hp: dict, *, trial_seed: int = 0, **context_overrides) -> TrialRequest:
    """TrialRequest from a raw hp dict (base_hp()/byt5_hp(), with per-test overrides
    already applied at the call site, e.g. base_hp(child_weight=None)) plus
    TrialContext overrides forwarded to build_trial_context (e.g. corpus=,
    target_head=, checkpoint_dir=, runtime=TrainRuntime(...)). `hp` goes through
    TrialHyperparams.from_dict -- see module note above."""
    return TrialRequest(
        hp=TrialHyperparams.from_dict(hp),
        context=build_trial_context(**context_overrides),
        trial_seed=trial_seed,
    )
