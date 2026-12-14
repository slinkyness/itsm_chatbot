"""Tests for src/hpo/hpo_stage_tfidf.py::TF1Stage/TF2Stage/TF3Stage: the three
"search" stages, consolidated into one file (replacing the former
test_hpo_stage_tfidf_tf1.py/tf2.py/tf3.py) now that they share one MLflow
parent-run grain, one kwargs shape (TfidfHPOStage._parse_kwargs/_TFSearchArgs),
and one candidate-logging tail (TfidfHPOStage._log_candidate_children).
TF4Stage: structurally different, no search phase, evaluates on the held-out
test split: stays in its own test_hpo_stage_tfidf_tf4.py.

The three previous files had drifted from the post-rename production kwarg
contract (n_iter/n_splits/val_frac instead of n_trials/cv_splits) and patched
two functions that don't exist anywhere in the repo
(src.tracking.mlflow_db.log_candidate_traces, src.evaluation.scoring.log_per_language_f1): every
test using either patch target raised AttributeError before ever reaching the
kwarg mismatch. Both are fixed here at the shared _kwargs()/fixture level.

Also covers: _min_viable_sample_frac.
"""

import hashlib
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.schema.checkpoint_layout import read_checkpoint_manifest
from src.hpo.hpo_stage_tfidf import TF1Stage, TF2Stage, TF3Stage, TfidfHPOStage
from src.schema.data_models_tfidf import TFIDFDataset
from tests.conftest import checked
from tests.src.model.conftest import (
    build_trainable_dataset as _trainable_dataset,
    configure_mlflow_run_ctx,
    track_run_nesting_depth,
)


# ── tf1-tf3 search stages ─────────────────────────────────────────────────────────────────────


_STAGE_CLASSES = {"tf1": TF1Stage, "tf2": TF2Stage, "tf3": TF3Stage}


# ── shared helpers ────────────────────────────────────────────────────────────


def _kwargs(stage: str, **overrides) -> dict:
    """Kwargs matching src/hpo/tfidf_hpo.py::_run_stage's actual call shape for
    the given stage: the one builder every test below uses, replacing three
    separately-drifted _s{1,2,3}_kwargs() functions."""
    base = dict(
        corpus="multi_lang",
        label_cols=["priority"],
        n_trials=5,
        cv_splits=2,
        seed=42,
        n_jobs=1,
        experiment_id="exp",
    )
    if stage == "tf1":
        base["sample_frac"] = 0.5
    elif stage == "tf2":
        base.update(
            sample_frac=0.5,
            top_k=10,
            prior_results={},
            prior_source="exp1",
            fixed_params={},
            drop_params=set(),
            clip_ranges={},
            proposed_bounds={},
            proposed_bounds_path=None,
            drop_models=[],
        )
    elif stage == "tf3":
        base.update(
            top_k=10,
            prior_results={},
            prior_source="exp2",
            fixed_params={},
            drop_models=[],
        )
    else:
        raise ValueError(f"unknown stage {stage!r}")
    base.update(overrides)
    return base


def _two_head_dataset(n: int = 40, n_classes: int = 3) -> TFIDFDataset:
    labels = np.tile(np.arange(n_classes), n // n_classes + 1)[:n]
    texts = [f"text {i}" for i in range(n)]
    return TFIDFDataset(
        texts=texts,
        labels={"priority": labels, "type": labels.copy()},
        lang_ids=np.zeros(n, dtype=np.int64),
    )


def _single_class_dataset(n: int = 10) -> TFIDFDataset:
    """is_trainable()/valid_indices() see >=2 classes overall (passing the
    first guard), but the sampled subset ends up single-class: exercises the
    'sample has only 1 class' skip branch, distinct from the zero-valid-rows
    branch."""
    labels = np.array([0] * (n - 1) + [1])
    texts = [f"text {i}" for i in range(n)]
    return TFIDFDataset(
        texts=texts, labels={"priority": labels}, lang_ids=np.zeros(n, dtype=np.int64)
    )


def _fake_pipeline():
    pipeline = MagicMock()
    pipeline.predict.side_effect = lambda texts: np.zeros(len(texts), dtype=int)
    return pipeline


def _phase_result(score: float = 0.5, std: float = 0.05, pipeline=None):
    result = MagicMock()
    result.best_score = score
    result.best_std = std
    result.search.cv_results_ = {}
    result.best_params = {}
    result.search.best_estimator_ = pipeline if pipeline is not None else _fake_pipeline()
    return result


# ── mock fixtures ────────────────────────────────────────────────────────────


def _tf1_tf2_mocks():
    """The patches tf1 and tf2 share (neither saves a checkpoint, unlike tf3)."""
    with (
        patch("src.hpo.hpo_stage_tfidf.mlflow") as mock_mlflow,
        patch("src.hpo.tfidf_stage_base.mlflow", mock_mlflow),
        patch("src.model.tfidf_model.run_phase") as mock_run_phase,
        patch("src.model.tfidf_model.TFIDFModel") as mock_model_cls,
        patch("src.hpo.tfidf_stage_base.TFIDFDataset") as mock_ds_cls,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="parent-run-id") as mock_create,
        patch("src.tracking.mlflow_logging.log_candidate_trials") as mock_log_candidates,
        patch("src.evaluation.scoring.per_language_cv_metrics", return_value={}) as mock_lang_metrics,
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        yield {
            "mlflow": mock_mlflow,
            "run_phase": mock_run_phase,
            "model_cls": mock_model_cls,
            "ds_cls": mock_ds_cls,
            "create_run": mock_create,
            "log_candidates": mock_log_candidates,
            "lang_metrics": mock_lang_metrics,
        }


@pytest.fixture()
def tf1_mocks():
    yield from _tf1_tf2_mocks()


@pytest.fixture()
def tf2_mocks():
    yield from _tf1_tf2_mocks()


@pytest.fixture()
def tf1_lr_mocks(tf1_mocks):
    """tf1_mocks offering one "lr" model for every head, the TF1Stage tests' shared setup."""
    mock_model = MagicMock(param_distributions={})
    mock_model.name = "lr"
    tf1_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    return tf1_mocks


@pytest.fixture()
def tf3_mocks(tmp_path):
    with (
        patch("src.hpo.hpo_stage_tfidf.mlflow") as mock_mlflow,
        patch("src.hpo.tfidf_stage_base.mlflow", mock_mlflow),
        patch("src.model.tfidf_model.run_phase") as mock_run_phase,
        patch("src.model.tfidf_model.TFIDFModel") as mock_model_cls,
        patch("src.hpo.tfidf_stage_base.TFIDFDataset") as mock_ds_cls,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="run-id") as mock_create,
        patch("src.tracking.mlflow_logging.log_candidate_trials") as mock_log_candidates,
        patch("src.tracking.mlflow_db.load_cross_pass_scores", return_value=[]) as mock_cross_pass,
        patch("src.hpo.hpo_stage_tfidf.joblib") as mock_joblib,
        # tf3 writes checkpoints/{corpus}/tfidf/ -- redirected so tmp_path is the checkpoint root
        patch("src.hpo.hpo_stage_tfidf.CHECKPOINTS_DIR", tmp_path),
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        # Writes real, deterministic bytes into the BytesIO buffer TF3Stage
        # passes it, so the sha256 fingerprint TF3Stage computes is a real,
        # assertable value instead of the hash of an untouched empty buffer.
        mock_joblib.dump.side_effect = lambda obj, buf: buf.write(repr(obj).encode())
        yield {
            "mlflow": mock_mlflow,
            "run_phase": mock_run_phase,
            "model_cls": mock_model_cls,
            "ds_cls": mock_ds_cls,
            "create_run": mock_create,
            "log_candidates": mock_log_candidates,
            "cross_pass": mock_cross_pass,
            "joblib": mock_joblib,
        }


# ── shared behavior: parent-run grain + nesting depth ───────────────────────


def test_search_stage_creates_one_parent_run_per_head_model_pair(request, tmp_path):
    """Direct regression test for the now-unified parent-run grain: TF2 used
    to cache one parent per (corpus, model) *across heads* instead of
    per (head, model); TF1/TF3 already created one per (model, head) every
    time. All three must now behave identically here. 2 heads x 2 models is
    the minimum case that actually distinguishes "one parent per model" from
    the real "one parent per (model, head)": a 1-head case can't tell them
    apart, which is why the old TF1-only version of this test only proved the
    grain by accident."""
    violations: list[str] = []

    for stage_name in ("tf1", "tf2", "tf3"):
        with checked(violations, stage_name):
            mocks = request.getfixturevalue(f"{stage_name}_mocks")
            stage_cls = _STAGE_CLASSES[stage_name]

            mocks["ds_cls"].load.return_value = _two_head_dataset(n=40, n_classes=3)
            model_a = MagicMock(param_distributions={})
            model_a.name = "svm"
            model_b = MagicMock(param_distributions={})
            model_b.name = "cnb"
            mocks["model_cls"].make_models_filtered.return_value = [model_a, model_b]
            mocks["run_phase"].return_value = (_phase_result(), 1.0)

            stage_cls(**_kwargs(stage_name, label_cols=["priority", "type"])).run()

            if mocks["create_run"].call_count != 4:
                violations.append(
                    f"{stage_name}: Stage.run() must create exactly one parent MLflow run per "
                    f"(head, model) pair (2 heads x 2 models = 4), not cache/reuse one — "
                    f"got {mocks['create_run'].call_count}"
                )

    if violations:
        raise AssertionError(
            f"Validation def test_search_stage_creates_one_parent_run_per_head_model_pair failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_search_stage_never_nests_a_run_inside_another_nested_run(request, tmp_path):
    """Every tf-idf HPO stage's run tree is documented as exactly two levels
    deep: one (corpus, head, model) parent with at most one layer of
    nested=True children under it (trial__NNN candidates via
    log_candidate_trials). A third level would mean some run nested a further
    nested=True call inside an already-open one, which TF3Stage's now-removed
    trial__eval middle layer used to risk. This is the direct regression
    guard for that invariant."""
    violations: list[str] = []

    for stage_name in ("tf1", "tf2", "tf3"):
        with checked(violations, stage_name):
            mocks = request.getfixturevalue(f"{stage_name}_mocks")
            depth = track_run_nesting_depth(mocks["mlflow"])

            mocks["ds_cls"].load.return_value = _trainable_dataset(n=20, n_classes=3)
            model = MagicMock(param_distributions={})
            model.name = "svm"
            mocks["model_cls"].make_models_filtered.return_value = [model]
            mocks["run_phase"].return_value = (_phase_result(), 1.0)

            _STAGE_CLASSES[stage_name](**_kwargs(stage_name)).run()

            if depth[1] > 1:
                violations.append(
                    f"{stage_name}: Stage.run() must never nest a run inside another already-open "
                    f"nested=True run — max nesting depth observed was {depth[1]}, expected <= 1"
                )

    if violations:
        raise AssertionError(
            f"Validation def test_search_stage_never_nests_a_run_inside_another_nested_run failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── TfidfHPOStage._parse_kwargs() ────────────────────────────────────────────


def test_parse_kwargs_missing_required_key_raises_naming_it():
    """The actual regression guard for the drift bug that started this
    cleanup: a missing/renamed required key must fail loudly, at construction,
    naming the exact key, not silently drift until some deep runtime
    failure."""
    kwargs = _kwargs("tf1")
    del kwargs["n_trials"]
    with pytest.raises(KeyError, match="n_trials"):
        TF1Stage(**kwargs)._parse_kwargs()


def test_parse_kwargs_round_trip_every_field():
    kwargs = _kwargs(
        "tf2",
        top_k=15,
        fixed_params={"a": 1},
        drop_params={"b"},
        clip_ranges={"c": (0.1, 0.9)},
    )
    args = TF2Stage(**kwargs)._parse_kwargs()

    violations: list[str] = []
    fields = (
        "corpus", "label_cols", "n_trials", "cv_splits", "seed", "n_jobs", "experiment_id",
        "sample_frac", "top_k", "fixed_params", "drop_params", "clip_ranges", "prior_results",
        "prior_source",
    )
    for field in fields:
        with checked(violations, field):
            got = getattr(args, field)
            if got != kwargs[field]:
                violations.append(f"{field}: _parse_kwargs must carry the kwarg through unchanged, expected {kwargs[field]!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def TfidfHPOStage._parse_kwargs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_parse_kwargs_optional_fields_default_to_none_when_omitted():
    minimal = dict(
        corpus="multi_lang",
        label_cols=["priority"],
        n_trials=5,
        cv_splits=2,
        seed=42,
        n_jobs=1,
        experiment_id="exp",
    )
    args = TF1Stage(**minimal)._parse_kwargs()

    violations: list[str] = []
    for field in ("sample_frac", "drop_models", "fixed_params", "top_k", "prior_results"):
        with checked(violations, field):
            got = getattr(args, field)
            if got is not None:
                violations.append(f"{field}: an omitted optional field must default to None, not raise, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def TfidfHPOStage._parse_kwargs (omitted fields) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_parse_kwargs_tf2_cache_fields_pass_through_by_identity():
    """TF2's prior_results dict must be the SAME object passed in, not a copy
    - a downstream change that started copying it would still pass every
    equality check but silently break any caller that mutates it in place."""
    shared_prior_results: dict = {}
    kwargs = _kwargs("tf2", prior_results=shared_prior_results)
    args = TF2Stage(**kwargs)._parse_kwargs()
    assert args.prior_results is shared_prior_results, (
        "prior_results must pass through by identity, not be copied"
    )


# ── TF1Stage ─────────────────────────────────────────────────────────────────


def test_tf1stage_calls_run_phase_for_trainable_head(tf1_lr_mocks):
    tf1_lr_mocks["ds_cls"].load.return_value = _trainable_dataset()
    tf1_lr_mocks["run_phase"].return_value = (_phase_result(), 1.0)

    TF1Stage(**_kwargs("tf1")).run()

    tf1_lr_mocks["run_phase"].assert_called_once()


def test_tf1stage_skips_untrainable_head(tf1_lr_mocks):
    tf1_lr_mocks["ds_cls"].load.return_value = _trainable_dataset(n=5, trainable=False)

    TF1Stage(**_kwargs("tf1")).run()

    tf1_lr_mocks["run_phase"].assert_not_called()


def test_tf1stage_logs_mlflow_tags(tf1_lr_mocks):
    tf1_lr_mocks["ds_cls"].load.return_value = _trainable_dataset()
    tf1_lr_mocks["run_phase"].return_value = (_phase_result(), 0.5)
    tf1_lr_mocks["lang_metrics"].return_value = {"f1_en": 0.9}

    TF1Stage(**_kwargs("tf1", seed=0, experiment_id="exp1")).run()

    tf1_lr_mocks["mlflow"].set_tag.assert_called()


def test_tf1stage_logs_candidate_children_via_shared_helper(tf1_lr_mocks):
    """TF1Stage must reach the real mlflow_logging.log_candidate_trials
    function (via TfidfHPOStage._log_candidate_children), not the two
    nonexistent functions the pre-refactor tests used to patch
    (src.tracking.mlflow_db.log_candidate_traces, src.evaluation.scoring.log_per_language_f1)."""
    tf1_lr_mocks["ds_cls"].load.return_value = _trainable_dataset()
    tf1_lr_mocks["run_phase"].return_value = (_phase_result(), 1.0)

    TF1Stage(**_kwargs("tf1")).run()

    tf1_lr_mocks["log_candidates"].assert_called_once()


# ── TF2Stage ─────────────────────────────────────────────────────────────────


def test_tf2stage_happy_path_uses_narrowed_distributions(tf2_mocks):
    tf2_mocks["ds_cls"].load.return_value = _trainable_dataset()
    mock_model = MagicMock(param_distributions={"clf__C": "wide"})
    mock_model.name = "svm"
    tf2_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    tf2_mocks["run_phase"].return_value = (_phase_result(), 1.0)

    TF2Stage(
        **_kwargs(
            "tf2",
            prior_results={("priority", "svm"): [{"params": {"clf__C": 1.0}, "score": 0.9}]},
        )
    ).run()

    phase_cfg = tf2_mocks["run_phase"].call_args.args[2]
    assert phase_cfg.search.param_distributions != {"clf__C": "wide"}, (
        "with real phase-1 candidates, TF2Stage must narrow the distributions via "
        "tfidf_model.resolve_distributions rather than using the model's raw wide "
        "param_distributions unmodified"
    )


def test_tf2stage_no_candidates_falls_back_to_standard_distributions(tf2_mocks):
    tf2_mocks["ds_cls"].load.return_value = _trainable_dataset()
    mock_model = MagicMock(param_distributions={"clf__C": "wide-dist"})
    mock_model.name = "svm"
    tf2_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    tf2_mocks["run_phase"].return_value = (_phase_result(), 1.0)

    TF2Stage(**_kwargs("tf2", prior_results={})).run()

    phase_cfg = tf2_mocks["run_phase"].call_args.args[2]
    assert phase_cfg.search.param_distributions == {"clf__C": "wide-dist"}, (
        "with no prior candidates, TF2Stage must fall back to the model's own wide "
        "param_distributions unmodified"
    )


def test_tf2stage_clip_ranges_override_applied(tf2_mocks):
    tf2_mocks["ds_cls"].load.return_value = _trainable_dataset()
    mock_model = MagicMock(param_distributions={"clf__C": "wide"})
    mock_model.name = "svm"
    tf2_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    tf2_mocks["run_phase"].return_value = (_phase_result(), 1.0)

    TF2Stage(
        **_kwargs(
            "tf2",
            prior_results={("priority", "svm"): [{"params": {"clf__C": 1.0}, "score": 0.9}]},
            clip_ranges={"clf__C": (0.1, 10.0)},
        )
    ).run()

    phase_cfg = tf2_mocks["run_phase"].call_args.args[2]
    assert hasattr(phase_cfg.search.param_distributions["clf__C"], "rvs"), (
        "a clip_ranges override for clf__C must replace the IQR-derived value with an "
        "rvs-capable loguniform distribution"
    )


def test_tf2stage_single_class_sample_is_skipped(tf2_mocks):
    tf2_mocks["ds_cls"].load.return_value = _single_class_dataset()
    mock_model = MagicMock(param_distributions={})
    mock_model.name = "svm"
    tf2_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    with patch("src.hpo.tfidf_stage_base.StratifiedShuffleSplit") as mock_sss_cls:
        # deterministically select rows 0,1,2 -- all class 0 in _single_class_dataset
        mock_sss_cls.return_value.split.return_value = iter(
            [(np.array([0, 1, 2]), np.array([3, 4]))]
        )
        TF2Stage(**_kwargs("tf2")).run()

    tf2_mocks["run_phase"].assert_not_called()


def test_tf2stage_logs_fixed_drop_and_clip_params_when_present(tf2_mocks):
    violations: list[str] = []
    tf2_mocks["ds_cls"].load.return_value = _trainable_dataset()
    mock_model = MagicMock(param_distributions={"clf__C": "wide"})
    mock_model.name = "svm"
    tf2_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    tf2_mocks["run_phase"].return_value = (_phase_result(), 1.0)

    with patch("utils.logging_setup.model_logger") as mock_log:
        TF2Stage(
            **_kwargs(
                "tf2",
                fixed_params={"tfidf__sublinear_tf": True},
                drop_params={"tfidf__min_df"},
                clip_ranges={"clf__C": (0.1, 10.0)},
            )
        ).run()

    with checked(violations, "non_empty_fixed_params_logged_with_fixed"):
        if not (any("Fixed params" in str(c.args[0]) for c in mock_log.info.call_args_list)):
            violations.append("non_empty_fixed_params_logged_with_fixed: a non-empty fixed_params must be logged with a 'Fixed params' info message")
    with checked(violations, "non_empty_drop_params_logged_with"):
        if not (any("Dropped params" in str(c.args[0]) for c in mock_log.info.call_args_list)):
            violations.append("non_empty_drop_params_logged_with: a non-empty drop_params must be logged with a 'Dropped params' info message")
    with checked(violations, "non_empty_clip_ranges_logged_with"):
        if not (any("Clipped ranges" in str(c.args[0]) for c in mock_log.info.call_args_list)):
            violations.append("non_empty_clip_ranges_logged_with: a non-empty clip_ranges must be logged with a 'Clipped ranges' info message")

    if violations:
        raise AssertionError(
            f"Validation def tf2stage_logs_fixed_drop_and_clip_params_when_present failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── TF3Stage ─────────────────────────────────────────────────────────────────


def test_tf3stage_skips_non_trainable_head(tf3_mocks, tmp_path):
    tf3_mocks["ds_cls"].load.return_value = _trainable_dataset(trainable=False)
    mock_model = MagicMock(param_distributions={})
    mock_model.name = "svm"
    tf3_mocks["model_cls"].make_models_filtered.return_value = [mock_model]

    TF3Stage(**_kwargs("tf3")).run()

    tf3_mocks["run_phase"].assert_not_called()


def test_tf3stage_happy_path_saves_best_pipeline_with_canonical_copy_and_manifest(tf3_mocks, tmp_path):
    violations: list[str] = []
    tf3_mocks["ds_cls"].load.return_value = _trainable_dataset(n=20, n_classes=3, trainable=True)
    pipeline_a, pipeline_b = _fake_pipeline(), _fake_pipeline()
    model_a = MagicMock(param_distributions={})
    model_a.name = "svm"
    model_b = MagicMock(param_distributions={})
    model_b.name = "cnb"
    tf3_mocks["model_cls"].make_models_filtered.return_value = [model_a, model_b]
    tf3_mocks["run_phase"].side_effect = [
        (_phase_result(score=0.7, std=0.05, pipeline=pipeline_a), 1.0),
        (_phase_result(score=0.9, std=0.05, pipeline=pipeline_b), 1.0),
    ]

    TF3Stage(**_kwargs("tf3")).run()

    tf3_mocks["joblib"].dump.assert_called_once()
    saved_pipeline = tf3_mocks["joblib"].dump.call_args[0][0]
    with checked(violations, "higher_scoring_model_cv_macro_f1_0_9_one"):
        if not (saved_pipeline is pipeline_b):
            violations.append("higher_scoring_model_cv_macro_f1_0_9_one: the higher-scoring model (cv_macro_f1=0.9) must be the one saved when there is no "
                "cross-pass history")
    # transformer-family layout: a dated file (head__UTC ts__solver__fp10), the canonical
    # best_{head}.pkl copy tf4 reads, and the manifest that verifies it
    ckpt_dir = tmp_path / "multi_lang" / "tfidf"
    dated = [p for p in ckpt_dir.glob("priority__*.pkl")]
    with checked(violations, "dated_file_carry_winning_solver_found"):
        if not (len(dated) == 1 and dated[0].name.split("__")[2] == "cnb"):
            violations.append(f"dated_file_carry_winning_solver_found: the dated file must carry the winning solver, found {[p.name for p in ckpt_dir.iterdir()]}")
    canonical = ckpt_dir / "best_priority.pkl"
    with checked(violations, "canonical_best"):
        if not (canonical.read_bytes() == dated[0].read_bytes()):
            violations.append(f"canonical_best: the canonical best_{head}.pkl must be a byte copy of the dated file")
    manifest = read_checkpoint_manifest(canonical)
    with checked(violations, "canonical_file_verify_against_manifest"):
        if not (manifest is not None):
            violations.append("canonical_file_verify_against_manifest: the canonical file must verify against its manifest")
    with checked(violations, "manifest_credit_tf3_run_that_saved"):
        if not (manifest["stage"] == "tf3" and manifest["run_id"] == "run-id"):
            violations.append(f"manifest_credit_tf3_run_that_saved: the manifest must credit tf3 and the run that saved it, got {manifest!r}")
    with checked(violations, "no_summary_json_written_any_more"):
        if not (list(tmp_path.rglob("*.json")) == [ckpt_dir / "best_priority.manifest.json"]):
            violations.append("no_summary_json_written_any_more: no summary JSON is written any more; the manifest is the only JSON")

    if violations:
        raise AssertionError(
            f"Validation def tf3stage_happy_path_saves_best_pipeline_with_canonical_copy_and_manifest failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf3stage_does_not_open_a_nested_trial_eval_run(tf3_mocks, tmp_path):
    """The nested trial__eval child TF3Stage used to open per (head, model) is
    gone: results now log directly on the (head, model) parent, the same
    shape TF1/TF2 use."""
    tf3_mocks["ds_cls"].load.return_value = _trainable_dataset(n=20, n_classes=3, trainable=True)
    mock_model = MagicMock(param_distributions={})
    mock_model.name = "svm"
    tf3_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    tf3_mocks["run_phase"].return_value = (_phase_result(score=0.8, std=0.01), 1.0)

    TF3Stage(**_kwargs("tf3")).run()

    trial_eval_calls = [
        c for c in tf3_mocks["mlflow"].start_run.call_args_list
        if c.kwargs.get("run_name") == "trial__eval"
    ]
    assert trial_eval_calls == [], (
        "TF3Stage must no longer open a nested trial__eval run — results log directly "
        "on the (head, model) parent now that every (head, model) pair already has one"
    )


def test_tf3stage_names_saved_pipeline_by_fingerprint_and_logs_no_path_params(tf3_mocks, tmp_path):
    violations: list[str] = []
    tf3_mocks["ds_cls"].load.return_value = _trainable_dataset(n=20, n_classes=3, trainable=True)
    mock_model = MagicMock(param_distributions={})
    mock_model.name = "svm"
    tf3_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    pipeline = _fake_pipeline()
    tf3_mocks["run_phase"].return_value = (_phase_result(score=0.8, std=0.01, pipeline=pipeline), 1.0)

    TF3Stage(**_kwargs("tf3")).run()

    expected_fingerprint = hashlib.sha256(repr(pipeline).encode()).hexdigest()
    ckpt_dir = tmp_path / "multi_lang" / "tfidf"

    saved_files = list(ckpt_dir.glob(f"priority__*__svm__{expected_fingerprint[:10]}.pkl"))
    with checked(violations, "saved_pipeline_filename_embed_solver"):
        if not (len(saved_files) == 1):
            violations.append(f"saved_pipeline_filename_embed_solver: the saved pipeline filename must embed the solver and the fingerprint's first 10 hex "
                f"chars, found {[p.name for p in ckpt_dir.iterdir()]}")
    with checked(violations, "manifest_record_sha256_exact_bytes"):
        if not (read_checkpoint_manifest(ckpt_dir / "best_priority.pkl")["sha256"] == expected_fingerprint):
            violations.append("manifest_record_sha256_exact_bytes: the manifest must record the sha256 of the exact bytes joblib.dump wrote")
    logged = {c.args[0] for c in tf3_mocks["mlflow"].log_param.call_args_list}
    with checked(violations, "tf4_finds_pipeline_through_manifest_now"):
        if not (not logged & {"local_model_path", "local_model_fingerprint"}):
            violations.append("tf4_finds_pipeline_through_manifest_now: tf4 finds the pipeline through the manifest now; the path/fingerprint params are gone")

    if violations:
        raise AssertionError(
            f"Validation def tf3stage_names_saved_pipeline_by_fingerprint_and_logs_no_path_params failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf3stage_selection_ranking(tf3_mocks, tmp_path):
    """TF3Stage's winner selection is stability-adjusted, not a raw-mean
    argmax: within one pass it ranks by mean - k*std, and
    across passes the cross-pass mean/std -- not just this pass's own score
    -- decides the winner."""
    violations: list[str] = []

    with checked(violations, "stability_adjusted_not_raw_mean"):
        # A candidate with a slightly higher mean but much higher std must
        # lose to a more consistent one, exercised here via each model's own
        # cv_macro_f1/cv_macro_f1_std (no cross-pass history in this case, so
        # cross_pass_score reduces to the within-pass score).
        tf3_mocks["ds_cls"].load.return_value = _trainable_dataset(n=20, n_classes=3, trainable=True)
        pipeline_lucky, pipeline_consistent = _fake_pipeline(), _fake_pipeline()
        model_lucky = MagicMock(param_distributions={})
        model_lucky.name = "svm"
        model_consistent = MagicMock(param_distributions={})
        model_consistent.name = "logreg_saga"
        tf3_mocks["model_cls"].make_models_filtered.return_value = [model_lucky, model_consistent]
        # svm: mean=0.85, std=0.20 -> adjusted 0.65; logreg_saga: mean=0.83, std=0.02 -> adjusted 0.81
        tf3_mocks["run_phase"].side_effect = [
            (_phase_result(score=0.85, std=0.20, pipeline=pipeline_lucky), 1.0),
            (_phase_result(score=0.83, std=0.02, pipeline=pipeline_consistent), 1.0),
        ]

        TF3Stage(**_kwargs("tf3")).run()

        saved_pipeline = tf3_mocks["joblib"].dump.call_args[0][0]
        if saved_pipeline is not pipeline_consistent:
            violations.append(
                "stability_adjusted_not_raw_mean: the lower-mean but much lower-std model must win "
                "selection under mean - k*std ranking"
            )

    with checked(violations, "cross_pass_history"):
        tf3_mocks["ds_cls"].load.return_value = _trainable_dataset(n=20, n_classes=3, trainable=True)
        pipeline_a, pipeline_b = _fake_pipeline(), _fake_pipeline()
        model_a = MagicMock(param_distributions={})
        model_a.name = "svm"
        model_b = MagicMock(param_distributions={})
        model_b.name = "cnb"
        tf3_mocks["model_cls"].make_models_filtered.return_value = [model_a, model_b]
        # This pass: svm scores higher (0.9) than cnb (0.8).
        tf3_mocks["run_phase"].side_effect = [
            (_phase_result(score=0.9, std=0.01, pipeline=pipeline_a), 1.0),
            (_phase_result(score=0.8, std=0.01, pipeline=pipeline_b), 1.0),
        ]
        # But svm has a noisy history (mean drops a lot once combined with this pass),
        # while cnb has a tight, consistently high history.
        tf3_mocks["cross_pass"].side_effect = [
            [0.5, 0.5, 0.5],  # svm's prior passes - this pass's 0.9 looks like a fluke
            [0.79, 0.79, 0.79],  # cnb's prior passes - consistent with this pass's 0.8
        ]

        TF3Stage(**_kwargs("tf3")).run()

        saved_pipeline = tf3_mocks["joblib"].dump.call_args[0][0]
        if saved_pipeline is not pipeline_b:
            violations.append(
                "cross_pass_history: cnb must win selection because its cross-pass history is "
                "consistent with this pass, while svm's noisy history makes this pass's high score "
                "look like a fluke"
            )

    if violations:
        raise AssertionError(
            f"Validation def test_tf3stage_selection_ranking failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf3stage_no_head_results_skips_save(tf3_mocks, tmp_path):
    tf3_mocks["ds_cls"].load.return_value = _trainable_dataset(trainable=True)
    tf3_mocks["model_cls"].make_models_filtered.return_value = []  # no models at all

    violations: list[str] = []
    with checked(violations, "run_completes"):
        TF3Stage(**_kwargs("tf3")).run()
    with checked(violations, "no_dump_call"):
        tf3_mocks["joblib"].dump.assert_not_called()
    with checked(violations, "no_pickle_on_disk"):
        saved = list(tmp_path.rglob("*.pkl"))
        if saved:
            violations.append(
                f"no_pickle_on_disk: with no model results at all, nothing must be saved, got {saved!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def TF3Stage.run failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tf3stage_does_not_load_test_split(tf3_mocks, tmp_path):
    """TF3Stage must never call TFIDFDataset.load(..., split='test'): that
    contact belongs to TF4Stage."""
    tf3_mocks["ds_cls"].load.return_value = _trainable_dataset(n=20, n_classes=3, trainable=True)
    mock_model = MagicMock(param_distributions={})
    mock_model.name = "svm"
    tf3_mocks["model_cls"].make_models_filtered.return_value = [mock_model]
    tf3_mocks["run_phase"].return_value = (_phase_result(score=0.8, std=0.01), 1.0)

    TF3Stage(**_kwargs("tf3")).run()

    for call in tf3_mocks["ds_cls"].load.call_args_list:
        assert call.kwargs.get("split") != "test", (
            f"TF3Stage must never load the test split — call {call} passed split='test'"
        )


# ── _min_viable_sample_frac ───────────────────────────────────────────────────────────────────
#
# Tests for src/hpo/tfidf_stage_base.py::TfidfHPOStage._min_viable_sample_frac.
#
# Rare-class sample_frac floor (from the TF-IDF sweep-tightening analysis),
# StratifiedShuffleSplit preserves proportions, not absolute counts, so a rare class can
# still end up with too few rows to stratify meaningfully across n_splits CV folds.


def test_min_viable_sample_frac_raises_for_rare_class():
    # class 1 has only 4 rows out of 100 -- at sample_frac=0.20 it would only
    # get ~1 row, too few for 2 rows/fold across 5 folds.
    labels = np.array([0] * 96 + [1] * 4)
    frac = TfidfHPOStage._min_viable_sample_frac(labels, n_splits=5, min_per_class_per_fold=2)
    # required = 2*5/4 = 2.5 > 1.0 in principle, clamped below 1.0
    assert frac == 0.99, "a rare class needing >100% sampling must be floored to the 0.99 clamp, not left over 1.0"


def test_min_viable_sample_frac_no_floor_needed_for_balanced_classes():
    labels = np.array([0] * 50 + [1] * 50)
    frac = TfidfHPOStage._min_viable_sample_frac(labels, n_splits=5, min_per_class_per_fold=2)
    # required = 2*5/50 = 0.20
    assert frac == 0.20, "balanced classes with enough rows per fold must not be floored above the natural required fraction"


def test_min_viable_sample_frac_clamped_below_one():
    violations: list[str] = []
    labels = np.array([0] * 99 + [1] * 1)
    frac = TfidfHPOStage._min_viable_sample_frac(labels, n_splits=5, min_per_class_per_fold=2)
    with checked(violations, "sample_frac_floor_never_reach_or_exceed"):
        if not (frac < 1.0):
            violations.append("sample_frac_floor_never_reach_or_exceed: the sample_frac floor must never reach or exceed 1.0, even for an extremely rare class")
    with checked(violations, "clamp_land_exactly_at_0_99_not_some"):
        if not (frac == 0.99):
            violations.append("clamp_land_exactly_at_0_99_not_some: the clamp must land exactly at 0.99, not some other sub-1.0 value")

    if violations:
        raise AssertionError(
            f"Validation def min_viable_sample_frac_clamped_below_one failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_min_viable_sample_frac_empty_labels_returns_one():
    frac = TfidfHPOStage._min_viable_sample_frac(np.array([], dtype=np.int64), n_splits=5)
    assert frac == 1.0, "empty labels must default to sample_frac=1.0 rather than raising or dividing by zero"
