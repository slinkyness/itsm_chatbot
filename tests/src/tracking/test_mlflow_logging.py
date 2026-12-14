"""
Tests for src/tracking/mlflow_logging.py: trial param/metric renaming, corpus-run
creation, and per-trial MLflow logging shared by the transformer HPO stages.

Split out of the former tests/model/test_transformer_utils.py (1741 lines),
see tests/src/hpo/test_hpo_search_space.py,
tests/src/model/test_train_runtime.py,
tests/src/model/test_training_loop_helpers.py, and
tests/src/model/test_training_loop_family_adapter.py for the other pieces.

Covers:
  - _rename_trial_params: key renaming, __ filter, TRIAL_PARAM_DROP
  - _validate_trial_metrics: canonical/untouched/diagnostic passthrough, and the
                              hard error on any non-canonical key,
                              untouched keys (val_loss / elapsed_seconds)
  - create_corpus_run: tags set, run name format (mocked MLflow client)
  - log_transformer_trial / log_trial_failure: param/metric renaming applied,
                              failure tags

Fail-complete convention: every group of test functions that exercised
different scenarios of the SAME production callable is merged into one test
function collecting every failure into `violations` (see tests/README_TESTS.md
and tests/src/etl/test_transform_cleaning.py for the reference shape). A
callable covered by only one scenario in this file (log_trial_failure) stays
a plain `assert`.

Known limitations
------------------
`set_train_runtime`/the module-global TrainRuntime singleton is gone (see
src/model/train_runtime.py's own module docstring). `log_transformer_trial`
now takes the already-resolved `TrainRuntime` and a `TrialOutcome`
(metrics + loss_curve, see src/schema/trial_request.py) directly as explicit
arguments, instead of individual `metrics=`/`loss_curve=`/`lr_sched=` kwargs
read against a global: every LR-schedule-provenance case below constructs a
real `TrainRuntime`/`TrialOutcome` and passes it in.
`test_log_trial_lr_sched_absent_by_default` is dropped: `runtime` is now a
required positional argument (no default), so there is no longer any way to
*omit* early_stop/lr_sched information from a call: `train__early_stop`/
`train__lr_sched` are unconditionally logged as "on" or "off" on every trial,
never absent. The (family, head) CLI-override resolution
(`--lr_sched_peak_for`) that used to happen inside a global-state
`resolve_lr_schedule_peak` also moved upstream, into
hpo_stage_transformer.py/transformer_hpo.py, before a `TrialContext` is ever
built (see src/schema/training.py's `TrainRuntime.resolve_lr_sched_peak_for_head`
and its own tests in tests/src/model/test_train_runtime.py) --
`log_transformer_trial` just receives the already-resolved `lr_sched_peak`/
`lr_sched_peak_source` as plain kwargs, which the
`peak_source_reflects_cli_override` case now passes directly rather than
deriving through a global CLI-parse step.
"""

from unittest.mock import MagicMock

from src.config.etl import GLOBAL_LANG_VOCAB
from src.hpo.hpo_search_space import KNOWN_HP_KEYS
from src.model.training_loop import _compute_head_metrics, accumulate_lang_metrics
from src.schema.mlflow_naming import (
    _TRIAL_PARAM_DROP,
    _TRIAL_PARAM_RENAME,
    ORACLE_PARENT_METRIC_PREFIX,
    TEACHER_FORCING_TAGS,
    MetricKey,
    OracleParentMetricKey,
)
from src.schema.training import TrainRuntime
from src.schema.trial_request import TrialOutcome
from src.tracking.mlflow_logging import (
    _rename_trial_params,
    _validate_trial_metrics,
    create_corpus_run,
    log_transformer_trial,
    log_trial_failure,
)
from tests.conftest import checked
from tests.src.model.conftest import configure_mlflow_run_ctx, patch_lazy_mlflow

# ── _rename_trial_params ──────────────────────────────────────────────────────


def test_rename_trial_params():
    violations: list[str] = []

    with checked(violations, "seed_becomes_trial_seed"):
        # "seed" → "trial__seed" and only kept if "__" in key
        out = _rename_trial_params({"seed": 42})
        if "trial__seed" not in out:
            violations.append(f"seed_becomes_trial_seed: 'seed' must be renamed to 'trial__seed', got {out!r}")

    with checked(violations, "learning_rate_renamed"):
        out = _rename_trial_params({"learning_rate": 1e-4})
        if "model__lr" not in out:
            violations.append(f"learning_rate_renamed: 'learning_rate' must be renamed to 'model__lr', got {out!r}")

    with checked(violations, "drops_trial_idx"):
        out = _rename_trial_params({"trial_idx": 7, "learning_rate": 1e-4})
        if "trial_idx" in out:
            violations.append(
                f"drops_trial_idx: 'trial_idx' is in TRIAL_PARAM_DROP and must not appear in output, got {out!r}"
            )

    with checked(violations, "only_double_underscore_keys_kept"):
        # Keys without __ in the final name must be filtered out.
        out = _rename_trial_params({"some_plain_key": "value"})
        if not all("__" in k for k in out):
            violations.append(f"only_double_underscore_keys_kept: any output key lacking '__' must have been filtered out, got {out!r}")

    with checked(violations, "unknown_key_passthrough_if_has_double_underscore"):
        # Unknown keys are returned unchanged if they contain __.
        out = _rename_trial_params({"model__custom": "x"})
        if "model__custom" not in out:
            violations.append(
                f"unknown_key_passthrough_if_has_double_underscore: an unrecognized key already containing "
                f"'__' must pass through unchanged, got {out!r}"
            )

    with checked(violations, "dropout_renamed"):
        out = _rename_trial_params({"dropout": 0.1})
        if "model__dropout" not in out:
            violations.append(f"dropout_renamed: 'dropout' must be renamed to 'model__dropout', got {out!r}")

    with checked(violations, "unfrozen_layers_renamed"):
        # The freeze-depth axis uh1/sh3 actually sweep. Its rename entry was
        # keyed on 'frozen_layers' - a key nothing produces - so the real
        # 'unfrozen_layers' fell through to the "__" filter and was silently
        # dropped from every run.
        out = _rename_trial_params({"unfrozen_layers": 6})
        if out.get("model__train_layers") != 6:
            violations.append(
                f"unfrozen_layers_renamed: 'unfrozen_layers' must be renamed to 'model__train_layers', not "
                f"dropped by the '__' filter, got {out!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _rename_trial_params failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── _validate_trial_metrics ───────────────────────────────────────────────────
#
# There is no legacy->canonical translation left to test: both producers build
# canonical names through MetricKey at the source, so this function only checks
# that what arrives is already canonical, and RAISES otherwise. The old
# translation tests are gone with the translation.


def test_validate_trial_metrics():
    violations: list[str] = []

    with checked(violations, "canonical_passthrough"):
        out = _validate_trial_metrics({"f1__queue__de__m": 0.5, "f1__global__all__m": 0.85})
        if out != {"f1__queue__de__m": 0.5, "f1__global__all__m": 0.85}:
            violations.append(f"canonical_passthrough: canonical keys must pass through unchanged, values included, got {out!r}")

    with checked(violations, "returns_a_copy"):
        src = {"f1__global__all__m": 0.85}
        out = _validate_trial_metrics(src)
        out["f1__type__all__m"] = 0.1
        if "f1__type__all__m" in src:
            violations.append("returns_a_copy: the caller's dict must not be mutated by the validator")

    for key, value in [("val_loss", 0.3), ("elapsed_seconds", 12.5), ("batch_size_effective", 64.0)]:
        with checked(violations, f"untouched_keys_pass[{key}]"):
            out = _validate_trial_metrics({key: value})
            if out != {key: value}:
                violations.append(f"untouched_keys_pass[{key}]: {key} is not head-scoped and must pass through unchanged, got {out!r}")

    with checked(violations, "diagnostic_key_passes"):
        out = _validate_trial_metrics({"fit_seconds__priority__all__m": 3.5})
        if "fit_seconds__priority__all__m" not in out:
            violations.append("diagnostic_key_passes: diagnostic bases share the canonical shape and must be accepted")

    for legacy_key in ["f1_mean", "f1_priority", "accuracy_queue", "recall_type", "f1_langde_priority"]:
        with checked(violations, f"legacy_flat_key_raises[{legacy_key}]"):
            # The exact shapes the transformer producer used to emit must now
            # be a hard error. They were silently DROPPED for weeks, which is
            # how every transformer trial came to log zero classification
            # metrics without anyone noticing.
            try:
                _validate_trial_metrics({legacy_key: 0.5})
            except ValueError as exc:
                if legacy_key not in str(exc):
                    violations.append(
                        f"legacy_flat_key_raises[{legacy_key}]: expected {legacy_key!r} named in the error, got {exc!r}"
                    )
            else:
                violations.append(
                    f"legacy_flat_key_raises[{legacy_key}]: expected a ValueError for the legacy key "
                    f"{legacy_key!r}, none was raised"
                )

    with checked(violations, "garbage_key_raises"):
        try:
            _validate_trial_metrics({"garbage_metric_xyz": 0.0})
        except ValueError as exc:
            if "garbage_metric_xyz" not in str(exc):
                violations.append(f"garbage_key_raises: expected 'garbage_metric_xyz' named in the error, got {exc!r}")
        else:
            violations.append("garbage_key_raises: expected a ValueError for an unrecognized metric key, none was raised")

    with checked(violations, "oracle_parent_keys_pass_beside_standard"):
        # The teacher-forcing variant logs both families on one trial: each passes unchanged.
        inner = MetricKey("f1", "l2")
        both = {str(inner): 0.6, str(OracleParentMetricKey(inner)): 0.7}
        out = _validate_trial_metrics(both)
        if out != both:
            violations.append(f"oracle_parent_keys_pass_beside_standard: both key families must pass unchanged, got {out!r}")

    with checked(violations, "malformed_oracle_key_raises"):
        bad = f"{ORACLE_PARENT_METRIC_PREFIX}f1__l2"
        try:
            _validate_trial_metrics({bad: 0.5})
        except ValueError as exc:
            if bad not in str(exc):
                violations.append(f"malformed_oracle_key_raises: expected {bad!r} named in the error, got {exc!r}")
        else:
            violations.append(f"malformed_oracle_key_raises: {bad!r} has no canonical inner key and must raise")

    with checked(violations, "accepts_real_producer_output"):
        # The real producers' combined output must pass the validator
        # unchanged. Built by CALLING _compute_head_metrics and
        # accumulate_lang_metrics rather than by hand-writing their key
        # shapes: a hand-written fixture would keep passing if the producers
        # drifted, which is precisely the failure being guarded against.
        heads = ["priority", "type", "queue"]
        preds = {h: [0, 1, 0, 1, 1, 0] for h in heads}
        labels = {h: [0, 1, 1, 1, 0, 0] for h in heads}
        langs = {h: [0, 0, 0, 1, 1, 1] for h in heads}  # en, de

        metrics = _compute_head_metrics(preds, labels)
        metrics.update(accumulate_lang_metrics(preds, labels, langs, lang_vocab=GLOBAL_LANG_VOCAB))
        metrics["val_loss"] = 0.4

        out = _validate_trial_metrics(metrics)

        if set(out) != set(metrics):
            violations.append("accepts_real_producer_output: no producer key may be rejected or dropped")
        expected_head = {
            f"{base}__{head}__all__m" for base in ("f1", "accuracy", "recall") for head in [*heads, "global"]
        }
        expected_lang = {
            f"{base}__{head}__{lang}__m"
            for base in ("f1", "accuracy", "recall")
            for head in heads
            for lang in ("en", "de")
        }
        if expected_head | expected_lang | {"val_loss"} != set(out):
            violations.append(
                "accepts_real_producer_output: the producers must emit exactly the canonical head-scoped, "
                "language-scoped and untouched keys — recall included at BOTH scopes"
            )

    if violations:
        raise AssertionError(
            f"Validation def _validate_trial_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── create_corpus_run ─────────────────────────────────────────────────────────


def _mock_client():
    client = MagicMock()
    run = MagicMock()
    run.info.run_id = "run-abc-123"
    client.create_run.return_value = run
    return client


def test_create_corpus_run():
    violations: list[str] = []

    with checked(violations, "returns_run_id"):
        client = _mock_client()
        run_id = create_corpus_run(
            client, "exp-1", "multi_lang", "tf1", model_family="tfidf", model_name="svm"
        )
        if run_id != "run-abc-123":
            violations.append(f"returns_run_id: create_corpus_run must return the created run's run_id, got {run_id!r}")

    with checked(violations, "sets_corpus_tag"):
        client = _mock_client()
        create_corpus_run(client, "exp-1", "multi_lang", "tf1", model_family="tfidf", model_name="svm")
        tags = client.create_run.call_args.kwargs.get("tags", {})
        if tags.get("corpus") != "multi_lang":
            violations.append(f"sets_corpus_tag: the created run must be tagged with its corpus, got {tags!r}")

    with checked(violations, "sets_stage_tag"):
        client = _mock_client()
        create_corpus_run(client, "exp-1", "multi_lang", "tf2", model_family="tfidf", model_name="cnb")
        tags = client.create_run.call_args.kwargs.get("tags", {})
        if tags.get("stage") != "tf2":
            violations.append(f"sets_stage_tag: the created run must be tagged with its stage, got {tags!r}")

    with checked(violations, "sets_model_family_tag"):
        client = _mock_client()
        create_corpus_run(client, "exp-1", "linux_bugs", "sh3", model_family="subword", model_name="xlmr")
        tags = client.create_run.call_args.kwargs.get("tags", {})
        if tags.get("model_family") != "subword":
            violations.append(f"sets_model_family_tag: the created run must be tagged with its model_family, got {tags!r}")

    with checked(violations, "head_tag_when_provided"):
        client = _mock_client()
        create_corpus_run(
            client, "exp-1", "multi_lang", "tf2", model_family="tfidf", model_name="svm", head="priority"
        )
        tags = client.create_run.call_args.kwargs.get("tags", {})
        if tags.get("head") != "priority":
            violations.append(f"head_tag_when_provided: passing head= must set a head tag on the created run, got {tags!r}")

    with checked(violations, "no_head_tag_when_absent"):
        client = _mock_client()
        create_corpus_run(client, "exp-1", "multi_lang", "tf1", model_family="tfidf", model_name="svm")
        tags = client.create_run.call_args.kwargs.get("tags", {})
        if "head" in tags:
            violations.append("no_head_tag_when_absent: omitting head= must leave the head tag absent, not set to None")

    with checked(violations, "name_contains_corpus_and_stage"):
        client = _mock_client()
        create_corpus_run(client, "exp-1", "linux_bugs", "sh3", model_family="subword", model_name="mbert")
        run_name = client.create_run.call_args.kwargs.get("run_name", "")
        if "linux_bugs" not in run_name:
            violations.append(f"name_contains_corpus_and_stage: the run name must embed the corpus, got {run_name!r}")
        if "sh3" not in run_name:
            violations.append(f"name_contains_corpus_and_stage: the run name must embed the stage, got {run_name!r}")

    if violations:
        raise AssertionError(
            f"Validation def create_corpus_run failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── log_transformer_trial ─────────────────────────────────────────────────────
#
# Every knob below is now threaded explicitly through a real TrainRuntime/
# TrialOutcome (constructed here, not resolved from a global) -- see this
# file's module docstring for the full rationale, including why
# test_log_trial_lr_sched_absent_by_default was dropped.


def test_log_transformer_trial():
    violations: list[str] = []

    with checked(violations, "applies_param_and_metric_renames"):
        with patch_lazy_mlflow() as mock_mlflow:
            configure_mlflow_run_ctx(mock_mlflow)

            log_transformer_trial(
                hp={"learning_rate": 1e-4, "dropout": 0.1, "model_name": "mbert"},
                outcome=TrialOutcome(
                    metrics={
                        "f1__global__all__m": 0.8,
                        "f1__priority__all__m": 0.7,
                        "f1__priority__de__m": 0.6,
                        "recall__priority__de__m": 0.55,
                        "elapsed_seconds": 1.5,
                    },
                    loss_curve=[{"epoch": 1, "loss": 0.5}],
                ),
                runtime=TrainRuntime(),
                parent_run_id="parent-1",
                idx=0,
                trial_seed=42,
                corpus="multi_lang",
            )

        logged_params = mock_mlflow.log_params.call_args.args[0]
        if "model__lr" not in logged_params:
            violations.append("applies_param_and_metric_renames: log_transformer_trial must apply _rename_trial_params to hp before logging")

        # First log_metrics call carries the renamed trial metrics; later calls
        # are the step-indexed loss__ curve rows. The call site, not just the
        # validator. The regression was invisible to the unit tests precisely
        # because nothing asserted what reached log_metrics.
        logged_metrics = mock_mlflow.log_metrics.call_args_list[0].args[0]
        for key in (
            "f1__global__all__m",
            "f1__priority__all__m",
            "f1__priority__de__m",
            "recall__priority__de__m",
        ):
            if key not in logged_metrics:
                violations.append(f"applies_param_and_metric_renames: {key} must reach mlflow.log_metrics, not be dropped en route")
        if mock_mlflow.log_text.called:
            violations.append("applies_param_and_metric_renames: log_transformer_trial must not call mlflow.log_text")
        step_call = mock_mlflow.log_metrics.call_args_list[1]
        if step_call.args[0] != {"loss__loss": 0.5}:
            violations.append(
                f"applies_param_and_metric_renames: the loss curve entry must be logged with a loss__ "
                f"prefix, got {step_call.args[0]!r}"
            )
        if step_call.kwargs["step"] != 1:
            violations.append(
                f"applies_param_and_metric_renames: the loss curve entry's epoch must become the MLflow "
                f"step, got {step_call.kwargs['step']!r}"
            )

    with checked(violations, "rejects_non_canonical_metric_key"):
        # A producer emitting a non-canonical key must fail the trial loudly
        # rather than log a metrics-less run - the whole point of the validator.
        with patch_lazy_mlflow() as mock_mlflow:
            configure_mlflow_run_ctx(mock_mlflow)
            try:
                log_transformer_trial(
                    hp={"learning_rate": 1e-4, "model_name": "mbert"},
                    outcome=TrialOutcome(
                        metrics={"f1_mean": 0.8}, loss_curve=[{"epoch": 1, "loss": 0.5}]
                    ),
                    runtime=TrainRuntime(),
                    parent_run_id="parent-1",
                    idx=0,
                    trial_seed=42,
                    corpus="multi_lang",
                )
            except ValueError as exc:
                if "f1_mean" not in str(exc):
                    violations.append(
                        f"rejects_non_canonical_metric_key: expected 'f1_mean' named in the error, got {exc!r}"
                    )
            else:
                violations.append(
                    "rejects_non_canonical_metric_key: expected a ValueError for a non-canonical metric "
                    "key, none was raised"
                )

    with checked(violations, "lr_sched_on_logs_resolved_config"):
        runtime = TrainRuntime(
            lr_sched=True,
            lr_sched_peak=5e-5,
            lr_sched_floor_ratio=0.2,
            lr_sched_plateau_patience=1,
            lr_sched_plateau_factor=0.3,
        )
        with patch_lazy_mlflow() as mock_mlflow:
            configure_mlflow_run_ctx(mock_mlflow)
            log_transformer_trial(
                hp={"learning_rate": 1e-4, "model_name": "xlmr"},
                outcome=TrialOutcome(
                    metrics={"f1__global__all__m": 0.8},
                    loss_curve=[{"epoch": 1, "train_loss": 0.5, "val_loss": 0.5}],
                ),
                runtime=runtime,
                parent_run_id="parent-1",
                idx=0,
                trial_seed=42,
                corpus="multi_lang",
                model_family="xlmr",
                lr_sched_peak_source="evidence_default",
            )
        logged_params = mock_mlflow.log_params.call_args.args[0]
        if logged_params["train__lr_sched"] != "on":
            violations.append(f"lr_sched_on_logs_resolved_config: expected train__lr_sched='on', got {logged_params['train__lr_sched']!r}")
        if float(logged_params["train__lr_sched_peak"]) != 5e-5:
            violations.append(
                f"lr_sched_on_logs_resolved_config: xlmr's evidence-default peak (5e-5), already resolved "
                f"onto the runtime by the caller, must be logged when no lr_sched_peak override is "
                f"passed, got {logged_params['train__lr_sched_peak']!r}"
            )
        if float(logged_params["train__lr_sched_floor"]) != 1e-5:
            violations.append(
                f"lr_sched_on_logs_resolved_config: floor = peak x floor_ratio (5e-5 x 0.2), got "
                f"{logged_params['train__lr_sched_floor']!r}"
            )
        if logged_params["train__lr_sched_plateau_patience"] != "1":
            violations.append(
                f"lr_sched_on_logs_resolved_config: expected train__lr_sched_plateau_patience='1', got "
                f"{logged_params['train__lr_sched_plateau_patience']!r}"
            )
        if float(logged_params["train__lr_sched_plateau_factor"]) != 0.3:
            violations.append(
                f"lr_sched_on_logs_resolved_config: expected train__lr_sched_plateau_factor=0.3, got "
                f"{logged_params['train__lr_sched_plateau_factor']!r}"
            )
        if logged_params["train__lr_sched_peak_source"] != "evidence_default":
            violations.append(
                f"lr_sched_on_logs_resolved_config: expected train__lr_sched_peak_source='evidence_default', "
                f"got {logged_params['train__lr_sched_peak_source']!r}"
            )

    with checked(violations, "lr_sched_off_logs_no_detail_params"):
        with patch_lazy_mlflow() as mock_mlflow:
            configure_mlflow_run_ctx(mock_mlflow)
            log_transformer_trial(
                hp={"learning_rate": 1e-4, "model_name": "mbert"},
                outcome=TrialOutcome(
                    metrics={"f1__global__all__m": 0.8},
                    loss_curve=[{"epoch": 1, "train_loss": 0.5, "val_loss": 0.5}],
                ),
                runtime=TrainRuntime(lr_sched=False),  # e.g. sh1/sh2's own stage default
                parent_run_id="parent-1",
                idx=0,
                trial_seed=42,
                corpus="multi_lang",
                model_family="mbert",
            )
        logged_params = mock_mlflow.log_params.call_args.args[0]
        if logged_params["train__lr_sched"] != "off":
            violations.append(f"lr_sched_off_logs_no_detail_params: expected train__lr_sched='off', got {logged_params['train__lr_sched']!r}")
        for key in (
            "train__lr_sched_peak", "train__lr_sched_floor",
            "train__lr_sched_plateau_patience", "train__lr_sched_plateau_factor",
            "train__lr_sched_peak_source",
        ):
            if key in logged_params:
                violations.append(f"lr_sched_off_logs_no_detail_params: {key} must not be logged when the schedule is off")

    with checked(violations, "peak_source_reflects_cli_override"):
        # The (family, head) CLI-override resolution (--lr_sched_peak_for) now
        # happens upstream of log_transformer_trial
        # (TrainRuntime.resolve_lr_sched_peak_for_head, called once at
        # TrialContext-construction time -- see tests/src/model/test_train_runtime.py)
        # -- this function just logs whatever already-resolved
        # lr_sched_peak/lr_sched_peak_source the caller passes.
        runtime = TrainRuntime(lr_sched=True)
        with patch_lazy_mlflow() as mock_mlflow:
            configure_mlflow_run_ctx(mock_mlflow)
            log_transformer_trial(
                hp={"learning_rate": 1e-4, "model_name": "xlmr"},
                outcome=TrialOutcome(
                    metrics={"f1__flattened__all__m": 0.1},
                    loss_curve=[{"epoch": 1, "train_loss": 0.5, "val_loss": 0.5}],
                ),
                runtime=runtime,
                parent_run_id="parent-1",
                idx=0,
                trial_seed=42,
                corpus="linux_bugs",
                model_family="xlmr",
                head="flattened",
                lr_sched_peak=7e-5,
                lr_sched_peak_source="cli_override:lr_sched_peak_for",
            )
        logged_params = mock_mlflow.log_params.call_args.args[0]
        if float(logged_params["train__lr_sched_peak"]) != 7e-5:
            violations.append(
                f"peak_source_reflects_cli_override: expected train__lr_sched_peak=7e-5, got "
                f"{logged_params['train__lr_sched_peak']!r}"
            )
        if logged_params["train__lr_sched_peak_source"] != "cli_override:lr_sched_peak_for":
            violations.append(
                f"peak_source_reflects_cli_override: expected train__lr_sched_peak_source="
                f"'cli_override:lr_sched_peak_for', got {logged_params['train__lr_sched_peak_source']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def log_transformer_trial failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── log_trial_failure ─────────────────────────────────────────────────────────


def test_log_trial_failure_truncates_long_reason_and_sets_failed_tags():
    violations: list[str] = []
    long_msg = "x" * 1000
    with patch_lazy_mlflow() as mock_mlflow:
        configure_mlflow_run_ctx(mock_mlflow)

        log_trial_failure(
            hp={"learning_rate": 1e-4},
            exc=ValueError(long_msg),
            elapsed=0.5,
            parent_run_id="parent-1",
            idx=1,
            trial_seed=7,
            corpus="multi_lang",
        )

    logged_params = mock_mlflow.log_params.call_args.args[0]
    with checked(violations, "long_exception_message_truncated_500"):
        if not (len(logged_params["trial__error"]) <= 500):
            violations.append("long_exception_message_truncated_500: a long exception message must be truncated to 500 chars")

    tags = mock_mlflow.set_tags.call_args.args[0]
    with checked(violations, "log_trial_failure_tag_run_status_as"):
        if not (tags["status"] == "FAILED"):
            violations.append("log_trial_failure_tag_run_status_as: log_trial_failure must tag the run status as FAILED")
    with checked(violations, "log_trial_failure_tag_run_with_exception"):
        if not (tags["exception_type"] == "ValueError"):
            violations.append("log_trial_failure_tag_run_with_exception: log_trial_failure must tag the run with the exception's type name")

    if violations:
        raise AssertionError(
            f"Validation def log_trial_failure_truncates_long_reason_and_sets_failed_tags failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_log_trial_failure_accepts_the_stage_runners_shared_log_extra():
    """The stage runner passes ONE log_extra dict to both log_transformer_trial and
    log_trial_failure; a key only the former accepted crashed the whole run on the
    first failed trial (TypeError: unexpected keyword 'n_epochs'), masking the
    real exception. Mocked-out failure logger in the stage tests hid it."""
    violations: list[str] = []
    log_extra = {
        "model_family": "byt5",
        "stage": "sh3",
        "n_epochs": 12,
        "lr_sched_peak": 1e-5,
        "lr_sched_peak_source": "cli",
    }
    with patch_lazy_mlflow() as mock_mlflow:
        configure_mlflow_run_ctx(mock_mlflow)
        log_trial_failure(
            {"learning_rate": 1e-4}, RuntimeError("boom"), 0.5, "parent-1", 1, 7, "multi_lang", **log_extra
        )
    logged_params = mock_mlflow.log_params.call_args.args[0]
    with checked(violations, "failed_run_keep_epoch_ceiling"):
        if not (logged_params["train__n_epochs_max"] == "12"):
            violations.append("failed_run_keep_epoch_ceiling: a failed run must keep its epoch ceiling")
    with checked(violations, "failed_run_keep_schedule_peak"):
        if not (logged_params["train__lr_sched_peak"] == repr(1e-5)):
            violations.append("failed_run_keep_schedule_peak: a failed run must keep its schedule peak")

    if violations:
        raise AssertionError(
            f"Validation def log_trial_failure_accepts_the_stage_runners_shared_log_extra failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_variant_extra_tags_reach_success_and_failure_children():
    """A variant arm's tags (here the teacher-forcing arch and variant tags) travel in the
    stage runner's one log_extra dict and override the stage-derived arch on BOTH a
    successful and a failed child, so no child of the arm reads as a plain sh3 trial."""
    violations: list[str] = []
    log_extra = {"model_family": "mbert", "stage": "sh3", "extra_tags": dict(TEACHER_FORCING_TAGS)}
    with checked(violations, "success_child"):
        with patch_lazy_mlflow() as mock_mlflow:
            configure_mlflow_run_ctx(mock_mlflow)
            log_transformer_trial(
                {"learning_rate": 1e-4, "model_name": "mbert"},
                TrialOutcome(metrics={"f1__global__all__m": 0.8}, loss_curve=[]),
                TrainRuntime(teacher_forcing=True),
                "parent-1", 0, 7, "linux_bugs", **log_extra,
            )
        tags = mock_mlflow.set_tags.call_args.args[0]
        wrong = {k: tags.get(k) for k, v in TEACHER_FORCING_TAGS.items() if tags.get(k) != v}
        if wrong:
            violations.append(f"success_child: the variant tags must be set over the derived ones, wrong: {wrong!r}")
    with checked(violations, "failure_child"):
        with patch_lazy_mlflow() as mock_mlflow:
            configure_mlflow_run_ctx(mock_mlflow)
            log_trial_failure(
                {"learning_rate": 1e-4}, RuntimeError("boom"), 0.5, "parent-1", 1, 7, "linux_bugs", **log_extra
            )
        tags = mock_mlflow.set_tags.call_args.args[0]
        wrong = {k: tags.get(k) for k, v in TEACHER_FORCING_TAGS.items() if tags.get(k) != v}
        if wrong:
            violations.append(f"failure_child: the variant tags must be set over the derived ones, wrong: {wrong!r}")

    if violations:
        raise AssertionError(
            f"Validation def variant extra_tags failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── sampler ↔ rename-map coverage ─────────────────────────────────────────────

# Logged as an MLflow *tag* (db_migrate_transforms._C_REQUIRED_TAGS), not a param, so this
# key is legitimately absent from _TRIAL_PARAM_RENAME.
_HP_KEYS_LOGGED_AS_TAGS = frozenset({"model_name"})


def test_trial_param_rename_map_consistency():
    violations: list[str] = []

    with checked(violations, "every_sampled_hp_key_survives_renaming_into_mlflow"):
        # Guard for a whole class of silent bug: a swept axis that never
        # reaches MLflow. _rename_trial_params drops every key that lacks
        # "__" after renaming, so an hp key the search spaces produce but
        # _TRIAL_PARAM_RENAME doesn't know about is logged nowhere and cannot
        # be read back by the next stage's selection. Nothing fails - the sweep
        # runs and the column is simply absent. This caught layer_aggregation,
        # n_layers, fusion_point and parent_signal
        # (the Zangari et al., 2023 alignment axes).
        unmapped = {
            key
            for key in KNOWN_HP_KEYS
            if key not in _TRIAL_PARAM_RENAME
            and key not in _TRIAL_PARAM_DROP
            and key not in _HP_KEYS_LOGGED_AS_TAGS
            and "__" not in key
        }
        if unmapped:
            violations.append(
                f"every_sampled_hp_key_survives_renaming_into_mlflow: hp keys produced by the search "
                f"spaces but absent from _TRIAL_PARAM_RENAME: {sorted(unmapped)} — _rename_trial_params "
                f"drops these silently, so the swept value never reaches MLflow. Add each to "
                f"_TRIAL_PARAM_RENAME, or to _HP_KEYS_LOGGED_AS_TAGS if it is logged as a tag instead."
            )

    with checked(violations, "trial_param_rename_maps_each_stored_name_to_exactly_one_hp_key"):
        # _TRIAL_PARAM_REVERSE inverts _TRIAL_PARAM_RENAME, so two hp keys
        # sharing one stored param name make the reverse lookup ambiguous,
        # a reader of stored params would hand the next stage whichever key
        # happened to win the dict comprehension. Retired spellings belong in
        # db_migrate_transforms._LEGACY_PARAM_RENAME, not here.
        stored_names = list(_TRIAL_PARAM_RENAME.values())
        collisions = sorted({name for name in stored_names if stored_names.count(name) > 1})
        if collisions:
            violations.append(
                f"trial_param_rename_maps_each_stored_name_to_exactly_one_hp_key: stored MLflow param "
                f"names claimed by more than one hp key: {collisions}. Keep only the in-use hp key in "
                f"_TRIAL_PARAM_RENAME and move the retired spelling to db_migrate_transforms._LEGACY_PARAM_RENAME."
            )

    if violations:
        raise AssertionError(
            f"Validation def _TRIAL_PARAM_RENAME consistency failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_language_tag_is_logged_from_the_trial_outcome_without_reading_files(monkeypatch):
    """data__language_tag reaches MLflow through TrialOutcome.params, which the worker fills
    from the dataset it loaded (ProcessedDataset.language_tag); the logger reads no file."""
    import src.config.etl as etl
    from src.schema.mlflow_naming import language_tag_params

    def _no_read(*_args, **_kwargs):
        raise AssertionError("log_transformer_trial must not read cleaning_meta.json")

    monkeypatch.setattr(etl, "read_cleaning_meta", _no_read)
    violations: list[str] = []
    for flag, expected in ((True, "true"), (False, "false")):
        with checked(violations, f"language_tag={flag}"):
            with patch_lazy_mlflow() as mock_mlflow:
                configure_mlflow_run_ctx(mock_mlflow)
                log_transformer_trial(
                    hp={"learning_rate": 1e-4, "model_name": "xlmr"},
                    outcome=TrialOutcome(
                        metrics={"f1__global__all__m": 0.5}, loss_curve=[], params=language_tag_params(flag)
                    ),
                    runtime=TrainRuntime(),
                    parent_run_id="parent-1",
                    idx=0,
                    trial_seed=1,
                    corpus="multi_lang",
                )
            got = mock_mlflow.log_params.call_args.args[0].get("data__language_tag")
            if got != expected:
                violations.append(
                    f"language_tag={flag}: the trial's language tag must be logged from its outcome params, "
                    f"expected {expected!r}, got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def log_transformer_trial (language tag) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_language_tag_params_formats_the_flag():
    violations: list[str] = []
    from src.schema.mlflow_naming import language_tag_params

    with checked(violations, "tagged_dataset_log_data_language_tag"):
        if not (language_tag_params(True) == {"data__language_tag": "true"}):
            violations.append("tagged_dataset_log_data_language_tag: a tagged dataset must log data__language_tag='true'")
    with checked(violations, "untagged_dataset_log_data_language_tag"):
        if not (language_tag_params(False) == {"data__language_tag": "false"}):
            violations.append("untagged_dataset_log_data_language_tag: an untagged dataset must log data__language_tag='false'")

    if violations:
        raise AssertionError(
            f"Validation def language_tag_params_formats_the_flag failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
