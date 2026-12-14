"""
Tests for src/hpo/hpo_stage_transformer.py's SH1Stage/SH2Stage/SH3Stage: the
shared-line (one encoder feeds all heads) training stages, plus the
still-standalone `_parse_fixed_params`/`resolve_effective_space` CLI-override
helpers (src/hpo/hpo_search_space.py) they build their per-trial sampler from.

Rewritten from the pre-restructure version of this file, which imported a
`_run_stage(stage=..., family=..., ..., client=..., args=...)` function from
src/hpo/transformer_hpo.py. That function no longer exists anywhere in the
repo (confirmed via grep): the sh1/sh2/sh3 stage-running logic it used to
hold moved into SH1Stage/SH2Stage/SH3Stage(TransformerHPOStage) here, and
prior-stage config resolution (what `_run_stage` used to do via
`resolve_stage_config`/`load_best_stage_config` internally) now happens
UPSTREAM, once, in transformer_hpo.py's `main()` (via
`hpo_config_selection.resolve_sweep_config`): a stage instance just reads the
already-resolved `InheritedStageConfig` off `self.launch.inherited_config`/
`.base_config`/`.range_overrides`. Tests below construct a stage directly
(same shape transformer_hpo.py's `main()` builds it with, and the same
approach test_hpo_stage_transformer_sh4_uh4.py already uses for SH4Stage/
UH4Stage) instead of mocking that resolution chain.

Two other architectural facts drive the rewrite:

- `_STAGE_WORKER_FN` (module-level dict: {"sh1": transformer_worker.run_trial,
  ...}) captures a direct reference to each worker function at
  transformer_stage_base.py's OWN import time: patching
  `src.model.transformer_worker.run_trial` afterwards does NOT change what's
  already stored in that dict. Every test below controls the worker call via
  `patch.dict("src.hpo.transformer_stage_base._STAGE_WORKER_FN", {...})`
  instead.
- A trial's real training call now returns a `TrialOutcome` (a dataclass:
  `.metrics`/`.loss_curve`/...), not the old bare `(dict, list)` tuple, and is
  invoked as `trial_fn(request, pool)` with a `TrialRequest` (`.hp` a
  `TrialHyperparams`, `.context` a `TrialContext`), not the old flat
  `run_trial(hp, family, corpus, ..., lr_sched=...)` positional/keyword
  signature. `mock.call_args.args[0]` on the patched worker is the
  `TrialRequest` a test can inspect.

Old invariants that no longer have an isolatable equivalent at this level
(and are dropped, not force-fitted):

- "create_corpus_run is called twice (once for the parent run, once for a
  per-trial corpus_run_cache lookup)": there is no more per-trial
  corpus-run cache; every trial now nests as a child run directly under the
  stage's own parent_run_id (see mlflow_logging.log_transformer_trial's own
  `start_run(nested=True, parent_run_id=...)`), so exactly ONE
  create_corpus_run call happens per stage run.
- "lr_sched is True only for sh3": lr_sched is no longer decided inside the
  stage; it's `self.launch.runtime.lr_sched`, resolved once upstream by
  transformer_hpo.py's `_resolve_es_and_lr` (stage in LR_SCHED_STAGES).
  Covered here only indirectly (the stage forwards `context.runtime`
  unchanged into every trial's `TrialRequest`).
- "sh3 loads its s2 best config via `client.search_runs`": sh3's checkpoint
  pool now starts as a plain empty list every launch (see
  `_setup_from_prior_stage`); there is no `client.search_runs` call in this
  path anymore. What IS still sh3-specific and testable here is that it gets
  a non-None checkpoint dir/pool and, at the end of its run, promotes its
  checkpoint pool (`checkpoint_pool.promote_checkpoint_pool`): sh1/sh2
  do neither.
"""

from unittest.mock import MagicMock, patch

import torch

from src.config.etl import CORPUS_SPECS
from src.hpo.hpo_stage_transformer import SH1Stage, SH2Stage, SH3Stage
from src.hpo.hpo_search_space import (
    _parse_fixed_params,
    resolve_effective_space,
    stage_space,
)
from src.model.training_loop import HEAD_GLOBAL
from src.schema import checkpoint_layout
from src.schema.hp_registry import PRIOR_STAGE
from src.schema.hpo_stage import PARENT_RUN_SAMPLE_ABS_PARAM
from src.schema.hpo_report import skipped_stage_config
from src.schema.mlflow_naming import TEACHER_FORCING_TAGS, TEACHER_FORCING_VARIANT
from src.schema.mlflow_naming import metric_key as _mkey
from src.schema.trial_request import TrialOutcome
from tests.conftest import checked
from tests.src.hpo.conftest import (
    build_inherited_stage_config,
    build_stage_block_args,
    build_train_runtime,
)
from tests.src.model.conftest import configure_mlflow_run_ctx
from utils import paths

_STAGE_CLASSES = {"sh1": SH1Stage, "sh2": SH2Stage, "sh3": SH3Stage}


def _outcome(f1: float = 0.5, extra_metrics: dict | None = None) -> TrialOutcome:
    return TrialOutcome(metrics={_mkey("f1", HEAD_GLOBAL): f1, **(extra_metrics or {})}, loss_curve=[])


def _stage_kwargs(stage: str, **overrides) -> dict:
    """kwargs matching StageLaunch's shape (via HPOStage's **kwargs sink),
    the same shape transformer_hpo.py's main() builds a real launch with."""
    family = overrides.get("family", "mbert")
    corpus = overrides.get("corpus", "multi_lang")
    kwargs = dict(
        family=family,
        corpus=corpus,
        device=torch.device("cpu"),
        experiment_id="exp",
        stop={"now": False},
        args=build_stage_block_args(stage=stage, family=family, corpus=corpus),
        runtime=build_train_runtime(),
        gpu_guard=None,
        base_config={},
        range_overrides=None,
        # Matches transformer_hpo.py's main(): a stage with no prior stage
        # (sh1) gets the trivial, settled InheritedStageConfig (empty tags/
        # params/metrics) -- a real InheritedStageConfig with non-trivial
        # provenance is only what a stage inheriting from sh1/sh2 gets, so
        # sh2/sh3-specific tests below build one explicitly instead.
        inherited_config=skipped_stage_config(settled=True),
    )
    kwargs.update(overrides)
    return kwargs


def _run_with_worker(cls, stage, worker, **overrides):
    with (
        patch("src.hpo.transformer_stage_base.mlflow") as mock_mlflow,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="run-1") as mock_create,
        patch.dict("src.hpo.transformer_stage_base._STAGE_WORKER_FN", {stage: worker}),
        patch("src.tracking.mlflow_logging.log_transformer_trial") as mock_log,
        patch("src.tracking.mlflow_logging.log_trial_failure") as mock_fail,
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        cls(**_stage_kwargs(stage, **overrides)).run()
    return {"mlflow": mock_mlflow, "create": mock_create, "log": mock_log, "fail": mock_fail}


# ── prior-stage mapping (regression guard only - see module docstring: the
# actual resolve_sweep_config/resolve_stage_config call now happens upstream
# of these Stage classes, in transformer_hpo.py's main()) ───────────────────


def test_prior_stage_mapping_for_sh2_and_sh3():
    violations: list[str] = []

    with checked(violations, "sh2"):
        if PRIOR_STAGE["sh2"] != "sh1":
            violations.append(f"sh2: must inherit from sh1, not any other stage, got {PRIOR_STAGE['sh2']!r}")

    with checked(violations, "sh3"):
        if PRIOR_STAGE["sh3"] != "sh2":
            violations.append(f"sh3: must inherit from sh2, not any other stage, got {PRIOR_STAGE['sh3']!r}")

    if violations:
        raise AssertionError(
            f"Validation def test_prior_stage_mapping_for_sh2_and_sh3 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── SH1Stage: no prior stage, plain parent-run + sample_abs logging ────────


def test_sh1stage_creates_exactly_one_parent_run_and_logs_sample_abs():
    result = _run_with_worker(
        SH1Stage, "sh1", MagicMock(return_value=_outcome()),
        args=build_stage_block_args(stage="sh1", family="mbert", corpus="multi_lang", n_trials=1, sample_n=100),
    )
    violations: list[str] = []
    with checked(violations, "one_parent_run"):
        if result["create"].call_count != 1:
            violations.append(
                "one_parent_run: exactly one create_corpus_run call must happen for the stage's own "
                "parent run (trials nest as child runs under that same parent_run_id, not a second "
                f"top-level run), got {result['create'].call_count!r}"
            )
    with checked(violations, "logs_sample_abs"):
        result["mlflow"].log_params.assert_any_call({PARENT_RUN_SAMPLE_ABS_PARAM: "100"})

    if violations:
        raise AssertionError(
            f"Validation def SH1Stage.run failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── SH2Stage: seeds its trial hp from the inherited prior-stage config ─────


def test_sh2stage_seeds_hp_from_inherited_base_config_and_logs_provenance():
    violations: list[str] = []
    mock_worker = MagicMock(return_value=_outcome())
    inherited = build_inherited_stage_config({"pooling": "mean"}, prior_stage="sh1")
    result = _run_with_worker(
        SH2Stage, "sh2", mock_worker,
        args=build_stage_block_args(stage="sh2", family="mbert", corpus="multi_lang", n_trials=1),
        inherited_config=inherited,
        base_config=inherited.base_config,
    )
    request = mock_worker.call_args.args[0]
    with checked(violations, "sh2_does_not_re_sweep_pooling_sh1_only"):
        if not (request.hp.pooling == "mean"):
            violations.append("sh2_does_not_re_sweep_pooling_sh1_only: sh2 does not re-sweep pooling (an sh1-only structural axis) -- it must seed the "
                "trial's hp from the inherited base_config instead of falling back to a default")
    logged_params = result["mlflow"].log_params.call_args_list[0].args[0]
    with checked(violations, "parent_run_record_which_stage_this"):
        if not (logged_params["inherited_config_prior_stage"] == "sh1"):
            violations.append("parent_run_record_which_stage_this: the parent run must record which stage this config was inherited from")
    result["mlflow"].set_tags.assert_any_call(inherited.tags)

    if violations:
        raise AssertionError(
            f"Validation def sh2stage_seeds_hp_from_inherited_base_config_and_logs_provenance failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── SH3Stage: the only sh stage that checkpoints + promotes its pool ──────


def test_sh3stage_checkpoints_and_promotes_its_pool():
    violations: list[str] = []
    with patch("src.hpo.checkpoint_pool.promote_checkpoint_pool") as mock_promote:
        _run_with_worker(
            SH3Stage, "sh3", MagicMock(return_value=_outcome()),
            args=build_stage_block_args(stage="sh3", family="mbert", corpus="multi_lang", n_trials=1),
        )
    mock_promote.assert_called_once()
    with checked(violations, "sh3_promote_own_checkpoint_pool_tagged"):
        if not (mock_promote.call_args.args[2] == "sh3"):
            violations.append("sh3_promote_own_checkpoint_pool_tagged: sh3 must promote its own checkpoint pool, tagged with its own stage code")
    # B6: promote_checkpoint_pool must be given the sh3 parent run's own id, so it
    # can write a best_mean.manifest.json verification manifest linking best_mean.pt
    # back to this run - sh4 refuses an unlinked/unverifiable checkpoint otherwise
    # (see checkpoint_layout.read_checkpoint_manifest).
    with checked(violations, "sh3_pass_own_parent_run_id_through"):
        if not (mock_promote.call_args.kwargs.get("run_id")):
            violations.append("sh3_pass_own_parent_run_id_through: sh3 must pass its own parent run_id through to promote_checkpoint_pool")

    if violations:
        raise AssertionError(
            f"Validation def sh3stage_checkpoints_and_promotes_its_pool failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sh3_teacher_forcing_variant_is_tagged_kept_apart_and_never_promoted():
    """A --teacher-forcing sh3 launch (TrainRuntime.teacher_forcing) tags its parent and every
    child, success and failure alike, with the variant's arch and tags; its pool lives under
    the variants tree, never in the family directory the promoted models use; and nothing
    is promoted (promotion would also read the FAMILY experiment's sh3 cohort)."""
    violations: list[str] = []
    corpus = next(c for c, spec in CORPUS_SPECS.items() if spec.cascade)
    worker = MagicMock(side_effect=[ValueError("boom"), _outcome()])
    with patch("src.hpo.checkpoint_pool.promote_checkpoint_pool") as mock_promote:
        result = _run_with_worker(
            SH3Stage, "sh3", worker,
            corpus=corpus,
            args=build_stage_block_args(stage="sh3", family="mbert", corpus=corpus, n_trials=2),
            runtime=build_train_runtime(teacher_forcing=True),
        )
    with checked(violations, "never_promoted"):
        if mock_promote.called:
            violations.append(f"never_promoted: the variant pool must not be promoted, got {mock_promote.call_count} call(s)")
    with checked(violations, "parent_tags"):
        tag_calls = [c.args[0] for c in result["mlflow"].set_tags.call_args_list]
        if not any(all(t.get(k) == v for k, v in TEACHER_FORCING_TAGS.items()) for t in tag_calls):
            violations.append(f"parent_tags: the parent run must carry {TEACHER_FORCING_TAGS!r}, got {tag_calls!r}")
    for label, logger in (("success_child", result["log"]), ("failure_child", result["fail"])):
        with checked(violations, label):
            if logger.call_count != 1 or logger.call_args.kwargs.get("extra_tags") != TEACHER_FORCING_TAGS:
                violations.append(f"{label}: must be logged once with extra_tags={TEACHER_FORCING_TAGS!r}, got {logger.call_args_list!r}")
    with checked(violations, "pool_dir_apart"):
        ckpt = worker.call_args.args[0].context.checkpoint_dir
        expected = checkpoint_layout.variant_family_dir(paths.CHECKPOINTS_DIR, TEACHER_FORCING_VARIANT, corpus, "mbert")
        family_dir = checkpoint_layout.family_dir(paths.CHECKPOINTS_DIR, corpus, "mbert")
        if ckpt != expected or ckpt == family_dir:
            violations.append(f"pool_dir_apart: the pool must be {expected}, never {family_dir}, got {ckpt}")

    if violations:
        raise AssertionError(
            f"Validation def sh3 teacher-forcing variant failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_sh1_and_sh2_never_promote_a_checkpoint_pool():
    violations: list[str] = []

    for stage, cls in (("sh1", SH1Stage), ("sh2", SH2Stage)):
        with checked(violations, stage):
            with patch("src.hpo.checkpoint_pool.promote_checkpoint_pool") as mock_promote:
                _run_with_worker(
                    cls, stage, MagicMock(return_value=_outcome()),
                    args=build_stage_block_args(stage=stage, family="mbert", corpus="multi_lang", n_trials=1),
                )
            if mock_promote.called:
                violations.append(
                    f"{stage}: must never promote a checkpoint pool (only sh3 does), "
                    f"got {mock_promote.call_count} call(s)"
                )

    if violations:
        raise AssertionError(
            f"Validation def test_sh1_and_sh2_never_promote_a_checkpoint_pool failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── shared trial loop (_run_stage_trials / _attempt), exercised via SH1Stage ─


def test_run_shared_stage_calls_thermal_gate_once_per_trial():
    guard = MagicMock()
    _run_with_worker(
        SH1Stage, "sh1", MagicMock(return_value=_outcome()),
        args=build_stage_block_args(stage="sh1", family="mbert", corpus="multi_lang", n_trials=3),
        gpu_guard=guard,
    )
    assert guard.wait_if_hot.call_count == 3, (
        "the thermal gate must be checked once per trial (3 trials), not skipped or batched"
    )


def test_run_shared_stage_never_sleeps():
    """Regression: the old fixed 30s/90s quarter/halftime sleeps are gone."""
    with patch("src.hpo.transformer_stage_base.time.sleep") as mock_sleep:
        _run_with_worker(
            SH1Stage, "sh1", MagicMock(return_value=_outcome()),
            args=build_stage_block_args(stage="sh1", family="mbert", corpus="multi_lang", n_trials=4),
        )
    mock_sleep.assert_not_called()


def test_run_shared_stage_trial_exception_handling():
    """_attempt (the shared per-trial try/except, exercised via SH1Stage's
    trial loop) classifies a trial exception into one of: an ordinary failure
    (log + continue), a manual KeyboardInterrupt (set stop + abort), a fatal
    CUDA context error (abort, no retry), or a non-fatal CUDA error like OOM
    (log + continue) -- one callable, five scenarios."""
    violations: list[str] = []

    with checked(violations, "generic_exception_continues"):
        mock_worker = MagicMock(side_effect=[ValueError("boom"), _outcome()])
        result = _run_with_worker(
            SH1Stage, "sh1", mock_worker,
            args=build_stage_block_args(stage="sh1", family="mbert", corpus="multi_lang", n_trials=2),
        )
        if mock_worker.call_count != 2:
            violations.append(
                f"generic_exception_continues: a failed trial must not abort the stage -- the second "
                f"trial must still run, got {mock_worker.call_count} call(s)"
            )
        if result["fail"].call_count != 1:
            violations.append(
                f"generic_exception_continues: exactly one failure must be logged, got "
                f"{result['fail'].call_count}"
            )
        if result["log"].call_count != 1:
            violations.append(
                f"generic_exception_continues: the second (successful) trial must still be logged, got "
                f"{result['log'].call_count}"
            )

    with checked(violations, "keyboard_interrupt_sets_stop_and_breaks"):
        stop = {"now": False}
        mock_worker = MagicMock(side_effect=KeyboardInterrupt)
        _run_with_worker(
            SH1Stage, "sh1", mock_worker,
            args=build_stage_block_args(stage="sh1", family="mbert", corpus="multi_lang", n_trials=5),
            stop=stop,
        )
        if mock_worker.call_count != 1:
            violations.append(
                f"keyboard_interrupt_sets_stop_and_breaks: must break immediately, got "
                f"{mock_worker.call_count} call(s)"
            )
        if stop["now"] is not True:
            violations.append(
                f"keyboard_interrupt_sets_stop_and_breaks: must set the shared stop flag so the outer "
                f"HPO loop halts too, got stop['now']={stop['now']!r}"
            )

    with checked(violations, "fatal_cuda_device_not_ready_aborts"):
        mock_worker = MagicMock(side_effect=RuntimeError("CUDA error: device not ready"))
        _run_with_worker(
            SH1Stage, "sh1", mock_worker,
            args=build_stage_block_args(stage="sh1", family="mbert", corpus="multi_lang", n_trials=5),
            device=torch.device("cuda"),
        )
        if mock_worker.call_count != 1:
            violations.append(
                f"fatal_cuda_device_not_ready_aborts: must abort after the first fatal error, got "
                f"{mock_worker.call_count} call(s)"
            )

    with checked(violations, "fatal_cuda_unknown_error_aborts"):
        # cudaErrorUnknown means the context is already corrupted (WSL host-RAM
        # starvation of the GPU-PV ioctl path) -- a second trial on the same
        # context would hit an uncatchable C++-level abort during del model's
        # cleanup, so this must be classified fatal and abort after the first
        # occurrence, same as "device not ready".
        mock_worker = MagicMock(side_effect=RuntimeError("CUDA error: unknown error"))
        _run_with_worker(
            SH1Stage, "sh1", mock_worker,
            args=build_stage_block_args(stage="sh1", family="mbert", corpus="multi_lang", n_trials=5),
            device=torch.device("cuda"),
        )
        if mock_worker.call_count != 1:
            violations.append(
                f"fatal_cuda_unknown_error_aborts: a poisoned context must abort after the first "
                f"occurrence, no second trial -- got {mock_worker.call_count} call(s)"
            )

    with checked(violations, "non_fatal_cuda_oom_continues"):
        mock_worker = MagicMock(side_effect=[RuntimeError("CUDA out of memory"), _outcome()])
        _run_with_worker(
            SH1Stage, "sh1", mock_worker,
            args=build_stage_block_args(stage="sh1", family="mbert", corpus="multi_lang", n_trials=2),
            device=torch.device("cuda"),
        )
        if mock_worker.call_count != 2:
            violations.append(
                f"non_fatal_cuda_oom_continues: a non-fatal CUDA error (e.g. OOM) must not abort the "
                f"stage -- the next trial must still run, got {mock_worker.call_count} call(s)"
            )

    if violations:
        raise AssertionError(
            f"Validation def test_run_shared_stage_trial_exception_handling failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _parse_fixed_params / resolve_effective_space ──────────────────────────
# (formerly TransformerHPOStage._build_overrides, retired when CLI-override
# resolution moved into src/hpo/hpo_search_space.py -- unaffected by the
# _run_stage removal, since neither function ever lived in transformer_hpo.py.)


def test_parse_fixed_params():
    violations: list[str] = []

    with checked(violations, "drop_params_key_present_in_base_config"):
        args = build_stage_block_args(stage="sh2", drop_params=["dropout"])
        fixed = _parse_fixed_params(args, {"dropout": 0.3})
        if fixed["dropout"] != 0.3:
            violations.append(
                f"drop_params_key_present_in_base_config: drop_params must be a no-op when the key "
                f"exists in the base config, keeping its value fixed, got {fixed['dropout']!r}"
            )

    with checked(violations, "unknown_fixed_param_warns"):
        # `--fixed_params cascade=independent` (the key is cascade_mode) is
        # carried into hp and read by nothing -- only a warning surfaces the typo.
        args = build_stage_block_args(stage="sh3", fixed_params=["cascade=independent"])
        with patch("src.hpo.hpo_search_space.log") as mock_log:
            fixed = _parse_fixed_params(args, {"dropout": 0.3})
        if fixed["cascade"] != "independent":
            violations.append(
                f"unknown_fixed_param_warns: the value must still be applied, warning is advisory "
                f"only, got {fixed.get('cascade')!r}"
            )
        if not any("cascade" in str(c) for c in mock_log.warning.call_args_list):
            violations.append(
                f"unknown_fixed_param_warns: an unrecognised --fixed_params key must warn, got "
                f"{mock_log.warning.call_args_list}"
            )

    with checked(violations, "known_fixed_param_does_not_warn"):
        # cascade_mode is swept by uh2 (not sh3, but still a known _HP_REGISTRY
        # key) and learning_rate is a known hp key with a fallback value --
        # neither may false-positive against the "unknown key" guard just
        # because this call's own base_config arg is empty.
        args = build_stage_block_args(
            stage="sh3", fixed_params=["cascade_mode=independent", "learning_rate=2e-5"]
        )
        with patch("src.hpo.hpo_search_space.log") as mock_log:
            _parse_fixed_params(args, {})
        if mock_log.warning.called:
            violations.append(
                f"known_fixed_param_does_not_warn: a known hp key must not warn, got "
                f"{mock_log.warning.call_args_list}"
            )

    with checked(violations, "drop_params_key_absent_warns_not_added"):
        args = build_stage_block_args(stage="sh2", drop_params=["nonexistent_key"])
        fixed = _parse_fixed_params(args, {"dropout": 0.3})
        if "nonexistent_key" in fixed:
            violations.append(
                f"drop_params_key_absent_warns_not_added: --drop_params for a key absent from the base "
                f"config must warn, not fabricate a fixed entry for it, got {fixed!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def test_parse_fixed_params failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_effective_space_sweep_params():
    violations: list[str] = []

    with checked(violations, "reopens_from_s1_space"):
        key = next(iter(stage_space("sh1", "subword")))
        args = build_stage_block_args(stage="sh2", sweep_params=[key])
        space = resolve_effective_space(args)
        if key not in space:
            violations.append(
                f"reopens_from_s1_space: --sweep_params {key!r} (an sh1 space key) must reopen it into "
                f"the sweep space, got {sorted(space)}"
            )

    with checked(violations, "reopens_s2_only_key_at_s3"):
        # Regression guard: a param fixed since sh2 (an sh2-space-only key,
        # e.g. max_seq_length) must be reopenable via --sweep_params at sh3 --
        # previously the CLI-override resolution only ever searched sh1's own
        # space, so this always fell through to the "ignored" warning and
        # silently did nothing. learning_rate no longer serves as the example
        # here -- under _HP_REGISTRY it is itself an open sh3 axis (reopened
        # continuously rather than inherited as a frozen scalar, see
        # src/schema/hp_registry.py's "learning_rate" row).
        key = "max_seq_length"
        s3_space = stage_space("sh3", "subword")
        if key in s3_space:
            violations.append(
                f"reopens_s2_only_key_at_s3: sanity failed -- max_seq_length must genuinely be "
                f"sh3-fixed (not in sh3's own space), or this regression guard tests nothing, got it "
                f"present in {sorted(s3_space)}"
            )
        args = build_stage_block_args(stage="sh3", sweep_params=[key])
        space = resolve_effective_space(args)
        if key not in space:
            violations.append(
                f"reopens_s2_only_key_at_s3: an sh2-only key fixed since sh2 must still be reopenable "
                f"via --sweep_params at sh3, got {sorted(space)}"
            )

    with checked(violations, "unknown_key_warns_not_added"):
        args = build_stage_block_args(stage="sh2", sweep_params=["not_a_real_param"])
        space = resolve_effective_space(args)
        if "not_a_real_param" in space:
            violations.append(
                f"unknown_key_warns_not_added: an unknown --sweep_params key must warn and be ignored, "
                f"not silently added to the sweep space, got {sorted(space)}"
            )

    if violations:
        raise AssertionError(
            f"Validation def test_resolve_effective_space_sweep_params failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
