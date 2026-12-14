"""Tests for src/hpo/transformer_hpo.py's CLI: _parse() (including the kebab/snake flag aliases)
and main()'s uniform stage dispatch. The training-envelope resolution is in
test_transformer_hpo_envelope.py.
"""

import argparse
import sys
from unittest.mock import MagicMock, patch

import pytest

from src.config.etl import CORPUS_SPECS
from src.hpo.transformer_hpo import (
    _TEACHER_FORCING_PINS,
    _build_runtime,
    _parse,
    main,
    resolve_general_envelope,
    resolve_training_envelope,
)
from src.schema.hpo_report import skipped_stage_config
from src.schema.mlflow_naming import (
    FAMILY_TRANSFORMER,
    STAGES_INDEPENDENT,
    STAGES_SHARED,
    TEACHER_FORCING_EXPERIMENT,
)
from src.tracking.db_migrate import _NON_HPO_EXPERIMENTS
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from tests.conftest import checked


# ── _parse() ──────────────────────────────────────────────────────────────────────────────────


# ── _parse ────────────────────────────────────────────────────────────────────


def _parse_argv(argv):
    with patch.object(sys, "argv", ["transformer_hpo.py"] + argv):
        return _parse()


def test_parse_stage_choices():
    args = _parse_argv(["--stage", "sh1", "--family", "mbert"])
    assert args.stage == "sh1", "an explicitly passed --stage value must round-trip onto args.stage"


@pytest.mark.parametrize("stage", STAGES_SHARED + STAGES_INDEPENDENT)
def test_parse_stage_accepts_full_stages_vocabulary(stage):
    """--stage choices are the shared+independent transformer stages -- tf-idf
    stages (tf1-4) run through the separate src/hpo/tfidf_hpo.py CLI instead."""
    args = _parse_argv(["--stage", stage, "--family", "mbert"])
    assert args.stage == stage, f"--stage {stage!r} is a shared/independent stage and must be an accepted choice"


def test_parse_stage_rejects_unknown_stage():
    with pytest.raises(SystemExit):
        _parse_argv(["--stage", "s4", "--family", "mbert"])


def test_parse_invalid_family_raises():
    with pytest.raises(SystemExit):
        _parse_argv(["--stage", "sh1", "--family", "not-a-family"])


def test_parse_argument_defaults():
    """temp_limit/temp_resume/sample_n all stay unset (None) at this layer by
    design -- _resolve_gpu_thermal/resolve_training_envelope
    (tests/src/hpo/test_transformer_hpo_envelope.py) are what fill in the real
    defaults (80/60, or 2000/x3 for byt5) later, so "not passed" stays
    distinguishable from "passed the same number the default happens to
    be"."""
    violations: list[str] = []
    args = _parse_argv(["--stage", "sh1", "--family", "mbert"])
    with checked(violations, "sample_stay_none_out_parse_resolve"):
        if not (args.sample_n is None):
            violations.append("sample_stay_none_out_parse_resolve: sample_n must stay None out of _parse() -- resolve_training_envelope resolves the real default")
    with checked(violations, "temp_limit_stay_none_out_parse_resolve"):
        if not (args.temp_limit is None):
            violations.append("temp_limit_stay_none_out_parse_resolve: temp_limit must stay None out of _parse() -- _resolve_gpu_thermal resolves the real default")
    with checked(violations, "temp_resume_stay_none_out_parse_resolve"):
        if not (args.temp_resume is None):
            violations.append("temp_resume_stay_none_out_parse_resolve: temp_resume must stay None out of _parse() -- _resolve_gpu_thermal resolves the real default")

    if violations:
        raise AssertionError(
            f"Validation def parse_argument_defaults failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize(
    "kebab, snake, dest, value",
    [
        ("--n-trials", "--n_trials", "n_trials", "5"),
        ("--sample-n", "--sample_n", "sample_n", "128"),
        ("--n-epochs", "--n_epochs", "n_epochs", "2"),
        ("--early-stop-patience", "--early_stop_patience", "early_stop_patience", "7"),
        ("--early-stop-min-delta-rel", "--early_stop_min_delta_rel", "early_stop_min_delta_rel", "0.01"),
        ("--grad-ckpt", "--grad_ckpt", "grad_ckpt", "on"),
        ("--oom-rollback", "--oom_rollback", "oom_rollback", "snapshot"),
    ],
)
def test_parse_snake_flag_aliases_resolve_to_the_same_dest(kebab, snake, dest, value):
    """Every multi-word flag has a kebab primary (what --help shows) and a
    retained snake alias, so Colab notebooks and overnight shell loops already
    typed against the snake spelling keep working. Both must land on one dest."""
    k = getattr(_parse_argv(["--stage", "sh1", "--family", "mbert", kebab, value]), dest)
    s = getattr(_parse_argv(["--stage", "sh1", "--family", "mbert", snake, value]), dest)
    assert k == s, (
        f"{snake} is a retained back-compat alias of {kebab} and must parse "
        f"onto the same args.{dest} value, got {kebab}={k!r} vs {snake}={s!r}"
    )


# ── --teacher-forcing (the sh3 conditioning variant) ─────────────────────────────────────────


def _hier_corpus() -> str:
    return next(c for c, spec in CORPUS_SPECS.items() if spec.cascade)


def _flat_corpus() -> str:
    return next(c for c, spec in CORPUS_SPECS.items() if not spec.cascade)


def _tf_argv(**over) -> list[str]:
    """A valid --teacher-forcing launch, with single flags replaced by `over`."""
    pins = [f"{k}={v}" for k, v in _TEACHER_FORCING_PINS.items()]
    opts = {"--stage": "sh3", "--family": "mbert", "--corpus": _hier_corpus(), **over}
    argv = [tok for k, v in opts.items() if v is not None for tok in (k, v)]
    return argv + ["--teacher-forcing", "--fixed_params", *pins]


def test_parse_teacher_forcing_accepts_only_an_isolated_sh3_hard_cascade_launch():
    """--teacher-forcing parses on sh3 over a hierarchical corpus with the hard-cascade pins,
    and is refused off sh3, on a flat corpus, without the pins, and with a family experiment
    (every thesis reader scopes by those)."""
    violations: list[str] = []
    with checked(violations, "valid_launch"):
        args = _parse_argv(_tf_argv())
        if args.teacher_forcing is not True:
            violations.append("valid_launch: --teacher-forcing must set args.teacher_forcing")
    refused = {
        "off_sh3": _tf_argv(**{"--stage": "sh2"}),
        "flat_corpus": _tf_argv(**{"--corpus": _flat_corpus()}),
        "family_experiment": _tf_argv(**{"--experiment": EXPERIMENT_BY_FAMILY["mbert"]}),
        "no_pins": ["--stage", "sh3", "--family", "mbert", "--corpus", _hier_corpus(), "--teacher-forcing"],
        "soft_pin": ["--stage", "sh3", "--family", "mbert", "--corpus", _hier_corpus(), "--teacher-forcing",
                     "--fixed_params", "cascade_mode=soft", "fusion_point=pre"],
    }
    for label, argv in refused.items():
        with checked(violations, label):
            try:
                _parse_argv(argv)
                violations.append(f"{label}: {argv} must be refused by the parser")
            except SystemExit:
                pass

    if violations:
        raise AssertionError(
            f"Validation def _parse --teacher-forcing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_teacher_forcing_logs_to_its_own_non_hpo_experiment():
    """The default experiment of a --teacher-forcing launch is the variant's own, which sits
    outside EXPERIMENT_BY_FAMILY (so no reader of the thesis tables meets it) and inside
    db_migrate's out-of-scope set (so no repair step rewrites its arch); the runtime it
    builds carries the flag to the worker."""
    violations: list[str] = []
    args = _parse_argv(_tf_argv())
    with checked(violations, "default_experiment"):
        resolve_general_envelope(args)
        if args.experiment != TEACHER_FORCING_EXPERIMENT:
            violations.append(f"default_experiment: expected {TEACHER_FORCING_EXPERIMENT!r}, got {args.experiment!r}")
    with checked(violations, "not_a_family_experiment"):
        if TEACHER_FORCING_EXPERIMENT in EXPERIMENT_BY_FAMILY.values():
            violations.append("not_a_family_experiment: the variant experiment must not be a family experiment")
    with checked(violations, "out_of_db_migrate_scope"):
        if TEACHER_FORCING_EXPERIMENT not in _NON_HPO_EXPERIMENTS:
            violations.append("out_of_db_migrate_scope: the variant experiment must be in db_migrate._NON_HPO_EXPERIMENTS")
    with checked(violations, "runtime_carries_flag"):
        resolve_training_envelope(args)
        runtime, _ = _build_runtime(args)
        if runtime.teacher_forcing is not True:
            violations.append("runtime_carries_flag: _build_runtime must set TrainRuntime.teacher_forcing")
    with checked(violations, "plain_launch_unchanged"):
        plain = _parse_argv(["--stage", "sh3", "--family", "mbert"])
        resolve_general_envelope(plain)
        if plain.experiment != EXPERIMENT_BY_FAMILY["mbert"] or plain.teacher_forcing:
            violations.append(f"plain_launch_unchanged: a plain sh3 launch must keep the family experiment, got {plain.experiment!r}")

    if violations:
        raise AssertionError(
            f"Validation def teacher-forcing experiment failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── main() dispatch ───────────────────────────────────────────────────────────────────────────
#
# Tests for src/hpo/transformer_hpo.py::main() -- CUDA device validation and
# dispatch to the registered HPOStage for the requested --stage.
#
# Rewritten from the pre-restructure version of this file (all 45 of its
# `mock.patch("model....")` targets were stale -- confirmed via grep, zero hits
# for the `model.` package anywhere in the current repo). main() no longer calls
# a `_run_stage` function (see test_hpo_stage_transformer_sh.py's module
# docstring for that removal), has no separate --stage/--family/--corpus
# "requires" runtime check (the current CLI's argparse `default=`/`choices=`
# already guarantee all three are always concrete real values -- see `_parse()`
# in src/hpo/transformer_hpo.py), and has no `set_train_runtime`/direct
# `mlflow.MlflowClient()`/`build_pg_uri()` calls of its own left to mock --
# runtime construction is now a pure, deterministic `_build_runtime(args)` call
# (a real `TrainRuntime`/`GpuThermalGuard` built straight from already-resolved
# args), and dispatch is a single
# `HPOStage.get(FAMILY_TRANSFORMER, args.stage)(**kwargs).run()` call for every stage code,
# uh1 included -- there is no separate uh1/uh2/uh3 branch left in main() itself;
# that now lives in src/hpo/hpo_stage_transformer.py's UH1Stage/UH2Stage/
# UH3Stage (see those files' own tests).
#
# Old invariants dropped, not force-fitted:
#
# - "--stage/--family/--corpus is required" -- there is no runtime SystemExit
#   check left in main() for this; argparse's own `default=`/`choices=`
#   already guarantee a concrete value for all three (covered instead by
#   test_transformer_hpo.py's `_parse()` CLI tests, out of this file's
#   scope).
# - "set_train_runtime(temp_limit=..., lr_sched=..., ...)" -- there is no such
#   mockable setter anymore; every runtime knob now flows straight into
#   `_build_runtime`'s real `TrainRuntime`/`GpuThermalGuard` construction,
#   observed here via the `runtime`/`gpu_guard` kwargs the dispatched stage
#   actually receives.


def _base_args(**overrides) -> argparse.Namespace:
    """The real parser's defaults (`_parse()` with no CLI arguments), plus overrides.

    Built from the parser rather than listed by hand, so a flag added to the CLI can never
    be missing here: a hand-listed Namespace lacked --data_seed/--val_frac after they were
    added on 2026-10-15, and every test that reached _build_runtime() failed on it."""
    with patch.object(sys, "argv", ["transformer_hpo"]):
        ns = _parse()
    # Deliberately non-None: resolve_general_envelope's own None-branch
    # (`args.experiment = EXPERIMENT_BY_FAMILY[args.family]`) hits a
    # pre-existing production bug at the log.info() right after it
    # (`"[resolved] experiment=%d"` against a STRING experiment name --
    # confirmed independently of these tests, out of this file's
    # ownership/scope to fix). Supplying a concrete value here sidesteps
    # that branch entirely, which is realistic anyway (a real launch
    # almost always passes --experiment explicitly) and keeps these tests
    # about main()'s dispatch, not that unrelated resolver bug.
    ns.experiment = "mbert-hpo"
    for k, v in overrides.items():
        if not hasattr(ns, k):
            raise AttributeError(f"_base_args override {k!r} is not a transformer_hpo CLI flag")
        setattr(ns, k, v)
    return ns


@pytest.fixture(autouse=True)
def _patch_common():
    with (
        patch("src.hpo.transformer_hpo.signal.signal"),
        patch("src.hpo.transformer_hpo.setup_mlflow", return_value="exp-id"),
        patch(
            "src.hpo.transformer_hpo.resolve_sweep_config",
            return_value=skipped_stage_config(settled=True),
        ) as mock_resolve_sweep,
        patch(
            "src.hpo.transformer_hpo._resolve_uh1_per_head_config", return_value={}
        ) as mock_uh1_resolve,
        patch("src.hpo.transformer_hpo.HPOStage") as mock_hpo_stage,
    ):
        yield {
            "resolve_sweep_config": mock_resolve_sweep,
            "resolve_uh1": mock_uh1_resolve,
            "hpo_stage": mock_hpo_stage,
        }


# ── main() - CUDA validation ─────────────────────────────────────────────


def test_main_cuda_device_validation():
    """check_device (main()'s first step after parsing) must raise SystemExit
    naming the problem for both ways a --device selection can be invalid:
    CUDA requested but unavailable, and a GPU index out of range."""
    violations: list[str] = []

    with checked(violations, "cuda_unavailable"):
        with (
            patch("src.hpo.transformer_hpo._parse", return_value=_base_args(device="cuda")),
            patch("torch.cuda.is_available", return_value=False),
        ):
            try:
                main()
                violations.append(
                    "cuda_unavailable: main() must raise SystemExit when CUDA is requested but "
                    "unavailable, but it returned normally"
                )
            except SystemExit as exc:
                if "CUDA is unavailable" not in str(exc):
                    violations.append(
                        f"cuda_unavailable: SystemExit message must mention CUDA is unavailable, "
                        f"got {exc!r}"
                    )

    with checked(violations, "device_index_out_of_range"):
        with (
            patch("src.hpo.transformer_hpo._parse", return_value=_base_args(device="cuda:5")),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=2),
        ):
            try:
                main()
                violations.append(
                    "device_index_out_of_range: main() must raise SystemExit for an out-of-range GPU "
                    "index, but it returned normally"
                )
            except SystemExit as exc:
                if "GPU" not in str(exc):
                    violations.append(
                        f"device_index_out_of_range: SystemExit message must mention GPU, got {exc!r}"
                    )

    if violations:
        raise AssertionError(
            f"Validation def test_main_cuda_device_validation failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_main_cpu_device_no_cuda_validation(_patch_common):
    with patch("src.hpo.transformer_hpo._parse", return_value=_base_args(device="cpu")):
        main()
    _patch_common["hpo_stage"].get.return_value.return_value.run.assert_called_once()


# ── main() - dispatch to the registered HPOStage ──────────────────────────


def test_main_single_stage_dispatches_with_resolved_kwargs(_patch_common):
    violations: list[str] = []
    with patch("src.hpo.transformer_hpo._parse", return_value=_base_args(stage="sh1", family="mbert")):
        main()

    mock_hpo_stage = _patch_common["hpo_stage"]
    mock_hpo_stage.get.assert_called_once_with(FAMILY_TRANSFORMER, "sh1")
    stage_cls = mock_hpo_stage.get.return_value
    stage_cls.assert_called_once()
    kwargs = stage_cls.call_args.kwargs
    with checked(violations, "parsed_family_forwarded_unchanged"):
        if not (kwargs["family"] == "mbert"):
            violations.append("parsed_family_forwarded_unchanged: the parsed --family must be forwarded unchanged to the dispatched stage")
    with checked(violations, "resolved_corpus_reach_stage"):
        if not (kwargs["corpus"] == "multi_lang"):
            violations.append(f"resolved_corpus_reach_stage: the resolved corpus must reach the stage, got {kwargs['corpus']!r}")
    stage_cls.return_value.run.assert_called_once()

    if violations:
        raise AssertionError(
            f"Validation def main_single_stage_dispatches_with_resolved_kwargs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_main_non_uh1_stages_resolve_via_resolve_sweep_config(_patch_common):
    violations: list[str] = []

    for stage in ("sh1", "sh2", "sh3", "uh2", "uh3"):
        with checked(violations, stage):
            # Fresh per-case mocks -- the autouse _patch_common fixture's
            # patches stay open for the whole test, so each case's own
            # assertions must read only what THIS case's main() call did.
            _patch_common["resolve_sweep_config"].reset_mock()
            _patch_common["resolve_uh1"].reset_mock()
            _patch_common["hpo_stage"].reset_mock()

            with patch("src.hpo.transformer_hpo._parse", return_value=_base_args(stage=stage, corpus="linux_bugs")):
                main()

            if _patch_common["resolve_sweep_config"].call_count != 1:
                violations.append(
                    f"{stage}: resolve_sweep_config must be called exactly once, got "
                    f"{_patch_common['resolve_sweep_config'].call_count}"
                )
            if _patch_common["resolve_uh1"].called:
                violations.append(f"{stage}: _resolve_uh1_per_head_config must not be called")
            if _patch_common["hpo_stage"].get.call_args != ((FAMILY_TRANSFORMER, stage), {}):
                violations.append(
                    f"{stage}: HPOStage.get must be called with ({FAMILY_TRANSFORMER!r}, {stage!r}), got "
                    f"{_patch_common['hpo_stage'].get.call_args!r}"
                )
            kwargs = _patch_common["hpo_stage"].get.return_value.call_args.kwargs
            if kwargs["per_head_inherited"] is not None:
                violations.append(
                    f"{stage}: has no per-head inheritance -- only uh1 resolves one "
                    f"InheritedStageConfig per head, got {kwargs['per_head_inherited']!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def test_main_non_uh1_stages_resolve_via_resolve_sweep_config failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_main_uh1_resolves_per_head_config_not_resolve_sweep_config(_patch_common):
    violations: list[str] = []
    per_head = {"l1": skipped_stage_config(settled=True)}
    _patch_common["resolve_uh1"].return_value = per_head
    with patch("src.hpo.transformer_hpo._parse", return_value=_base_args(stage="uh1", corpus="linux_bugs")):
        main()

    _patch_common["resolve_uh1"].assert_called_once()
    _patch_common["resolve_sweep_config"].assert_not_called()
    _patch_common["hpo_stage"].get.assert_called_once_with(FAMILY_TRANSFORMER, "uh1")
    kwargs = _patch_common["hpo_stage"].get.return_value.call_args.kwargs
    with checked(violations, "uh1_per_head_inheritedstageconfig_dict"):
        if not (kwargs["per_head_inherited"] is per_head):
            violations.append("uh1_per_head_inheritedstageconfig_dict: uh1's per-head InheritedStageConfig dict must reach the dispatched stage unchanged")
    with checked(violations, "uh1_has_no_pooled_inherited_config_own"):
        if not (kwargs["inherited_config"].settled is True):
            violations.append("uh1_has_no_pooled_inherited_config_own: uh1 has no pooled inherited_config of its own (resolved per head instead) -- it must get "
                "the trivial, settled placeholder, not an unsettled one that would misreport uh1 as unresolved")

    if violations:
        raise AssertionError(
            f"Validation def main_uh1_resolves_per_head_config_not_resolve_sweep_config failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_main_builds_runtime_from_resolved_args(_patch_common):
    """_build_runtime(args) (main()'s pure, deterministic TrainRuntime/
    GpuThermalGuard construction) must forward every resolved CLI knob into
    the dispatched stage's kwargs unchanged -- checked across the thermal
    (gpu_guard) and LR-schedule (runtime) knob groups."""
    violations: list[str] = []

    with checked(violations, "temp_args_reach_gpu_guard"):
        args = _base_args(temp_limit=75, temp_resume=50)
        with patch("src.hpo.transformer_hpo._parse", return_value=args):
            main()

        kwargs = _patch_common["hpo_stage"].get.return_value.call_args.kwargs
        if kwargs["gpu_guard"].temp_limit != 75:
            violations.append(
                f"temp_args_reach_gpu_guard: --temp_limit must reach the dispatched stage's "
                f"GpuThermalGuard unchanged, got {kwargs['gpu_guard'].temp_limit!r}"
            )
        if kwargs["gpu_guard"].temp_resume != 50:
            violations.append(
                f"temp_args_reach_gpu_guard: --temp_resume must reach the dispatched stage's "
                f"GpuThermalGuard unchanged, got {kwargs['gpu_guard'].temp_resume!r}"
            )

    with checked(violations, "lr_sched_args_reach_runtime"):
        args = _base_args(
            lr_sched="on",
            lr_sched_peak=4e-5,
            lr_sched_floor_ratio=0.2,
            lr_sched_warmup_ratio=0.05,
            lr_sched_plateau_patience=1,
            lr_sched_plateau_factor=0.3,
            lr_sched_plateau_min_lr_ratio=0.2,
        )
        with patch("src.hpo.transformer_hpo._parse", return_value=args):
            main()

        runtime = _patch_common["hpo_stage"].get.return_value.call_args.kwargs["runtime"]
        for attr, expected in (
            ("lr_sched", True),
            ("lr_sched_peak", 4e-5),
            ("lr_sched_floor_ratio", 0.2),
            ("lr_sched_warmup_ratio", 0.05),
            ("lr_sched_plateau_patience", 1),
            ("lr_sched_plateau_factor", 0.3),
            ("lr_sched_plateau_min_lr_ratio", 0.2),
        ):
            actual = getattr(runtime, attr)
            if actual != expected:
                violations.append(
                    f"lr_sched_args_reach_runtime: runtime.{attr} must be {expected!r}, got {actual!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def test_main_builds_runtime_from_resolved_args failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
