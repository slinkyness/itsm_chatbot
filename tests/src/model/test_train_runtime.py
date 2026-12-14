"""
Tests for src/model/train_runtime.py -- precision/grad-checkpoint runtime
helpers and the GPU thermal guard shared by the transformer HPO stages.

Split out of the former tests/model/test_transformer_utils.py (1741 lines) --
see tests/src/hpo/test_hpo_search_space.py, tests/src/tracking/test_mlflow_logging.py,
tests/src/model/test_training_loop_helpers.py, and
tests/src/model/test_training_loop_family_adapter.py for the other pieces.

Covers:
  - autocast_ctx / make_grad_scaler -- precision-driven AMP helpers (train_runtime.py)
  - resolve_lr_sched_peak_for_head -- (family, head) peak precedence (src/schema/training.py)
  - _resolve_checkpoints / _resolve_precision_tf32 / _resolve_gpu_thermal -- the CLI-time
    resolution functions in hpo/transformer_hpo.py that replaced the old per-trial
    resolve_grad_ckpt()/set_train_runtime() global-state machinery
  - GpuThermalGuard / is_colab / read_gpu_temp -- thermal gating, colab detection

Fail-complete convention: each group of scenarios exercising one callable is one
test function collecting every failure into `violations` (see tests/README_TESTS.md
and tests/src/etl/test_transform_cleaning.py for the reference shape) -- a lone
single-check test stays a plain `assert`.

Known limitations
------------------
The module-global TrainRuntime singleton (`_STATE`, `set_train_runtime()`,
`get_train_runtime()`, `get_gpu_guard()`) documented in train_runtime.py's own
module docstring as removed on 2026-09-21 took several test cases with it,
which is why this file looks substantially different from its former self:

- `resolve_lr_schedule_peak`'s "defaults to the evidence table" / "global
  override beats evidence" / "family override beats global" cases have no
  equivalent standalone function anymore. The evidence-table fallback
  (`LR_SCHED_PEAK_EVIDENCE[args.family]` when `--lr_sched_peak` is unset) is
  now a single inlined ternary inside `transformer_hpo._build_runtime`, which
  also needs a fully-populated CLI `argparse.Namespace` (precision, tf32,
  early_stop_*, lr_sched_*, family, device, temp_limit/resume, ...) to
  construct: that is an integration-level concern belonging to
  tests/src/hpo/test_transformer_hpo.py or
  tests/src/hpo/test_hpo_stage_transformer_sh.py, not a train_runtime unit
  test. What *is* still a clean, directly-testable pure function is
  `TrainRuntime.resolve_lr_sched_peak_for_head` (src/schema/training.py) --
  the (family, head)-override-beats-global-peak precedence is covered against
  that method directly below. The old "family override beats global" case
  (two different families overridden independently within one launch) has no
  equivalent at all: a launch has exactly one `args.family`, so overriding a
  family's peak is now indistinguishable from overriding the launch's global
  `--lr_sched_peak` -- there is no separate family-level tier left to test.
- `_parse_lr_sched_peak_overrides` was replaced by the generic
  `hpo_search_space._parse_cli_dict_params` (shared with
  `--fixed_params`/`--clip_ranges`), which already has its own dedicated
  coverage in tests/src/hpo/test_hpo_search_space.py -- no equivalent needed
  here.
- `resolve_grad_ckpt`'s tri-state test cases are retargeted at
  `transformer_hpo._resolve_checkpoints`, which resolves the same "on"/"off"/
  "auto" CLI value once per launch instead of once per trial. This is a real
  behavior change, not just an API move: the old "auto" mode with no CUDA fell
  through to *the trial's own hp value* (`resolve_grad_ckpt(hp_value)` took an
  hp argument); the new `_resolve_checkpoints` takes no hp value at all --
  "auto" with a non-subword kind and no CUDA now unconditionally resolves to
  `grad_ckpt=True`. This is a genuine production behavior discrepancy (not
  something this test pass fixes, since src/hpo/transformer_hpo.py is out of
  scope here) -- pinned as current behavior below rather than the old
  hp-fallback behavior. `_resolve_checkpoints` was further changed (by the
  parallel session owning src/) partway through this pass to also force
  `grad_ckpt=False` under "auto" whenever `args.kind == "subword"`, regardless
  of VRAM -- confirmed by re-reading the function and covered as its own case
  (`auto_disables_for_subword_regardless_of_vram`) below.
- `resolve_lr_schedule`'s bare tri-state test (mode x stage_default ->
  expected) has no standalone function left either -- the same
  auto/on/off-against-a-stage-default logic is now an inlined 2-line loop
  body inside `transformer_hpo._resolve_es_and_lr` shared by both
  `early_stop` and `lr_sched`, and that function needs `args.stage` plus
  `ES_STAGES`/`LR_SCHED_STAGES` membership to mean anything -- squarely
  transformer_hpo/hpo_stage territory, not train_runtime. Dropped rather than
  force-fit.
- The bf16-fallback test cases are retargeted at
  `transformer_hpo._resolve_precision_tf32`, which now resolves precision
  once per launch from a plain `argparse.Namespace(device, precision, tf32)`
  rather than via `set_train_runtime(precision=..., device=...)`.
- The "installs guard" / "rejects resume above limit" cases are retargeted at
  constructing `GpuThermalGuard` directly and at
  `transformer_hpo._resolve_gpu_thermal` respectively -- both are plain
  functions of their arguments now, with no global installation step.
"""

import argparse
import subprocess
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
import torch

from src.hpo.transformer_hpo import (
    _resolve_checkpoints,
    _resolve_gpu_thermal,
    _resolve_precision_tf32,
)
from src.model.train_runtime import (
    GpuThermalGuard,
    autocast_ctx,
    is_colab,
    make_grad_scaler,
    read_gpu_temp,
)
from src.schema.training import TrainRuntime
from tests.conftest import checked

# ── autocast_ctx / make_grad_scaler ─────────────────────────────────────────


def test_autocast_ctx_fp32_is_nullcontext():
    assert isinstance(autocast_ctx("fp32", torch.device("cpu")), nullcontext), (
        "fp32 precision must use a no-op autocast context"
    )


def test_make_grad_scaler_none_unless_fp16():
    violations: list[str] = []

    with checked(violations, "fp32_none"):
        if make_grad_scaler("fp32") is not None:
            violations.append("fp32_none: a grad scaler must not be created for fp32 precision")

    with checked(violations, "bf16_none"):
        if make_grad_scaler("bf16") is not None:
            violations.append(
                "bf16_none: bf16 has fp32-like dynamic range and must not get a grad scaler"
            )

    with checked(violations, "fp16_creates_scaler"):
        if make_grad_scaler("fp16") is None:
            violations.append("fp16_creates_scaler: fp16 precision must get a real grad scaler")

    if violations:
        raise AssertionError(
            f"Validation def make_grad_scaler failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── TrainRuntime.resolve_lr_sched_peak_for_head ─────────────────────────────


def test_resolve_lr_sched_peak_for_head():
    violations: list[str] = []

    with checked(violations, "lr_sched_off_returns_none"):
        rt = TrainRuntime(lr_sched=False)
        result = rt.resolve_lr_sched_peak_for_head("xlmr", "flattened")
        if result != (None, None):
            violations.append(
                f"lr_sched_off_returns_none: with lr_sched=False, expected (None, None), got {result!r}"
            )

    with checked(violations, "no_override_falls_back_to_global_peak"):
        rt = TrainRuntime(lr_sched=True, lr_sched_peak=5e-5)
        value, source = rt.resolve_lr_sched_peak_for_head("xlmr", "flattened")
        if (value, source) != (5e-5, "resolved_at_launch"):
            violations.append(
                "no_override_falls_back_to_global_peak: with no (family, head) override, expected "
                f"(5e-5, 'resolved_at_launch'), got {(value, source)!r}"
            )

    with checked(violations, "head_override_beats_global_peak"):
        rt = TrainRuntime(
            lr_sched=True,
            lr_sched_peak=5e-5,
            lr_sched_peak_by_head={("xlmr", "flattened"): 7e-5},
        )
        value, source = rt.resolve_lr_sched_peak_for_head("xlmr", "flattened")
        if (value, source) != (7e-5, "cli_override:lr_sched_peak_for"):
            violations.append(
                "head_override_beats_global_peak: a matching (family, head) override must win, "
                f"expected (7e-5, 'cli_override:lr_sched_peak_for'), got {(value, source)!r}"
            )

    with checked(violations, "override_scoped_to_its_own_head"):
        rt = TrainRuntime(
            lr_sched=True,
            lr_sched_peak=5e-5,
            lr_sched_peak_by_head={("xlmr", "flattened"): 7e-5},
        )
        value, source = rt.resolve_lr_sched_peak_for_head("xlmr", "l1")
        if (value, source) != (5e-5, "resolved_at_launch"):
            violations.append(
                "override_scoped_to_its_own_head: an override for 'flattened' must not leak onto "
                f"head 'l1', expected the global peak (5e-5, 'resolved_at_launch'), got {(value, source)!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def resolve_lr_sched_peak_for_head failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── transformer_hpo._resolve_checkpoints (grad_ckpt tri-state) ──────────────


def _ckpt_args(
    grad_ckpt: str, device: str = "cpu", oom_rollback: str = "halve", kind: str = "byt5"
) -> argparse.Namespace:
    # kind defaults to "byt5" so the VRAM-only cases below isolate that axis --
    # "auto" now also forces grad_ckpt off for kind="subword" regardless of
    # VRAM (src.hpo.transformer_hpo._resolve_checkpoints reads args.kind), see
    # the dedicated subword case.
    return argparse.Namespace(grad_ckpt=grad_ckpt, device=device, oom_rollback=oom_rollback, kind=kind)


def test_resolve_checkpoints():
    violations: list[str] = []

    with checked(violations, "on_forces_true"):
        args = _ckpt_args("on")
        _resolve_checkpoints(args)
        if args.grad_ckpt is not True:
            violations.append(
                f"on_forces_true: 'on' must force grad checkpointing on regardless of hardware, got {args.grad_ckpt!r}"
            )

    with checked(violations, "off_forces_false"):
        args = _ckpt_args("off")
        _resolve_checkpoints(args)
        if args.grad_ckpt is not False:
            violations.append(
                f"off_forces_false: 'off' must force grad checkpointing off regardless of hardware, got {args.grad_ckpt!r}"
            )

    with checked(violations, "auto_disables_on_big_vram"):
        props = MagicMock(total_memory=40 * 2**30)
        with (
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(torch.cuda, "current_device", lambda: 0),
            patch.object(torch.cuda, "get_device_properties", lambda idx: props),
        ):
            args = _ckpt_args("auto", device="cuda")
            _resolve_checkpoints(args)
        if args.grad_ckpt is not False:
            violations.append(
                f"auto_disables_on_big_vram: 'auto' on a large-VRAM GPU must disable grad checkpointing, got {args.grad_ckpt!r}"
            )

    with checked(violations, "auto_enables_on_small_vram"):
        props = MagicMock(total_memory=6 * 2**30)
        with (
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(torch.cuda, "current_device", lambda: 0),
            patch.object(torch.cuda, "get_device_properties", lambda idx: props),
        ):
            args = _ckpt_args("auto", device="cuda")  # kind="byt5" -- isolates the VRAM axis
            _resolve_checkpoints(args)
        if args.grad_ckpt is not True:
            violations.append(
                f"auto_enables_on_small_vram: 'auto' on a small-VRAM GPU (non-subword kind) must enable "
                f"grad checkpointing, got {args.grad_ckpt!r}"
            )

    with checked(violations, "auto_enables_with_no_cuda"):
        # Pins CURRENT behavior: unlike the old per-trial resolve_grad_ckpt(), 'auto'
        # resolution no longer takes a per-trial hp value to fall back to -- with no
        # CUDA device (and a non-subword kind) it unconditionally enables grad
        # checkpointing. See this file's module docstring "Known limitations" note.
        with patch.object(torch.cuda, "is_available", lambda: False):
            args = _ckpt_args("auto", device="cpu")  # kind="byt5"
            _resolve_checkpoints(args)
        if args.grad_ckpt is not True:
            violations.append(
                f"auto_enables_with_no_cuda: 'auto' with no CUDA device (non-subword kind) must currently "
                f"resolve to enabled, got {args.grad_ckpt!r}"
            )

    with checked(violations, "auto_disables_for_subword_regardless_of_vram"):
        # subword families now force grad_ckpt off under "auto" even with no
        # CUDA / small VRAM -- a second, independent condition alongside the
        # big-VRAM check (args.kind == "subword" or big_vram_gpu(device)).
        with patch.object(torch.cuda, "is_available", lambda: False):
            args = _ckpt_args("auto", device="cpu", kind="subword")
            _resolve_checkpoints(args)
        if args.grad_ckpt is not False:
            violations.append(
                f"auto_disables_for_subword_regardless_of_vram: 'auto' for kind='subword' must disable "
                f"grad checkpointing even with no CUDA device, got {args.grad_ckpt!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _resolve_checkpoints failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── transformer_hpo._resolve_precision_tf32 (bf16 fallback tri-state) ───────


def _precision_args(precision: str, device: str = "cuda", tf32: bool = False) -> argparse.Namespace:
    return argparse.Namespace(precision=precision, device=device, tf32=tf32)


def test_resolve_precision_tf32():
    violations: list[str] = []

    with checked(violations, "bf16_without_cuda_falls_back_to_fp32"):
        args = _precision_args("bf16", device="cpu")
        _resolve_precision_tf32(args)
        if args.precision != "fp32":
            violations.append(
                f"bf16_without_cuda_falls_back_to_fp32: requesting bf16 on a CPU device must fall back to fp32, got {args.precision!r}"
            )

    with checked(violations, "bf16_unsupported_gpu_falls_back_to_fp16"):
        # No hardware bf16 support falls back to fp16, not fp32 -- Turing-class GPUs
        # have real fp16 tensor cores, so fp16 isn't left unused for no reason.
        with (
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(torch.cuda, "is_bf16_supported", lambda *a, **k: False),
        ):
            args = _precision_args("bf16", device="cuda")
            _resolve_precision_tf32(args)
        if args.precision != "fp16":
            violations.append(
                f"bf16_unsupported_gpu_falls_back_to_fp16: no hardware bf16 support must fall back to fp16, not fp32, got {args.precision!r}"
            )

    with checked(violations, "bf16_emulation_only_falls_back_to_fp16"):
        # T4/Turing: is_bf16_supported() says True by default (emulation) but strict
        # hardware check says False -- emulated bf16 is ~5-10x slower than fp32, so
        # the resolution must fall back to fp16 (Turing has real fp16 tensor cores).
        with (
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(
                torch.cuda,
                "is_bf16_supported",
                lambda *, including_emulation=True: including_emulation,
            ),
        ):
            args = _precision_args("bf16", device="cuda")
            _resolve_precision_tf32(args)
        if args.precision != "fp16":
            violations.append(
                f"bf16_emulation_only_falls_back_to_fp16: emulation-only bf16 support must fall back to fp16, not use slow emulation, got {args.precision!r}"
            )

    with checked(violations, "bf16_hardware_accepted"):
        with (
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(torch.cuda, "is_bf16_supported", lambda *a, **k: True),
        ):
            args = _precision_args("bf16", device="cuda")
            _resolve_precision_tf32(args)
        if args.precision != "bf16":
            violations.append(
                f"bf16_hardware_accepted: genuine hardware bf16 support must be honored, not downgraded, got {args.precision!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _resolve_precision_tf32 failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── transformer_hpo._resolve_gpu_thermal / GpuThermalGuard construction ─────


def test_resolve_gpu_thermal_rejects_resume_above_limit():
    args = argparse.Namespace(temp_limit=60, temp_resume=80)
    with pytest.raises(AssertionError):
        _resolve_gpu_thermal(args)


# ── GPU thermal guard -- is_colab / read_gpu_temp / GpuThermalGuard ─────────


@pytest.fixture
def _no_colab(monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)


def test_is_colab_reflects_env_var(_no_colab, monkeypatch):
    violations: list[str] = []
    with checked(violations, "without_any_colab_env_var_colab_report"):
        if not (is_colab() is False):
            violations.append("without_any_colab_env_var_colab_report: without any COLAB_* env var, is_colab() must report False")
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release")
    with checked(violations, "with_colab_release_tag_set_colab_report"):
        if not (is_colab() is True):
            violations.append("with_colab_release_tag_set_colab_report: with COLAB_RELEASE_TAG set, is_colab() must report True")

    if violations:
        raise AssertionError(
            f"Validation def is_colab_reflects_env_var failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_read_gpu_temp():
    violations: list[str] = []

    with checked(violations, "parses_output"):
        with patch(
            "src.model.train_runtime.subprocess.run",
            return_value=MagicMock(returncode=0, stdout="67\n"),
        ) as mock_run:
            result = read_gpu_temp()
        if result != 67:
            violations.append(f"parses_output: nvidia-smi stdout '67' must be parsed into the int 67, got {result!r}")
        argv = mock_run.call_args[0][0]
        if argv[:3] != ["nvidia-smi", "-i", "0"]:
            violations.append(f"parses_output: device index 0 (default) must be passed via -i, got argv {argv!r}")
        if "--query-gpu=temperature.gpu" not in argv:
            violations.append(
                f"parses_output: the nvidia-smi call must query the temperature.gpu field, got argv {argv!r}"
            )

    with checked(violations, "passes_device_index"):
        with patch(
            "src.model.train_runtime.subprocess.run",
            return_value=MagicMock(returncode=0, stdout="55\n"),
        ) as mock_run:
            result = read_gpu_temp(1)
        if result != 55:
            violations.append(f"passes_device_index: nvidia-smi stdout '55' must be parsed into the int 55, got {result!r}")
        argv = mock_run.call_args[0][0]
        if argv[:3] != ["nvidia-smi", "-i", "1"]:
            violations.append(f"passes_device_index: the requested device index must be passed via -i, got argv {argv!r}")

    for label, failure in [
        ("failure_filenotfound", {"side_effect": FileNotFoundError("nvidia-smi")}),
        ("failure_timeout", {"side_effect": subprocess.TimeoutExpired("nvidia-smi", 10)}),
        ("failure_nonzero_returncode", {"return_value": MagicMock(returncode=1, stdout="")}),
        ("failure_unparseable_stdout", {"return_value": MagicMock(returncode=0, stdout="N/A\n")}),
    ]:
        with checked(violations, label):
            with patch("src.model.train_runtime.subprocess.run", **failure):
                result = read_gpu_temp()
            if result is not None:
                violations.append(
                    f"{label}: a failed/unparseable nvidia-smi call must return None, not raise, got {result!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def read_gpu_temp failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_guard_enabled_state(_no_colab):
    violations: list[str] = []

    with checked(violations, "disabled_on_cpu"):
        guard = GpuThermalGuard("cpu")
        if guard.enabled is not False:
            violations.append(f"disabled_on_cpu: a CPU device must produce a disabled guard, got enabled={guard.enabled!r}")
        with patch("src.model.train_runtime.read_gpu_temp") as mock_read:
            guard.wait_if_hot()
        if mock_read.called:
            violations.append("disabled_on_cpu: a disabled guard must never attempt a temperature read")

    with checked(violations, "disabled_on_colab"):
        with patch("src.model.train_runtime.is_colab", return_value=True):
            enabled = GpuThermalGuard("cuda").enabled
        if enabled is not False:
            violations.append(f"disabled_on_colab: running on Colab must disable the thermal guard, got enabled={enabled!r}")

    with checked(violations, "disabled_when_limit_zero"):
        enabled = GpuThermalGuard("cuda", temp_limit=0).enabled
        if enabled is not False:
            violations.append(f"disabled_when_limit_zero: temp_limit=0 must disable the thermal guard, got enabled={enabled!r}")

    with checked(violations, "carries_through_temp_limit_and_resume"):
        cuda_guard = GpuThermalGuard(device="cuda", temp_limit=75, temp_resume=55)
        if cuda_guard.enabled is not True:
            violations.append(
                f"carries_through_temp_limit_and_resume: a cuda device with a positive temp_limit must produce "
                f"an enabled guard, got enabled={cuda_guard.enabled!r}"
            )
        if (cuda_guard.temp_limit, cuda_guard.temp_resume) != (75, 55):
            violations.append(
                "carries_through_temp_limit_and_resume: the guard must carry through the requested "
                f"temp_limit/temp_resume unchanged, got {(cuda_guard.temp_limit, cuda_guard.temp_resume)!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def GpuThermalGuard.enabled failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_guard_wait_if_hot(_no_colab):
    violations: list[str] = []

    with checked(violations, "cool_gpu_no_sleep"):
        guard = GpuThermalGuard("cuda")
        with (
            patch("src.model.train_runtime.read_gpu_temp", return_value=55),
            patch("src.model.train_runtime.time.sleep") as mock_sleep,
        ):
            guard.wait_if_hot()
        if mock_sleep.called:
            violations.append("cool_gpu_no_sleep: a cool GPU reading must never sleep")
        if guard.enabled is not True:
            violations.append(f"cool_gpu_no_sleep: a cool GPU reading must leave the guard enabled, got {guard.enabled!r}")

    with checked(violations, "hot_gpu_waits_until_resume"):
        guard = GpuThermalGuard("cuda")
        with (
            patch("src.model.train_runtime.read_gpu_temp", side_effect=[85, 78, 65, 58]) as mock_read,
            patch("src.model.train_runtime.time.sleep") as mock_sleep,
        ):
            guard.wait_if_hot()
        if mock_read.call_count != 4:
            violations.append(
                f"hot_gpu_waits_until_resume: expected an initial read plus 3 polls before the last one <= "
                f"resume temp, got {mock_read.call_count} reads"
            )
        if mock_sleep.call_count != 3:
            violations.append(
                f"hot_gpu_waits_until_resume: the guard must sleep once per poll while still hot, got "
                f"{mock_sleep.call_count} sleeps"
            )
        if mock_sleep.call_args != ((guard.poll_s,),):
            violations.append(
                f"hot_gpu_waits_until_resume: each sleep must wait poll_s ({guard.poll_s}), got call args {mock_sleep.call_args!r}"
            )

    with checked(violations, "read_failure_disables_permanently"):
        guard = GpuThermalGuard("cuda")
        with patch("src.model.train_runtime.read_gpu_temp", return_value=None) as mock_read:
            guard.wait_if_hot()
            if guard.enabled is not False:
                violations.append(
                    f"read_failure_disables_permanently: a failed temperature read must permanently disable the "
                    f"guard, got enabled={guard.enabled!r}"
                )
            guard.wait_if_hot()
        if mock_read.call_count != 1:
            violations.append(
                f"read_failure_disables_permanently: once disabled, the guard must not attempt another "
                f"temperature read, got {mock_read.call_count} reads"
            )

    with checked(violations, "max_wait_cap_proceeds"):
        guard = GpuThermalGuard("cuda", poll_s=15, max_wait_s=30)
        with (
            patch("src.model.train_runtime.read_gpu_temp", return_value=85),
            patch("src.model.train_runtime.time.sleep") as mock_sleep,
        ):
            guard.wait_if_hot()  # returns despite staying hot
        if mock_sleep.call_count != 2:
            violations.append(
                f"max_wait_cap_proceeds: the guard must stop polling once max_wait_s (2 x 15s) is reached, "
                f"got {mock_sleep.call_count} sleeps"
            )
        if guard.enabled is not True:
            violations.append(
                f"max_wait_cap_proceeds: hitting the max-wait cap must not disable the guard, got {guard.enabled!r}"
            )

    with checked(violations, "cuda_index_extracted"):
        guard = GpuThermalGuard("cuda:1")
        with patch("src.model.train_runtime.read_gpu_temp", return_value=50) as mock_read:
            guard.wait_if_hot()
        if mock_read.call_args != ((1,),):
            violations.append(
                f"cuda_index_extracted: the device index parsed from 'cuda:1' must be passed to read_gpu_temp, "
                f"got call args {mock_read.call_args!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def GpuThermalGuard.wait_if_hot failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
