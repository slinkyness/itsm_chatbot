"""
src/model/train_runtime.py: training-runtime helpers: precision helpers
(autocast_ctx, make_grad_scaler), hardware queries (bf16 support, big-VRAM check,
Colab detection, GPU temperature) and the GPU thermal guard used between HPO trials.

There is no global runtime state: a launch's TrainRuntime (src/schema/training.py)
is resolved exactly ONCE, in src/hpo/transformer_hpo.py's CLI-resolution step
(before any trial runs), and threaded explicitly from there through TrialContext
(src/schema/trial_request.py) to whatever needs it. What lives here is stateless
(hardware queries) or per-launch mutable state that is not a resolved config
value (GpuThermalGuard's live temperature tracking).
"""

import importlib.util
import os
import subprocess
import time
from contextlib import nullcontext
from typing import ContextManager, Optional

import torch

from utils.logging_setup import model_logger as log

# ---------------------------------------------------------------------------
# Hardware-conditional resolution helpers - pure functions of real hardware
# state, not of any stored "mode". Called ONCE by transformer_hpo.py's CLI
# resolution (resolve_training_envelope), before TrainRuntime is constructed.
# ---------------------------------------------------------------------------

_BIG_VRAM_GB = 20  # grad_ckpt "auto" turns checkpointing off above this


def _bf16_hw_supported() -> bool:
    """True only for real (sm80+) hardware bf16, never for Turing emulation."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # older torch without the flag: fall back to capability check
        try:
            major, _ = torch.cuda.get_device_capability()
            return major >= 8
        except Exception:  # pylint: disable=broad-exception-caught
            return False


def big_vram_gpu(device: str = "cpu") -> bool:
    """True when CUDA is available and the current device has >= _BIG_VRAM_GB,
    the one live-hardware check --grad-ckpt auto needs, now called once at CLI
    resolution time (transformer_hpo.py._resolve_checkpoints) instead of once
    per trial."""
    if not (str(device).startswith("cuda") and torch.cuda.is_available()):
        return False
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return props.total_memory >= _BIG_VRAM_GB * 2**30
    except Exception:  # pylint: disable=broad-exception-caught
        return False


# SH2-evidence-derived per-family LR-schedule peaks (2026-09-19 analysis of live
# SH2 trial history). This IS
# the runtime default (the launch-time resolution's last fallback) for this first
# iteration, not just documentation - a trial's own hp["learning_rate"] is
# deliberately NOT consulted for the schedule's peak, per the explicit decision to
# ship a fixed peak before merging with HPO's own continuous LR sampling (see the
# plan doc's Design Decision section for why: sh2's entire mbert/xlmr evidence base
# was collected at unfrozen_layers=0, a different fine-tuning regime than sh3/uh1
# actually sweep). byt5 is LOW CONFIDENCE (n=20 usable sh2 trials, no sh3 evidence
# at all) - watch byt5 sh3/uh1 runs closely during the trial period.

# The effective-peak/provenance lookup (family[, head] -> value, and whether it
# came from a --lr_sched_peak_for override) is a plain one-line dict .get()
# against TrainRuntime.lr_sched_peak_by_head/.lr_sched_peak - deliberately
# inlined at its two call sites in hpo_stage_transformer.py rather than
# wrapped in a named function here; there is no per-trial work left to hide
# behind an abstraction; both the (family, head) overrides table itself
# (parsed via hpo_search_space._parse_cli_dict_params, the same generic
# KEY=VALUE parser --fixed_params/--clip_ranges already use - see
# transformer_hpo.py's _build_runtime) and the final peak/source are resolved
# once, at TrialContext-construction time, never per trial.


# ---------------------------------------------------------------------------
# Precision/AMP helpers - take the resolved TrainRuntime explicitly.
# ---------------------------------------------------------------------------


def autocast_ctx(precision: str, device: torch.device) -> ContextManager:
    """Autocast context for `precision` ('fp32'/'bf16'/'fp16', TrainRuntime.precision's
    already-resolved value); nullcontext on fp32/CPU. Takes the precision string
    directly rather than a whole TrainRuntime: the many callers that don't care
    about precision (evaluation-only code, most tests) can default it to 'fp32'
    without needing a TrainRuntime instance in hand at all."""
    if precision == "fp32":
        return nullcontext()
    dev_type = (
        device.type if isinstance(device, torch.device) else str(device).split(":", maxsplit=1)[0]
    )
    if dev_type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_grad_scaler(precision: str) -> Optional["torch.amp.GradScaler"]:
    """GradScaler is only needed for fp16 (bf16 has fp32-like dynamic range)."""
    if precision != "fp16":
        return None
    return torch.amp.GradScaler("cuda")


# ---------------------------------------------------------------------------
# GPU thermal guard - protects the home GPU during infinite HPO loops
# ---------------------------------------------------------------------------

GPU_TEMP_LIMIT_DEFAULT = 80  # °C - gate closes at/above this
GPU_TEMP_RESUME_DEFAULT = 60  # °C - gate reopens at/below this
_GPU_TEMP_POLL_S = 15.0
_GPU_TEMP_MAX_WAIT_S = 600.0  # proceed (with a warning) after this long


def is_colab() -> bool:
    """True inside Google Colab (datacenter-cooled GPUs: no thermal guard)."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def read_gpu_temp(device_index: int = 0) -> Optional[int]:
    """GPU core temperature in °C via nvidia-smi, or None on any failure.

    NB: with CUDA_VISIBLE_DEVICES remapping the torch index may differ from
    the nvidia-smi index: acceptable for the single-GPU home rig.
    """
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(device_index),
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return int(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class GpuThermalGuard:
    """Between-trials thermal gate for the home GPU.

    Enabled only on a CUDA device, off Colab, with temp_limit > 0. Self-disables
    permanently after the first nvidia-smi failure (warn once, never spam).
    Replaces the old fixed quarter/halftime sleep schedule in the HPO loops.

    Live, mutated-in-place temperature-polling state, unlike TrainRuntime this
    is deliberately NOT a frozen, resolved config value, so it stays its own
    object (constructed once in transformer_hpo.py, passed explicitly into the
    stage's trial-loop entry point) rather than a TrialContext field.
    """

    def __init__(
        self,
        device: str = "cpu",
        temp_limit: int = GPU_TEMP_LIMIT_DEFAULT,
        temp_resume: int = GPU_TEMP_RESUME_DEFAULT,
        poll_s: float = _GPU_TEMP_POLL_S,
        max_wait_s: float = _GPU_TEMP_MAX_WAIT_S,
    ) -> None:
        self.temp_limit = temp_limit
        self.temp_resume = temp_resume
        self.poll_s = poll_s
        self.max_wait_s = max_wait_s
        dev = torch.device(device)
        self._index = dev.index if dev.index is not None else 0
        self._disabled = not (dev.type == "cuda" and temp_limit > 0 and not is_colab())
        if dev.type == "cuda" and self._disabled:
            log.info("[thermal] guard off (%s)", "Colab" if temp_limit > 0 else "temp_limit=0")

    @property
    def enabled(self) -> bool:
        """False on CPU, on Colab, with temp_limit 0, or after the guard self-disabled."""
        return not self._disabled

    def wait_if_hot(self) -> None:
        """Block until the GPU has cooled to temp_resume if it is at/above temp_limit."""
        if self._disabled:
            return
        temp = read_gpu_temp(self._index)
        if temp is None:
            log.warning("[thermal] nvidia-smi unavailable — thermal guard disabled for this run")
            self._disabled = True
            return
        if temp < self.temp_limit:
            return
        log.info(
            "[thermal] GPU at %d°C >= %d°C — waiting for cooldown to <= %d°C",
            temp,
            self.temp_limit,
            self.temp_resume,
        )
        waited = 0.0
        while True:
            time.sleep(self.poll_s)
            waited += self.poll_s
            temp = read_gpu_temp(self._index)
            if temp is None:
                log.warning(
                    "[thermal] nvidia-smi unavailable — thermal guard disabled for this run"
                )
                self._disabled = True
                return
            if temp <= self.temp_resume:
                log.info("[thermal] resumed after %.0fs at %d°C", waited, temp)
                return
            if waited >= self.max_wait_s:
                log.warning("[thermal] still %d°C after %.0fs — proceeding anyway", temp, waited)
                return
