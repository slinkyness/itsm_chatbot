"""
transformer_hpo.py: unified HPO driver for subword (mBERT / XLM-R) and ByT5 families.

Runs any transformer HPO stage from a single entry point. Stage codes are
<arch><phase> (see src/schema/mlflow_naming.py): the SHARED architecture (sh, one
encoder feeds all heads) and the INDEPENDENT architecture (uh, per-head frozen
specialists + trainable combiner, one specialist per head in
CORPUS_ENSEMBLE_HEADS[corpus]); `--help` lists what each stage sweeps (uh2 also
sweeps cascade_mode for corpora with a hierarchical cascade edge).

Repeated/cycling runs (e.g. the full sh1→sh2→sh3 cycle, or across multiple
families/corpora) are driven by an external shell loop, not by this script.

Usage
-----
  python -m src.hpo.transformer_hpo --stage sh1 --family mbert
  python -m src.hpo.transformer_hpo --stage sh2 --family xlmr  --corpus multi_lang
  python -m src.hpo.transformer_hpo --stage sh3 --family mbert --corpus linux_bugs

  # Continue sweeping a structurally-undecisive param alongside sh2 optimisation:
  python -m src.hpo.transformer_hpo --stage sh2 --family xlmr --corpus multi_lang \\
      --sweep_params pooling --fixed_params input=full
"""

import argparse
import os
import signal
import sys
from pathlib import Path
from typing import Optional, Tuple

from src.schema.hp_registry import ES_DEFAULTS, ES_STAGES, LR_SCHED_STAGES

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# mlflow/torch must import after the CUDA allocator env var above, and the
# src.*/utils.* imports must come after sys.path.insert so this still
# resolves when run standalone from a relative path (e.g. Colab's
# %cd /content/ITSM) - see module docstring.
# pylint: disable=wrong-import-position
import mlflow
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import src.hpo.hpo_stage_transformer  # noqa: F401 - registers sh*/uh* stages via __init_subclass__
from src.config.etl import CORPUS_SPECS
from src.config.model import (
    ALL_CORPORA,
    CORPUS_ENSEMBLE_HEADS,
    FAMILY_KIND,
    LR_SCHED_FLOOR_RATIO_EVIDENCE,
    LR_SCHED_PEAK_EVIDENCE,
    LR_SCHED_PEAK_EVIDENCE_BY_HEAD,
    LR_SCHED_PLATEAU_PATIENCE_EVIDENCE,
    SUPPORTED_BACKBONES,
    resolve_head_families,
)
from src.hpo.hpo_config_selection import resolve_sweep_config, skipped_stage_config
from src.hpo.hpo_search_space import _parse_cli_dict_params
from src.model.train_runtime import (
    GPU_TEMP_LIMIT_DEFAULT,
    GPU_TEMP_RESUME_DEFAULT,
    GpuThermalGuard,
    _bf16_hw_supported,
    big_vram_gpu,
)
from src.schema.hpo_report import InheritedStageConfig
from src.schema.hpo_stage import HPOStage
from src.schema.mlflow_naming import (
    ARCH_SHARED_TEACHER_FORCED,
    COMBINER_HEADS_EXPERIMENT,
    COMBINER_HEADS_TAG,
    FAMILY_TRANSFORMER,
    ORACLE_PARENT_METRIC_PREFIX,
    STAGES_INDEPENDENT,
    STAGES_SHARED,
    TEACHER_FORCING_EXPERIMENT,
)
from src.schema.training import (
    AUTO_DETECT_OPTIONS,
    DEFAULT_VAL_FRAC,
    OOM_ROLLBACK,
    PRECISIONS,
    TrainRuntime,
)
from src.tracking.mlflow_db import setup_mlflow
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from utils.logging_setup import model_logger as log

# pylint: enable=wrong-import-position
# uh1's count is *per specialist* (×3 total): 3 LR × 5 freeze.
_N_TRIALS: dict[str, int] = {"sh1": 20, "sh2": 20, "sh3": 20, "uh1": 15, "uh2": 15, "uh3": 20}
_N_EPOCHS: dict[str, int] = {"sh1": 3, "sh2": 10, "sh3": 10, "uh1": 10, "uh2": 5, "uh3": 5}
# ByT5 epoch CEILINGS. Deliberately far above where the stopper is expected to fire,
# they are a safety bound, not a budget, and EarlyStopper is what actually terminates
# training (every stage runs with it).
#
# Provenance matters here and is easy to misreport: the enlargement is an EMPIRICAL
# response to ByT5 underperforming mBERT/XLM-R at parity sample sizes, not a constant
# derived from the literature. Xue et al. 2022 §7 (~1.2x operations, ~0.75x
# sequences/second, +33% pre-training time vs. mT5) says a byte model costs more compute
# per unit of text, which is why a larger ceiling is PLAUSIBLE; it does not measure
# epochs-to-convergence and cannot be cited as if it did.
#
# uh1 mirrors sh3 because uh1 IS sh3, per head. uh2/uh3 train the combiner on cached
# embeddings, so a high ceiling there costs almost nothing.
_N_EPOCHS_BYT5: dict[str, float] = {"sh1": 9, "sh2": 20, "sh3": 50, "uh1": 50, "uh2": 30, "uh3": 30}

_SAMPLE_N_DEFAULT = 2000
# ByT5 sees 3x the rows per epoch, same empirical provenance as the ceilings above.
_SAMPLE_N_BYT5_MULTIPLIER = 3


def check_device(device: "torch.device") -> None:
    """Validate a --device CLI selection, raising SystemExit with a clear
    message if CUDA was requested but unavailable, or an out-of-range GPU
    index was given. Called from main() right after parsing --device."""
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"--device {device} requested but CUDA is unavailable.")
    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            raise SystemExit(
                f"--device {device} requested but only "
                f"{torch.cuda.device_count()} GPU(s) found."
            )


def _resolve_specialists(args: argparse.Namespace) -> None:
    """Resolve --specialists to a concrete, validated tuple of heads, once, in place,
    the independent (uh*) stages' per-head specialist filter. sh* stages have no per-head
    specialist axis (one shared encoder trains every head), so this is a no-op for them.
    Every uh* stage class reads the already-resolved args.specialists directly."""
    if args.stage not in STAGES_INDEPENDENT:
        return
    heads = CORPUS_ENSEMBLE_HEADS[args.corpus]
    if args.specialists is None:
        args.specialists = heads
        return
    invalid = set(args.specialists) - set(heads)
    if invalid:
        log.warning(
            "[%s] --specialists contains %s not in corpus heads %s — ignored",
            args.stage,
            sorted(invalid),
            heads,
        )
    filtered = tuple(h for h in heads if h in args.specialists)
    if not filtered:
        raise SystemExit(
            f"[{args.stage}] --specialists {args.specialists!r} matches none of this "
            f"corpus's heads {heads!r}"
        )
    args.specialists = filtered
    log.info(
        "[%s] Training %d/%d specialists: %s",
        args.stage,
        len(filtered),
        len(heads),
        ", ".join(filtered),
    )


def _resolve_es_and_lr(args: argparse.Namespace) -> None:
    """Resolve the CLI's tri-state --early-stop/--lr-sched into final,
    per-launch bools, ONCE. 'on'/'off' force; 'auto' resolves to this stage's
    own default: early_stop defaults on for ES_STAGES (sh1-3/uh1: the only
    stages whose trial loop, _fit, consults it at all: uh2/uh3 have their own
    bespoke epoch loop with no EarlyStopper, sh4/uh4 don't train); lr_sched
    defaults on only for LR_SCHED_STAGES (sh3/uh1). Both booleans then become
    TrainRuntime.early_stop/.lr_sched directly (see _build_runtime)."""
    defaults_stage = _defaults_stage(args)
    for mode, stage_default in (
        ("early_stop", defaults_stage in ES_STAGES),
        ("lr_sched", defaults_stage in LR_SCHED_STAGES),
    ):
        value = getattr(args, mode)
        resolved = stage_default if value == "auto" else value == "on"
        setattr(args, mode, resolved)
        log.info("[resolved] %s=%s", mode, resolved)

    if args.early_stop:
        es = ES_DEFAULTS[args.kind]
        for key in es:
            if getattr(args, f"early_stop_{key}") is None:
                setattr(args, f"early_stop_{key}", es[key])
                log.info("[resolved] early_stop_%s=%s", key, es[key])

    if args.lr_sched and args.lr_sched_floor_ratio is None:
        # Family evidence (src/config/model.py's LR_SCHED_FLOOR_RATIO_EVIDENCE, calibrated
        # from the logged sh2/sh3 trials) beats the global 0.1 default only when that
        # family has a calibrated value.
        args.lr_sched_floor_ratio = LR_SCHED_FLOOR_RATIO_EVIDENCE.get(args.family, 0.1)
        log.info("[resolved] lr_sched_floor_ratio=%s", args.lr_sched_floor_ratio)

    if args.lr_sched and args.lr_sched_plateau_patience is None:
        # Family evidence beats the early_stop_patience-derived fallback below, same
        # precedence as lr_sched_floor_ratio above - see LR_SCHED_PLATEAU_PATIENCE_EVIDENCE's
        # docstring for why byt5 gets a shorter patience.
        if args.family in LR_SCHED_PLATEAU_PATIENCE_EVIDENCE:
            args.lr_sched_plateau_patience = LR_SCHED_PLATEAU_PATIENCE_EVIDENCE[args.family]
        else:
            # Deliberately shorter than early_stop_patience (resolved above) so the
            # plateau shrink fires before early stopping gives up. For byt5
            # (early_stop_patience default 1) this resolves to 1 too, so the two
            # fire the same epoch.
            args.lr_sched_plateau_patience = max(1, args.early_stop_patience - 1)
        log.info("[resolved] lr_sched_plateau_patience=%s", args.lr_sched_plateau_patience)


def _resolve_gpu_thermal(args: argparse.Namespace) -> None:
    if args.temp_limit is None:
        args.temp_limit = int(os.environ.get("GPU_TEMP_LIMIT_DEFAULT", GPU_TEMP_LIMIT_DEFAULT))
        log.info("[resolved] temp_limit=%d", args.temp_limit)
    if args.temp_resume is None:
        args.temp_resume = int(os.environ.get("GPU_TEMP_RESUME_DEFAULT", GPU_TEMP_RESUME_DEFAULT))
        log.info("[resolved] temp_resume=%d", args.temp_resume)
    assert args.temp_resume <= args.temp_limit, "temp_resume must be <= temp_limit"


def _resolve_precision_tf32(args: argparse.Namespace) -> None:
    """Resolve --precision in place: auto -> bf16 on real (sm80+) bf16 hardware, else fp16 on
    CUDA, else fp32; non-fp32 falls back to fp32 off CUDA, bf16 to fp16 on emulating GPUs.
    With --tf32 on an sm80+ GPU it also switches torch's process-wide TF32 matmul flags on."""
    on_cuda = str(args.device).startswith("cuda") and torch.cuda.is_available()
    if args.precision == "auto":
        # Same real-hw-bf16-else-fp16-else-fp32 preference as the bf16 fallback
        # below, just resolved up front.
        if on_cuda and _bf16_hw_supported():
            args.precision = "bf16"
        elif on_cuda:
            args.precision = "fp16"
        else:
            args.precision = "fp32"
        log.info("[resolved] precision=%s (device=%s)", args.precision, args.device)

    if args.precision != "fp32" and not on_cuda:
        log.warning(
            "[runtime] precision %s needs CUDA (device=%s) — falling back to fp32",
            args.precision,
            args.device,
        )
        args.precision = "fp32"

    if args.precision == "bf16" and on_cuda and not _bf16_hw_supported():
        # NB: torch.cuda.is_bf16_supported() defaults to including_emulation=True and
        # says yes on Turing (T4/1660 Ti), where bf16 is EMULATED - ~5-10x slower
        # than fp32, no tensor cores. Only accept real sm80+ hardware bf16.
        # Turing does have real fp16 tensor cores, so fall back there instead of
        # fp32 - fp32 leaves those tensor cores unused for no reason.
        log.warning(
            "[runtime] GPU has no hardware bf16 (T4/Turing only emulates it, "
            "much slower than fp32) — falling back to fp16. "
            "Use an L4/A100 runtime for bf16."
        )
        args.precision = "fp16"
    if args.tf32 and on_cuda:
        if torch.cuda.get_device_capability()[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            log.info("[resolved] tf32=%s (tensorfloat-32 enabled)", args.tf32)
    elif args.tf32:
        log.warning("[runtime] tf32 has no effect without CUDA")


def _resolve_checkpoints(args: argparse.Namespace) -> None:
    """Resolve --oom-rollback/--grad-ckpt to final per-launch bools, ONCE.
    'auto' grad-ckpt resolves via a live device-VRAM check here, see
    train_runtime.big_vram_gpu."""
    args.oom_rollback = args.oom_rollback == "snapshot"
    log.info("[resolved] oom_rollback=%s", args.oom_rollback)

    if args.grad_ckpt == "on":
        args.grad_ckpt = True
    elif args.grad_ckpt == "off":
        args.grad_ckpt = False
    else:  # "auto"
        args.grad_ckpt = not (big_vram_gpu(args.device) or args.kind == "subword")
    log.info("[resolved] grad_ckpt=%s", args.grad_ckpt)


def resolve_training_envelope(args: argparse.Namespace) -> None:
    """Fill the family-conditional training defaults args left as None, in place.

    Every knob here keeps an explicit operator value untouched: the CLI flags default to
    None precisely so "not passed" is distinguishable from "passed the same number the
    default happens to be". Each resolution is logged, and logged as a DEFAULT rather
    than as a plain value, so a family-conditional can never look like an operator
    decision when someone reads the run log back. `args.kind` is resolved earlier, by
    resolve_general_envelope.
    """
    log.info("Parsing runtime CLI arguments")
    _resolve_specialists(args)
    _resolve_es_and_lr(args)
    _resolve_gpu_thermal(args)
    _resolve_precision_tf32(args)
    _resolve_checkpoints(args)


def _replicate_index_and_seed(text: str) -> Tuple[int, int]:
    """--resume-replicate value "IDX:SEED" as (replicate index, trial seed)."""
    try:
        idx, seed = (int(part) for part in text.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected IDX:SEED, got {text!r}") from exc
    return idx, seed


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Unified HPO driver for transformer families (subword + ByT5).\n"
            "  --stage sh1  shared: structural sweep  (pooling × input)\n"
            "  --stage sh2  shared: optimisation      "
            "(lr × dropout × batch_size × max_seq_length)\n"
            "  --stage sh3  shared: regularisation    "
            "(unfrozen_layers × learning_rate × fusion_mode × child_weight)\n"
            "  --stage sh4  shared: evaluate sh3's promoted checkpoint on the held-out\n"
            "               test split and promote a servable final_model (no sweep)\n"
            "  --stage uh1  independent: per-head specialists, each inheriting its own\n"
            "               head-specific sh2 config; re-sweeps lr × unfrozen_layers\n"
            "  --stage uh2  independent: combiner architecture sweep (cached embeddings)\n"
            "  --stage uh3  independent: combiner optimisation sweep (cached embeddings)\n"
            "  --stage uh4  independent: evaluate uh3's promoted combiner on the held-out\n"
            "               test split and promote a servable final_model (no sweep)\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ── universal ────────────────────────────────────────────────────────────
    g = p.add_argument_group("general")
    g.add_argument(
        "--stage",
        default="sh1",
        choices=list(STAGES_SHARED + STAGES_INDEPENDENT),
        help="Which stage to run.",
    )
    g.add_argument(
        "--family", default="mbert", choices=sorted(SUPPORTED_BACKBONES), help="Model family."
    )
    g.add_argument("--corpus", default="multi_lang", choices=ALL_CORPORA, help="Corpus to run.")
    g.add_argument(
        "--n-trials",
        "--n_trials",
        dest="n_trials",
        default=None,
        type=int,
        help="Trials to run per stage",
    )
    g.add_argument(
        "--sample-n",
        "--sample_n",
        dest="sample_n",
        default=None,
        type=int,
        help=f"Stratified subsample size per trial (default: {_SAMPLE_N_DEFAULT}; "
        f"x{_SAMPLE_N_BYT5_MULTIPLIER} for --family byt5). None means 'not supplied', "
        "which is what lets the family default apply — see resolve_training_envelope.",
    )
    g.add_argument(
        "--n-epochs",
        "--n_epochs",
        dest="n_epochs",
        default=None,
        type=int,
        help=f"Epoch CEILING per trial (subword stage defaults: sh1={_N_EPOCHS['sh1']}, "
        f"sh2={_N_EPOCHS['sh2']}, sh3={_N_EPOCHS['sh3']}; byt5 uses its own, much larger "
        f"table: sh1={_N_EPOCHS_BYT5['sh1']}, sh2={_N_EPOCHS_BYT5['sh2']}, "
        f"sh3={_N_EPOCHS_BYT5['sh3']}, uh1={_N_EPOCHS_BYT5['uh1']}). A ceiling, not a "
        "budget: early stopping is expected to end training first, and every trial logs "
        "train__n_epochs_run/train__early_stopped so you can check whether it did.",
    )
    g.add_argument("--experiment", default=None, help="Override MLflow experiment name")
    g.add_argument("--seed", default=None, type=int, help="Global random seed")
    g.add_argument("--device", default="cpu", help="Torch device: 'cpu', 'cuda', or 'cuda:N'")
    g.add_argument(
        "--kind",
        default=None,
        choices=set(FAMILY_KIND.values()),
        help="Subword or ByT5 search space and defaults applied, inferred from model name if empty",
    )
    g.add_argument(
        "--seed-replicates",
        "--seed_replicates",
        dest="seed_replicates",
        default=0,
        type=int,
        help="sh4/uh4 only: after evaluating the promoted checkpoint, retrain the selected "
        "configuration this many times with fresh weight seeds (one shared --data-seed) and "
        "score each on the test split, logged as separate sh4/uh4 runs tagged replicate_of/"
        "replicate_idx. Training defaults (epochs, early stopping, LR schedule) resolve as "
        "the stage that produced the checkpoint (sh3 for sh4, uh1 for uh4); --sample_n "
        "defaults to the whole training split. Default 0: evaluation only, as before.",
    )
    g.add_argument(
        "--combiner-heads",
        "--combiner_heads",
        dest="combiner_heads",
        nargs="+",
        default=None,
        metavar="HEAD",
        help="uh4 with --seed-replicates only, an ablation: per replicate already on disk "
        "(specialists and cached embeddings), train and score a combiner that reads and "
        "predicts these heads only, e.g. l1 l2. Nothing is encoded, no specialist is trained, "
        "the selected model is neither scored nor promoted. Runs are logged to the experiment "
        f"{COMBINER_HEADS_EXPERIMENT} with the heads as the tag {COMBINER_HEADS_TAG}.",
    )
    g.add_argument(
        "--teacher-forcing",
        "--teacher_forcing",
        dest="teacher_forcing",
        action="store_true",
        help="sh3 on a hierarchical corpus only, a conditioning variant: the child levels "
        "train on the TRUE parent class (hard cascade; pin --fixed_params cascade_mode=hard "
        "fusion_point=pre), and each trial is scored on its hold-out twice: with its own "
        "parent prediction under the standard keys, with the true parent under "
        f"{ORACLE_PARENT_METRIC_PREFIX}* keys. Early stopping reads the own-prediction loss. "
        f"Runs are logged to the experiment {TEACHER_FORCING_EXPERIMENT} (arch "
        f"{ARCH_SHARED_TEACHER_FORCED}); the checkpoint pool is kept apart and never promoted.",
    )
    g.add_argument(
        "--resume-replicate",
        "--resume_replicate",
        dest="resume_replicate",
        default=None,
        type=_replicate_index_and_seed,
        metavar="IDX:SEED",
        help="uh4 with --seed-replicates only: finish replicate IDX with trial seed SEED after "
        "an interrupted launch. Specialists already saved in that replicate's checkpoint "
        "directory are used as they are, the others are trained; the embeddings, the combiner "
        "and the test scoring then run as for every replicate. The run is tagged "
        "replicate_resumed and logs no cost metrics.",
    )
    g.add_argument(
        "--allow-unlinked-checkpoint",
        action="store_true",
        help=(
            "sh4/uh4 only: evaluate best_mean.pt even when its verification manifest "
            "(best_mean.manifest.json, written by sh3/uh3's promote_checkpoint_pool) is "
            "missing or its recorded sha256 no longer matches the .pt -- i.e. the checkpoint "
            "isn't verifiably traceable to the run that produced it. Off by default, so a "
            "stale or hand-copied checkpoint is never evaluated silently."
        ),
    )
    # ── training runtime ─────────────────────────────────────────────────────
    rt = p.add_argument_group("runtime")
    rt.add_argument(
        "--precision",
        default="auto",
        choices=PRECISIONS + ("auto",),
        help="Autocast precision for train/eval forward passes. bf16 needs an Ampere+ GPU "
        "(A100/L4); falls back to fp32 with a warning elsewhere. 'auto' picks real-hw bf16 / "
        "Turing fp16 / fp32 for you based on the device. Weights/checkpoints stay fp32 either way.",
    )
    rt.add_argument(
        "--tf32",
        action="store_true",
        help="Enable TF32 matmuls/cudnn (near-free speedup on Ampere+; no-op on CPU).",
    )
    rt.add_argument(
        "--grad-ckpt",
        "--grad_ckpt",
        dest="grad_ckpt",
        default="auto",
        choices=AUTO_DETECT_OPTIONS,
        help="Gradient checkpointing: 'auto' (default) = off on big-VRAM GPUs "
        "where it only costs time, else the trial's own hp value.",
    )
    rt.add_argument(
        "--oom-rollback",
        "--oom_rollback",
        dest="oom_rollback",
        default=None,
        choices=OOM_ROLLBACK,
        help="OOM recovery mode: 'halve' = halve batch + continue (lightweight, default); "
        "'snapshot' = exact start-of-epoch rollback (multi-GB host-RAM copies per epoch).",
    )
    rt.add_argument(
        "--early-stop-patience",
        "--early_stop_patience",
        dest="early_stop_patience",
        default=None,
        type=int,
        help="Early-stopping patience in epochs (default: 3; 1 for --family byt5). "
        "Lower for a cheap ranking pass over a grid; best-epoch weights are always "
        "restored regardless of when stopping fires.",
    )
    rt.add_argument(
        "--early-stop",
        "--early_stop",
        dest="early_stop",
        default="auto",
        choices=("on", "off", "auto"),
        help="Global early-stopping override (default: auto = each stage's own "
        "default, which is ON for every stage). 'off' restores the fixed epoch-budget "
        "behaviour sh1 used to have unconditionally. Same tri-state as --grad_ckpt.",
    )
    rt.add_argument(
        "--early-stop-min-delta",
        "--early_stop_min_delta",
        dest="early_stop_min_delta",
        default=None,
        type=float,
        help="ABSOLUTE val-loss improvement threshold for early stopping (default: 1e-4; 0.01 for "
        "--family byt5). The effective threshold is max(min_delta, min_delta_rel x best_loss), so "
        "this is what binds at byt5's ~5-7 loss scale, where the relative floor is only "
        "~0.005-0.007. Wired through to EarlyStopper for the first time on 2026-09-04 — before "
        "that it was permanently 1e-4 regardless of any flag.",
    )
    rt.add_argument(
        "--early-stop-min-delta-rel",
        "--early_stop_min_delta_rel",
        dest="early_stop_min_delta_rel",
        default=None,
        type=float,
        help="Relative val-loss improvement threshold for early stopping (default: 1e-3 = 0.1%% of "
        "best loss). Raise for a cheap ranking pass so plateaus stop sooner.",
    )
    rt.add_argument(
        "--early-stop-min-epochs",
        "--early_stop_min_epochs",
        dest="early_stop_min_epochs",
        default=None,
        type=int,
        help="Epochs that must run before early stopping can trigger at all "
        "(default: 1 = no floor). Guards against mistaking a slow-start-then-"
        "breakout curve (common at higher freeze_layers) for a plateau — "
        "raise this before tightening --early_stop_patience for a cheap pass.",
    )
    rt.add_argument(
        "--lr-sched",
        "--lr_sched",
        dest="lr_sched",
        default="auto",
        choices=AUTO_DETECT_OPTIONS,
        help="LR-scheduler override (default: auto = each stage's own default, which is ON only "
        "for sh3/uh1 — every other stage keeps a constant per-trial LR). Same tri-state as "
        "--early-stop. Warmup + cosine decay from a peak down to peak/10, plus a "
        "ReduceLROnPlateau-style safety shrink on val_loss stalls; see "
        "WarmupCosinePlateauScheduler (src/model/training_loop.py).",
    )
    rt.add_argument(
        "--lr-sched-peak",
        "--lr_sched_peak",
        dest="lr_sched_peak",
        default=None,
        type=float,
        help="Global override for the schedule's peak LR, beating the baked-in per-family evidence "
        "constants (src/model/train_runtime.py's _LR_SCHED_PEAK_EVIDENCE: mbert=4e-5, xlmr=5e-5, "
        "byt5=1e-5). Beaten by --lr_sched_peak_for. Not this trial's own sampled learning_rate — "
        "the schedule's peak is a fixed value for this first iteration, independent of what HPO "
        "drew for the trial.",
    )
    rt.add_argument(
        "--lr-sched-peak-for",
        "--lr_sched_peak_for",
        dest="lr_sched_peak_for",
        nargs="*",
        default=[],
        metavar="family:head=VALUE",
        help="Per-head peak-LR overrides for uh1 (one launch always trains a single family, so a "
        "family-only override is just --lr_sched_peak — there is no separate family-level tier "
        "here). Beats --lr_sched_peak, which beats the evidence constants. Meaningless for sh3 (no "
        "head axis). Example: --lr_sched_peak_for xlmr:flattened=7e-5",
    )
    rt.add_argument(
        "--lr-sched-floor-ratio",
        "--lr_sched_floor_ratio",
        dest="lr_sched_floor_ratio",
        default=None,
        type=float,
        help="Schedule floor = resolved peak x this ratio (default: this stage's own family "
        "default, LR_SCHED_FLOOR_RATIO_EVIDENCE in src/config/model.py -- 0.1 (decay to peak/10) "
        "unless a family has recalibrated evidence, e.g. byt5=0.05).",
    )
    rt.add_argument(
        "--lr-sched-warmup-ratio",
        "--lr_sched_warmup_ratio",
        dest="lr_sched_warmup_ratio",
        default=0.1,
        type=float,
        help="Warmup length = total planned steps x this ratio (default: 0.1). 0 disables warmup.",
    )
    rt.add_argument(
        "--lr-sched-plateau-patience",
        "--lr_sched_plateau_patience",
        dest="lr_sched_plateau_patience",
        default=None,
        type=int,
        help="Epochs of val_loss stall before the plateau-safety shrink fires (default: max(1, "
        "early_stop_patience - 1), so it fires before early stopping gives up — except for byt5, "
        "whose patience=1 default means the two fire the same epoch).",
    )
    rt.add_argument(
        "--lr-sched-plateau-factor",
        "--lr_sched_plateau_factor",
        dest="lr_sched_plateau_factor",
        default=0.5,
        type=float,
        help="Multiplicative LR shrink applied on a plateau (default: 0.5). "
        "Never auto-restored, same as torch's ReduceLROnPlateau — compounds "
        "with the ongoing cosine decay if it fires more than once.",
    )
    rt.add_argument(
        "--lr-sched-plateau-min-lr-ratio",
        "--lr_sched_plateau_min_lr_ratio",
        dest="lr_sched_plateau_min_lr_ratio",
        default=0.1,
        type=float,
        help="Plateau floor = resolved schedule floor x this ratio (default: "
        "0.1, i.e. peak/100) — allowed to go below the schedule's own planned "
        "floor, since a plateau is direct evidence this trial is too hot.",
    )
    rt.add_argument(
        "--data-seed",
        "--data_seed",
        dest="data_seed",
        default=None,
        type=int,
        help="Seed for the stratified subsample and the validation subset, shared by every "
        "trial (and every uh1 head) of this launch; each trial's own seed still drives "
        "weight init and data order. Default: none = the legacy behaviour, where each "
        "trial's seed drew its own subsample and validation subset. Use one value for all "
        "specialists of a corpus so uh2/uh3 can validate on rows no specialist saw.",
    )
    rt.add_argument(
        "--val-frac",
        "--val_frac",
        dest="val_frac",
        default=DEFAULT_VAL_FRAC,
        type=float,
        help=f"Share of each trial's subsample held out for validation (default: "
        f"{DEFAULT_VAL_FRAC}, the legacy split). 0.2 for uh1 specialists leaves twice as "
        "many rows unseen by every specialist for the uh2/uh3 combiner.",
    )
    rt.add_argument(
        "--temp-limit",
        "--temp_limit",
        dest="temp_limit",
        default=None,
        type=int,
        help=f"Pause between trials when GPU core temp reaches this (°C). "
        f"0 disables. Auto-disabled on Colab and non-CUDA devices. Default: "
        f"{GPU_TEMP_LIMIT_DEFAULT} (or $GPU_TEMP_LIMIT_DEFAULT if set).",
    )
    rt.add_argument(
        "--temp-resume",
        "--temp_resume",
        dest="temp_resume",
        default=None,
        type=int,
        help=f"Resume trials once GPU temp falls to this (°C). Default: "
        f"{GPU_TEMP_RESUME_DEFAULT} (or $GPU_TEMP_RESUME_DEFAULT if set).",
    )
    # ── s1/s2/s3 search-space controls ──────────────────────────────────────────
    s = p.add_argument_group("hpo_sweep")
    # pylint: disable=duplicate-code
    # --fixed-params/--drop-params/--clip-ranges below mirror tfidf_hpo.py's
    # dest/nargs/default/metavar shape, but the two CLIs' argument groups and
    # help text are intentionally independent - see tfidf_hpo.py's identical note.
    s.add_argument(
        "--sweep-params",
        "--sweep_params",
        dest="sweep_params",
        nargs="*",
        default=[],
        metavar="KEY",
        help="Re-sweep prior structural params instead of fixing from prior best. "
        "Example: --sweep_params pooling input",
    )
    s.add_argument(
        "--fixed-params",
        "--fixed_params",
        dest="fixed_params",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="[all stages] Pin params to constants (overrides prior-stage best). "
        "sh1 honours it too — it has no prior stage, so there it just removes an "
        "axis from sh1's own space (e.g. pin pooling/input to sweep only "
        "layer_aggregation x n_layers). Example: --fixed_params input=full pooling=mean",
    )
    s.add_argument(
        "--drop-params",
        "--drop_params",
        dest="drop_params",
        nargs="*",
        default=[],
        metavar="KEY",
        help="[s2/s3] Exclude from sweep; prior-stage best value is used. "
        "Example: --drop_params dropout",
    )
    s.add_argument(
        "--clip-ranges",
        "--clip_ranges",
        dest="clip_ranges",
        nargs="*",
        default=[],
        metavar="KEY=LO,HI",
        help="[s2/s3] Narrow search range for continuous params. "
        "Example: --clip_ranges learning_rate=1e-5,1e-4",
    )
    # ── independent-line specialist training ──────────────────────────────────
    ind = p.add_argument_group("independent_line")
    ind.add_argument(
        "--specialists",
        type=str,
        nargs="+",
        default=None,
        metavar="SPECIALIST",
        help="[uh1/uh2/uh3] Train only specified specialists "
        "(e.g., --specialists type priority). Default: all specialists for corpus.",
    )
    ind.add_argument(
        "--keep-specialists",
        dest="keep_specialists",
        action="store_true",
        help="[uh2/uh3] Use each head's specialist_<head>.pt exactly as it is on disk instead of "
        "re-promoting uh1's pool first. Every head needs that file with a verified manifest; "
        "the source run of each is logged as specialist_<head>__source_run_id on the parent run.",
    )
    args = p.parse_args()
    if args.resume_replicate is not None and (
        args.stage != "uh4" or not 0 <= args.resume_replicate[0] < args.seed_replicates
    ):
        p.error("--resume-replicate needs --stage uh4 and an IDX below --seed-replicates")
    if args.combiner_heads is not None and (
        args.stage != "uh4" or args.seed_replicates < 1 or args.resume_replicate is not None
    ):
        p.error("--combiner-heads needs --stage uh4 with --seed-replicates, without --resume-replicate")
    if args.combiner_heads is not None and args.experiment in EXPERIMENT_BY_FAMILY.values():
        p.error("--combiner-heads must not log to a family experiment")
    if args.teacher_forcing:
        problem = _teacher_forcing_problem(args)
        if problem is not None:
            p.error(f"--teacher-forcing: {problem}")
    return args


# The conditioning a --teacher-forcing launch must train with: sh3 draws fusion_mode, whose
# unfold never yields "hard", so the pair is pinned explicitly (a pin wins over the unfold).
_TEACHER_FORCING_PINS: dict[str, str] = {"cascade_mode": "hard", "fusion_point": "pre"}


def _teacher_forcing_problem(args: argparse.Namespace) -> Optional[str]:
    """Why a --teacher-forcing launch is refused, or None when it may run: it needs sh3, a
    hierarchical corpus, the hard-cascade pins in --fixed_params, and an experiment of its own
    (never a family experiment, which every thesis reader scopes by)."""
    if args.stage != "sh3":
        return f"needs --stage sh3, got {args.stage}"
    if not CORPUS_SPECS[args.corpus].cascade:
        return f"corpus {args.corpus} has no hierarchical levels to condition"
    if args.experiment in EXPERIMENT_BY_FAMILY.values():
        return "must not log to a family experiment"
    fixed = _parse_cli_dict_params(args.fixed_params)
    wrong = {k: fixed.get(k) for k, v in _TEACHER_FORCING_PINS.items() if fixed.get(k) != v}
    if wrong:
        pins = " ".join(f"{k}={v}" for k, v in _TEACHER_FORCING_PINS.items())
        return f"needs --fixed_params {pins} (got {wrong})"
    return None


# A phase-four seed-replicate launch trains like the stage that produced what it evaluates.
_REPLICATE_TRAINING_STAGE = {"sh4": "sh3", "uh4": "uh1"}
# --sample_n default for a replicate: larger than any training split, i.e. all of it
# (_stratified_sample returns every valid row when sample_n >= their count).
_REPLICATE_SAMPLE_N = 10**9


def _defaults_stage(args: argparse.Namespace) -> str:
    """The stage whose training defaults apply to this launch: the training stage behind
    sh4/uh4 when --seed-replicates asks them to train, else the launch's own stage."""
    if getattr(args, "seed_replicates", 0) and args.stage in _REPLICATE_TRAINING_STAGE:
        return _REPLICATE_TRAINING_STAGE[args.stage]
    return args.stage


def _default_experiment(args: argparse.Namespace) -> str:
    """The experiment a launch logs to without --experiment: an ablation or variant arm's own
    (--combiner-heads, --teacher-forcing), else the family's."""
    if getattr(args, "combiner_heads", None):
        return COMBINER_HEADS_EXPERIMENT
    if getattr(args, "teacher_forcing", False):
        return TEACHER_FORCING_EXPERIMENT
    return EXPERIMENT_BY_FAMILY[args.family]


def resolve_general_envelope(args: argparse.Namespace) -> None:
    """Fill every unset launch argument in place: kind and experiment from the family,
    n_trials from the launch's own stage, sample_n and n_epochs from the defaults of the stage
    whose training it runs (a seed-replicate sh4/uh4 launch uses sh3's / uh1's; sample_n is
    then the whole split, and uh4 also gets uh3's combiner_n_epochs). sample_n defaults to
    the sh* sample (times a multiplier for byt5) and to 0 elsewhere; byt5 has its own epoch
    table. Each resolved value is logged as "[resolved] ..."."""
    log.info("Parsing general CLI arguments")
    defaults_stage = _defaults_stage(args)
    if defaults_stage != args.stage:
        log.info(
            "[resolved] %s --seed-replicates: training defaults of %s", args.stage, defaults_stage
        )
        if args.sample_n is None:
            args.sample_n = _REPLICATE_SAMPLE_N
            log.info("[resolved] sample_n=all (whole training split) for the replicates")
        if args.stage == "uh4" and getattr(args, "combiner_n_epochs", None) is None:
            table = _N_EPOCHS_BYT5 if "byt5" in args.family else _N_EPOCHS
            args.combiner_n_epochs = round(table.get("uh3", 1))
            log.info("[resolved] combiner_n_epochs=%d (uh3 default)", args.combiner_n_epochs)

    if args.kind is None:
        args.kind = FAMILY_KIND[args.family]
        log.info("[resolved] kind=%s", args.kind)

    if args.n_trials is None:
        args.n_trials = _N_TRIALS.get(args.stage, 10)
        log.info("[resolved] n_trials=%d", args.n_trials)

    if args.sample_n is None:
        if defaults_stage in STAGES_SHARED:
            args.sample_n = _SAMPLE_N_DEFAULT * (
                _SAMPLE_N_BYT5_MULTIPLIER if "byt5" in args.family else 1
            )
            log.info("[resolved] sample_n=%d", args.sample_n)
        else:
            args.sample_n = 0
            log.info("[resolved] sample_n=%d", args.sample_n)

    if args.n_epochs is None:
        # _N_EPOCHS_BYT5 is a full REPLACEMENT table (byt5's own epoch
        # ceilings), not a multiplier on top of _N_EPOCHS.
        args.n_epochs = round(
            _N_EPOCHS_BYT5.get(defaults_stage, 2)
            if "byt5" in args.family
            else _N_EPOCHS.get(defaults_stage, 1)
        )
        log.info("[resolved] n_epochs=%d", args.n_epochs)

    if args.experiment is None:
        args.experiment = _default_experiment(args)
        log.info("[resolved] experiment=%s", args.experiment)

    if args.seed is None:
        log.info("[resolved] seed is randomly drawn per trial")


def _build_runtime(args: argparse.Namespace) -> Tuple[TrainRuntime, GpuThermalGuard]:
    """Construct this launch's TrainRuntime + GpuThermalGuard: ONCE, from
    already-fully-resolved args (resolve_training_envelope has already turned
    every tri-state/"auto" knob into a plain value by the time this runs).
    Both objects are threaded explicitly into the dispatched HPOStage's kwargs
    (see main())."""
    lr_sched_peak = (
        args.lr_sched_peak
        if args.lr_sched_peak is not None
        else LR_SCHED_PEAK_EVIDENCE[args.family]
    )
    # Seed from the per-head evidence table first (src/config/model.py's
    # LR_SCHED_PEAK_EVIDENCE_BY_HEAD, calibrated from the logged trials),
    # filtered to this launch's family since the table spans all three; an explicit
    # --lr_sched_peak_for below overrides it entry-by-entry, same "CLI beats evidence"
    # precedence as lr_sched_peak itself.
    lr_sched_peak_by_head: dict[tuple[str, str], float] = {
        key: value for key, value in LR_SCHED_PEAK_EVIDENCE_BY_HEAD.items() if key[0] == args.family
    }
    # --lr_sched_peak_for tokens are KEY=VALUE, same shape as --fixed_params/--clip_ranges.
    # KEY is always "family:head" (see the CLI help text); split it here into
    # the (family, head) tuple TrainRuntime.lr_sched_peak_by_head stores.
    for key, value in _parse_cli_dict_params(args.lr_sched_peak_for).items():
        assert ":" in key, f"malformed --lr_sched_peak_for token (want family:head=VALUE): {key!r}"
        family, head = key.split(":", 1)
        lr_sched_peak_by_head[(family, head)] = float(value)
    runtime = TrainRuntime(
        precision=args.precision,
        tf32=args.tf32,
        grad_ckpt=args.grad_ckpt,
        oom_rollback=args.oom_rollback,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        early_stop_min_delta_rel=args.early_stop_min_delta_rel,
        early_stop_min_epochs=args.early_stop_min_epochs,
        early_stop=args.early_stop,
        lr_sched=args.lr_sched,
        lr_sched_peak_by_head=lr_sched_peak_by_head,
        lr_sched_peak=lr_sched_peak,
        lr_sched_floor_ratio=args.lr_sched_floor_ratio,
        lr_sched_warmup_ratio=args.lr_sched_warmup_ratio,
        lr_sched_plateau_patience=args.lr_sched_plateau_patience,
        lr_sched_plateau_factor=args.lr_sched_plateau_factor,
        lr_sched_plateau_min_lr_ratio=args.lr_sched_plateau_min_lr_ratio,
        data_seed=args.data_seed,
        val_frac=args.val_frac,
        teacher_forcing=bool(getattr(args, "teacher_forcing", False)),
    )
    gpu_guard = GpuThermalGuard(
        device=args.device, temp_limit=args.temp_limit, temp_resume=args.temp_resume
    )
    log.info(
        "[runtime] precision=%s  tf32=%s  grad_ckpt=%s  oom_rollback=%s  "
        "early_stop=%s  lr_sched=%s  thermal_guard=%s  data_seed=%s  val_frac=%s  "
        "teacher_forcing=%s",
        runtime.precision,
        runtime.tf32,
        runtime.grad_ckpt,
        runtime.oom_rollback,
        runtime.early_stop,
        runtime.lr_sched,
        "on" if gpu_guard.enabled else "off",
        "per-trial" if runtime.data_seed is None else runtime.data_seed,
        runtime.val_frac,
        runtime.teacher_forcing,
    )
    return runtime, gpu_guard


def _resolve_uh1_per_head_config(
    args: argparse.Namespace, runtime: TrainRuntime
) -> dict[str, InheritedStageConfig]:
    """uh1's per-head counterpart to resolve_sweep_config, resolved once at CLI-resolution
    time. Each head gets its OWN Reporter resolution (never a pooled one):
    resolve_stage_config's per-head TARGET metric (f1__{head}__all__m vs. the global mean)
    can genuinely propose a different learning_rate band per head even though sh2's own
    trial set/LR draws are identical across heads. `args.specialists` is already the
    validated/filtered/defaulted head tuple (see _resolve_specialists); UH1Stage.run()
    reads the result off self.launch.per_head_inherited."""
    head_families = resolve_head_families(args.corpus, args.family)
    per_head: dict[str, InheritedStageConfig] = {}
    for h in args.specialists:
        head_family = head_families[h]
        peak, _ = runtime.resolve_lr_sched_peak_for_head(head_family, h)
        per_head[h] = resolve_sweep_config(
            args.corpus,
            head_family,
            "uh1",
            FAMILY_KIND[head_family],
            fixed_params_raw=args.fixed_params,
            lr_sched=runtime.lr_sched,
            lr_sched_peak=peak if peak is not None else 1e-6,
            head=h,
        )
    return per_head


def main() -> None:
    """CLI entry point: parse args, validate the requested device, resolve
    every runtime/training knob ONCE, resolve prior-stage inheritance via
    resolve_sweep_config (a no-op for sh1/sh4/uh2/uh4, which have no prior
    stage), and dispatch to the requested HPOStage."""
    args = _parse()

    # Check device connectivity first as non availability raises System Exit
    device = torch.device(args.device)
    check_device(device)

    resolve_general_envelope(args)

    # Before _build_runtime: it consumes the early-stop/lr-sched/precision/grad-ckpt
    # values this resolves, and before the stage runs, which consumes sample_n/n_epochs.
    resolve_training_envelope(args)
    runtime, gpu_guard = _build_runtime(args)

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update({"now": True}))

    experiment_id = setup_mlflow(args.experiment)

    # uh1's inheritance is resolved PER HEAD (see _resolve_uh1_per_head_config):
    # a pooled call here would be a Reporter/Postgres round trip nothing reads.
    per_head_inherited = None
    if args.stage == "uh1":
        per_head_inherited = _resolve_uh1_per_head_config(args, runtime)
        inherited = skipped_stage_config(settled=True)
    else:
        inherited = resolve_sweep_config(
            args.corpus,
            args.family,
            args.stage,
            args.kind,
            fixed_params_raw=args.fixed_params,
            lr_sched=runtime.lr_sched,
            lr_sched_peak=runtime.lr_sched_peak,
        )

    HPOStage.get(FAMILY_TRANSFORMER, args.stage)(
        family=args.family,
        corpus=args.corpus,
        device=device,
        experiment_id=experiment_id,
        stop=stop,
        args=args,
        runtime=runtime,
        gpu_guard=gpu_guard,
        base_config=inherited.base_config,
        range_overrides=inherited.range_overrides,
        inherited_config=inherited,
        per_head_inherited=per_head_inherited,
    ).run()


if __name__ == "__main__":
    main()
