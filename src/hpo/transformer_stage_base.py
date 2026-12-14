"""
Core of the transformer-family HPO stages: the launch bundle (StageLaunch) and
TransformerStageCore, the HPOStage base that src/hpo/hpo_stage_transformer.py's
TransformerHPOStage and its concrete sh*/uh* stages build on.

Every training stage (sh1/sh2/sh3/uh1/uh2/uh3) runs its trials through ONE path:
TransformerStageCore._run_stage_trials (the per-trial loop: sample, build a
TrialRequest, attempt, log, track best) calling TransformerStageCore._attempt
(the CUDA-fatal-classification wrapper around whichever worker function
_STAGE_WORKER_FN[stage] picks: run_trial for sh1-3, run_specialist_trial for uh1,
run_ensemble_trial for uh2/uh3). A fatal CUDA context aborts every stage at once.
sh4/uh4 (evaluation, no sampling) use TransformerStageCore._attempt_eval_and_promote,
which applies the same CUDA-fatal wrapper to its one evaluate-and-promote attempt.
"""

import argparse
import functools
import time
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import mlflow
import mlflow.pytorch
import numpy as np
import torch

from src.config import model as mc
from src.evaluation import scoring as eval_
from src.evaluation import model_predictions, model_runs, model_test_scoring, scoring_pr_curves
from src.evaluation.model_test_scoring import _baseline_metric_names, _eval_metric_names
from src.hpo import hpo_config_selection, hpo_search_space
from src.model import (
    train_runtime,
    transformer_worker,
)
from src.model.training_loop import HEAD_GLOBAL
from src.schema import checkpoint_layout, training
from src.schema.hp_registry import SEED_BOUND
from src.schema.hpo_stage import PARENT_RUN_SAMPLE_ABS_PARAM, HPOStage
from src.schema.mlflow_naming import (
    BEST_FOR_CORPUS_TAG,
    LANG_ALL,
    SOURCE_RUN_ID_TAG,
    TEACHER_FORCING_TAGS,
    TEACHER_FORCING_VARIANT,
    MetricKey,
)
from src.schema.mlflow_naming import metric_key as _mkey
from src.schema.trial_request import TrialContext, TrialHyperparams, TrialRequest
from src.tracking import mlflow_logging, model_footprint
from src.tracking.hp_log_format import format_hp
from utils import logging_setup, paths

# The worker function each training stage's trial attempt calls (see _attempt); every
# other step of the attempt is the same for all six. uh2/uh3 share run_ensemble_trial
# (cached embeddings, no encoder).
_STAGE_WORKER_FN: Dict[str, Callable[..., "transformer_worker.TrialOutcome"]] = {
    "sh1": transformer_worker.run_trial,
    "sh2": transformer_worker.run_trial,
    "sh3": transformer_worker.run_trial,
    "uh1": transformer_worker.run_specialist_trial,
    "uh2": transformer_worker.run_ensemble_trial,
    "uh3": transformer_worker.run_ensemble_trial,
}


# CUDA errors where the allocator/context is permanently corrupted.
_FATAL_CUDA_PATTERNS = (
    "device not ready",
    "handles_.at(i)",
    "context has been invalidated",
    # cudaErrorUnknown: on WSL2 this fires when host-RAM pressure starves the
    # GPU-PV ioctl path (see docs) - by the time it surfaces, the CUDA context
    # is already dead, so an "unknown error" trial's own cleanup (del model's
    # CachingHostAllocator free()) can throw a C++-level abort that no Python
    # try/except can catch. Must be classified fatal on first occurrence so
    # the stage aborts before a second trial ever touches the poisoned context.
    "unknown error",
)


def _is_fatal_cuda(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(p in msg for p in _FATAL_CUDA_PATTERNS)


def _logged_eval_runs(
    client: Any,
    experiment_id: str,
    corpus: str,
    stage: str,
    *,
    replicates: bool,
    tags: Dict[str, str],
) -> list:
    """FINISHED, active sh4/uh4 runs already logged for this corpus and stage with `tags`: what a
    relaunch after an interruption (a killed queue step) must not score or train again."""
    return model_runs.eval_runs(
        client, experiment_id, corpus=corpus, stage=stage, replicates=replicates, tags=tags
    )


def _reset_peak_vram(device: "torch.device") -> None:
    """Start a fresh peak-VRAM window for a phase-four eval or replicate (no-op off CUDA)."""
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_metrics(device: "torch.device") -> Dict[str, float]:
    """peak_vram_mb/peak_vram_reserved_mb since the last _reset_peak_vram, under the same
    names transformer_worker logs on training trials; empty off CUDA."""
    if torch.device(device).type != "cuda":
        return {}
    return {
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def _cuda_fatal_recover(
    exc: Exception,
    device: "torch.device",
    stage: str,
    family: str,
    corpus: Optional[str],
    idx: int,
) -> bool:
    """Classify a trial exception as fatal-CUDA-context vs. recoverable, and
    clean up the CUDA context in the recoverable case. Returns True (fatal) if
    the caller must abort its trial loop immediately. Shared by _attempt (every
    training stage) and _attempt_eval_and_promote (sh4/uh4); failure logging
    stays in each caller."""
    log = logging_setup.model_logger
    if device.type != "cuda":
        return False
    if _is_fatal_cuda(exc):
        log.error(
            "[%s/%s/%s] Fatal CUDA error on trial %03d — "
            "context is unrecoverable, aborting stage.\n"
            "  Error: %s",
            stage,
            family,
            corpus,
            idx,
            exc,
        )
        return True
    try:
        torch.cuda.synchronize()
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return False


@dataclass(frozen=True)
class StageLaunch:
    """This launch's full CLI-invocation shape: transformer_hpo.py's main() builds exactly one
    of these per launch (as **kwargs, via HPOStage's shared __init__), and every sh*/uh* stage
    reads it as `self.launch` instead of unpacking `self.kwargs` by hand.

    stop/args/runtime are Optional only because SH4Stage/UH4Stage's eval-and-promote path (and
    its own unit tests, which construct a stage directly with just family/corpus/device/
    experiment_id) never touch them: every real launch (transformer_hpo.py's main()) always
    supplies all of these. No `client` field: HPOStage._mlflow_client() constructs one on
    demand. No n_trials/n_epochs/sample_n/specialists/seed fields either: `args`
    (transformer_hpo.py's parsed, fully-resolved CLI Namespace) carries those, and a second
    copy here could drift from it."""

    family: str
    corpus: str
    device: "torch.device"
    experiment_id: str
    stop: Optional[Dict] = None
    args: Optional[argparse.Namespace] = None
    runtime: Optional["training.TrainRuntime"] = None
    gpu_guard: Optional["train_runtime.GpuThermalGuard"] = None
    base_config: Dict[str, Any] = field(default_factory=dict)
    range_overrides: Optional[Dict[str, Any]] = None
    inherited_config: Optional["hpo_config_selection.InheritedStageConfig"] = None
    # uh1 only - one InheritedStageConfig PER HEAD, resolved once at CLI-resolution
    # time by transformer_hpo.py's _resolve_uh1_per_head_config (never a pooled one,
    # see that function's docstring).
    per_head_inherited: Optional[Dict[str, "hpo_config_selection.InheritedStageConfig"]] = None


class TransformerStageCore(HPOStage):
    """Shared step methods for the transformer stages (sh1-sh4, uh1-uh4): the
    sh4/uh4 evaluate-and-promote attempt, trial-line/summary logging, the
    prior-stage setup and parent run, and the per-trial execution wrapper
    (CUDA-fatal detection + failure logging) with the trial loop around it."""

    def __init__(self, **kwargs: Any) -> None:
        # HPOStage.__init__ stays a generic **kwargs sink (shared with
        # TfidfHPOStage's differently-shaped kwargs); this parses the
        # transformer launch shape into self.launch once.
        super().__init__(**kwargs)
        self.launch = StageLaunch(**kwargs)

    def _attempt_eval_and_promote(
        self,
        *,
        ensemble: bool,
        arch_tag: str,
        evaluate_fn: Callable[..., Union[Dict, Tuple[Dict, Dict]]],
        model_builder_fn: Callable[[str, str, "torch.device", Path], Any],
        create_run_kwargs_fn: Callable[[str, str], Dict],
    ) -> List[dict]:
        """SH4Stage/UH4Stage's single shared entry point. Resolves checkpoint
        path/family/corpus/device from self.launch, evaluates the promoted
        checkpoint on the test split, reconstructs a servable model, and logs
        one MLflow run (metrics/tag/model/predictions-artifact).

        Applies the same thermal-gate-then-CUDA-fatal-classification wrapper
        _attempt applies to a training trial (_cuda_fatal_recover), but not
        _run_stage_trials' loop/best-tracking: there is exactly one outcome to
        log and no hyperparameters to sample.

        model_builder_fn/create_run_kwargs_fn are small factories, not
        pre-built closures/dicts: this method is the one place family/corpus/
        device/checkpoint_path are resolved, so subclasses build their piece
        from those instead of each re-deriving its own copy. TF4Stage
        (src/hpo/hpo_stage_tfidf.py) stays a separate implementation: its
        per-head loop, nested promote runs, and richer per-language/PR-curve
        metrics don't fit this shape without threading a per-item/nested-run
        parameter through everything, which would just trade this duplication
        for a leakier abstraction."""
        launch = self.launch
        family, corpus, device = launch.family, launch.corpus, launch.device
        experiment_id = launch.experiment_id
        stage = self.stage
        gpu_guard = launch.gpu_guard

        checkpoint_path = (
            checkpoint_layout.combiner_checkpoint(
                paths.CHECKPOINTS_DIR, corpus, mc.ensemble_family_key(corpus, family)
            )
            if ensemble
            else checkpoint_layout.shared_checkpoint(paths.CHECKPOINTS_DIR, corpus, family)
        )
        if not checkpoint_path.exists():
            self.log.warning("[%s] no checkpoint at %s", stage, checkpoint_path)
            return []

        allow_unlinked = bool(
            launch.args is not None and getattr(launch.args, "allow_unlinked_checkpoint", False)
        )
        manifest = checkpoint_layout.read_checkpoint_manifest(checkpoint_path)
        source_run_id = manifest["run_id"] if manifest is not None else None
        if manifest is None and not allow_unlinked:
            self.log.warning(
                "[%s] %s has no valid verification manifest (best_mean.manifest.json is missing, "
                "or its recorded sha256 no longer matches the .pt on disk) — refusing to evaluate "
                "a checkpoint that isn't verifiably traceable to the sh3/uh3 run that produced it. "
                "Pass --allow-unlinked-checkpoint to override.",
                stage,
                checkpoint_path,
            )
            return []
        # Phase four scores test once per recipe: a relaunch (e.g. a queue step restarted after a
        # crash, to finish its seed replicates) must not score and promote the same checkpoint twice.
        if source_run_id is not None and _logged_eval_runs(
            self._mlflow_client(),
            experiment_id,
            corpus,
            stage,
            replicates=False,
            tags={SOURCE_RUN_ID_TAG: source_run_id},
        ):
            self.log.info(
                "[%s] %s/%s: the checkpoint of run %s is already scored on test, skipping",
                stage,
                family,
                corpus,
                source_run_id,
            )
            return []

        if gpu_guard is not None:
            gpu_guard.wait_if_hot()
        _reset_peak_vram(device)
        t0 = time.perf_counter()
        try:
            result = evaluate_fn(family, corpus, checkpoint_path, device, return_predictions=True)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.log.error(
                "[%s/%s/%s] eval-and-promote FAILED [%s]: %s",
                stage,
                family,
                corpus,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            _cuda_fatal_recover(exc, device, stage, family, corpus, 0)
            return []
        assert isinstance(
            result, tuple
        ), "return_predictions=True must yield (metrics, predictions)"
        metrics, predictions = result
        # Wall time and peak VRAM of scoring the test split: the phase-four inference
        # cost for SQ4, read off the same run that carries the test scores.
        cost_metrics = {"elapsed_seconds": time.perf_counter() - t0, **_peak_vram_metrics(device)}
        # The same model on phase 4's fixed validation slice of train - what
        # soft-voting weights are tuned on (src/evaluation/model_voting.py), so test is
        # never used for weights. Best-effort: a failure here must not block
        # promoting the test-scored model.
        val_predictions: Optional[Dict] = None
        try:
            _, val_predictions = evaluate_fn(
                family,
                corpus,
                checkpoint_path,
                device,
                return_predictions=True,
                rows=eval_.validation_row_ids(corpus),
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.log.warning("[%s] validation-slice predictions failed: %s", stage, exc)
        scored_metrics = model_test_scoring.scored_metrics(metrics)
        model = model_builder_fn(family, corpus, device, checkpoint_path)
        # sh's conditioning setting, folded to one fusion_mode level exactly as
        # hp_registry.fold_fusion_mode_expr does, so the SQ3 table can group eval
        # runs by it (uh's assembled ensemble carries no single cfg - omitted).
        model_cfg = getattr(model, "cfg", None)
        fusion_mode = (
            ("post" if model_cfg.fusion_point == "post" else model_cfg.cascade_mode)
            if model_cfg is not None and hasattr(model_cfg, "cascade_mode")
            else None
        )
        footprint_metrics: Dict[str, float] = {}
        try:
            footprint_metrics["param_count"] = float(model_footprint.torch_param_count(model))
            footprint_metrics["artefact_bytes"] = float(
                model_footprint.artefact_bytes(checkpoint_path)
            )
        except OSError as exc:
            # Footprint is a reporting metric, not a correctness one -- it must
            # never abort a promotion (checkpoint_path.exists() was already
            # checked above, but guard the same as TF4Stage's own footprint call
            # in case of a race with a concurrent checkpoint rewrite).
            self.log.warning("[%s] could not compute footprint: %s", stage, exc)

        client = self._mlflow_client()
        run_id = mlflow_logging.create_corpus_run(
            client, experiment_id, corpus, stage=stage, **create_run_kwargs_fn(family, corpus)
        )
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(
                {
                    **_eval_metric_names(scored_metrics),
                    **_baseline_metric_names(predictions),
                    **eval_.consistency_test_metric(corpus, predictions),
                    **footprint_metrics,
                    **cost_metrics,
                }
            )
            mlflow.set_tag(BEST_FOR_CORPUS_TAG, corpus)
            mlflow.set_tag("device_name", mlflow_logging.device_name(device=device))
            if fusion_mode is not None:
                mlflow.set_tag("fusion_mode", fusion_mode)
            if source_run_id is not None:
                mlflow.set_tag(SOURCE_RUN_ID_TAG, source_run_id)
            # serialization_format="pickle": mlflow's newer default ("pt2",
            # torch.export graph tracing) requires a clean tensor/tuple
            # input_example and doesn't support this model's Dict[str, Tensor]
            # forward() output or its cascade_mode branching. Plain pickling
            # needs neither and round-trips the
            # exact ByT5Classifier/SubwordEncoder object mlflow.pytorch.load_model
            # (docker/model_service/app.py) expects.
            # name=, not artifact_path=: mlflow 3 deprecates artifact_path for log_model. Same
            # layout either way (checked on 3.16): runs:/<run_id>/final_model still loads and
            # list_artifacts(run_id, "final_model") still lists it, as the model service expects.
            mlflow.pytorch.log_model(model, name="final_model", serialization_format="pickle")
            model_predictions.log_predictions_artifact(
                predictions, corpus=corpus, arch=arch_tag, family=family
            )
            # PR-AUC + PR-curve figure from the same arrays; a plotting failure must not
            # block promoting the model (tf4 treats its PR curve the same way).
            try:
                scoring_pr_curves.log_run_pr_curves(predictions, corpus, family, arch_tag)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                self.log.warning("[%s] PR curves failed: %s", stage, exc)
            if val_predictions is not None:
                model_predictions.log_predictions_artifact(
                    val_predictions, corpus=corpus, arch=arch_tag, family=family, split="val"
                )
        self.log.info(
            "[%s] %s/%s test: %s",
            stage,
            family,
            corpus,
            {k: round(v, 4) for k, v in scored_metrics.items()},
        )
        return [
            {
                "arch": arch_tag,
                "family": family,
                "corpus": corpus,
                "run_id": run_id,
                **scored_metrics,
            }
        ]

    @staticmethod
    def _log_trial_line(
        idx: int,
        corpus: str,
        hp: Dict,
        f1: float,
        head_scores: str,
        elapsed: float,
        marker: str,
        swept: Sequence[str] = (),
    ) -> None:
        """Emit the per-trial result: one line of accuracy, one of the params
        that vary on this run.

        The params half renders `swept`: the same measured key list behind the
        "Swept this stage" header, so the two cannot disagree. Inherited
        constants are not repeated here; they are logged once per stage.
        """
        log = logging_setup.model_logger

        # One log record, \n-separated for readability - two log.info() calls
        # would otherwise let another thread's line land between them.
        fmt = "[%03d]  corpus=%s  f1_mean=%.4f  %s  %.1fs%s"
        fmt_args: Tuple[Any, ...] = (idx, corpus, f1, head_scores, elapsed, marker)
        # Empty only if the stage never probed (or genuinely sweeps nothing,
        # a fully-pinned run), in which case there is no second line to add.
        params = format_hp(hp, swept)
        if params:
            fmt += "\n[%03d]  %s"
            fmt_args += (idx, params)
        log.info(fmt, *fmt_args)

    @staticmethod
    def _log_best_summary(
        best_f1: Dict[str, float],
        best_hp: Dict[str, Dict],
        stage: str,
        family: str,
        swept: Sequence[str] = (),
    ) -> None:
        """The winning point of the sweep, per corpus.

        Renders the same measured `swept` keys as the per-trial line; inherited
        constants belong to the stage header, not to a line about which trial won.
        """
        log = logging_setup.model_logger

        for corp, f1 in sorted(best_f1.items()):
            # NB: best_hp carries the winner's metrics merged over its hp (see
            # _run_stage_trials) - format_hp reads only the swept keys, so the
            # metrics never leak into this line.
            bhp = best_hp.get(corp, {})
            log.info("Best f1_mean[%s/%s/%s]=%.4f", corp, family, stage, f1)
            params = format_hp(bhp, swept)
            if params:
                log.info("  --> %s", params)

    def _setup_from_prior_stage(
        self,
        stage: str,
        family: str,
        corpus: str,
        client: "mlflow.MlflowClient",
        experiment_id: str,
        sample_n: int,
    ) -> Dict[str, Any]:
        """Shared sh1/sh2/sh3 setup: create the ONE parent run every stage gets
        (sh1's is empty-tags/params/metrics, since transformer_hpo.py's
        resolve_sweep_config short-circuits to a trivial, settled
        InheritedStageConfig when a stage has no prior stage, see
        skipped_stage_config) and (sh3 only) start this launch's checkpoint
        pool. The prior stage's best config is resolved once, upstream, by
        transformer_hpo.py's main(): via
        src.hpo.hpo_config_selection.resolve_sweep_config, not a raw
        single-trial argmax. The result arrives via
        self.launch.base_config/.range_overrides, see _run_shared_stage,
        plus self.launch.inherited_config (the full InheritedStageConfig, kept
        separate from the two above so a caller that only needs
        base_config/range_overrides for sampling isn't forced through the
        dataclass) for the settled/reason/pooling provenance _make_parent_run
        logs onto this stage's parent run. CLI-override resolution lives
        inside hpo_search_space.sample_stage_hp itself; the "fixed by
        design"/"at registry default" breakdown is logged once per
        stage-launch by hpo_param_contract.log_swept_params."""
        inherited = self.launch.inherited_config
        assert inherited is not None, (
            "sh1/sh2/sh3 always resolve inherited_config upstream, in "
            "transformer_hpo.py's main()"
        )
        parent_run_id = self._make_parent_run(
            client,
            experiment_id,
            corpus,
            stage,
            family,
            sample_n,
            extra_tags={**inherited.tags, **self._variant_tags()},
            extra_params=inherited.params,
            extra_metrics=inherited.metrics,
        )

        checkpoint_dir: Optional[Path] = None
        pool: Optional[List["transformer_worker.PoolEntry"]] = None
        if stage == "sh3" and self._variant_tags():
            # A variant arm's pool lives outside {root}/{corpus}/{family}, the promoted
            # models' tree, and is never promoted (see _run_shared_stage).
            checkpoint_dir = checkpoint_layout.variant_family_dir(
                paths.CHECKPOINTS_DIR, TEACHER_FORCING_VARIANT, corpus, family
            )
            pool = []
        elif stage == "sh3":
            checkpoint_dir = paths.CHECKPOINTS_DIR / corpus / family
            # Starts empty every launch, same as uh1's/uh3's pools - cross-launch
            # history isn't lost: src.hpo.checkpoint_pool.promote_checkpoint_pool
            # (called at the end of this stage's own run, mirroring uh3's
            # self-promotion before uh4) globs every "best__*.pt" file already on
            # disk, not just what this session's pool holds, so a resumed launch
            # still compares against every prior trial's retained checkpoint.
            pool = []

        return {
            "parent_run_id": parent_run_id,
            "checkpoint_dir": checkpoint_dir,
            "pool": pool,
        }

    def _variant_tags(self) -> Dict[str, str]:
        """The arch and variant tags of a --teacher-forcing launch (TEACHER_FORCING_TAGS),
        set on its parent run and every child; {} for every other launch."""
        runtime = self.launch.runtime
        return dict(TEACHER_FORCING_TAGS) if runtime is not None and runtime.teacher_forcing else {}

    def _attempt(
        self,
        stage: str,
        request: TrialRequest,
        idx: int,
        stop: Dict,
        pool: Optional[List] = None,
    ) -> Tuple[Optional["transformer_worker.TrialOutcome"], Optional[Exception], bool]:
        """One trial attempt, for any training stage (sh1-3/uh1/uh2/uh3): a
        single try/except/CUDA-fatal-classification wrapper. Every stage aborts
        immediately on a poisoned CUDA context. An OutOfMemoryError that
        escapes the worker (its own halving loop already exhausted
        _MAX_OOM_HALVINGS retries) is fatal too: halving having failed even at
        batch_size=1 is not a trial to log as "just failed" and move on from.

        `trial_fn` is looked up from module-level _STAGE_WORKER_FN[stage]: a
        plain function reference, never a per-call closure.

        Returns (outcome_or_None, exc_or_None, must_abort). KeyboardInterrupt
        sets stop["now"] and signals abort; a fatal CUDA error (or an escaped
        OOM) signals abort WITHOUT touching stop["now"]: a manual stop and an
        unrecoverable GPU context stay distinguishable.
        """
        family = request.context.family
        corpus = request.context.corpus
        device = request.context.device
        trial_fn = _STAGE_WORKER_FN[stage]

        try:
            return trial_fn(request, pool), None, False
        except KeyboardInterrupt:
            stop["now"] = True
            return None, None, True
        except torch.cuda.OutOfMemoryError as exc:
            self.log.error(
                "[%s/%s/%s] trial %03d exhausted OOM recovery at the smallest batch "
                "size — treating as fatal.",
                stage,
                family,
                corpus,
                idx,
            )
            return None, exc, True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # No in-place retry here: a CUDA "unknown error" (or any other
            # _is_fatal_cuda match) means the context is already corrupted,
            # retrying on it just delays an uncatchable C++-level abort during
            # the next del model/loader teardown instead of preventing it.
            self.log.warning(
                "[%s/%s/%s] trial %03d FAILED [%s]: %s",
                stage,
                family,
                corpus,
                idx,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            fatal = _cuda_fatal_recover(exc, device, stage, family, corpus, idx)
            return None, exc, fatal

    @staticmethod
    def _next_trial(
        seed: Optional[int], idx: int, gpu_guard: Optional["train_runtime.GpuThermalGuard"]
    ) -> Tuple[int, "Random"]:
        """Thermal gate + per-trial seed derivation: the "get ready to run trial
        idx" preamble shared by every training stage. Returns (trial_seed,
        trial_rng). `gpu_guard` is threaded explicitly (constructed once in
        transformer_hpo.py, passed down via self.launch): there is no global
        to read it back from."""
        if gpu_guard is not None:
            gpu_guard.wait_if_hot()
        rng = np.random.default_rng(None if seed is None else seed + idx)
        trial_seed = int(rng.integers(0, SEED_BOUND))
        return trial_seed, Random(trial_seed)

    @staticmethod
    def _make_sample_hp(
        args: argparse.Namespace,
        base_config: Dict[str, Any],
        range_overrides: Optional[Dict[str, Any]],
    ) -> Callable[["Random"], Dict[str, Any]]:
        """The `sample_hp` callable `_run_stage_trials`/`log_swept_params` expect: a plain
        partial application of hpo_search_space.sample_stage_hp, built once per stage-launch
        (or once per uh1 head). functools.partial binds args/base_config/range_overrides at
        construction time, so a caller building one inside a `for head in heads:` loop
        (UH1Stage) is safe from Python's late-binding loop-variable capture."""
        return functools.partial(
            hpo_search_space.sample_stage_hp,
            args,
            base_config=base_config,
            range_overrides=range_overrides,
        )

    def _make_parent_run(
        self,
        client: "mlflow.MlflowClient",
        experiment_id: str,
        corpus: str,
        stage: str,
        family: str,
        sample_n: Optional[int],
        extra_tags: Optional[Dict[str, str]] = None,
        extra_params: Optional[Dict[str, str]] = None,
        extra_metrics: Optional[Dict[str, float]] = None,
        model_family: Optional[str] = None,
        ensemble_members: Optional[str] = None,
    ) -> str:
        """Create a stage parent run and log sample_abs once (create_corpus_run +
        start_run + log_params), for every training stage's parent.
        extra_tags/extra_params/extra_metrics (from
        src.hpo.hpo_config_selection.InheritedStageConfig, when this stage
        inherited its base_config from a prior one) log alongside sample_abs in
        the same run, see that module for why settled/reason/pooling are
        split across tags vs params vs a metric rather than dumped into tags.
        `model_family` overrides the model_family TAG away from `family` (uh2/
        uh3's "{family}-ensemble" bookkeeping tag: model_name stays the plain
        `family` either way, see src/evaluation/hpo_report_build.py's _resolve_space
        docstring). `sample_n` is Optional and, when None, logs no sample_abs
        param at all: uh2/uh3 train on cached embeddings, not a raw-text
        sample, so sample_n is meaningless for them (see TrialContext's own
        sample_n=0 placeholder in _run_ensemble_trials)."""
        ml = mlflow_logging
        run_id = ml.create_corpus_run(
            client,
            experiment_id,
            corpus,
            stage=stage,
            model_family=model_family if model_family is not None else family,
            model_name=family,
            ensemble_members=ensemble_members,
        )
        with mlflow.start_run(run_id=run_id):
            params = dict(extra_params or {})
            if sample_n is not None:
                params[PARENT_RUN_SAMPLE_ABS_PARAM] = str(sample_n)
            mlflow.log_params(params)
            if extra_tags:
                mlflow.set_tags(extra_tags)
            if extra_metrics:
                mlflow.log_metrics(extra_metrics)
        return run_id

    def _log_stage_start(
        self,
        family: str,
        corpus: str,
        n_trials: int,
        n_epochs: int,
        sample_n: int,
        device: "torch.device",
        setup_elapsed: float,
    ) -> None:
        """The setup-timing debug line + trial-count info line of sh1/sh2/sh3,
        tagged with self.stage."""
        self.log.debug(
            "[%s/%s/%s] Setup took %.2fs before first GPU touch",
            self.stage,
            family,
            corpus,
            setup_elapsed,
        )
        self.log.info(
            "[%s] family=%s  corpus=%s  trials=%d  sample_n=%d  n_epochs=%d  device=%s",
            self.stage,
            family,
            corpus,
            n_trials,
            sample_n,
            n_epochs,
            device,
        )

    # Each arg is a distinct trial-loop knob shared across every training
    # stage - see the docstring below; locals are the loop's own per-trial
    # bookkeeping.
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
    def _run_stage_trials(
        self,
        stage: str,
        context: TrialContext,
        n_trials: int,
        seed: Optional[int],
        stop: Dict,
        parent_run_id: str,
        sample_hp: Callable[["Random"], Dict],
        log_extra: Dict[str, Any],
        pool: Optional[List] = None,
        gpu_guard: Optional["train_runtime.GpuThermalGuard"] = None,
        start_idx: int = 0,
    ) -> Tuple[int, bool]:
        """Single shared driver for every transformer TRAINING stage
        (sh1/sh2/sh3/uh1/uh2/uh3): thermal gate, per-trial seed derivation,
        hp sampling (via the caller-supplied sample_hp(trial_rng)), _attempt
        with CUDA-fatal handling, trial success/failure logging, and best-f1
        tracking ("*** BEST ***" marker and best-summary line). The worker
        function is _STAGE_WORKER_FN[stage]. sh4/uh4 (evaluation, no sampling)
        do NOT go through this method, see _attempt_eval_and_promote.

        `log_extra` carries whatever `model_family`/`head`/`ensemble_members`
        kwargs this stage's own log_transformer_trial/log_trial_failure calls
        need: these differ per stage (head=... for uh1, ensemble_members=...
        for uh2/uh3), so the caller builds them once rather than this method
        re-deriving them from `context`.

        `start_idx` offsets the trial-index numbering (and the MLflow child
        run name `trial__{idx:03d}`): used by UH1Stage, which calls this once
        per head but keeps ALL heads' trials nested under the SAME
        parent_run_id, so a per-head reset to 0 would give two different
        heads' trials the same run name under one parent.

        Returns (n_run, aborted): n_run is how many trials this call actually
        ran (fewer than n_trials on an early stop or a fatal error); aborted
        is True for either an early stop OR a fatal error (unlike stop["now"],
        which a fatal error deliberately does NOT set), so a caller looping
        over several TrialContexts (UH1Stage's per-head loop) knows to stop
        moving to the next one either way.
        """
        # uh1 tracks best-by-this-head's-own f1 (target_head set); every other
        # stage tracks the global mean - both are exactly what each stage's
        # own per-trial log line already highlights.
        track_key = (
            _mkey("f1", context.target_head) if context.target_head else _mkey("f1", HEAD_GLOBAL)
        )
        best_f1: Dict[str, float] = {}
        best_hp: Dict[str, Dict] = {}
        n_succeeded = n_failed = 0
        last_idx = -1
        n_run = 0
        aborted = False

        for offset in range(n_trials):
            if stop["now"]:
                aborted = True
                break
            idx = start_idx + offset
            n_run += 1
            trial_seed, trial_rng = self._next_trial(seed, idx, gpu_guard)
            hp = sample_hp(trial_rng)
            request = TrialRequest(TrialHyperparams.from_dict(hp), context, trial_seed)

            t0 = time.perf_counter()
            outcome, exc, fatal = self._attempt(stage, request, idx, stop, pool)
            if fatal:
                aborted = True
                break
            elapsed = time.perf_counter() - t0

            if exc is not None:
                n_failed += 1
                mlflow_logging.log_trial_failure(
                    hp,
                    exc,
                    elapsed,
                    parent_run_id,
                    idx,
                    trial_seed,
                    context.corpus,
                    device=context.device,
                    **log_extra,
                )
                last_idx = idx
                continue

            assert outcome is not None, "_attempt returns a non-None outcome whenever exc is None"
            outcome.metrics["elapsed_seconds"] = elapsed
            mlflow_logging.log_transformer_trial(
                hp,
                outcome,
                context.runtime,
                parent_run_id,
                idx,
                trial_seed,
                context.corpus,
                device=context.device,
                **log_extra,
            )
            n_succeeded += 1
            last_idx = idx

            f1 = outcome.metrics.get(track_key, 0.0)
            best_key = context.target_head or context.corpus
            current_best = best_f1.get(best_key, -1.0)
            marker = "  *** BEST ***" if f1 > current_best else ""
            # Rendered from PARSED keys, not string surgery: the printed label stays
            # the bare "f1_<head>" the log-recovery regex in src/tracking/db_migrate.py
            # (_LOG_HEAD_SCORE_RE / _LOG_TRIAL_SUMMARY_RE) expects, while the lookup
            # side is canonical. Changing this rendering would break log recovery for
            # every past run, so it deliberately does not follow the key rename.
            head_scores = "  ".join(
                f"f1_{mk.head}={v:.4f}"
                for k, v in outcome.metrics.items()
                for mk in [MetricKey.parse(k)]
                if mk is not None
                and mk.base == "f1"
                and mk.lang == LANG_ALL
                and mk.head != HEAD_GLOBAL
            )
            self._log_trial_line(
                idx, context.corpus, hp, f1, head_scores, elapsed, marker, context.swept
            )

            if f1 > current_best:
                best_f1[best_key] = f1
                best_hp[best_key] = {**hp, **outcome.metrics}

        if stop["now"]:
            self.log.info(
                "[%s/%s/%s] Stopped early after trial %03d.",
                stage,
                context.family,
                context.corpus,
                last_idx,
            )
        self.log.info(
            "[%s/%s/%s] Done: %d succeeded, %d failed",
            stage,
            context.family,
            context.corpus,
            n_succeeded,
            n_failed,
        )
        if best_f1:
            self._log_best_summary(best_f1, best_hp, stage, context.family, context.swept)
        return n_run, aborted
