"""
Transformer-family HPO stages. See src/schema/hpo_stage.py for the shared HPOStage
registry base, src/hpo/transformer_stage_base.py for the trial-execution core these
stages build on, and src/hpo/hpo_stage_tfidf.py for the TF-IDF stages. Importing this
module registers all eight stages below.

Two architectures:

- SHARED line (SH1Stage/SH2Stage/SH3Stage/SH4Stage: codes sh1/sh2/sh3/sh4;
  one encoder feeds all heads). SH1-3 share TransformerHPOStage._run_shared_stage.
- INDEPENDENT line (Option A: per-head frozen specialists + trainable
  combiner) is UH1Stage (uh1, train l1/l2 specialists: inherits the shared
  line's best sh2 config), UH2Stage/UH3Stage (uh2/uh3, combiner arch then
  combiner optimisation sweeps on cached embeddings, sharing
  TransformerHPOStage._run_ensemble_trials), and UH4Stage (eval + promote).

SH4Stage/UH4Stage add phase-four seed replicates from
src/hpo/transformer_stage_replicates.py.
"""

import argparse
import time
from typing import Any, ClassVar, Dict, List, Sequence, Tuple

from src.config import etl as ec
from src.config import model as mc
from src.evaluation import model_test_scoring
from src.hpo import checkpoint_pool, hpo_param_contract
from src.hpo.transformer_stage_base import (
    TransformerStageCore,
    _peak_vram_metrics,
    _reset_peak_vram,
)
from src.hpo.transformer_stage_replicates import _SeedReplicates
from src.model import (
    training_loop,
    transformer_worker,
)
from src.model.training_loop import HEAD_GLOBAL
from src.schema import checkpoint_layout
from src.schema.hp_registry import PRIOR_STAGE
from src.schema.mlflow_naming import (
    CACHE_BATCH_SIZE_METRIC,
    CACHE_PEAK_VRAM_METRIC,
    CACHE_PEAK_VRAM_RESERVED_METRIC,
    FAMILY_TRANSFORMER,
)
from src.schema.mlflow_naming import metric_key as _mkey
from src.schema.trial_request import TrialContext
from utils import paths


class TransformerHPOStage(TransformerStageCore):
    """The stage drivers on top of TransformerStageCore: the shared sh1/sh2/sh3
    body, the --keep-specialists check, and the shared uh2/uh3 combiner sweep."""

    def _run_shared_stage(self, stage: str) -> None:
        """Shared sh1/sh2/sh3 run() body: parse CLI-derived trial args, set up
        (_setup_from_prior_stage, inheriting the previous stage's base_config:
        sh3 additionally getting a checkpoint dir), log the stage header,
        sample hp via hpo_search_space.sample_stage_hp, and run the trial loop.
        Early stopping follows `runtime.early_stop` (resolved once at launch,
        accounting for a `--early-stop off` override)."""
        launch = self.launch
        args = launch.args
        assert args is not None, "every real launch (transformer_hpo.py's main()) supplies args"
        family = launch.family
        corpus = launch.corpus
        n_trials = args.n_trials
        n_epochs = args.n_epochs
        sample_n = args.sample_n
        device = launch.device
        seed = args.seed
        experiment_id = launch.experiment_id
        client = self._mlflow_client()
        stop = launch.stop
        assert stop is not None, "every real launch (transformer_hpo.py's main()) supplies stop"
        strat_col = ec.CORPUS_SPECS[corpus].strat_col
        base_config = launch.base_config
        range_overrides = launch.range_overrides or {}
        runtime = launch.runtime
        assert (
            runtime is not None
        ), "every real launch (transformer_hpo.py's main()) supplies runtime"
        gpu_guard = launch.gpu_guard

        _setup_t0 = time.perf_counter()
        # One code path for sh1/sh2/sh3: sh1 has no prior stage, so
        # self.launch.inherited_config is already the trivial, settled
        # skipped_stage_config() resolve_sweep_config returns for it - the
        # parent run this creates just gets empty tags/params/metrics, same
        # shape as sh2/sh3's real inherited-config provenance.
        setup = self._setup_from_prior_stage(stage, family, corpus, client, experiment_id, sample_n)
        trial_parent_run_id = setup["parent_run_id"]
        checkpoint_dir = setup["checkpoint_dir"]
        pool = setup["pool"]

        self._log_stage_start(
            family, corpus, n_trials, n_epochs, sample_n, device, time.perf_counter() - _setup_t0
        )

        # CLI-override resolution (--fixed_params/--sweep_params/--clip_ranges/
        # --drop_params) lives inside sample_stage_hp itself. range_overrides
        # (from src.hpo.hpo_config_selection.resolve_stage_config, when this
        # stage reopens a continuous axis the prior stage's evidence bounds,
        # e.g. sh3/uh1's learning_rate) is a lower-precedence seed than any of
        # those CLI overrides - see sample_stage_hp's own docstring.
        _sample_hp = self._make_sample_hp(args, base_config, range_overrides)

        # sh3 is family-scoped (no head axis, and one launch trains exactly one
        # family) - runtime.lr_sched_peak, resolved once at CLI time (see
        # transformer_hpo.py._build_runtime), is the whole story.
        lr_sched_peak = runtime.lr_sched_peak if runtime.lr_sched else None

        swept = hpo_param_contract.log_swept_params(
            stage,
            corpus,
            _sample_hp,
            seed,
            args=args,
            range_overrides=range_overrides,
            base_config=base_config,
            lr_sched=runtime.lr_sched,
            lr_sched_peak=runtime.lr_sched_peak if runtime.lr_sched else None,
        )

        context = TrialContext(
            family=family,
            corpus=corpus,
            n_epochs=n_epochs,
            sample_n=sample_n,
            strat_col=strat_col,
            device=device,
            runtime=runtime,
            lr_sched_peak=lr_sched_peak if lr_sched_peak is not None else 1e-6,
            checkpoint_dir=checkpoint_dir,
            swept=swept,
        )
        log_extra: Dict[str, Any] = {"model_family": family, "stage": stage, "n_epochs": n_epochs}
        if lr_sched_peak is not None:
            log_extra["lr_sched_peak"] = lr_sched_peak
        # Success and failure children alike carry a variant arm's arch and variant tags.
        variant_tags = self._variant_tags()
        if variant_tags:
            log_extra["extra_tags"] = variant_tags

        self._run_stage_trials(
            stage,
            context,
            n_trials,
            seed,
            stop,
            trial_parent_run_id,
            sample_hp=_sample_hp,
            log_extra=log_extra,
            pool=pool,
            gpu_guard=gpu_guard,
        )

        # Promote sh3's own checkpoint pool to best_mean.pt - the canonical filename
        # SH4Stage requires verbatim (mirrors uh3's self-promotion before uh4).
        # Nothing downstream reads sh1/sh2's checkpoints (sh1/sh2 never even open
        # a pool - checkpoint_dir stays None), so this only runs for sh3.
        # A trial's checkpoint retained here for being competitive on a HARDER head
        # (e.g. "queue"/"flattened"/"l2") than the global mean isn't lost by this,
        # promote_checkpoint_pool only deletes a pool file once it's no longer
        # competitive on ANY axis it was ever retained for; a still-competitive
        # per-head file survives on disk for a later, deliberate choice to load it
        # instead of best_mean.pt, it just isn't auto-promoted to that filename.
        # A variant arm (--teacher-forcing) is never promoted: its pool stays as written, and
        # promote_checkpoint_pool would read the FAMILY experiment's sh3 cohort to judge it.
        if variant_tags:
            self.log.info(
                "[%s/%s/%s] variant %s: pool kept under %s, not promoted",
                stage,
                family,
                corpus,
                variant_tags,
                checkpoint_dir,
            )
        elif stage == "sh3" and checkpoint_dir is not None:
            checkpoint_pool.promote_checkpoint_pool(
                corpus,
                family,
                "sh3",
                checkpoint_dir,
                "best",
                ("learning_rate", "unfrozen_layers"),
                _mkey("f1", HEAD_GLOBAL),
                checkpoint_dir / checkpoint_layout.BEST_MEAN,
                run_id=trial_parent_run_id,
            )

    def _kept_specialist_sources(
        self, stage: str, corpus: str, head_families: Dict[str, str], heads: Sequence[str]
    ) -> Dict[str, str]:
        """{head: source run_id} for --keep-specialists: every head's canonical specialist
        file must exist with a manifest that still verifies against it. Raises
        FileNotFoundError naming each head that fails, before anything is cached or logged."""
        sources: Dict[str, str] = {}
        missing: List[str] = []
        for h in heads:
            path = checkpoint_layout.specialist_checkpoint(
                paths.CHECKPOINTS_DIR, corpus, head_families[h], h
            )
            manifest = checkpoint_layout.read_checkpoint_manifest(path)
            if manifest is None or not manifest.get("run_id"):
                missing.append(
                    f"{h} ({path}: {'no verified manifest' if path.exists() else 'file missing'})"
                )
                continue
            sources[h] = str(manifest["run_id"])
            self.log.info(
                "[%s] --keep-specialists: head %s uses %s (source run %s, stage %s)",
                stage,
                h,
                path,
                sources[h],
                manifest.get("stage", "?"),
            )
        if missing:
            raise FileNotFoundError(
                f"[{stage}] --keep-specialists needs a pinned specialist with a verified manifest "
                f"for every head; not usable: {'; '.join(missing)}"
            )
        return sources

    # uh2/uh3 combiner sweep over uh1's cached embeddings - locals are this
    # pass's own state, not incidental sprawl.
    # pylint: disable-next=too-many-locals,too-many-statements
    def _run_ensemble_trials(self, stage: str) -> None:
        """Shared uh2/uh3 run() body: sweep the combiner (uh2: structural search;
        uh3: inherits uh2's winner, sweeps learning_rate/batch_size) over uh1's
        cached frozen specialist embeddings: `stage` selects uh2 vs uh3 behavior.
        UH2Stage/UH3Stage call this with their own ClassVar stage, the same
        pattern SH1Stage/SH2Stage/SH3Stage use for _run_shared_stage."""
        tw = transformer_worker

        launch = self.launch
        args = launch.args
        assert args is not None, "every real launch (transformer_hpo.py's main()) supplies args"
        family = launch.family
        corpus = launch.corpus
        n_trials = args.n_trials
        n_epochs = args.n_epochs
        device = launch.device
        seed = args.seed
        experiment_id = launch.experiment_id
        client = self._mlflow_client()
        stop = launch.stop
        assert stop is not None, "every real launch (transformer_hpo.py's main()) supplies stop"
        runtime = launch.runtime
        assert (
            runtime is not None
        ), "every real launch (transformer_hpo.py's main()) supplies runtime"
        # --specialists is already validated/filtered/defaulted to a concrete tuple by
        # transformer_hpo.py's _resolve_specialists, once, at CLI-resolution time.
        heads: Tuple[str, ...] = args.specialists

        # Promote uh1's per-head specialist pools to the canonical filename
        # build_embedding_cache requires below - a Reporter-settled pick from
        # the retained pool, not whichever trial happened to be best-so-far
        # when uh1 last ran. A no-op (warns, changes nothing) for a head with
        # no pool files yet, leaving build_embedding_cache's own
        # FileNotFoundError to catch a genuinely missing checkpoint.
        #
        # --keep-specialists skips that pick: each head's canonical file was pinned
        # deliberately beforehand and is used exactly as it is on disk.
        head_families = mc.resolve_head_families(corpus, family)
        specialist_sources: Dict[str, str] = {}
        if getattr(args, "keep_specialists", False):
            specialist_sources = self._kept_specialist_sources(stage, corpus, head_families, heads)
        else:
            for h in heads:
                head_dir = checkpoint_layout.family_dir(
                    paths.CHECKPOINTS_DIR, corpus, head_families[h]
                )
                checkpoint_pool.promote_checkpoint_pool(
                    corpus,
                    head_families[h],
                    "uh1",
                    head_dir,
                    f"specialist_{h}",
                    ("learning_rate", "unfrozen_layers"),
                    _mkey("f1", h),
                    head_dir / checkpoint_layout.specialist_name(h),
                    head=h,
                )

        _reset_peak_vram(device)
        try:
            built = tw.build_embedding_cache(corpus, family, device)
        except FileNotFoundError as exc:
            self.log.error("[%s] %s", stage, exc)
            return
        # The build's device peak goes on the parent only when this launch encoded a cache; a
        # skipped build (caches already on disk) would log a meaningless near-zero peak.
        build_vram = _peak_vram_metrics(device) if built else {}
        cache_metrics: Dict[str, float] = (
            {
                CACHE_PEAK_VRAM_METRIC: build_vram["peak_vram_mb"],
                CACHE_PEAK_VRAM_RESERVED_METRIC: build_vram["peak_vram_reserved_mb"],
                CACHE_BATCH_SIZE_METRIC: float(tw.EMBEDDING_CACHE_BATCH_SIZE),
            }
            if build_vram
            else {}
        )
        if cache_metrics:
            self.log.info(
                "[%s] embedding cache %s: peak VRAM %.0f MB allocated, %.0f MB reserved (batch %d)",
                stage,
                built,
                cache_metrics[CACHE_PEAK_VRAM_METRIC],
                cache_metrics[CACHE_PEAK_VRAM_RESERVED_METRIC],
                tw.EMBEDDING_CACHE_BATCH_SIZE,
            )

        ensemble_family = f"{family}-ensemble"
        # uh2 has no prior stage (PRIOR_STAGE.get("uh2") is None) and uh3's prior stage
        # is uh2 - either way, transformer_hpo.py's main() already resolved this via
        # resolve_sweep_config once, upstream, and put it on self.launch.
        base_config = launch.base_config
        range_overrides = launch.range_overrides or {}
        inherited = launch.inherited_config
        assert inherited is not None, (
            "uh2/uh3 always resolve inherited_config upstream, in " "transformer_hpo.py's main()"
        )

        # Cross-backbone ensembles are SUPPORTED but deliberately not evaluated: the
        # comparison is the three homogeneous triples (byt5/byt5/byt5, mbert x3,
        # xlmr x3), so a result is attributable to the backbone rather than to a
        # mixture. See hp_registry.EXCLUDED_FROM_EVALUATION.
        #
        # ensemble_family_label() is the sorted "+"-join ("byt5+mbert" when
        # CORPUS_ENSEMBLE_HEAD_FAMILIES overrides this corpus, plain `family`
        # otherwise). Tagging homogeneity explicitly means a mixed run can never be
        # mistaken for the evaluated comparison on read-back.
        ensemble_members = mc.ensemble_family_key(corpus, family)
        homogeneous = len(set(head_families.values())) == 1
        # inherited.tags/.params/.metrics are empty dicts (not None) for uh2 - a
        # trivial, settled InheritedStageConfig, same shape as a real uh3 resolution,
        # so no separate "if inherited" branch/run-context is needed. sample_n=None:
        # uh2/uh3 train on cached embeddings, not a raw-text sample - nothing to log.
        parent_run_id = self._make_parent_run(
            client,
            experiment_id,
            corpus,
            stage,
            family,
            None,
            extra_tags={
                "head_families_homogeneous": str(homogeneous).lower(),
                **({"keep_specialists": "true"} if specialist_sources else {}),
                **inherited.tags,
            },
            extra_params={
                "head_families": ensemble_members,
                **{f"specialist_{h}__source_run_id": rid for h, rid in specialist_sources.items()},
                **inherited.params,
            },
            extra_metrics={**(inherited.metrics or {}), **cache_metrics} or None,
            model_family=ensemble_family,
            ensemble_members=ensemble_members,
        )
        if not homogeneous:
            self.log.warning(
                "[%s] MIXED-backbone ensemble (%s) â€” supported, but OUTSIDE the evaluated "
                "comparison, which covers homogeneous triples only.",
                stage,
                ensemble_members,
            )

        # Only uh3 (the final combiner-optimization stage) checkpoints its winner,
        # uh2 is a structural search that feeds uh3, not a terminal state uh4 reads.
        ensemble_ckpt_dir = (
            checkpoint_layout.ensemble_dir(paths.CHECKPOINTS_DIR, corpus, ensemble_members)
            if stage == "uh3"
            else None
        )
        ensemble_pool: List[transformer_worker.PoolEntry] = []

        _sample_hp = self._make_sample_hp(args, base_config, range_overrides)

        # uh2/uh3 never turn the LR schedule on (it's sh3/uh1-only - see
        # LR_SCHED_STAGES) - runtime.lr_sched is already False for this launch.
        swept = hpo_param_contract.log_swept_params(
            stage,
            corpus,
            _sample_hp,
            seed,
            args=args,
            range_overrides=range_overrides,
            base_config=base_config,
            lr_sched=runtime.lr_sched,
            lr_sched_peak=None,
        )

        # sample_n/strat_col are meaningless here (uh2/uh3 train on cached
        # embeddings, not raw text) - placeholder values run_ensemble_trial
        # never reads.
        context = TrialContext(
            family=family,
            corpus=corpus,
            n_epochs=n_epochs,
            sample_n=0,
            strat_col="",
            device=device,
            runtime=runtime,
            checkpoint_dir=ensemble_ckpt_dir,
            swept=swept,
        )
        self._run_stage_trials(
            stage,
            context,
            n_trials,
            seed,
            stop,
            parent_run_id,
            sample_hp=_sample_hp,
            log_extra={
                "model_family": ensemble_family,
                "stage": stage,
                "ensemble_members": ensemble_members,
                "n_epochs": n_epochs,
            },
            pool=ensemble_pool,
            gpu_guard=launch.gpu_guard,
        )

        # Promote uh3's own combiner pool to best_mean.pt - the canonical
        # filename load_ensemble_checkpoint (uh4 eval) and UH4Stage both
        # require verbatim. Nothing downstream currently reads uh2's pool
        # (uh2's structural winner is inherited via resolve_stage_config
        # above, not a checkpoint), so this only runs for uh3.
        if stage == "uh3" and ensemble_ckpt_dir is not None:
            # family, not ensemble_family: EXPERIMENT_BY_FAMILY/Reporter's model_name
            # filter both key off the plain family - "-ensemble" is only ever the
            # model_family TAG.
            checkpoint_pool.promote_checkpoint_pool(
                corpus,
                family,
                "uh3",
                ensemble_ckpt_dir,
                "best_mean",
                ("dropout", "batch_size"),
                _mkey("f1", HEAD_GLOBAL),
                ensemble_ckpt_dir / checkpoint_layout.BEST_MEAN,
                run_id=parent_run_id,
            )

        self.log.info("[%s/%s/%s] Done.", stage, family, corpus)


class SH1Stage(TransformerHPOStage):
    """Structural sweep (pooling x input)."""

    family: ClassVar[str] = FAMILY_TRANSFORMER
    stage: ClassVar[str] = "sh1"

    def run(self) -> None:
        """Sample and run sh1's structural trials (no prior stage to inherit
        from), logging each trial via _run_stage_trials."""
        # early_stopping=True at every stage, sh1 included: the large ByT5 epoch
        # ceilings are only defensible if a stated rule decides when to stop before
        # the ceiling is reached. `--early-stop off` gives a fixed-cost ranking pass.
        self._run_shared_stage(self.stage)


class SH2Stage(TransformerHPOStage):
    """Optimisation sweep (lr x dropout x batch_size x max_seq_length)."""

    family: ClassVar[str] = FAMILY_TRANSFORMER
    stage: ClassVar[str] = "sh2"

    def run(self) -> None:
        """Inherit sh1's winning structural config, sample and run sh2's
        optimisation trials with early stopping enabled."""
        self._run_shared_stage(self.stage)


class SH3Stage(TransformerHPOStage):
    """Regularisation sweep (unfrozen_layers x learning_rate x fusion_mode x child_weight).

    The axis list above is read off _HP_REGISTRY. Prefer the "Swept this stage" log
    line (log_swept_params, measured rather than declared) over any prose list
    including this one.
    """

    family: ClassVar[str] = FAMILY_TRANSFORMER
    stage: ClassVar[str] = "sh3"

    def run(self) -> None:
        """Inherit sh2's winning config, sample and run sh3's regularisation
        trials with early stopping and per-head checkpointing enabled."""
        self._run_shared_stage(self.stage)


class UH1Stage(TransformerHPOStage):
    """Option A Stage 0: train one single-task specialist per head in
    CORPUS_ENSEMBLE_HEADS[corpus] (both corpora: multi_lang's type/priority/queue,
    linux_bugs' l1/l2/priority).

    The inheritance contract, stated explicitly because it differs from every sh* stage:

    - Each head inherits its OWN statistically-resolved sh2 config, not a shared one,
      resolve_stage_config(..., head=h) per head, whose TARGET metric is that head's
      f1__{head}__all__m rather than the global mean, so two heads can legitimately
      resolve to different learning-rate bands off the same sh2 trial set.
    - learning_rate and unfrozen_layers are RE-SWEPT here (see _HP_REGISTRY: uh1 reopens
      LR continuously off resolve_stage_config's per-head bounds, and reuses sh3's own
      unfrozen grid).
    - cascade_mode is forced "independent" regardless of hp (cascade_mode_override in
      run_specialist_trial): a single-head specialist has no parent head to condition
      on. fusion_mode/fusion_point do not apply here at all and are not logged: the
      uh* path builds EnsembleHierarchicalHead, which has no fusion point.

    Its trials go through the same _run_stage_trials/_attempt every other training
    stage uses (called once per head, see run()), CUDA-fatal detection included.
    """

    family: ClassVar[str] = FAMILY_TRANSFORMER
    stage: ClassVar[str] = "uh1"

    # One training pass per ensemble head - locals are that pass's own state
    # (configs, checkpoints, per-head trial results), not incidental sprawl.
    # pylint: disable-next=too-many-locals
    def run(self) -> None:
        """Train and checkpoint one frozen single-task specialist per ensemble
        head (CORPUS_ENSEMBLE_HEADS[corpus]), via _run_stage_trials."""
        tw = transformer_worker
        corpus_specs = ec.CORPUS_SPECS
        checkpoints_dir = paths.CHECKPOINTS_DIR

        launch = self.launch
        args = launch.args
        assert args is not None, "every real launch (transformer_hpo.py's main()) supplies args"
        family = launch.family
        corpus = launch.corpus
        n_trials = args.n_trials
        n_epochs = args.n_epochs
        sample_n = args.sample_n
        device = launch.device
        seed = args.seed
        experiment_id = launch.experiment_id
        client = self._mlflow_client()
        stop = launch.stop
        assert stop is not None, "every real launch (transformer_hpo.py's main()) supplies stop"
        # --specialists is already validated/filtered/defaulted to a concrete tuple by
        # transformer_hpo.py's _resolve_specialists, once, at CLI-resolution time.
        heads: Tuple[str, ...] = args.specialists
        # Per-head family - `family` broadcast to every head unless
        # src.config.model.CORPUS_ENSEMBLE_HEAD_FAMILIES overrides this
        # corpus for a deliberately mixed-family ensemble (after the ML-LM
        # ensemble of Zangari et al. (2023)).
        head_families = mc.resolve_head_families(corpus, family)

        self.log.info(
            "[uh1] Using statistically-settled S2 config per head for corpus=%s family=%s "
            "(resolved at CLI time by transformer_hpo.py's _resolve_uh1_per_head_config) ...",
            corpus,
            family,
        )
        # One resolution per (family, head) actually present - uh1 trains
        # independent per-head specialists (unlike sh2's single joint
        # encoder), and resolve_stage_config's per-head TARGET metric
        # (f1__{head}__all__m vs. the global mean) can genuinely propose a
        # different learning_rate band per head even though sh2's own trial
        # set/LR draws are identical across heads. Resolved once, at
        # CLI-resolution time, by transformer_hpo.py's
        # _resolve_uh1_per_head_config.
        runtime = launch.runtime
        assert (
            runtime is not None
        ), "every real launch (transformer_hpo.py's main()) supplies runtime"
        inherited = launch.per_head_inherited
        assert inherited is not None, (
            "uh1 always resolves per_head_inherited upstream, in "
            "transformer_hpo.py's _resolve_uh1_per_head_config"
        )
        overall_settled = all(bool(ic.settled) for ic in inherited.values())
        parent_run_id = self._make_parent_run(
            client,
            experiment_id,
            corpus,
            self.stage,
            family,
            sample_n,
            extra_tags={"inherited_config_settled": str(overall_settled).lower()},
            extra_params={
                "inherited_config_prior_stage": PRIOR_STAGE["uh1"],
                "inherited_config_reason": "; ".join(
                    f"{h}: {ic.params.get('inherited_config_reason', '(skipped)')}"
                    for h, ic in inherited.items()
                ),
            },
            extra_metrics={
                "inherited_config_n_flagged": sum(
                    ic.metrics.get("inherited_config_n_flagged", 0.0) for ic in inherited.values()
                )
            },
        )

        pools: Dict[str, List[transformer_worker.PoolEntry]] = {h: [] for h in heads}
        strat_col = corpus_specs[corpus].strat_col
        gpu_guard = launch.gpu_guard

        # A single running counter across every head's trials, not reset to 0
        # per head - every head's trials still nest under the SAME parent_run_id
        # above, and _run_stage_trials names each child run "trial__{idx:03d}",
        # so a per-head reset would make two different heads' trials collide on
        # the same run name under one parent. _run_stage_trials returns how many
        # trials it actually ran (n_trials, or fewer on an early stop/abort) so
        # this stays correct across an early return.
        idx = 0
        for target_head in heads:
            head_family = head_families[target_head]
            head_inherited = inherited[target_head]
            base_config = head_inherited.base_config
            range_overrides = head_inherited.range_overrides
            checkpoint_dir = checkpoints_dir / corpus / head_family
            # sample_stage_hp reads family off args - override per head so a
            # mixed-family ensemble (CORPUS_ENSEMBLE_HEAD_FAMILIES) samples
            # off that head's own family/kind, not the ensemble-level
            # --family (a no-op when head_family == family). `kind` is overridden
            # alongside `family` here, not just copied via vars(args) - args.kind
            # is a per-launch fact resolved once from the ensemble-level family
            # (transformer_hpo.py's resolve_training_envelope), so copying it
            # unchanged onto a head_args with a DIFFERENT family would silently
            # resolve this head's search space against the wrong kind.
            head_kind = mc.FAMILY_KIND[head_family]
            head_args = (
                args
                if head_family == family
                else argparse.Namespace(**{**vars(args), "family": head_family, "kind": head_kind})
            )

            _sample_hp = self._make_sample_hp(head_args, base_config, range_overrides)

            head_lr_sched_peak, head_lr_sched_peak_source = runtime.resolve_lr_sched_peak_for_head(
                head_family, target_head
            )
            head_swept = hpo_param_contract.log_swept_params(
                f"uh1/{target_head}",
                corpus,
                _sample_hp,
                seed,
                args=head_args,
                range_overrides=range_overrides,
                base_config=base_config,
                lr_sched=runtime.lr_sched,
                lr_sched_peak=head_lr_sched_peak,
            )

            head_context = TrialContext(
                family=head_family,
                corpus=corpus,
                n_epochs=n_epochs,
                sample_n=sample_n,
                strat_col=strat_col,
                device=device,
                runtime=runtime,
                lr_sched_peak=head_lr_sched_peak if head_lr_sched_peak is not None else 1e-6,
                checkpoint_dir=checkpoint_dir,
                swept=head_swept,
                target_head=target_head,
            )
            log_extra: Dict[str, Any] = {
                "model_family": head_family,
                "stage": "uh1",
                "head": target_head,
                "n_epochs": n_epochs,
            }
            if head_lr_sched_peak is not None:
                log_extra["lr_sched_peak"] = head_lr_sched_peak
                log_extra["lr_sched_peak_source"] = head_lr_sched_peak_source

            n_run, aborted = self._run_stage_trials(
                "uh1",
                head_context,
                n_trials,
                seed,
                stop,
                parent_run_id,
                sample_hp=_sample_hp,
                log_extra=log_extra,
                pool=pools[target_head],
                gpu_guard=gpu_guard,
                start_idx=idx,
            )
            idx += n_run
            if aborted:
                return

        self.log.info(
            "[uh1/%s/%s] Done â€” specialists saved under %s", family, corpus, checkpoint_dir
        )


class UH2Stage(TransformerHPOStage):
    """uh2: Option A combiner structural search on cached specialist embeddings.
    Real body is TransformerHPOStage._run_ensemble_trials, shared with UH3Stage."""

    family: ClassVar[str] = FAMILY_TRANSFORMER
    stage: ClassVar[str] = "uh2"

    def run(self) -> None:
        """Run the uh2 combiner trials (_run_ensemble_trials)."""
        self._run_ensemble_trials(self.stage)


class UH3Stage(TransformerHPOStage):
    """uh3: Option A combiner optimisation sweep (inherits uh2's structural
    winner), on cached specialist embeddings. See UH2Stage."""

    family: ClassVar[str] = FAMILY_TRANSFORMER
    stage: ClassVar[str] = "uh3"

    def run(self) -> None:
        """Run the uh3 combiner trials (_run_ensemble_trials)."""
        self._run_ensemble_trials(self.stage)


class SH4Stage(_SeedReplicates, TransformerHPOStage):
    """Phase 4 (evaluation): score the sh3 best shared-encoder checkpoint
    (best_mean.pt) on the held-out test split, log an sh4 eval run so this
    (family, corpus) is comparable to tf4/uh4 for the cross-arch comparator,
    and promote the checkpoint to a servable MLflow model artifact (mirroring
    tf4's own promote-at-eval-time behaviour under the model-serving contract).
    sh has one joint model for every head, unlike tf's per-head pipelines, so
    promotion is tagged best_for_corpus rather than best_for_head."""

    family: ClassVar[str] = FAMILY_TRANSFORMER
    stage: ClassVar[str] = "sh4"

    def run(self) -> List[dict]:
        """Evaluate sh3's best checkpoint on test and promote it to a servable
        final_model artifact. See class docstring for the full contract."""
        results = self._attempt_eval_and_promote(
            ensemble=False,
            arch_tag="shared",
            evaluate_fn=model_test_scoring.evaluate_checkpoint_on_test,
            model_builder_fn=lambda family, corpus, device, ckpt: (
                training_loop.load_transformer_checkpoint(ckpt).to(device).eval()
            ),
            create_run_kwargs_fn=lambda family, corpus: {
                "model_family": family,
                "model_name": family,
            },
        )
        n_rep = self._replicate_count()
        return results + (self._shared_seed_replicates(n_rep) if n_rep else [])


class UH4Stage(_SeedReplicates, TransformerHPOStage):
    """Phase 4 (evaluation): score the uh3 UH-ensemble combiner on the test split
    (both corpora), so this (family, corpus) is comparable to sh4/tf4 for the
    cross-arch comparator. Reconstructs the combiner from the uh3 best_mean.pt
    checkpoint over cached specialist embeddings (eval_transformer.
    evaluate_ensemble_on_test): a different load path than the shared-encoder
    checkpoint used by sh4. Also promotes the winner to a servable MLflow model
    artifact: unlike evaluate_ensemble_on_test (combiner over cached embeddings
    only), transformer_worker.assemble_ensemble_model reconstructs the full
    specialists+combiner module a raw-text serving request needs (under the
    model-serving contract), logged as one final_model artifact tagged
    best_for_corpus (like sh4: uh also has one joint model per corpus)."""

    family: ClassVar[str] = FAMILY_TRANSFORMER
    stage: ClassVar[str] = "uh4"

    def run(self) -> List[dict]:
        """Evaluate uh3's best combiner on test and promote the reconstructed
        specialists+combiner module to a servable final_model artifact. See
        class docstring for the full contract. A --combiner-heads launch scores and promotes
        nothing of the selected model: it only trains and scores the subset combiners."""
        subset = self._combiner_heads()
        if subset is not None:
            with mc.restricted_ensemble_heads(self.launch.corpus, subset):
                return self._independent_seed_replicates(self._replicate_count())
        results = self._attempt_eval_and_promote(
            ensemble=True,
            arch_tag="independent",
            evaluate_fn=model_test_scoring.evaluate_ensemble_on_test,
            model_builder_fn=lambda family, corpus, device, ckpt: (
                transformer_worker.assemble_ensemble_model(family, corpus, device)
            ),
            create_run_kwargs_fn=lambda family, corpus: {
                "model_family": f"{family}-ensemble",
                "model_name": family,
                "ensemble_members": family,
            },
        )
        n_rep = self._replicate_count()
        return results + (self._independent_seed_replicates(n_rep) if n_rep else [])
