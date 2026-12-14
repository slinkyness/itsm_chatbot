"""
Phase-four seed replicates of the transformer stages: the _SeedReplicates mixin that
src/hpo/hpo_stage_transformer.py's SH4Stage and UH4Stage combine with TransformerHPOStage
(retrain the selected configuration under fresh weight seeds, score each copy on test).
"""

import dataclasses
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import numpy as np
import torch

from src.config import etl as ec
from src.config import model as mc
from src.evaluation import scoring as eval_
from src.evaluation import model_predictions, model_test_scoring
from src.evaluation.model_test_scoring import _baseline_metric_names, _eval_metric_names
from src.hpo.transformer_stage_base import (
    _logged_eval_runs,
    _peak_vram_metrics,
    _reset_peak_vram,
)
from src.model import (
    training_loop,
    transformer_worker,
)
from src.schema import checkpoint_layout, training
from src.schema.hp_registry import SEED_BOUND
from src.schema.mlflow_naming import (
    COMBINER_HEADS_TAG,
    REPLICATE_IDX_TAG,
    REPLICATE_OF_TAG,
    REPLICATE_RESUMED_TAG,
)
from src.schema.trial_request import TrialContext, TrialHyperparams, TrialRequest
from src.tracking import mlflow_logging
from utils import paths

# Data seed for phase-four seed replicates when the launch sets no --data-seed: every
# replicate (and every design's replicates) then trains on the same rows and early-stops on
# the same validation subset, so the spread over replicates is initialisation variance only.
_REPLICATE_DATA_SEED = 20261014


class _SeedReplicates:
    """Phase-four seed replicates (--seed-replicates N), mixed into SH4Stage/UH4Stage: retrain the
    selected configuration N times with fresh weight seeds and one shared data seed, score each
    copy on the test split, and log it as its own sh4/uh4 run tagged replicate_of/replicate_idx.
    Nothing is promoted: the served model stays the selected checkpoint. Every replicate
    trains under this launch's runtime, which transformer_hpo resolves with the training
    stage's defaults (sh3 for sh4, uh1 for uh4) whenever --seed-replicates is set."""

    def _replicate_count(self) -> int:
        args = self.launch.args  # type: ignore[attr-defined]
        return int(getattr(args, "seed_replicates", 0) or 0) if args is not None else 0

    def _replicate_runtime(self) -> training.TrainRuntime:
        runtime = self.launch.runtime  # type: ignore[attr-defined]
        assert runtime is not None, "every real launch supplies runtime"
        if runtime.data_seed is not None:
            return runtime
        return dataclasses.replace(runtime, data_seed=_REPLICATE_DATA_SEED)

    def _replicate_seeds(self, n: int) -> List[int]:
        args = self.launch.args  # type: ignore[attr-defined]
        seed = getattr(args, "seed", None) if args is not None else None
        rng = np.random.default_rng(seed)
        seeds = [int(rng.integers(0, SEED_BOUND)) for _ in range(n)]
        resumed = self._resumed_replicate()
        if resumed is not None and resumed[0] < n:
            seeds[resumed[0]] = resumed[1]
        for idx, cached_seed in self._cached_replicate_seeds().items():
            if idx < n:
                seeds[idx] = cached_seed
        return seeds

    def _combiner_heads(self) -> Optional[Tuple[str, ...]]:
        """The head subset of a --combiner-heads launch (uh4), else None."""
        args = self.launch.args  # type: ignore[attr-defined]
        heads = getattr(args, "combiner_heads", None) if args is not None else None
        return tuple(heads) if heads else None

    def _combiner_heads_tag(self) -> Dict[str, str]:
        """{COMBINER_HEADS_TAG: "l1+l2"} on a --combiner-heads launch, else {}."""
        subset = self._combiner_heads()
        return {COMBINER_HEADS_TAG: "+".join(subset)} if subset else {}

    def _cached_replicate_seeds(self) -> Dict[int, int]:
        """{replicate index: trial seed} of this family's replicates whose specialist embeddings
        are cached for both splits: the copies a --combiner-heads launch trains its combiners
        on, so it encodes nothing and trains no specialist. Empty for every other launch."""
        if self._combiner_heads() is None:
            return {}
        launch = self.launch  # type: ignore[attr-defined]
        cache = Path(launch.corpus) / mc.ensemble_family_key(launch.corpus, launch.family)
        found: Dict[int, int] = {}
        for root in sorted((paths.ENSEMBLE_DATA / "replicates").glob(f"replicate_{self.stage}__*")):  # type: ignore[attr-defined]
            if all((root / cache / f"{split}.pt").exists() for split in ("train", "test")):
                idx, seed = checkpoint_layout.parse_replicate_tag(root.name)
                found[idx] = seed
        return found

    def _resumed_replicate(self) -> Optional[Tuple[int, int]]:
        """(index, trial seed) of the replicate --resume-replicate finishes, else None."""
        args = self.launch.args  # type: ignore[attr-defined]
        return getattr(args, "resume_replicate", None) if args is not None else None

    def _log_replicate(
        self,
        *,
        idx: int,
        source: str,
        arch_tag: str,
        trial_seed: int,
        runtime: training.TrainRuntime,
        metrics: Dict,
        predictions: Dict,
        create_run_kwargs: Dict,
        cost_metrics: Optional[Dict[str, float]] = None,
        resumed: bool = False,
    ) -> dict:
        """`cost_metrics` is the replicate's whole price: elapsed_seconds from the start
        of its retraining to the end of its test scoring, plus peak VRAM over that window.
        A `resumed` replicate (finished from specialists already on disk) has no such window:
        it is tagged and logs none."""
        launch = self.launch  # type: ignore[attr-defined]
        family, corpus = launch.family, launch.corpus
        scored = model_test_scoring.scored_metrics(metrics)
        client = self._mlflow_client()  # type: ignore[attr-defined]
        run_id = mlflow_logging.create_corpus_run(
            client, launch.experiment_id, corpus, stage=self.stage, **create_run_kwargs  # type: ignore[attr-defined]
        )
        with mlflow.start_run(run_id=run_id):
            mlflow.set_tags(
                {
                    REPLICATE_OF_TAG: source,
                    REPLICATE_IDX_TAG: str(idx),
                    "device_name": mlflow_logging.device_name(device=launch.device),
                    **({REPLICATE_RESUMED_TAG: "true"} if resumed else {}),
                    **self._combiner_heads_tag(),
                }
            )
            mlflow.log_params(
                {
                    "trial__seed": str(trial_seed),
                    "train__data_seed": str(runtime.data_seed),
                    "train__val_frac": repr(runtime.val_frac),
                    "train__lr_sched": "on" if runtime.lr_sched else "off",
                }
            )
            mlflow.log_metrics(
                {
                    **_eval_metric_names(scored),
                    **_baseline_metric_names(predictions),
                    **eval_.consistency_test_metric(corpus, predictions),
                    **(cost_metrics or {}),
                }
            )
            model_predictions.log_predictions_artifact(
                predictions, corpus=corpus, arch=arch_tag, family=family
            )
        self.log.info(  # type: ignore[attr-defined]
            "[%s] replicate %d (seed %d) %s/%s test: %s",
            self.stage,  # type: ignore[attr-defined]
            idx,
            trial_seed,
            family,
            corpus,
            {k: round(v, 4) for k, v in scored.items() if "__global__all" in k},
        )
        return {
            "arch": arch_tag,
            "family": family,
            "corpus": corpus,
            "run_id": run_id,
            "replicate_idx": idx,
            **scored,
        }

    @staticmethod
    def _replicate_source(checkpoint_path: Path) -> str:
        manifest = checkpoint_layout.read_checkpoint_manifest(checkpoint_path)
        return manifest["run_id"] if manifest is not None else checkpoint_path.name

    def _logged_replicate_indices(self, source: str) -> set:
        """Replicate indices of `source` already logged (FINISHED): a relaunch trains only the
        missing ones, so readers keyed on replicate_idx never see an index twice."""
        launch = self.launch  # type: ignore[attr-defined]
        runs = _logged_eval_runs(
            self._mlflow_client(),  # type: ignore[attr-defined]
            launch.experiment_id,
            launch.corpus,
            self.stage,  # type: ignore[attr-defined]
            replicates=True,
            tags={REPLICATE_OF_TAG: source, **self._combiner_heads_tag()},
        )
        done = {
            int(r.data.tags[REPLICATE_IDX_TAG]) for r in runs if REPLICATE_IDX_TAG in r.data.tags
        }
        if done:
            self.log.info(  # type: ignore[attr-defined]
                "[%s] replicates of %s already logged: %s; training the others only",
                self.stage,  # type: ignore[attr-defined]
                source,
                sorted(done),
            )
        return done

    def _train_copy(
        self, hp: Dict, trial_seed: int, runtime: training.TrainRuntime, target_head: Optional[str]
    ) -> Tuple[Any, Dict, TrialRequest]:
        """One fresh training of `hp` (the shared encoder, or one specialist when
        `target_head` is set) on the whole training split, nothing pooled or promoted."""
        launch = self.launch  # type: ignore[attr-defined]
        # The recipe the checkpoint was trained with (stamped into its hp by run_trial /
        # run_specialist_trial), not this launch's: runtime's peak is the evidence-table default
        # (7e-5 for xlmr priority/queue/type) and args.n_epochs is uh1's 10. A checkpoint written
        # without the stamp falls back to the launch values.
        runtime_peak = (
            runtime.resolve_lr_sched_peak_for_head(launch.family, target_head)[0]
            if target_head is not None
            else runtime.lr_sched_peak
        )
        stamped_peak = hp.get("lr_sched_peak")
        stamped_epochs = hp.get("n_epochs")
        context = TrialContext(
            family=launch.family,
            corpus=launch.corpus,
            n_epochs=int(stamped_epochs) if stamped_epochs else launch.args.n_epochs,
            sample_n=launch.args.sample_n,
            strat_col=ec.CORPUS_SPECS[launch.corpus].strat_col,
            device=launch.device,
            runtime=runtime,
            lr_sched_peak=(float(stamped_peak) if stamped_peak else runtime_peak) or 1e-6,
            target_head=target_head,
        )
        request = TrialRequest(TrialHyperparams.from_dict(hp), context, trial_seed)
        cfg, val_bs_cap = transformer_worker._build_family_config(
            request
        )  # pylint: disable=protected-access
        model, outcome = transformer_worker._run_family_trial(
            request, cfg, val_bs_cap
        )  # pylint: disable=protected-access
        return model, outcome.metrics, request

    @staticmethod
    def _save_copy(model: Any, hp: Dict, metrics: Dict, request: TrialRequest, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "metrics": metrics,
                "hp": hp,
                "timestamp": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                "data": transformer_worker._data_provenance(
                    request
                ),  # pylint: disable=protected-access
            },
            path,
        )

    def _shared_seed_replicates(self, n: int) -> List[dict]:
        """sh4: retrain sh3's selected configuration (the hp stored in best_mean.pt)."""
        launch = self.launch  # type: ignore[attr-defined]
        family, corpus, device = launch.family, launch.corpus, launch.device
        checkpoint_path = checkpoint_layout.shared_checkpoint(paths.CHECKPOINTS_DIR, corpus, family)
        if not checkpoint_path.exists():
            self.log.warning("[%s] replicates: no checkpoint at %s", self.stage, checkpoint_path)  # type: ignore[attr-defined]
            return []
        _, hp, _ = training_loop._load_checkpoint_blob(
            checkpoint_path
        )  # pylint: disable=protected-access
        source = self._replicate_source(checkpoint_path)
        runtime = self._replicate_runtime()
        done = self._logged_replicate_indices(source)
        out: List[dict] = []
        for idx, trial_seed in enumerate(self._replicate_seeds(n)):
            if idx in done:
                continue
            # Saved beside the sh3 checkpoints (load_transformer_checkpoint reads the corpus off
            # the path), under a name no promote_checkpoint_pool prefix ("best", "specialist_")
            # matches, so a replicate can never be promoted or evicted by mistake.
            path = checkpoint_layout.shared_replicate_checkpoint(
                paths.CHECKPOINTS_DIR, corpus, family, self.stage, idx, trial_seed  # type: ignore[attr-defined]
            )
            _reset_peak_vram(device)
            t0 = time.perf_counter()
            model, metrics, request = self._train_copy(hp, trial_seed, runtime, None)
            self._save_copy(model, hp, metrics, request, path)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            test_metrics, predictions = model_test_scoring.evaluate_checkpoint_on_test(
                family, corpus, path, device, return_predictions=True
            )
            cost_metrics = {
                "elapsed_seconds": time.perf_counter() - t0,
                **_peak_vram_metrics(device),
            }
            out.append(
                self._log_replicate(
                    idx=idx,
                    source=source,
                    arch_tag="shared",
                    trial_seed=trial_seed,
                    runtime=runtime,
                    metrics=test_metrics,
                    predictions=predictions,
                    create_run_kwargs={"model_family": family, "model_name": family},
                    cost_metrics=cost_metrics,
                )
            )
        return out

    def _specialist_on_disk(self, spec_dir: Path, head: str, hp: Dict) -> bool:
        """True when a resumed replicate already holds this head's specialist, trained with
        `hp`. A file trained with other settings (another backbone's copy under the same
        index and seed) stops the launch instead of entering the ensemble."""
        path = spec_dir / checkpoint_layout.specialist_name(head)
        if not path.exists():
            return False
        saved_hp = training_loop._load_checkpoint_blob(path)[1]  # pylint: disable=protected-access
        if saved_hp != hp:
            raise ValueError(
                f"{path} was not trained with the promoted {head} specialist's settings"
            )
        self.log.info("[%s] resumed replicate: %s found, not retrained", self.stage, path)  # type: ignore[attr-defined]
        return True

    def _independent_seed_replicates(self, n: int) -> List[dict]:
        """uh4: per replicate, retrain every specialist (its uh1 winner, the hp stored in
        specialist_{head}.pt) and the combiner (uh3's winner, best_mean.pt), each copy in its
        own checkpoint dir and embedding-cache root, then score the combiner on test."""
        launch = self.launch  # type: ignore[attr-defined]
        family, corpus, device = launch.family, launch.corpus, launch.device
        heads = mc.CORPUS_ENSEMBLE_HEADS[corpus]
        head_families = mc.resolve_head_families(corpus, family)
        if len(set(head_families.values())) != 1:
            self.log.warning("[%s] replicates: mixed-family ensembles are not replicated", self.stage)  # type: ignore[attr-defined]
            return []
        combiner_path = checkpoint_layout.combiner_checkpoint(
            paths.CHECKPOINTS_DIR, corpus, mc.ensemble_family_key(corpus, family)
        )
        specialist_paths = {
            h: checkpoint_layout.specialist_checkpoint(paths.CHECKPOINTS_DIR, corpus, family, h)
            for h in heads
        }
        missing = [str(p) for p in [combiner_path, *specialist_paths.values()] if not p.exists()]
        if missing:
            self.log.warning("[%s] replicates: missing %s", self.stage, missing)  # type: ignore[attr-defined]
            return []
        combiner_hp = torch.load(combiner_path, map_location="cpu")["hp"]
        specialist_hp = {
            h: training_loop._load_checkpoint_blob(p)[1] for h, p in specialist_paths.items()
        }  # pylint: disable=protected-access
        source = self._replicate_source(combiner_path)
        runtime = self._replicate_runtime()
        done = self._logged_replicate_indices(source)
        # --combiner-heads: a combiner over a subset of the heads (mc.restricted_ensemble_heads
        # is in force, see UH4Stage.run), trained on the copies already on disk and saved in a
        # directory of its own inside each copy
        subset = self._combiner_heads()
        cached = self._cached_replicate_seeds()
        out: List[dict] = []
        for idx, trial_seed in enumerate(self._replicate_seeds(n)):
            if idx in done:
                continue
            if subset is not None and idx not in cached:
                self.log.warning("[%s] --combiner-heads: replicate %d has no cached embeddings, skipped", self.stage, idx)  # type: ignore[attr-defined]
                continue
            tag = checkpoint_layout.replicate_tag(self.stage, idx, trial_seed)  # type: ignore[attr-defined]
            # checkpoints/{corpus}/{tag}/: load_transformer_checkpoint reads the corpus off the path
            spec_dir = checkpoint_layout.replicate_dir(paths.CHECKPOINTS_DIR, corpus, self.stage, idx, trial_seed)  # type: ignore[attr-defined]
            combiner_dir = (
                spec_dir if subset is None else spec_dir / ("combiner_" + "-".join(subset))
            )
            resumed = subset is not None or self._resumed_replicate() == (idx, trial_seed)
            _reset_peak_vram(device)
            t0 = time.perf_counter()
            for h in heads:
                if resumed and self._specialist_on_disk(spec_dir, h, specialist_hp[h]):
                    continue
                if subset is not None:
                    raise FileNotFoundError(
                        f"--combiner-heads trains no specialist: {spec_dir} lacks {h}"
                    )
                model, metrics, request = self._train_copy(specialist_hp[h], trial_seed, runtime, h)
                self._save_copy(
                    model,
                    specialist_hp[h],
                    metrics,
                    request,
                    spec_dir / checkpoint_layout.specialist_name(h),
                )
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            cache_root = paths.ENSEMBLE_DATA / "replicates" / tag
            transformer_worker.build_embedding_cache(
                corpus, family, device, checkpoint_dir=spec_dir, out_root=cache_root
            )
            combiner_context = TrialContext(
                family=family,
                corpus=corpus,
                n_epochs=int(getattr(launch.args, "combiner_n_epochs", 0) or 1),
                sample_n=0,
                strat_col="",
                device=device,
                runtime=runtime,
                checkpoint_dir=combiner_dir,
                ensemble_cache_root=cache_root,
            )
            pool: List[transformer_worker.PoolEntry] = []
            transformer_worker.run_ensemble_trial(
                TrialRequest(TrialHyperparams.from_dict(combiner_hp), combiner_context, trial_seed),
                pool=pool,
            )
            if not pool:
                self.log.warning("[%s] replicate %d: combiner was not saved", self.stage, idx)  # type: ignore[attr-defined]
                continue
            test_metrics, predictions = model_test_scoring.evaluate_ensemble_on_test(
                family,
                corpus,
                pool[0].path,
                device,
                return_predictions=True,
                cache_root=cache_root,
                specialist_dir=spec_dir,
            )
            cost_metrics = (
                {}
                if resumed
                else {"elapsed_seconds": time.perf_counter() - t0, **_peak_vram_metrics(device)}
            )
            out.append(
                self._log_replicate(
                    idx=idx,
                    resumed=resumed,
                    source=source,
                    arch_tag="independent",
                    trial_seed=trial_seed,
                    runtime=runtime,
                    metrics=test_metrics,
                    predictions=predictions,
                    create_run_kwargs={
                        "model_family": f"{family}-ensemble",
                        "model_name": family,
                        "ensemble_members": family,
                    },
                    cost_metrics=cost_metrics,
                )
            )
        return out
