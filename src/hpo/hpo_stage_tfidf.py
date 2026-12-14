"""
TF-IDF HPO stages TF1Stage/TF2Stage/TF3Stage/TF4Stage (codes tf1/tf2/tf3/tf4; per-head
independent classical pipelines), and the tf4-shaped test scoring the two TF-IDF arms
(src/hpo/tfidf_arms.py) log alike (score_and_log): one corpus-level eval run plus one
promote__<head> child per target with test__* metrics, the final_model and the test and
validation predictions artifacts, built from the same per-target pieces as TF4Stage.

Their shared step methods are TfidfHPOStage (src/hpo/tfidf_stage_base.py); src/schema/hpo_stage.py
holds the registry base, src/hpo/hpo_stage_transformer.py the transformer-family stages. Every
search stage logs one MLflow parent per (corpus, head, model), created fresh for each pass.
"""

import hashlib
import io
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Mapping, Optional, Sequence

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.config import etl as ec
from src.evaluation import scoring as eval_
from src.evaluation import model_predictions, scoring_pr_curves
from src.hpo import hpo_config_selection
from src.model import tfidf_model
from src.schema import checkpoint_layout
from src.schema import mlflow_naming as mlflow_schema
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.hp_registry import PRIOR_STAGE, SEED_BOUND
from src.schema.hpo_stage import PARENT_RUN_SAMPLE_ABS_PARAM
from src.hpo.tfidf_stage_base import TfidfHPOStage
from src.tracking import mlflow_db, mlflow_logging, model_footprint
from utils import logging_setup
from utils.paths import CHECKPOINTS_DIR, FIG_DIR

_TFIDF = mlflow_schema.FAMILY_TFIDF


class TF1Stage(TfidfHPOStage):
    """Phase 1: broad RandomizedSearch on a stratified sample."""

    family: ClassVar[str] = _TFIDF
    stage: ClassVar[str] = "tf1"

    # pylint: disable-next=too-many-locals
    def run(self) -> None:
        """Broad RandomizedSearch per (model, head) over a stratified sample of
        corpus, logging each search's CV trials to MLflow."""
        log = logging_setup.model_logger
        args = self._parse_kwargs()

        log.info(
            "Pass start  dataset=%s  seed=%d  sample_frac=%.2f  n_trials=%d",
            args.corpus,
            args.seed,
            args.sample_frac,
            args.n_trials,
        )
        if args.fixed_params:
            log.info("Fixed params: %s", args.fixed_params)

        client = self._mlflow_client()
        lang_scope = mlflow_schema.LANG_ALL
        setup = self._corpus_setup(args)

        # sample_abs: the row count this pass drew from (a transformer parent's --sample-n)
        parent_params: Dict[str, object] = {
            "n_trials": args.n_trials,
            "cv_splits": args.cv_splits,
            "seed": args.seed,
            "sample_prc": args.sample_frac,
            PARENT_RUN_SAMPLE_ABS_PARAM: setup.sample_abs,
        }
        parent_params.update(mlflow_schema.run_override_params(fixed=args.fixed_params or {}))

        elapsed = 0.0
        for model in self._build_models(args.drop_models):
            model_name = model.name
            distributions, _ = tfidf_model.resolve_distributions(
                model, prior_candidates=None, top_k=None, fixed_params=args.fixed_params
            )

            for head in args.label_cols:
                sample = self._head_data(
                    setup.ds, head, args.sample_frac, args.seed, args.cv_splits
                )
                if sample is None:
                    continue

                # One parent per (model, head), head tag on the parent: the tree stays
                # exactly two levels deep (parent -> trial__NNN), as every query assumes.
                parent_run_id, tags = self._stage_run_context(
                    client, args, model_name, head, lang_scope
                )

                lang_dist = self._lang_distribution(sample.s_lang, setup.lang_vocab)
                self._log_head_sample(head, args.corpus, sample, lang_dist)

                cv = self._cv_splitter(args)

                with mlflow.start_run(run_id=parent_run_id):
                    mlflow.set_tag("lang", lang_scope)
                    mlflow.log_params(parent_params)
                    mlflow.log_params(
                        {
                            f"{mlflow_schema.RUN_PARAM_PREFIX}search_space": ",".join(
                                sorted(distributions)
                            )
                        }
                    )
                    mlflow.log_metrics(setup.corpus_lang_dist)

                    result, elapsed = self._run_phase_search(
                        sample.s_texts,
                        sample.s_labels,
                        distributions,
                        model,
                        cv,
                        args.n_trials,
                        args.n_jobs,
                        args.seed,
                        args.corpus,
                        head,
                        phase=1,
                    )
                    mlflow.log_metrics(
                        {
                            # per-head sampled count: not sample_abs / n_heads (own
                            # valid rows, possibly raised fraction for a rare class)
                            **self._sample_dist_metrics(sample),
                            "elapsed_seconds": elapsed,
                            **self._baseline_metrics(sample.s_labels, head, lang_scope),
                            **self._as_dist_metrics(lang_dist),
                            **eval_.distribution_metrics(sample.s_labels, "dist__label_"),
                        }
                    )
                    self._log_lang_metrics(sample, model, result, cv, head, setup.lang_vocab)

                    self._log_candidate_children(
                        result, args.seed, args.cv_splits, tags, language_tag=setup.ds.language_tag
                    )

        log.info(
            "Pass complete  dataset=%s  seed=%d  elapsed=%.1fs", args.corpus, args.seed, elapsed
        )


class TF2Stage(TfidfHPOStage):
    """Phase 2: IQR-narrowed search on a larger sample.

    Real implementation, moved from the former run_s2_pass (the wrapper has since
    been deleted: callers/tests use this class directly).
    """

    family: ClassVar[str] = _TFIDF
    stage: ClassVar[str] = "tf2"

    # pylint: disable-next=too-many-locals,too-many-branches
    def run(self) -> None:
        """IQR-narrowed RandomizedSearch per (model, head) over a larger sample
        than tf1, logging each search's CV trials to MLflow."""
        log = logging_setup.model_logger
        args = self._parse_kwargs()

        log.info(
            "Pass start  dataset=%s  seed=%d  sample_frac=%.2f  n_trials=%d  top_k=%s",
            args.corpus,
            args.seed,
            args.sample_frac,
            args.n_trials,
            args.top_k,
        )
        if args.fixed_params:
            log.info("Fixed params: %s", args.fixed_params)
        if args.drop_params:
            log.info("Dropped params: %s", args.drop_params)
        if args.clip_ranges:
            log.info("Clipped ranges: %s", args.clip_ranges)
        proposed_bounds = args.proposed_bounds or {}
        if proposed_bounds:
            log.info(
                "Proposed bounds from %s: %d (head, model) cell(s) — %s",
                args.proposed_bounds_path,
                len(proposed_bounds),
                ", ".join(f"{h or '*'}/{m or '*'}" for h, m in sorted(proposed_bounds)),
            )

        lang_scope = mlflow_schema.LANG_ALL
        client = self._mlflow_client()
        models = self._build_models(args.drop_models)
        prior_results = args.prior_results or {}
        setup = self._corpus_setup(args)

        for head in args.label_cols:
            sample = self._head_data(setup.ds, head, args.sample_frac, args.seed, args.cv_splits)
            if sample is None:
                continue

            if np.unique(sample.s_labels).size < 2:
                log.info(
                    "Skipping head '%s': sample has only 1 class — increase --sample_frac",
                    head,
                )
                continue

            lang_dist = self._lang_distribution(sample.s_lang, setup.lang_vocab)
            self._log_head_sample(head, args.corpus, sample, lang_dist)

            cv = self._cv_splitter(args)

            for model in models:
                key = (head, model.name)
                candidates = prior_results.get(key)

                if not candidates:
                    log.warning(
                        "No phase 1 results for (%s, %s) — falling back to standard distributions",
                        head,
                        model.name,
                    )
                else:
                    log.info(
                        "(%s, %s): IQR-narrowed distributions from %d pooled phase 1 candidates "
                        "(top_k=%s, fixed=%d, dropped=%d, clipped=%d)",
                        head,
                        model.name,
                        len(candidates),
                        args.top_k,
                        len(args.fixed_params or {}),
                        len(args.drop_params or ()),
                        len(args.clip_ranges or {}),
                    )

                # Reporter-resolved bounds first; a file/CLI proposed bound for this cell wins
                # over them, --clip_ranges over both (inside resolve_distributions).
                tf_inherited = (
                    hpo_config_selection.resolve_tfidf_overrides(
                        args.prior_trial_frames,
                        PRIOR_STAGE["tf2"],
                        args.corpus,
                        head,
                        model.name,
                    )
                    if args.prior_trial_frames is not None
                    else None
                )
                cell_bounds = {
                    **(tf_inherited.continuous_bounds if tf_inherited else {}),
                    **proposed_bounds.get(key, {}),
                }
                distributions, dist_summary = tfidf_model.resolve_distributions(
                    model,
                    prior_candidates=candidates,
                    top_k=args.top_k,
                    iqr=True,
                    fixed_params=args.fixed_params,
                    drop_params=args.drop_params,
                    clip_ranges=args.clip_ranges,
                    proposed_bounds=cell_bounds,
                    discrete_overrides=tf_inherited.discrete_overrides if tf_inherited else None,
                    fixed_continuous=tf_inherited.fixed_continuous if tf_inherited else None,
                )
                for param, desc in dist_summary.items():
                    log.info("  %s → %s", param, desc)

                model_short = model.name

                # one parent per (model, head), the grain of tf1/tf3
                parent_run_id, _child_tags = self._stage_run_context(
                    client, args, model_short, head, lang_scope
                )

                with mlflow.start_run(run_id=parent_run_id):
                    mlflow.set_tag("lang", lang_scope)
                    _p_params: dict = {
                        "n_trials": args.n_trials,
                        "cv_splits": args.cv_splits,
                        "seed": args.seed,
                        "sample_prc": args.sample_frac,
                        PARENT_RUN_SAMPLE_ABS_PARAM: setup.sample_abs,
                        "top_k": args.top_k,
                    }
                    _p_params.update(
                        mlflow_schema.run_override_params(
                            fixed=args.fixed_params or {},
                            clipped=args.clip_ranges or {},
                            dropped=sorted(args.drop_params or ()),
                        )
                    )
                    mlflow.log_params(_p_params)
                    mlflow.log_metrics(setup.corpus_lang_dist)

                    # Provenance: the bounds file that steered this run, if any; the bounds
                    # actually applied are logged as run__bound_* params below.
                    info_tags: dict = {
                        "proposed_bounds_file": str(args.proposed_bounds_path or ""),
                    }
                    info_tags.update({f"dist__{k}": v for k, v in dist_summary.items()})
                    if tf_inherited is not None:
                        info_tags.update(tf_inherited.tags)
                        mlflow.log_params(tf_inherited.params)
                        mlflow.log_metrics(tf_inherited.metrics)
                    mlflow.set_tags(info_tags)

                    result, elapsed = self._run_phase_search(
                        sample.s_texts,
                        sample.s_labels,
                        distributions,
                        model,
                        cv,
                        args.n_trials,
                        args.n_jobs,
                        args.seed,
                        args.corpus,
                        head,
                        phase=2,
                    )

                    # the bounds actually applied for this (head, model)
                    _overrides = {**cell_bounds, **(args.clip_ranges or {})}
                    _applied = {
                        p: (lo, hi) for p, (lo, hi) in _overrides.items() if p in distributions
                    }
                    if _applied:
                        mlflow.log_params(mlflow_schema.run_override_params(bounds=_applied))
                    mlflow.log_metrics(
                        {
                            **mlflow_schema.scoped_metrics(result.best_scores, head, lang_scope),
                            mlflow_schema.metric_key(
                                "f1", head, lang_scope, mlflow_schema.AGG_STD
                            ): result.best_std,
                            "elapsed_seconds": elapsed,
                            **self._sample_dist_metrics(sample),
                            "n_p1_candidates": float(len(candidates) if candidates else 0),
                            **self._baseline_metrics(sample.s_labels, head, lang_scope),
                            **self._as_dist_metrics(lang_dist),
                            **eval_.distribution_metrics(sample.s_labels, "dist__label_"),
                        }
                    )
                    self._log_lang_metrics(sample, model, result, cv, head, setup.lang_vocab)

                    self._log_candidate_children(
                        result,
                        args.seed,
                        args.cv_splits,
                        _child_tags,
                        model,
                        args.drop_params,
                        language_tag=setup.ds.language_tag,
                    )

        log.info("Pass complete  dataset=%s  seed=%d", args.corpus, args.seed)


class TF3Stage(TfidfHPOStage):
    """Phase 3: tight final search on full data, CV-only selection, save.

    Trains on the full train split and picks the winning model family purely from
    CV evidence (stability-adjusted within-pass score, and cross-seed-pass
    agreement), mirroring sh3/uh3. Does not touch the test split; that is tf4's job,
    so nobody steering --fixed_params/--clip_ranges between passes sees test scores.

    Logs the search result directly onto the (head, model) parent run, which is also
    the run the winner's manifest names.
    """

    family: ClassVar[str] = _TFIDF
    stage: ClassVar[str] = "tf3"

    # pylint: disable-next=too-many-locals,too-many-statements
    def run(self) -> None:
        """Tight final RandomizedSearch on the full train split, picking the
        winning model per head purely from CV evidence: does not touch test."""
        log = logging_setup.model_logger
        args = self._parse_kwargs()

        lang_scope = mlflow_schema.LANG_ALL

        log.info(
            "Phase 3 start  dataset=%s  seed=%d  n_trials=%d", args.corpus, args.seed, args.n_trials
        )
        if args.fixed_params:
            log.info("Fixed params: %s", args.fixed_params)
        if args.drop_params:
            log.info("Dropped params: %s", args.drop_params)

        train_ds = self._load_train_dataset(args.corpus)
        models = self._build_models(args.drop_models)
        client = self._mlflow_client()
        prior_results = args.prior_results or {}

        if args.drop_models:
            log.info("Dropped model families: %s", args.drop_models)

        summary: List[dict] = []

        for head in args.label_cols:
            sample = self._head_data(train_ds, head, None, args.seed, args.cv_splits)
            if sample is None:
                log.info("Skipping non-trainable head '%s'", head)
                continue

            n_classes = int(np.unique(sample.s_labels).size)
            log.info(
                "Head '%s': train=%d  classes=%d",
                head,
                len(sample.s_texts),
                n_classes,
            )

            cv = self._cv_splitter(args)
            head_results: List[dict] = []

            for model in models:
                key = (head, model.name)
                candidates = prior_results.get(key)

                if not candidates:
                    log.warning(
                        "No phase 2 results for (%s, %s) — falling back to standard distributions",
                        head,
                        model.name,
                    )
                else:
                    log.info(
                        "(%s, %s): tight distributions from %d pooled phase 2 candidates",
                        head,
                        model.name,
                        len(candidates),
                    )
                tf_inherited = (
                    hpo_config_selection.resolve_tfidf_overrides(
                        args.prior_trial_frames,
                        PRIOR_STAGE["tf3"],
                        args.corpus,
                        head,
                        model.name,
                    )
                    if args.prior_trial_frames is not None
                    else None
                )
                cell_bounds = {
                    **(tf_inherited.continuous_bounds if tf_inherited else {}),
                    **(args.proposed_bounds or {}).get(key, {}),
                }
                distributions, dist_summary = tfidf_model.resolve_distributions(
                    model,
                    prior_candidates=candidates,
                    top_k=args.top_k,
                    iqr=False,
                    fixed_params=args.fixed_params,
                    drop_params=args.drop_params,
                    clip_ranges=args.clip_ranges,
                    proposed_bounds=cell_bounds,
                    discrete_overrides=tf_inherited.discrete_overrides if tf_inherited else None,
                    fixed_continuous=tf_inherited.fixed_continuous if tf_inherited else None,
                )
                for param, desc in dist_summary.items():
                    log.info("  %s → %s", param, desc)

                model_short = model.name
                worker_seed = (args.seed + hash(model.name)) % SEED_BOUND

                # One parent per (model, head), same grain as tf1/tf2.
                run_id, _child_tags = self._stage_run_context(
                    client, args, model_short, head, lang_scope
                )

                with mlflow.start_run(run_id=run_id):
                    mlflow.set_tags(
                        {
                            **_child_tags,
                            "phase2_source": args.prior_source or "",
                            **(tf_inherited.tags if tf_inherited else {}),
                        }
                    )
                    mlflow.log_params(
                        {
                            # `seed`: the parent key tf1/tf2 log; `trial__seed`: the dist__
                            # backfill reads it
                            "seed": args.seed,
                            "trial__seed": args.seed,
                            "n_trials": args.n_trials,
                            "cv_splits": args.cv_splits,
                            "top_k": args.top_k,
                            **mlflow_schema.run_override_params(
                                fixed=args.fixed_params or {},
                                dropped=sorted(args.drop_params or ()),
                            ),
                            **(tf_inherited.params if tf_inherited else {}),
                        }
                    )
                    if tf_inherited is not None:
                        mlflow.log_metrics(tf_inherited.metrics)

                    result, elapsed = self._run_phase_search(
                        sample.s_texts,
                        sample.s_labels,
                        distributions,
                        model,
                        cv,
                        args.n_trials,
                        args.n_jobs,
                        worker_seed,
                        args.corpus,
                        head,
                        phase=3,
                        refit=True,
                    )

                    pipeline = result.search.best_estimator_

                    # No support__ here, deliberately: tf1/tf2 log it beside their per-language
                    # CV scores (_log_lang_metrics), tf3 logs none, and nothing reads it.
                    mlflow.log_metrics(
                        {
                            **mlflow_schema.scoped_metrics(result.best_scores, head, lang_scope),
                            mlflow_schema.metric_key(
                                "f1", head, lang_scope, mlflow_schema.AGG_STD
                            ): result.best_std,
                            "elapsed_seconds": elapsed,
                            "dist__train": float(len(sample.s_texts)),
                            "dist__classes": float(n_classes),
                            "n_p2_candidates": float(len(candidates) if candidates else 0),
                            **self._baseline_metrics(sample.s_labels, head, lang_scope),
                            **eval_.distribution_metrics(sample.s_labels, "dist__label_"),
                        }
                    )

                    self._log_candidate_children(
                        result,
                        worker_seed,
                        args.cv_splits,
                        _child_tags,
                        model,
                        args.drop_params,
                        language_tag=train_ds.language_tag,
                    )

                    # Family selection on mean - k*std across passes of (corpus, head, model),
                    # queried after this pass's metrics are logged, so it counts itself.
                    cross_pass_scores = mlflow_db.load_cross_pass_scores(
                        client,
                        args.experiment_id,
                        args.corpus,
                        head,
                        model_short,
                        stage=self.stage,
                        metric_key=mlflow_schema.metric_key("f1", head, lang_scope),
                    )
                    n_cross_pass = len(cross_pass_scores)
                    if n_cross_pass > 1:
                        # between-pass variance: CV-fold and search-draw noise together
                        cross_pass_mean = float(np.mean(cross_pass_scores))
                        cross_pass_std = float(np.std(cross_pass_scores))
                    else:
                        # one pass so far: its own within-pass std keeps the penalty
                        cross_pass_mean = result.best_score
                        cross_pass_std = result.best_std
                    cross_pass_key = cross_pass_mean - tfidf_model.STABILITY_K * cross_pass_std
                    mlflow.log_metric("n_cross_pass", float(n_cross_pass))

                    log.info(
                        "(%s, %s): CV macro-F1=%.4f ± %.4f  cross-pass(n=%d)=%.4f",
                        head,
                        model.name,
                        result.best_score,
                        result.best_std,
                        n_cross_pass,
                        cross_pass_key,
                    )

                    head_results.append(
                        {
                            "model_name": model.name,
                            "cv_macro_f1": result.best_score,
                            "cv_macro_f1_std": result.best_std,
                            "cross_pass_score": cross_pass_key,
                            "n_cross_pass": n_cross_pass,
                            "pipeline": pipeline,
                            # the (head, model) parent: the winner's manifest names it
                            "run_id": run_id,
                        }
                    )

            if not head_results:
                log.warning("No results for head '%s' — nothing to save", head)
                continue

            best = max(head_results, key=lambda r: r["cross_pass_score"])
            log.info(
                "Best for '%s': %s  CV=%.4f ± %.4f  cross-pass(n=%d)=%.4f",
                head,
                best["model_name"],
                best["cv_macro_f1"],
                best["cv_macro_f1_std"],
                best["n_cross_pass"],
                best["cross_pass_score"],
            )

            # A dated file per tf3 pass plus best_{head}.pkl, the copy tf4 reads (verified by
            # its manifest); serialised first, since the dated name fingerprints the bytes.
            buf = io.BytesIO()
            joblib.dump(best["pipeline"], buf)
            pipeline_bytes = buf.getvalue()
            fingerprint = hashlib.sha256(pipeline_bytes).hexdigest()
            ckpt_dir = CHECKPOINTS_DIR / args.corpus / _TFIDF
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            solver = best["model_name"].replace("_", "-")
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            stem = f"{checkpoint_layout.tfidf_head_name(head)}__{timestamp}__{solver}"
            model_path = ckpt_dir / f"{stem}__{fingerprint[:10]}.pkl"
            model_path.write_bytes(pipeline_bytes)
            canonical = checkpoint_layout.tfidf_best_checkpoint(ckpt_dir, head)
            shutil.copy2(model_path, canonical)
            checkpoint_layout.write_checkpoint_manifest(canonical, best["run_id"], self.stage)
            log.info("Pipeline saved to %s -> %s", model_path, canonical)

            # the servable MLflow model is logged by TF4Stage, at evaluation time
            with mlflow.start_run(run_id=best["run_id"]):
                mlflow.set_tag(mlflow_schema.BEST_FOR_HEAD_TAG, head)

            summary.append(
                {
                    "head": head,
                    "best_model": best["model_name"],
                    "cv_macro_f1": best["cv_macro_f1"],
                    "cv_macro_f1_std": best["cv_macro_f1_std"],
                    "cross_pass_score": best["cross_pass_score"],
                    "n_cross_pass": best["n_cross_pass"],
                }
            )

        if summary:
            log.info(
                "\nSUMMARY\n%-24s  %-32s  %8s  %8s  %10s",
                "head",
                "best_model",
                "CV F1",
                "CV std",
                "cross-pass",
            )
            for row in summary:
                log.info(
                    "%-24s  %-32s  %.4f    %.4f    %.4f (n=%d)",
                    row["head"],
                    row["best_model"],
                    row["cv_macro_f1"],
                    row["cv_macro_f1_std"],
                    row["cross_pass_score"],
                    row["n_cross_pass"],
                )

        log.info("Phase 3 complete  dataset=%s  seed=%d", args.corpus, args.seed)


class TF4Stage(TfidfHPOStage):
    """Phase 4 (evaluation): score tf3's saved best-per-head pipelines on the held-out test split
    and promote each to a servable MLflow `final_model`.

    tf3 saves its winner per head as checkpoints/{corpus}/tfidf/best_{head}.pkl plus a
    best_{head}.manifest.json naming the producing run and the file's sha256; tf4 scores only a
    pipeline whose manifest verifies. Each head gets a nested promote__<head> child tagged
    best_for_head ("servable"; tf3's own best_for_head tag records the tf3->tf4 handoff), so the
    serving manifest names one run per head. tf4 is the only tf-idf stage that reads the test
    split; it also scores the phase-four validation slice, so soft voting never touches test.
    No refit happens here: tf3's RandomizedSearchCV refit already covers the whole train split."""

    family: ClassVar[str] = _TFIDF
    stage: ClassVar[str] = "tf4"

    # pylint: disable-next=too-many-locals
    def run(self) -> List[dict]:
        """Evaluate each head's verified tf3 pipeline on test and log a servable final_model
        artifact per head under a best_for_head-tagged child run."""
        log = logging_setup.model_logger
        kw = self.kwargs
        corpus = kw["corpus"]
        ckpt_dir = CHECKPOINTS_DIR / corpus / _TFIDF
        client = self._mlflow_client()
        test_ds = TFIDFDataset.load(corpus=corpus, split="test")
        train_ds = TFIDFDataset.load(corpus=corpus, split="train")
        val_rows = eval_.validation_row_ids(corpus)
        n_classes = ec.CORPUS_SPECS[corpus].head_classes
        # every head's test predictions, for the cross-head consistency rate
        test_predictions: Dict[str, dict] = {}

        eval_run_id = mlflow_logging.create_corpus_run(
            client,
            kw["experiment_id"],
            corpus,
            stage=self.stage,
            model_family=_TFIDF,
            model_name=_TFIDF,
        )
        results: List[dict] = []
        with mlflow.start_run(run_id=eval_run_id):
            for head in kw["label_cols"]:
                # no manifest, or a stale sha256: not traceable to its tf3 run, so not scored
                canonical = checkpoint_layout.tfidf_best_checkpoint(ckpt_dir, head)
                manifest = checkpoint_layout.read_checkpoint_manifest(canonical)
                if manifest is None:
                    log.warning(
                        "[tf4] head %s: %s has no valid verification manifest (missing, or its "
                        "sha256 no longer matches) — run tf3 for this head first",
                        head,
                        canonical,
                    )
                    continue
                try:
                    pipeline = joblib.load(canonical)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    log.warning("[tf4] could not load %s: %s", canonical, exc)
                    continue
                if len(test_ds.valid_indices(head)[0]) == 0:
                    log.warning("[tf4] head '%s': no valid test rows", head)
                    continue
                with_proba = hasattr(pipeline, "predict_proba")
                if not with_proba:
                    log.warning(
                        "[tf4] head %s: pipeline has no predict_proba — no probabilities "
                        "logged, so it can't take part in soft voting",
                        head,
                    )
                test_record, val_record, texts, langs = head_records(
                    pipeline, head, train_ds, test_ds, val_rows, n_classes[head], with_proba
                )
                test_predictions[head] = test_record
                head_metrics = eval_.head_test_metrics(
                    f"{_TFIDF}/{head}",
                    head,
                    test_record["y_true"],
                    test_record["y_pred"],
                    langs,
                    ec.GLOBAL_LANG_VOCAB,
                    logger=log,
                )
                eval_m: Dict[str, float] = {f"test__{k}": v for k, v in head_metrics.items()}
                # fig/, named by the evaluated model's sha256 so another model's curve never
                # overwrites this one; the PNG only stages the MLflow "plots" artifact
                png = FIG_DIR / f"{corpus}_{head}_{_TFIDF}_pr_curve_{manifest['sha256'][:10]}.png"
                pr_png = (
                    pr_curve(pipeline, head, texts, test_record["y_true"], langs, eval_m, png)
                    if with_proba
                    else None
                )
                try:
                    eval_m.update(
                        param_count=float(model_footprint.sklearn_param_count(pipeline)),
                        artefact_bytes=float(model_footprint.artefact_bytes(canonical)),
                    )
                except OSError as exc:
                    # a reporting metric, not a correctness one: an unreadable file must not
                    # abort the promotion, and a partial footprint would only confuse
                    log.warning("[tf4] could not compute footprint for head %s: %s", head, exc)
                promoted_run_id = log_promoted_head(
                    pipeline,
                    head,
                    tags=mlflow_logging.base_tags(
                        corpus, _TFIDF, self.stage, model_name=_TFIDF, head=head, best_for_head=head
                    ),
                    metrics=eval_m,
                    pr_png=pr_png,
                    records=(test_record, val_record),
                    corpus=corpus,
                    arch=_TFIDF,
                    family=_TFIDF,
                )
                results.append(
                    {
                        "arch": _TFIDF,
                        "head": head,
                        "model": f"{_TFIDF}/{head}",
                        "macro_f1": head_metrics[mlflow_schema.metric_key("f1", head)],
                        "run_id": promoted_run_id,
                    }
                )

            # Per-head pipelines, so the consistency rate is a cross-head metric on the eval run.
            consistency = eval_.consistency_test_metric(corpus, test_predictions)
            if consistency:
                mlflow.log_metrics(consistency)

        log.info("[tf4] evaluated %d head(s) on '%s' test split", len(results), corpus)
        return results


# ---------------------------------------------------------------------------
# tf4's per-target scoring pieces, reused by the TF-IDF arms
# ---------------------------------------------------------------------------


def head_records(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    pipeline: Pipeline,
    head: str,
    train_ds: TFIDFDataset,
    test_ds: TFIDFDataset,
    val_rows: np.ndarray,
    n_classes: int,
    with_proba: bool = True,
) -> tuple[dict, dict, list[str], np.ndarray]:
    """(test record, validation record, test texts, test language ids) of one target: y_true,
    y_pred, row_id and, `with_proba`, the probabilities expanded to the target's full class
    count."""
    idx, y_true = test_ds.valid_indices(head)
    texts = [test_ds.texts[i] for i in idx]
    test_record = {
        "y_true": y_true,
        "y_pred": pipeline.predict(texts),
        "row_id": np.asarray(idx, dtype=np.int64),
    }
    v_idx = val_rows[train_ds.labels[head][val_rows] != ec.ABSENT_LABEL]
    v_texts = [train_ds.texts[i] for i in v_idx]
    val_record = {
        "y_true": train_ds.labels[head][v_idx],
        "y_pred": pipeline.predict(v_texts),
        "row_id": v_idx,
    }
    if with_proba:
        for record, rec_texts in ((test_record, texts), (val_record, v_texts)):
            record["proba"] = eval_.expand_proba(
                pipeline.predict_proba(rec_texts), pipeline.classes_, n_classes
            )
    return test_record, val_record, texts, test_ds.lang_ids[idx]


def pr_curve(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    pipeline: Pipeline,
    head: str,
    texts: list[str],
    y_true: np.ndarray,
    langs: np.ndarray,
    eval_m: Dict[str, float],
    png: Path,
) -> Optional[Path]:
    """The PR curve of a multilingual target (more than one test language): its PR-AUC metrics
    go into `eval_m`, the figure to `png`. None when there is one language or the plot fails
    (a plotting failure must not fail the promotion)."""
    if len(np.unique(langs)) < 2:
        return None
    try:
        pr = scoring_pr_curves.plot_pr_curve(pipeline, head, texts, y_true, langs, ec.GLOBAL_LANG_VOCAB, png)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging_setup.model_logger.warning("PR curve failed for %s: %s", head, exc)
        return None
    eval_m[f"test__{mlflow_schema.metric_key('pr_auc', head)}"] = pr["macro_pr_auc"]
    for lang, auc in pr["per_lang_pr_auc"].items():
        eval_m[f"test__{mlflow_schema.metric_key('pr_auc', head, lang)}"] = auc
    return png


def log_promoted_head(  # pylint: disable=too-many-arguments
    pipeline: Pipeline,
    head: str,
    *,
    tags: Mapping[str, str],
    metrics: Mapping[str, float],
    pr_png: Optional[Path],
    records: tuple[dict, dict],
    corpus: str,
    arch: str,
    family: str,
) -> str:
    """The nested promote__<head> child of an open eval run: tags, test metrics, the PR plot,
    the servable final_model and the test and validation predictions artifacts. Returns its
    run id."""
    test_record, val_record = records
    with mlflow.start_run(run_name=f"promote__{head}", nested=True) as promoted:
        mlflow.set_tags(dict(tags))
        mlflow.log_metrics(dict(metrics))
        if pr_png is not None:
            mlflow.log_artifact(str(pr_png), artifact_path="plots")
        # cloudpickle: mlflow 3's default ("skops") refuses a pipeline holding types outside
        # its trust list (CalibratedClassifierCV internals, tfidf_model.ConvergenceTracking)
        mlflow.sklearn.log_model(pipeline, name="final_model", serialization_format="cloudpickle")
        model_predictions.log_predictions_artifact(
            {head: test_record}, corpus=corpus, arch=arch, family=family
        )
        model_predictions.log_predictions_artifact(
            {head: val_record}, corpus=corpus, arch=arch, family=family, split="val"
        )
        return promoted.info.run_id


# tags_for(**scope) -> an arm's tags for the tf4 stage (scope: model_name, head, best_for_head)
TagsFor = Callable[..., Dict[str, str]]


# ---------------------------------------------------------------------------
# the tf4-shaped test scoring of a TF-IDF arm (src/hpo/tfidf_arms.py)
# ---------------------------------------------------------------------------


def arm_head_metrics(
    model_name: str, head: str, test_record: Mapping[str, np.ndarray], langs: np.ndarray
) -> Dict[str, float]:
    """An arm's test__ macro/weighted F1, accuracy, the uninformed baselines and the
    per-language macro F1 of one target (languages with at least two test rows)."""
    y_true, y_pred = test_record["y_true"], test_record["y_pred"]
    metrics = eval_.evaluate(
        name=f"{model_name}/{head}", y_true=y_true, y_pred=y_pred, log=logging_setup.model_logger
    )
    baseline = eval_.compute_uninformed_baseline(y_true)
    key = mlflow_schema.metric_key
    out: Dict[str, float] = {
        f"test__{key('f1', head)}": float(metrics["macro_f1"]),
        f"test__{key('f1', head, agg='w')}": float(metrics["weighted_f1"]),
        f"test__{key('accuracy', head)}": float(metrics["accuracy"]),
        f"test__{key('accuracy', head, agg='bm')}": baseline["majority_accuracy"],
        f"test__{key('f1', head, agg='br')}": baseline["random_macro_f1"],
    }
    for lang_id in np.unique(langs):
        mask = langs == lang_id
        if mask.sum() < 2:
            continue
        lang = ec.GLOBAL_LANG_VOCAB.get(int(lang_id), f"lang_{lang_id}")
        out[f"test__{key('f1', head, lang)}"] = float(
            f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)
        )
    return out


def score_and_log(  # pylint: disable=too-many-arguments,too-many-locals
    client: Any,
    experiment_id: str,
    corpus: str,
    *,
    arch: str,
    model_name: str,
    tags_for: TagsFor,
    pipelines: Mapping[str, Pipeline],
    paths: Mapping[str, Path],
    heads: Sequence[str],
    params: Optional[Mapping[str, str]] = None,
    metrics: Optional[Mapping[str, float]] = None,
) -> str:
    """An arm's tf4: score each target's fitted pipeline once on test (and on the phase-four
    validation slice, for voting) and log it like TF4Stage: one corpus-level eval run plus one
    promote__<head> child per target. The arm refits and saves its pipelines; the test split is
    read here and nowhere else in an arm. `params` / `metrics` go on the eval run (the
    selection's record). Returns the eval run id."""
    train_ds = TFIDFDataset.load(corpus=corpus, split="train")
    test_ds = TFIDFDataset.load(corpus=corpus, split="test")
    val_rows = eval_.validation_row_ids(corpus)
    n_classes = ec.CORPUS_SPECS[corpus].head_classes
    eval_run_id = client.create_run(
        experiment_id=experiment_id,
        run_name=mlflow_schema.corpus_run_name(corpus, model_name, "tf4"),
        tags=tags_for(model_name=model_name),
    ).info.run_id
    test_predictions: Dict[str, dict] = {}
    with mlflow.start_run(run_id=eval_run_id):
        if params:
            mlflow.log_params(dict(params))
        if metrics:
            mlflow.log_metrics(dict(metrics))
        for head in heads:
            pipeline = pipelines[head]
            test_record, val_record, texts, langs = head_records(
                pipeline, head, train_ds, test_ds, val_rows, n_classes[head]
            )
            test_predictions[head] = test_record
            eval_m = arm_head_metrics(model_name, head, test_record, langs)
            digest = checkpoint_layout.sha256_file(paths[head])[:10]
            pr_png = pr_curve(
                pipeline,
                head,
                texts,
                test_record["y_true"],
                langs,
                eval_m,
                FIG_DIR / f"{corpus}_{head}_{model_name}_pr_curve_{digest}.png",
            )
            eval_m.update(
                param_count=float(model_footprint.sklearn_param_count(pipeline)),
                artefact_bytes=float(model_footprint.artefact_bytes(paths[head])),
            )
            log_promoted_head(
                pipeline,
                head,
                tags=tags_for(model_name=model_name, head=head, best_for_head=head),
                metrics=eval_m,
                pr_png=pr_png,
                records=(test_record, val_record),
                corpus=corpus,
                arch=arch,
                family=model_name,
            )
        consistency = eval_.consistency_test_metric(corpus, test_predictions)
        if consistency:
            mlflow.log_metrics(consistency)
    return eval_run_id
