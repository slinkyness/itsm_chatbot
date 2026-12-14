"""
src/hpo/tfidf_stage_base.py: what the TF-IDF searches share.

- TfidfHPOStage: the step methods of the tf1-tf4 stages (src/hpo/hpo_stage_tfidf.py): dataset
  loading, model construction, stratified per-head sampling, the shared kwargs shape
  (_TFSearchArgs), the RandomizedSearchCV call and the candidate-trial logging tail. Every search
  stage logs one MLflow parent per (corpus, head, model) with its candidates as trial__NNN
  children, exactly two levels deep.
- The machinery of the two TF-IDF arms (src/hpo/tfidf_arms.py): the cached fold vectorizer,
  tf3's folds, one fold fit-and-score, the host-RAM floor, the cv_results shape
  mlflow_logging.log_candidate_trials reads, the search parent's logging tail, the trial table
  with its stability-adjusted pick, and the checkpoint save.

The tf4-shaped test scoring that TF4Stage and the arms log alike lives beside TF4Stage, in
src/hpo/hpo_stage_tfidf.py.
"""

from __future__ import annotations

import gc
import hashlib
import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import joblib
import mlflow
import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize

from src.config import etl as ec
from src.evaluation import scoring as eval_
from src.model import tfidf_model, tfidf_worker
from src.model.tfidf_model import TFIDFModel
from src.schema import checkpoint_layout
from src.schema import mlflow_naming as ms
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.hpo_report import TrialFrames
from src.schema.hpo_stage import HPOStage
from src.schema.training import TFIDFModelConfig, TFIDFRunConfig
from src.tracking import mlflow_logging
from utils import logging_setup

log = logging_setup.model_logger

BYTES_PER_GIB = 1024**3
# tf3's scorer set (tfidf_model.TFIDF_SCORING) plus the fit time every fold records
SCORERS: Tuple[str, ...] = tuple(tfidf_model.TFIDF_SCORERS)
FIT_TIME = "fit_time"


# ---------------------------------------------------------------------------
# TfidfHPOStage: the step methods of tf1-tf4
# ---------------------------------------------------------------------------


class _HeadSample(NamedTuple):
    """One head's training rows, from TfidfHPOStage._head_data (None there means "skip this
    head: no usable rows"). v_* hold every valid row, s_* the sampled subset (tf1/tf2); in the
    full-data case (tf3, sample_frac None) v_* and s_* are the same rows."""

    v_idx: np.ndarray
    v_labels: np.ndarray
    v_texts: List[str]
    v_lang: np.ndarray
    s_texts: List[str]
    s_labels: np.ndarray
    s_lang: np.ndarray
    # The fraction actually used: _min_viable_sample_frac raises the requested one when the
    # rarest class would otherwise be reduced to noise across the CV folds. 1.0 when nothing
    # was sampled.
    effective_frac: float = 1.0


class _TFSearchArgs(NamedTuple):
    """The kwargs shape of TF1Stage/TF2Stage/TF3Stage, populated once by
    TfidfHPOStage._parse_kwargs from what tfidf_hpo._run_stage passes. A field a stage does not
    use arrives at its default (tf1 gets no prior_results/top_k, tf3 no sample_frac)."""

    corpus: str
    label_cols: List[str]
    n_trials: int
    cv_splits: int
    seed: int
    n_jobs: int
    experiment_id: str
    sample_frac: Optional[float] = None
    drop_models: Optional[List[str]] = None
    fixed_params: Optional[Dict[str, object]] = None
    drop_params: Optional[set] = None
    clip_ranges: Optional[Dict[str, Tuple[float, float]]] = None
    proposed_bounds: Optional[Dict[Tuple[str, str], Dict[str, Tuple[float, float]]]] = None
    proposed_bounds_path: Optional[str] = None
    prior_results: Optional[Dict[Tuple[str, str], list]] = None
    prior_source: Optional[str] = None
    top_k: Optional[int] = None
    # Fetched once per (stage, corpus) by tfidf_hpo._run_stage and shared by every (head,
    # model) cell's hpo_config_selection.resolve_tfidf_overrides call: one Postgres round trip.
    prior_trial_frames: Optional[TrialFrames] = None


class _CorpusSetup(NamedTuple):
    """Dataset and corpus-level logging context of the sampling stages (tf1/tf2): the training
    set, its language distribution and the absolute row count a pass draws from. tf3 does not
    sample and loads its dataset directly."""

    ds: "TFIDFDataset"
    lang_vocab: dict
    corpus_lang_dist: Dict[str, float]
    sample_abs: int


class TfidfHPOStage(HPOStage):
    """Shared step methods of the TF-IDF stages: dataset loading, model construction, an MLflow
    client, the stratified per-head sampling, the shared kwargs shape and the candidate-trial
    logging tail."""

    def _load_train_dataset(self, corpus: str) -> TFIDFDataset:
        return TFIDFDataset.load(corpus=corpus, split="train")

    def _build_models(self, drop_models: Optional[List[str]]) -> list[TFIDFModel]:
        return tfidf_model.TFIDFModel.make_models_filtered(
            TFIDFModelConfig(),
            drop=tfidf_worker.expand_drop_models(drop_models or []),
        )

    def _parse_kwargs(self) -> _TFSearchArgs:
        """Unpack self.kwargs into the shared search-stage shape.

        Fields every search stage needs are read with kw["x"], so a missing or renamed key
        raises KeyError naming it at the top of .run(). Stage-optional fields are read with
        kw.get(...) and left at their raw value; their consumers (resolve_distributions,
        _build_models, _head_data, ...) normalise None/empty themselves.
        """
        kw = self.kwargs
        return _TFSearchArgs(
            corpus=kw["corpus"],
            label_cols=kw["label_cols"],
            n_trials=kw["n_trials"],
            cv_splits=kw["cv_splits"],
            seed=kw["seed"],
            n_jobs=kw["n_jobs"],
            experiment_id=kw["experiment_id"],
            sample_frac=kw.get("sample_frac"),
            drop_models=kw.get("drop_models"),
            fixed_params=kw.get("fixed_params"),
            drop_params=kw.get("drop_params"),
            clip_ranges=kw.get("clip_ranges"),
            proposed_bounds=kw.get("proposed_bounds"),
            proposed_bounds_path=kw.get("proposed_bounds_path"),
            prior_results=kw.get("prior_results"),
            prior_source=kw.get("prior_source"),
            top_k=kw.get("top_k"),
            prior_trial_frames=kw.get("prior_trial_frames"),
        )

    @staticmethod
    def _min_viable_sample_frac(
        valid_labels: np.ndarray, n_splits: int, min_per_class_per_fold: int = 2
    ) -> float:
        """
        Smallest ``sample_frac`` that leaves the rarest class enough rows to
        stratify meaningfully across ``n_splits`` CV folds.

        StratifiedShuffleSplit preserves class proportions, not absolute counts: a rare class
        can still be reduced to ~1 row per fold after sampling, which runs but is noise rather
        than a usable per-fold estimate.
        """
        counts = np.bincount(valid_labels.astype(np.int64))
        counts = counts[counts > 0]
        if len(counts) == 0:
            return 1.0
        rarest = int(counts.min())
        required = (min_per_class_per_fold * n_splits) / rarest
        # Clamp below 1.0, not at it - the caller feeds this into
        # StratifiedShuffleSplit(test_size=1.0-effective_frac, ...), which requires
        # a strictly positive test_size.
        return float(min(0.99, required))

    def _stratified_head_sample(
        self,
        ds: "TFIDFDataset",
        head: str,
        sample_frac: float,
        seed: int,
        n_splits: int = 1,
    ) -> Optional[_HeadSample]:
        """Trainability check + stratified sampling over the full dataset (TFIDFDataset's
        is_trainable/valid_indices). None when the head has no usable rows. Called by
        _head_data when sample_frac is not None."""
        if not ds.is_trainable(head):
            log.info("Skipping head '%s': not trainable (see TFIDFDataset.is_trainable)", head)
            return None

        v_idx, v_labels = ds.valid_indices(head)
        v_texts = [ds.texts[i] for i in v_idx]
        v_lang = ds.lang_ids[v_idx]

        effective_frac = max(sample_frac, self._min_viable_sample_frac(v_labels, n_splits))
        if effective_frac > sample_frac:
            log.info(
                "Head '%s': raised sample_frac %.3f -> %.3f — rarest class has too few rows "
                "at the configured fraction to stratify meaningfully across %d folds",
                head,
                sample_frac,
                effective_frac,
                n_splits,
            )

        sss = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - effective_frac, random_state=seed)
        s_idx, _ = next(sss.split(v_texts, v_labels))
        s_texts = [v_texts[i] for i in s_idx]
        s_labels = v_labels[s_idx]
        s_lang = v_lang[s_idx]

        return _HeadSample(
            v_idx, v_labels, v_texts, v_lang, s_texts, s_labels, s_lang, effective_frac
        )

    def _head_data(
        self,
        ds: "TFIDFDataset",
        head: str,
        sample_frac: Optional[float],
        seed: int,
        cv_splits: int,
    ) -> Optional[_HeadSample]:
        """One head's training data, the single call site of every search stage.

        sample_frac=None (tf3: train on everything) returns every valid row for `head`, with
        v_*/s_* identical. A float (tf1/tf2) delegates to _stratified_head_sample. Returns None
        when the head has no usable rows either way.
        """
        if sample_frac is not None:
            return self._stratified_head_sample(ds, head, sample_frac, seed, n_splits=cv_splits)

        if not ds.is_trainable(head):
            log.info("Skipping head '%s': not trainable (see TFIDFDataset.is_trainable)", head)
            return None
        v_idx, v_labels = ds.valid_indices(head)
        v_texts = [ds.texts[i] for i in v_idx]
        v_lang = ds.lang_ids[v_idx]
        return _HeadSample(v_idx, v_labels, v_texts, v_lang, v_texts, v_labels, v_lang, 1.0)

    def _corpus_setup(self, args: _TFSearchArgs) -> _CorpusSetup:
        """Dataset load, corpus-level language distribution and sample_abs of a sampling pass
        (tf1/tf2), logged before the per-head loop starts."""
        ds = self._load_train_dataset(args.corpus)
        lang_vocab = ec.GLOBAL_LANG_VOCAB
        corpus_lang_dist = self._as_dist_metrics(self._lang_distribution(ds.lang_ids, lang_vocab))
        sample_abs = int(round((args.sample_frac or 0) * len(ds)))
        return _CorpusSetup(ds, lang_vocab, corpus_lang_dist, sample_abs)

    @staticmethod
    def _cv_splitter(args: _TFSearchArgs) -> StratifiedKFold:
        """StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed): the folds every
        search stage scores on."""
        return StratifiedKFold(n_splits=args.cv_splits, shuffle=True, random_state=args.seed)

    def _stage_run_context(
        self,
        client: mlflow.MlflowClient,
        args: _TFSearchArgs,
        model_name: str,
        head: str,
        lang: str,
    ) -> Tuple[str, Dict[str, str]]:
        """(parent_run_id, child_tags) for one (head, model) pair: its dedicated MLflow parent
        and the tags of its trial children."""
        parent_run_id = mlflow_logging.create_corpus_run(
            client,
            args.experiment_id,
            args.corpus,
            stage=self.stage,
            model_family=self.family,
            model_name=model_name,
            head=head,
        )
        tags = self._corpus_tags(args.corpus, head, lang, model_name, self.stage)
        return parent_run_id, tags

    @staticmethod
    def _log_head_sample(
        head: str, corpus: str, sample: _HeadSample, lang_dist: Dict[str, int]
    ) -> None:
        """The per-head "valid=... sample=... lang_dist=..." line of the sampling stages."""
        log.info(
            "Head '%s' on '%s': valid=%d  sample=%d  lang_dist=%s",
            head,
            corpus,
            len(sample.v_idx),
            len(sample.s_texts),
            lang_dist,
        )

    @staticmethod
    def _sample_dist_metrics(sample: _HeadSample) -> Dict[str, float]:
        """dist__sample/dist__valid/dist__sample_prc_effective of a sampling stage (tf1/tf2);
        tf3 does not sample and logs dist__train/dist__classes instead."""
        return {
            "dist__sample": float(len(sample.s_texts)),
            "dist__valid": float(len(sample.v_idx)),
            "dist__sample_prc_effective": float(sample.effective_frac),
        }

    @staticmethod
    def _as_dist_metrics(dist: Dict[str, int]) -> Dict[str, float]:
        """{dist__k: float(v)} from a _lang_distribution count dict."""
        return {f"dist__{k}": float(v) for k, v in dist.items()}

    @staticmethod
    def _lang_distribution(
        lang_ids: np.ndarray, lang_vocab: dict, prefix: str = "lang_"
    ) -> Dict[str, int]:
        """{prefix}{lang_code}: count, for corpus-level and per-sample language logging."""
        unique_langs, lang_counts = np.unique(lang_ids, return_counts=True)
        return {
            f"{prefix}{lang_vocab.get(int(l), str(int(l)))}": int(c)
            for l, c in zip(unique_langs, lang_counts)
        }

    @staticmethod
    # Each arg is a distinct RandomizedSearchCV/PhaseConfig knob shared by tf1-tf3.
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def _run_phase_search(
        texts: List[str],
        labels: np.ndarray,
        distributions: dict,
        model: "tfidf_model.TFIDFModel",
        cv: StratifiedKFold,
        n_trials: int,
        n_jobs: int,
        seed: int,
        corpus: str,
        head: str,
        phase: int,
        refit: bool = False,
    ) -> Tuple["tfidf_model.TFIDFRunResult", float]:
        """RandomizedSearchCV + PhaseConfig, the same for every search stage: tf1/tf2 search a
        sample with refit=False; tf3 refits the winner (refit=True) with its worker seed as both
        random_state and PhaseConfig.seed."""

        return tfidf_model.run_phase(
            texts,
            labels,
            TFIDFRunConfig(
                search=RandomizedSearchCV(
                    estimator=model.build(),
                    param_distributions=distributions,
                    n_iter=n_trials,
                    # Multi-metric: a TF-IDF trial logs the {f1, accuracy, recall} set every
                    # transformer trial logs, plus a per-fold convergence fraction. Selection
                    # and refit key on f1_macro alone (tfidf_model.PRIMARY_SCORER).
                    scoring=tfidf_model.TFIDF_SCORING,
                    cv=cv,
                    n_jobs=n_jobs,
                    # Stability-adjusted refit (mean - k*std), see tfidf_model.select_best_index.
                    refit=tfidf_model.select_best_index if refit else False,
                    error_score=0.0,
                    random_state=seed,
                ),
                tag=f"{corpus} | {head} | {model.name} | Phase {phase}",
                phase=phase,
                seed=seed,
            ),
        )

    @staticmethod
    def _corpus_tags(
        corpus: str, head: str, lang: str, model_name: str, stage: str
    ) -> Dict[str, str]:
        """MLflow tags of a tf-idf run: mlflow_logging.base_tags (the base every transformer run
        uses, arch included) plus the CPU device name."""
        tags = mlflow_logging.base_tags(
            corpus, ms.FAMILY_TFIDF, stage, model_name=model_name, head=head, lang=lang
        )
        tags["device_name"] = mlflow_logging.device_name(cuda=False)
        return tags

    @staticmethod
    def _log_lang_metrics(
        sample: _HeadSample,
        model: "tfidf_model.TFIDFModel",
        result: "tfidf_model.TFIDFRunResult",
        cv: StratifiedKFold,
        head: str,
        lang_vocab: dict,
    ) -> None:
        """Per-language scores over the SAME CV folds the search scored on: `cv` carries its own
        shuffle seed, so re-splitting reproduces the folds that produced the head's `__m` (see
        src.evaluation.scoring.per_language_cv_metrics)."""
        metrics = eval_.per_language_cv_metrics(
            texts=sample.s_texts,
            labels=sample.s_labels,
            lang_ids=sample.s_lang,
            pipeline=model.build().set_params(**result.best_params),
            cv=cv,
            head=head,
            lang_vocab=lang_vocab,
        )
        if metrics:
            mlflow.log_metrics(metrics)

    @staticmethod
    def _baseline_metrics(labels: np.ndarray, head: str, lang: str) -> Dict[str, float]:
        """Uninformed-baseline floor (majority accuracy, random macro F1) of one head's labels,
        so every CV macro-F1 a sweep decision rests on is anchored against chance. Closed-form
        from the label distribution. No `global` aggregate for tf-idf: it trains one
        independent pipeline per head (trial_frames._expected_metrics and
        mlflow_naming.resolve_target exclude `global` for this family)."""
        base = eval_.compute_uninformed_baseline(labels)
        return {
            ms.metric_key("accuracy", head, lang, "bm"): base["majority_accuracy"],
            ms.metric_key("f1", head, lang, "br"): base["random_macro_f1"],
        }

    def _log_candidate_children(
        self,
        result: "tfidf_model.TFIDFRunResult",
        seed: int,
        cv_splits: int,
        tags: Dict[str, str],
        model: Optional["tfidf_model.TFIDFModel"] = None,
        drop_params: Optional[set] = None,
        language_tag: bool = False,
    ) -> None:
        """Log every RandomizedSearchCV candidate as a nested trial__NNN child of the open
        parent run (the second and last level of the tree).

        `model` + `drop_params` log the pipeline default of every axis the search dropped
        (--drop_params) on each child, so those trials still carry the value they ran with."""
        mlflow_logging.log_candidate_trials(
            result.search.cv_results_,
            seed=seed,
            cv_splits=cv_splits,
            scorer_bases=tfidf_model.TFIDF_SCORERS,
            tags=tags,
            constant_params={
                **(model.pipeline_defaults(drop_params) if model and drop_params else {}),
                **ms.language_tag_params(language_tag),
            },
        )


# ---------------------------------------------------------------------------
# Fold vectorizer: TfidfVectorizer fitted on a CV fold's training texts, computed from a
# cached full-train count matrix, so a fold needs no re-tokenising
# ---------------------------------------------------------------------------


def _count_vectorizer(ngram_range: Tuple[int, int], analyzer: str = "word") -> CountVectorizer:
    """tfidf_model.TFIDFModel._tfidf's tokenisation, with no pruning; `analyzer` "char_wb" is
    the character n-gram arm's."""
    return CountVectorizer(
        ngram_range=ngram_range,
        analyzer=analyzer,
        strip_accents="unicode",
        dtype=np.float64,
    )


def _csr_bytes(m: sp.csr_matrix) -> int:
    return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)


class FoldVectorizer:
    """Full-train term counts per ngram_range, computed once; `fold` then reproduces
    TfidfVectorizer(**params).fit(texts[train]).transform(texts[rows]) exactly.

    Why it is exact: CountVectorizer sorts its vocabulary, so the vocabulary of a fold is the
    full vocabulary's columns with a training document frequency above zero, in the same
    order. Pruning (max_df/min_df, then the max_features most frequent) and the idf are then
    computed from the training rows alone, with sklearn's own formulas and the same argsort
    over the same arrays (VectorizerMixin._limit_features, TfidfTransformer.fit/transform)."""

    MAX_CACHED_FOLDS = 5  # one target's folds at tf3's cv_splits; run_search loops target-major

    def __init__(
        self,
        texts: Sequence[str],
        cache_folds: bool = False,
        max_counts_bytes: Optional[int] = None,
        analyzer: str = "word",
    ) -> None:
        self.texts = list(texts)
        # "word" (tf3, the shared arm) or "char_wb" (the character n-gram arm); the exactness
        # argument above holds for any CountVectorizer analyzer
        self.analyzer = analyzer
        self._counts: Dict[Tuple[int, int], sp.csr_matrix] = {}
        # count matrices beyond this many bytes evict the oldest ngram_range (the newest is always
        # kept): on linux_bugs the five ranges' matrices together outgrow the host's RAM
        self.max_counts_bytes = max_counts_bytes
        # with cache_folds, the matrices of the last vectorizer config per fold: per_target_c
        # scores many C values with one fixed vectorizer, so its folds are weighed once (off for
        # shared_c, where every candidate has its own vectorizer and the cache only costs RAM)
        self.cache_folds = cache_folds
        self._folds_key: Optional[Tuple[Any, ...]] = None
        self._folds: Dict[bytes, Tuple[sp.csr_matrix, List[sp.csr_matrix]]] = {}

    def counts(self, ngram_range: Tuple[int, int]) -> sp.csr_matrix:
        """Full-train term counts for one ngram_range: float64 CSR (n_texts, full vocabulary),
        columns in sorted vocabulary order; computed once and cached (see max_counts_bytes)."""
        key = tuple(ngram_range)
        if key not in self._counts:
            cv = _count_vectorizer(key, self.analyzer)  # type: ignore[arg-type]
            matrix = sp.csr_matrix(cv.fit_transform(self.texts))
            matrix.sort_indices()
            del cv  # the vocabulary dict is the large part; only the column order is needed
            self._counts[key] = matrix  # type: ignore[index]
            self._evict_counts(keep=key)
            gc.collect()
        return self._counts[key]  # type: ignore[index]

    def _evict_counts(self, keep: Tuple[int, ...]) -> None:
        if self.max_counts_bytes is None:
            return
        while (
            len(self._counts) > 1
            and sum(map(_csr_bytes, self._counts.values())) > self.max_counts_bytes
        ):
            oldest = next(k for k in self._counts if k != keep)
            del self._counts[oldest]

    def fold(
        self, params: Mapping[str, Any], train_rows: np.ndarray, other_rows: Sequence[np.ndarray]
    ) -> Tuple[sp.csr_matrix, List[sp.csr_matrix]]:
        """(train matrix, [matrix of each `other_rows`]) for one fold.

        `params` are the tfidf__* pipeline params (ngram_range, max_df, min_df, max_features,
        sublinear_tf); `train_rows` the int row indices of the fold's training texts and
        `other_rows` further index arrays (the fold's validation rows, a test set) weighed
        with the training vocabulary and idf. Each matrix is L2-normalised float64 CSR."""
        if not self.cache_folds:
            return self._weigh_fold(params, train_rows, other_rows)
        key = tuple(sorted((k, str(v)) for k, v in params.items()))
        if key != self._folds_key:
            self._folds_key, self._folds = key, {}
        rows_key = hashlib.sha1(
            b"|".join(
                np.ascontiguousarray(r, dtype=np.int64).tobytes() for r in (train_rows, *other_rows)
            )
        ).digest()
        if rows_key not in self._folds:
            # a new target's folds: drop the last one's
            if len(self._folds) >= self.MAX_CACHED_FOLDS:
                self._folds.clear()
            self._folds[rows_key] = self._weigh_fold(params, train_rows, other_rows)
        return self._folds[rows_key]

    def _weigh_fold(
        self, params: Mapping[str, Any], train_rows: np.ndarray, other_rows: Sequence[np.ndarray]
    ) -> Tuple[sp.csr_matrix, List[sp.csr_matrix]]:
        """`fold` without the cache: prune by the training rows' document frequencies
        (max_df/min_df, then max_features by term frequency), smooth idf, optional sublinear
        tf, L2 norm. Raises ValueError like TfidfVectorizer when pruning leaves nothing."""
        counts = self.counts(tuple(params["tfidf__ngram_range"]))  # type: ignore[arg-type]
        train = counts[train_rows]
        n_doc = train.shape[0]
        dfs = np.bincount(train.indices, minlength=train.shape[1])
        present = np.flatnonzero(dfs > 0)
        dfs_p = dfs[present]
        max_df, min_df = params["tfidf__max_df"], params["tfidf__min_df"]
        max_doc = max_df if isinstance(max_df, (int, np.integer)) else max_df * n_doc
        min_doc = min_df if isinstance(min_df, (int, np.integer)) else min_df * n_doc
        if max_doc < min_doc:
            raise ValueError("max_df corresponds to < documents than min_df")
        mask = (dfs_p <= max_doc) & (dfs_p >= min_doc)
        limit = params["tfidf__max_features"]
        if limit is not None and mask.sum() > limit:
            tfs = np.asarray(train[:, present].sum(axis=0)).ravel()
            mask_inds = (-tfs[mask]).argsort()[:limit]
            new_mask: np.ndarray = np.zeros(len(dfs_p), dtype=bool)
            new_mask[np.where(mask)[0][mask_inds]] = True
            mask = new_mask
        kept = present[mask]
        if len(kept) == 0:
            raise ValueError(
                "After pruning, no terms remain. Try a lower min_df or a higher max_df."
            )
        idf = np.log((n_doc + 1.0) / (dfs[kept].astype(np.float64) + 1.0)) + 1.0

        def weigh(m: sp.csr_matrix) -> sp.csr_matrix:
            m = sp.csr_matrix(m[:, kept], dtype=np.float64, copy=True)
            if params["tfidf__sublinear_tf"]:
                np.log(m.data, m.data)
                m.data += 1.0
            m.data *= idf[m.indices]
            return sp.csr_matrix(normalize(m, norm="l2", copy=False))

        return weigh(train), [weigh(counts[rows]) for rows in other_rows]


# ---------------------------------------------------------------------------
# Arm CV: tf3's folds, one fold fit-and-score, the host-RAM floor, cv_results
# ---------------------------------------------------------------------------


@dataclass
class HeadData:
    """One target's labelled train rows and its tf3 folds for one pass seed."""

    head: str
    rows: np.ndarray
    labels: np.ndarray
    folds: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


def head_data(ds: TFIDFDataset, heads: Sequence[str], cv_splits: int, seed: int) -> List[HeadData]:
    """tf3's folds: StratifiedKFold(cv_splits, shuffle=True, random_state=seed) on each target's
    own labelled rows and labels (TfidfHPOStage._cv_splitter), mapped back to dataset rows."""
    out = []
    for head in heads:
        if not ds.is_trainable(head):
            log.info("Skipping head '%s': not trainable", head)
            continue
        rows, labels = ds.valid_indices(head)
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
        folds = [(rows[tr], rows[te]) for tr, te in cv.split(np.zeros(len(rows)), labels)]
        out.append(HeadData(head, np.asarray(rows), np.asarray(labels), folds))
    return out


def fit_score(
    tail: Pipeline,
    x_train: sp.csr_matrix,
    y_train: np.ndarray,
    x_test: sp.csr_matrix,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """One fold: the pipeline steps after the vectorizer (scaler and classifier) fitted on the
    training fold and scored with tf3's scorer set on the held-out fold."""
    start = time.perf_counter()
    tail.fit(x_train, y_train)
    fit_time = time.perf_counter() - start
    y_pred = tail.predict(x_test)
    return {
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        ms.METRIC_CONVERGED: float(getattr(tail.named_steps["clf"], "converged_", True)),
        FIT_TIME: fit_time,
    }


def gib_bytes(gib: Optional[float]) -> Optional[int]:
    """A GiB budget from the CLI as bytes (None stays None)."""
    return None if gib is None else int(gib * BYTES_PER_GIB)


class LowMemory(RuntimeError):
    """Host RAM fell below the pass's floor: the pass stops and logs the trials it finished."""


def mem_available_bytes(path: Path = Path("/proc/meminfo")) -> Optional[int]:
    """MemAvailable in bytes, or None where there is no /proc/meminfo (not Linux)."""
    try:
        for line in path.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def memory_floor(min_free_bytes: int, read: Any = mem_available_bytes) -> Any:
    """A check that raises LowMemory once MemAvailable is below `min_free_bytes` (0 disables):
    the GPU queue shares the host's RAM, and a pass that swaps blocks it for hours."""

    def check() -> None:
        avail = read() if min_free_bytes > 0 else None
        if avail is not None and avail < min_free_bytes:
            raise LowMemory(
                f"MemAvailable {avail / BYTES_PER_GIB:.2f} GB "
                f"< {min_free_bytes / BYTES_PER_GIB:.2f} GB"
            )

    return check


def score_folds(
    vec: FoldVectorizer,
    hd: HeadData,
    y_all: np.ndarray,
    vectorizer_params: Mapping[str, Any],
    tail: Pipeline,
    check_memory: Any = None,
) -> Dict[str, np.ndarray]:
    """{scorer: array over folds} of one candidate on one target: each fold's vectorizer from
    `vec`, a fresh clone of `tail` fitted per fold. `check_memory` runs before every fold (it
    raises LowMemory to abandon the candidate)."""
    per_fold: Dict[str, List[float]] = {s: [] for s in (*SCORERS, FIT_TIME)}
    for train_rows, test_rows in hd.folds:
        if check_memory is not None:
            check_memory()
        x_train, (x_test,) = vec.fold(vectorizer_params, train_rows, [test_rows])
        scores = fit_score(clone(tail), x_train, y_all[train_rows], x_test, y_all[test_rows])
        for key, value in scores.items():
            per_fold[key].append(value)
    return {k: np.asarray(v, dtype=float) for k, v in per_fold.items()}


CandidateScores = Dict[str, Dict[str, np.ndarray]]  # {head: {scorer: array over folds}}


def score_sequence(
    label: str, candidates: Sequence[Mapping[str, Any]], score_one: Callable[[Any], CandidateScores]
) -> Tuple[List[CandidateScores], Optional[LowMemory], float]:
    """Scores the candidates in order with `score_one`: (finished scores, the LowMemory that
    stopped the sequence or None, the start time of the candidate it dropped)."""
    scores: List[CandidateScores] = []
    cand_start = time.perf_counter()
    for i, cand in enumerate(candidates):
        cand_start = time.perf_counter()
        try:
            scores.append(score_one(cand))
        except LowMemory as exc:
            return scores, exc, cand_start
        log.info(
            "[%s] trial %d/%d  f1=%.4f", label, i + 1, len(candidates),
            float(np.mean([s["f1_macro"].mean() for s in scores[-1].values()])),
        )
    return scores, None, cand_start


def cv_results(
    candidates: Sequence[Mapping[str, Any]], scores: Sequence[Mapping[str, Mapping[str, np.ndarray]]]
) -> Dict[str, Any]:
    """A RandomizedSearchCV-shaped cv_results_ over the candidates, for
    mlflow_logging.log_candidate_trials: each scorer's fold value is the mean over the targets
    scored (one target for a per-target cell), so mean/std are over folds, as in tf3."""
    out: Dict[str, Any] = {"params": [dict(c) for c in candidates]}
    for scorer in (*SCORERS, FIT_TIME):
        per_fold = np.asarray(
            [np.mean([s[h][scorer] for h in s], axis=0) for s in scores], dtype=float
        )
        if scorer == FIT_TIME:
            # summed over targets: the cost of one fold of the whole candidate
            totals = np.asarray([np.sum([s[h][scorer] for h in s], axis=0) for s in scores])
            out["mean_fit_time"], out["std_fit_time"] = totals.mean(axis=1), totals.std(axis=1)
            continue
        out[f"mean_test_{scorer}"] = per_fold.mean(axis=1)
        out[f"std_test_{scorer}"] = per_fold.std(axis=1)
    return out


def head_cv_results(
    scores: Sequence[Mapping[str, Mapping[str, np.ndarray]]]
) -> Dict[str, Dict[str, Any]]:
    """target -> that target's own cv_results_-shaped dict (fold mean/std per scorer, fit time
    of that target alone), for log_candidate_trials' per-target metrics on a `global` trial."""
    heads = list(scores[0]) if scores else []
    out: Dict[str, Dict[str, Any]] = {}
    for head in heads:
        res: Dict[str, Any] = {}
        for scorer in (*SCORERS, FIT_TIME):
            per_fold = np.asarray([s[head][scorer] for s in scores], dtype=float)
            prefix = "" if scorer == FIT_TIME else "test_"
            res[f"mean_{prefix}{scorer}"] = per_fold.mean(axis=1)
            res[f"std_{prefix}{scorer}"] = per_fold.std(axis=1)
        out[head] = res
    return out


# ---------------------------------------------------------------------------
# Arm MLflow: tags, the search parent, the trial table, checkpoints
# ---------------------------------------------------------------------------


def arm_tags(
    corpus: str, stage: str, arch: str, extra: Mapping[str, str], **scope: Optional[str]
) -> Dict[str, str]:
    """mlflow_logging.base_tags with the arm's arch and its own `extra` tags. base_tags derives
    arch from the stage (tf* -> tfidf); an arm's arch is not stage-derivable, like a voting
    run's."""
    tags = mlflow_logging.base_tags(corpus, ms.FAMILY_TFIDF, stage, **scope)
    tags[ms.TAG_ARCH] = arch
    tags.update(extra)
    return tags


@dataclass
class SearchRecord:
    """What one finished search cell logs on its parent: the candidates in evaluation order,
    the finished scores (a prefix of them), the parent params, the trial tags and constant
    params, the wall time, and the LowMemory stop with the dropped candidate's start time."""

    corpus: str
    head: str
    model_name: str
    seed: int
    cv_splits: int
    candidates: List[Dict[str, Any]]
    scores: List[Dict[str, Dict[str, np.ndarray]]]
    params: Dict[str, Any]
    tags: Dict[str, str]
    constant: Dict[str, str]
    elapsed: float
    n_rows: int
    low_memory: Optional[LowMemory] = None
    dropped_start: float = 0.0
    per_head_results: bool = False
    label: str = ""  # the log prefix, e.g. "multi_lang shared_c global"


def log_search_parent(client: Any, experiment_id: str, rec: SearchRecord) -> Optional[str]:
    """Create the cell's tf3 parent (ms.corpus_run_name) and log on it the params, the best
    candidate's f1 mean/std, the wall time and every finished candidate as a trial__NNN child.
    A candidate a low-memory stop dropped is logged as a FAILED trial (FINISHED-only readers
    skip it), so the count of censored configurations stays in MLflow. A cell with no finished
    candidate is terminated FAILED and returns None."""
    rec.tags["device_name"] = mlflow_logging.device_name(cuda=False)
    run_id = client.create_run(
        experiment_id=experiment_id,
        run_name=ms.corpus_run_name(rec.corpus, rec.model_name, "tf3", head=rec.head),
        tags=rec.tags,
    ).info.run_id
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(rec.params)
        if rec.scores:
            results = cv_results(rec.candidates[: len(rec.scores)], rec.scores)
            best = tfidf_model.select_best_index(results)
            mlflow.log_metrics(
                {
                    ms.metric_key("f1", rec.head): float(results["mean_test_f1_macro"][best]),
                    ms.metric_key("f1", rec.head, agg=ms.AGG_STD): float(
                        results["std_test_f1_macro"][best]
                    ),
                    "elapsed_seconds": rec.elapsed,
                    "dist__train": float(rec.n_rows),
                }
            )
            mlflow_logging.log_candidate_trials(
                results,
                seed=rec.seed,
                cv_splits=rec.cv_splits,
                scorer_bases=tfidf_model.TFIDF_SCORERS,
                tags=rec.tags,
                constant_params=rec.constant,
                head_cv_results=head_cv_results(rec.scores) if rec.per_head_results else None,
            )
            log.info(
                "[%s] pass done: %d trials in %.0f s, best f1=%.4f +- %.4f",
                rec.label, len(rec.scores), rec.elapsed,
                results["mean_test_f1_macro"][best], results["std_test_f1_macro"][best],
            )
        if rec.low_memory is not None:
            log.warning(
                "[%s] stopping the pass after %d/%d trials: %s",
                rec.label, len(rec.scores), len(rec.candidates), rec.low_memory,
            )
            dropped = {**rec.constant, **rec.candidates[len(rec.scores)]}
            mlflow_logging.log_trial_failure(
                {k: str(v) for k, v in dropped.items()},
                rec.low_memory,
                time.perf_counter() - rec.dropped_start,
                run_id,
                len(rec.scores),
                rec.seed,
                rec.corpus,
                model_family=ms.FAMILY_TFIDF,
                stage="tf3",
                head=rec.head,
                lang=ms.LANG_ALL,
                extra_tags=rec.tags,
            )
    if not rec.scores:
        client.set_terminated(run_id, "FAILED")
        return None
    return run_id


def trial_table(
    client: Any, experiment_id: str, filter_string: str, head: str, keys: Sequence[str]
) -> pl.DataFrame:
    """Every finished trial child matching `filter_string` that carries the head's f1 metric
    and every param in `keys`: run_id, parent_run_id, f1_m, f1_s and the params (stored-form
    strings)."""
    # pylint: disable-next=import-outside-toplevel
    from src.tracking.mlflow_db import search_all_runs

    runs = search_all_runs(
        client, experiment_id, f"{filter_string} AND attributes.status = 'FINISHED'"
    )
    key_m, key_s = ms.metric_key("f1", head), ms.metric_key("f1", head, agg=ms.AGG_STD)
    rows = [
        {
            "run_id": run.info.run_id,
            "parent_run_id": run.data.tags["mlflow.parentRunId"],
            "f1_m": run.data.metrics[key_m],
            "f1_s": run.data.metrics.get(key_s, 0.0),
            **{k: run.data.params[k] for k in keys},
        }
        for run in runs
        if "mlflow.parentRunId" in run.data.tags
        and key_m in run.data.metrics
        and all(k in run.data.params for k in keys)
    ]
    return pl.DataFrame(rows)


def stability_pick(table: pl.DataFrame) -> Dict[str, Any]:
    """The row of the trial with the best mean - STABILITY_K * std (ties: the smaller run id)."""
    return (
        table.with_columns(
            (pl.col("f1_m") - tfidf_model.STABILITY_K * pl.col("f1_s")).alias("_score")
        )
        .sort(["_score", "run_id"], descending=[True, False])
        .row(0, named=True)
    )


def save_checkpoints(
    out_dir: Path, pipelines: Mapping[str, Pipeline], parent_by_head: Mapping[str, str]
) -> Dict[str, Path]:
    """best_<head>.pkl + manifest per target under `out_dir`; the manifest names the tf3 parent
    of the selected trial, as tf3's do. Each pipeline is serialised to memory first, so a failed
    dump leaves no partial file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for head, pipeline in pipelines.items():
        path = checkpoint_layout.tfidf_best_checkpoint(out_dir, head)
        buf = io.BytesIO()
        joblib.dump(pipeline, buf)
        path.write_bytes(buf.getvalue())
        checkpoint_layout.write_checkpoint_manifest(path, parent_by_head[head], "tf3")
        paths[head] = path
    return paths
