"""
src/hpo/tfidf_arms.py: the two TF-IDF arms beside tf1-tf4, run through the tfidf_hpo CLI
(`python -m src.hpo.tfidf_hpo shared ...` / `... char ...`).

The shared arm (shared_*): one TF-IDF vectorizer config, fitted once on the train text and
shared by every target, with one fixed classifier family (multinomial logistic regression,
lbfgs) per target. tf4 differs from sh4 in three ways at once (a vectorizer config per target, a
solver per target, a tuning objective per target), while sh4 has one encoder, the same softmax
head per target and one config selected on the mean over targets. This arm changes one thing at
a time and completes the 2x2 (TF-IDF / transformer x shared / per target):

  * variant `shared_c`: the vectorizer AND one C, chosen jointly on the mean CV macro F1 across
    targets (`f1__global__all__m`, the sh selection metric);
  * variant `per_target_c`: the `shared_c` vectorizer kept, C tuned per target on that target's
    CV macro F1: how much of the tf4 gap is per-target tuning.

The character n-gram arm (char_*): each target's tf4 pipeline with its vectorizer switched from
word to character n-grams inside word boundaries (analyzer "char_wb"), the n-gram range searched
over CHAR_NGRAM_RANGES and the classifier's regularisation (C) re-searched over that target's
tf3 range; everything else is carried from the tf4 pipeline (solver, class weights, scaler,
calibration, min_df, max_df, max_features, sublinear_tf, accent stripping). The thesis motivates
the byte-level ByT5 by robustness to codes, misspellings and unseen words; this arm is the
cheapest test of sub-word features without a transformer (pre-registered in the dated plan in
docs/results: n-gram ranges, trial budget, selection rule, one test read per target).

Each arm logs to its own experiment (mlflow_naming.TFIDF_SHARED_EXPERIMENT /
TFIDF_CHAR_EXPERIMENT), outside EXPERIMENT_BY_FAMILY, keeps the stage codes (tf3 for the CV
search, tf4 for the test scoring) and carries its own arch (ARCH_TFIDF_SHARED plus a `variant`
tag / ARCH_TFIDF_CHAR plus an `analyzer` tag). Checkpoints go under
checkpoints/<corpus>/tfidf_shared/<variant>/ and checkpoints/<corpus>/tfidf_char/, never the
tf3/tf4 directory.

CV mirrors tf3: StratifiedKFold(cv_splits, shuffle=True, random_state=<pass seed>) per target on
that target's labels, a fresh seed per pass, tf3's scorer set and stability-adjusted selection
(mean - STABILITY_K * std over every finished trial of the cell). Each fold's vectorizer is
fitted on that fold's training texts only, from a cached full-train count matrix
(tfidf_stage_base.FoldVectorizer, exact against TfidfVectorizer). A pass logs only when it ends,
so passes are kept short (<= CHUNK_MAX trials).
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import polars as pl
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from src.hpo import hpo_config_selection
from src.hpo.hpo_stage_tfidf import score_and_log
from src.hpo.tfidf_stage_base import (
    BYTES_PER_GIB,
    CandidateScores,
    FoldVectorizer,
    HeadData,
    LowMemory,
    SearchRecord,
    arm_tags,
    gib_bytes,
    head_data,
    log_search_parent,
    memory_floor,
    save_checkpoints,
    score_folds,
    score_sequence,
    stability_pick,
    trial_table,
)
from src.model import tfidf_model
from src.schema import checkpoint_layout
from src.schema import mlflow_naming as ms
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.training import LogRegLBFGSConfig
from src.tracking import mlflow_logging
from src.tracking.mlflow_db import get_pg_connection
from src.tracking.trial_frames import load_trial_pair_raw
from utils import logging_setup
from utils.paths import CHECKPOINTS_DIR

log = logging_setup.model_logger

CHUNK_MAX = 50  # trials per pass: a pass logs only when it ends
EXIT_LOW_MEMORY = 3  # exit code of a search that ran out of host RAM before finishing any trial
_RANDOM_STATE_BOUND = 2**32  # np.random.RandomState accepts seeds below this

def _search_params(seed: int, cv_splits: int, n_done: int, n_requested: int) -> Dict[str, Any]:
    """The search-parent params both arms log beside their own."""
    return {
        "seed": seed,
        "trial__seed": seed,
        "cv_splits": cv_splits,
        "n_trials": n_done,
        "n_trials_requested": n_requested,
    }


def _check_chunk(n_trials: int) -> None:
    if n_trials > CHUNK_MAX:
        raise ValueError(f"a pass logs only at its end: keep n_trials <= {CHUNK_MAX}")


# ---------------------------------------------------------------------------
# Shared arm: one vectorizer for every target, logreg_lbfgs per target
# ---------------------------------------------------------------------------

SHARED_SOLVER = "logreg_lbfgs"
VARIANT_TAG = "variant"
VARIANTS: Tuple[str, ...] = ("shared_c", "per_target_c")
VECTORIZER_KEYS: Tuple[str, ...] = (
    "tfidf__ngram_range",
    "tfidf__max_features",
    "tfidf__min_df",
    "tfidf__max_df",
    "tfidf__sublinear_tf",
)
C_KEY = "clf__C"
# the tf3 lane's rule: a cell closes once the probe calls it settled with at least this many trials
SHARED_SETTLED_MIN = 250


def variant_model_name(variant: str) -> str:
    """The `model_name` of a variant's tf4 and raw-test runs: model_significance.compare_all keys a
    design on (arch, model_name), so the two variants stay two designs."""
    return f"tfidf_{variant}"


def shared_checkpoint_dir(corpus: str, variant: str, root: Optional[Path] = None) -> Path:
    """{root or CHECKPOINTS_DIR}/{corpus}/tfidf_shared/{variant}: the arm's best_<head>.pkl."""
    return (root if root is not None else CHECKPOINTS_DIR) / corpus / ms.ARCH_TFIDF_SHARED / variant


def cell_head(variant: str, head: str) -> str:
    """The `head` tag of a search cell: shared_c is one cell over every target (`global`),
    per_target_c one cell per target."""
    return ms.HEAD_GLOBAL if variant == "shared_c" else head


def shared_tags(corpus: str, stage: str, variant: str, **scope: Optional[str]) -> Dict[str, str]:
    """arm_tags with the shared arm's arch and its variant tag."""
    return arm_tags(corpus, stage, ms.ARCH_TFIDF_SHARED, {VARIANT_TAG: variant}, **scope)


class LogUniformInt:
    """Integer draws log-uniform on [lo, hi] (tf3's max_features axis is a discretised
    log-uniform one, see hpo_search_space's F5 note)."""

    def __init__(self, lo: float, hi: float) -> None:
        self.lo, self.hi = float(lo), float(hi)
        self._dist = loguniform(self.lo, self.hi)

    def rvs(self, random_state: Any = None) -> int:
        """One draw (scipy-distribution interface, so RandomizedSearchCV-style samplers work)."""
        return int(round(float(self._dist.rvs(random_state=random_state))))

    def __repr__(self) -> str:
        return f"LogUniformInt({self.lo:g}, {self.hi:g})"


@dataclass(frozen=True)
class SearchSpace:
    """Bounds per key; read from tf3's own trials so the arm searches the region tf3 searched.
    Continuous keys are (lo, hi); ngram_range/sublinear_tf the levels tf3 drew."""

    ngram_range: Tuple[Tuple[int, int], ...]
    sublinear_tf: Tuple[bool, ...]
    max_features: Tuple[int, int]
    min_df: Tuple[int, int]
    max_df: Tuple[float, float]
    C: Tuple[float, float]  # pylint: disable=invalid-name

    def vectorizer_distributions(self) -> Dict[str, Any]:
        """{tfidf__* pipeline path: list of levels or distribution} over the tf3 hull."""
        return {
            "tfidf__ngram_range": list(self.ngram_range),
            "tfidf__max_features": LogUniformInt(*self.max_features),
            "tfidf__min_df": randint(self.min_df[0], self.min_df[1] + 1),
            "tfidf__max_df": loguniform(*self.max_df),
            "tfidf__sublinear_tf": list(self.sublinear_tf),
        }

    def c_distribution(self) -> Dict[str, Any]:
        """{C_KEY: loguniform over the tf3 hull of the logistic-regression C}."""
        return {C_KEY: loguniform(*self.C)}

    def as_params(self) -> Dict[str, str]:
        """Logged on every search parent, so a pass records the bounds it sampled from."""
        return {
            "space__ngram_range": ";".join(str(v) for v in self.ngram_range),
            "space__sublinear_tf": ";".join(str(v) for v in self.sublinear_tf),
            "space__max_features": f"{self.max_features[0]}-{self.max_features[1]}",
            "space__min_df": f"{self.min_df[0]}-{self.min_df[1]}",
            "space__max_df": f"{self.max_df[0]:.6g}-{self.max_df[1]:.6g}",
            "space__C": f"{self.C[0]:.6g}-{self.C[1]:.6g}",
        }


def space_from_trials(params: pl.DataFrame) -> SearchSpace:
    """The hull of tf3's sampled values: `params` holds one row per tf3 trial with columns
    model_name, key, value (stored-form strings). The vectorizer keys come from every solver's
    trials (they are solver-independent); C from the logistic-regression trials only, since
    the SVM's C is another parameter of another objective."""

    def values(key: str, logreg_only: bool = False) -> List[str]:
        rows = params.filter(pl.col("key") == key)
        if logreg_only:
            rows = rows.filter(pl.col("model_name").str.starts_with("logreg"))
        out = rows["value"].to_list()
        if not out:
            raise ValueError(f"no tf3 trial carries {key}")
        return out

    ngrams = sorted({tuple(ast.literal_eval(v)) for v in values("tfidf__ngram_range")})
    sublinear = sorted({v == "True" for v in values("tfidf__sublinear_tf")})
    max_features = [float(v) for v in values("tfidf__max_features")]
    min_df = [float(v) for v in values("tfidf__min_df")]
    max_df = [float(v) for v in values("tfidf__max_df")]
    c = [float(v) for v in values(C_KEY, logreg_only=True)]
    return SearchSpace(
        ngram_range=tuple(ngrams),  # type: ignore[arg-type]
        sublinear_tf=tuple(sublinear),
        max_features=(int(min(max_features)), int(max(max_features))),
        min_df=(int(min(min_df)), int(max(min_df))),
        max_df=(min(max_df), max(max_df)),
        C=(min(c), max(c)),
    )


def load_tf3_space(corpus: str, connect: Any = None) -> SearchSpace:
    """The tf3 hull for `corpus`, read from the TF-IDF experiment (read-only) through the
    cohort-gated trial loader, so failed trials and children of deleted parents never widen it."""
    source = mlflow_logging.EXPERIMENT_TFIDF
    frames = load_trial_pair_raw(
        connect or get_pg_connection, source, {"stage": "tf3", "corpus": corpus}
    )
    if frames.runs.is_empty():
        raise ValueError(f"no tf3 trials for {corpus} in {source}")
    return space_from_trials(
        frames.params.filter(pl.col("param").is_in([*VECTORIZER_KEYS, C_KEY]))
        .join(frames.runs.select("run_id", "model_name"), on="run_id")
        .select("model_name", pl.col("param").alias("key"), "value")
    )


def base_pipeline() -> Pipeline:
    """tf3's logreg_lbfgs pipeline, unfitted (TF-IDF, MaxAbsScaler, ConvergenceTracking LR)."""
    return tfidf_model.LogRegModelLBFGS(LogRegLBFGSConfig()).build()


def shared_score_candidate(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    vec: FoldVectorizer,
    data: Sequence[HeadData],
    labels_by_row: Mapping[str, np.ndarray],
    vectorizer_params: Mapping[str, Any],
    c_by_head: Mapping[str, float],
    check_memory: Any = None,
) -> CandidateScores:
    """Per target, each scorer's value per fold: MaxAbsScaler + LR with that target's C."""
    return {
        hd.head: score_folds(
            vec,
            hd,
            labels_by_row[hd.head],
            vectorizer_params,
            base_pipeline()[1:].set_params(clf__C=float(c_by_head[hd.head])),
            check_memory,
        )
        for hd in data
    }


@dataclass
class SharedSearchArgs:
    """One shared-arm `search` pass: variant "shared_c" | "per_target_c", n_trials per cell,
    `heads`, tf3's folds (cv_splits, seed), the RAM floor (GB, 0 = off), counts cache budget (GB)."""

    corpus: str
    variant: str
    n_trials: int
    cv_splits: int
    seed: int
    heads: List[str]
    min_free_gb: float = 0.0
    counts_cache_gb: Optional[float] = None


def run_shared_search(
    args: SharedSearchArgs, experiment_id: str, client: Any, space: SearchSpace
) -> List[str]:
    """One pass (<= CHUNK_MAX trials per cell): shared_c samples vectorizer + C into one
    `global` cell; per_target_c samples C per target with the shared_c selection's vectorizer
    fixed. Logs one parent per cell with every candidate as a trial__NNN child. Returns the
    parent run ids.

    When MemAvailable falls below `min_free_gb` the pass stops: the candidate in progress is
    dropped, the finished ones are logged (the first k of the sampled sequence, so still a
    random sample of the space) and later cells are not started."""
    _check_chunk(args.n_trials)
    ds = TFIDFDataset.load(corpus=args.corpus, split="train")
    labels_by_row = {h: np.asarray(ds.labels[h]) for h in args.heads}
    data = head_data(ds, args.heads, args.cv_splits, args.seed)
    vec = FoldVectorizer(
        ds.texts,
        cache_folds=args.variant == "per_target_c",
        max_counts_bytes=gib_bytes(args.counts_cache_gb),
    )
    check_memory = memory_floor(int(args.min_free_gb * BYTES_PER_GIB))
    rng = np.random.RandomState(args.seed % _RANDOM_STATE_BOUND)

    if args.variant == "shared_c":
        dists = {**space.vectorizer_distributions(), **space.c_distribution()}
        candidates = list(ParameterSampler(dists, n_iter=args.n_trials, random_state=rng))
        cells: List[Tuple[str, List[HeadData], List[Dict[str, Any]], Dict[str, str]]] = [
            (ms.HEAD_GLOBAL, data, candidates, {})
        ]
    else:
        fixed = select_shared(client, experiment_id, args.corpus).vectorizer_params
        cs = list(ParameterSampler(space.c_distribution(), n_iter=args.n_trials, random_state=rng))
        candidates = [{**fixed, **c} for c in cs]
        constant = {k: str(v) for k, v in fixed.items()}
        cells = [(hd.head, [hd], [{C_KEY: c[C_KEY]} for c in cs], constant) for hd in data]

    parent_ids: List[str] = []
    low_memory: Optional[LowMemory] = None
    for head, cell_data, cell_candidates, constant in cells:
        label = f"{args.corpus} {args.variant} {head}"
        start = time.perf_counter()

        def score_one(cand: Mapping[str, Any], cell_data: List[HeadData] = cell_data) -> Any:
            vparams = {k: cand[k] for k in VECTORIZER_KEYS}
            c_by_head = {hd.head: cand[C_KEY] for hd in cell_data}
            return shared_score_candidate(
                vec, cell_data, labels_by_row, vparams, c_by_head, check_memory
            )

        scores, low_memory, cand_start = score_sequence(label, candidates, score_one)
        record = SearchRecord(
            corpus=args.corpus,
            head=head,
            model_name=SHARED_SOLVER,
            seed=args.seed,
            cv_splits=args.cv_splits,
            candidates=cell_candidates,
            scores=scores,
            params={
                **_search_params(args.seed, args.cv_splits, len(scores), len(candidates)),
                "heads": ",".join(hd.head for hd in cell_data),
                **space.as_params(),
                **{f"fixed__{k}": v for k, v in constant.items()},
            },
            tags=shared_tags(
                args.corpus, "tf3", args.variant, model_name=SHARED_SOLVER, head=head,
                lang=ms.LANG_ALL,
            ),
            constant=constant,
            elapsed=time.perf_counter() - start,
            n_rows=len(ds),
            low_memory=low_memory,
            dropped_start=cand_start,
            per_head_results=len(cell_data) > 1,
            label=label,
        )
        run_id = log_search_parent(client, experiment_id, record)
        if run_id is not None:
            parent_ids.append(run_id)
        if low_memory is not None:
            break
    if low_memory is not None and not parent_ids:
        raise low_memory  # nothing finished: the caller exits non-zero, a lane counts a failure
    return parent_ids


def _parse_param(key: str, value: str) -> Any:
    if key == "tfidf__ngram_range":
        return tuple(ast.literal_eval(value))
    if key == "tfidf__sublinear_tf":
        return value == "True"
    if key in ("tfidf__max_features", "tfidf__min_df"):
        return int(float(value))
    return float(value)


@dataclass(frozen=True)
class SharedSelection:
    """The chosen trial of one shared-arm cell: its params (pipeline path -> value), f1
    mean/std."""

    corpus: str
    variant: str
    head: str
    trial_run_id: str
    parent_run_id: str
    params: Dict[str, Any]
    f1_m: float
    f1_s: float
    n_trials: int

    @property
    def score(self) -> float:
        """Stability-adjusted macro-F1, mean - STABILITY_K * std over folds."""
        return self.f1_m - tfidf_model.STABILITY_K * self.f1_s

    @property
    def vectorizer_params(self) -> Dict[str, Any]:
        """The VECTORIZER_KEYS subset of `params`."""
        return {k: self.params[k] for k in VECTORIZER_KEYS}


def shared_trial_table(
    client: Any, experiment_id: str, corpus: str, variant: str, head: str
) -> pl.DataFrame:
    """Every finished trial child of a shared-arm cell: run ids, params and its f1 mean/std."""
    return trial_table(
        client,
        experiment_id,
        f"tags.corpus = '{corpus}' AND tags.stage = 'tf3' AND tags.{VARIANT_TAG} = '{variant}' "
        f"AND tags.head = '{head}'",
        head,
        (*VECTORIZER_KEYS, C_KEY),
    )


def _select(
    client: Any, experiment_id: str, corpus: str, variant: str, head: str
) -> SharedSelection:
    table = shared_trial_table(client, experiment_id, corpus, variant, head)
    if table.is_empty():
        raise LookupError(f"no {variant} trials for {corpus}/{head}")
    row = stability_pick(table)
    return SharedSelection(
        corpus=corpus,
        variant=variant,
        head=head,
        trial_run_id=row["run_id"],
        parent_run_id=row["parent_run_id"],
        params={k: _parse_param(k, row[k]) for k in (*VECTORIZER_KEYS, C_KEY)},
        f1_m=row["f1_m"],
        f1_s=row["f1_s"],
        n_trials=table.height,
    )


def select_shared(client: Any, experiment_id: str, corpus: str) -> SharedSelection:
    """The shared_c `global` cell's selection (`client`: an mlflow.MlflowClient)."""
    return _select(client, experiment_id, corpus, "shared_c", ms.HEAD_GLOBAL)


def select_variant(
    client: Any, experiment_id: str, corpus: str, variant: str, heads: Sequence[str]
) -> Dict[str, SharedSelection]:
    """head -> the selection whose C (and, for shared_c, vectorizer) that head is scored with."""
    shared = select_shared(client, experiment_id, corpus)
    if variant == "shared_c":
        return {h: shared for h in heads}
    out = {}
    for h in heads:
        sel = _select(client, experiment_id, corpus, variant, h)
        if sel.vectorizer_params != shared.vectorizer_params:
            raise ValueError(
                f"{corpus}/{h}: per_target_c trials ran with another vectorizer than the current "
                "shared_c selection; re-run them after shared_c is settled"
            )
        out[h] = sel
    return out


def shared_cell_status(
    corpus: str, variant: str, head: str, frames: Any
) -> Tuple[bool, Dict[str, str]]:
    """(settled, unresolved axes) of one cell, read by resolve_tfidf_overrides as the tf3 lane
    reads its cells. A per_target_c cell sweeps C alone, with the vectorizer held at the
    shared_c selection by design; the engine reports such a one-level axis as INSUFFICIENT
    ("unswept", hpo_report.Reporter._axis_verdict), which can never change, so that cell is
    read on the axis it searches: settled when C is resolved."""
    res = hpo_config_selection.resolve_tfidf_overrides(frames, "tf3", corpus, head, SHARED_SOLVER)
    unresolved = dict(res.unresolved_axes)
    if variant == "shared_c":
        return res.settled, unresolved
    unresolved = {k: v for k, v in unresolved.items() if k == C_KEY}
    resolved_c = C_KEY in res.continuous_bounds or C_KEY in res.fixed_continuous
    return resolved_c and not unresolved, unresolved


def load_shared_frames(corpus: str, variant: str) -> Any:
    """The shared arm's tf3 trial frames for one variant (variant-scoped, so the two variants'
    cells never pool)."""
    return load_trial_pair_raw(
        get_pg_connection,
        ms.TFIDF_SHARED_EXPERIMENT,
        {"stage": "tf3", "corpus": corpus, VARIANT_TAG: variant},
    )


def shared_refit(
    ds: TFIDFDataset, heads: Sequence[str], selections: Mapping[str, SharedSelection]
) -> Dict[str, Pipeline]:
    """One TfidfVectorizer fitted once on the train text and shared by every target's
    pipeline; per target, MaxAbsScaler + LR fitted on that target's labelled rows."""
    vparams = next(iter(selections.values())).vectorizer_params
    vectorizer = clone(base_pipeline().named_steps["tfidf"]).set_params(
        **{k.removeprefix("tfidf__"): v for k, v in vparams.items()}
    )
    assert isinstance(vectorizer, TfidfVectorizer)
    x_all = vectorizer.fit_transform(ds.texts)
    pipelines = {}
    for head in heads:
        rows, labels = ds.valid_indices(head)
        base = base_pipeline()
        scaler = clone(base.named_steps["scaler"])
        clf = clone(base.named_steps["clf"]).set_params(C=float(selections[head].params[C_KEY]))
        clf.fit(scaler.fit_transform(x_all[rows]), labels)
        pipelines[head] = Pipeline([("tfidf", vectorizer), ("scaler", scaler), ("clf", clf)])
    return pipelines


def run_shared_score(
    corpus: str, variant: str, heads: Sequence[str], experiment_id: str, client: Any
) -> str:
    """Refit the selected config on the whole train split, save it, and score it once on test
    (score_and_log, tf4-shaped). Returns the eval run id."""
    selections = select_variant(client, experiment_id, corpus, variant, heads)
    pipelines = shared_refit(TFIDFDataset.load(corpus=corpus, split="train"), heads, selections)
    paths = save_checkpoints(
        shared_checkpoint_dir(corpus, variant),
        pipelines,
        {h: s.parent_run_id for h, s in selections.items()},
    )
    shared = next(iter(selections.values()))
    return score_and_log(
        client,
        experiment_id,
        corpus,
        arch=ms.ARCH_TFIDF_SHARED,
        model_name=variant_model_name(variant),
        tags_for=lambda **scope: shared_tags(corpus, "tf4", variant, **scope),
        pipelines=pipelines,
        paths=paths,
        heads=list(heads),
        params={
            **{f"selected__{k}": str(v) for k, v in shared.vectorizer_params.items()},
            **{f"selected__C__{h}": f"{s.params[C_KEY]:.6g}" for h, s in selections.items()},
            **{f"selected_trial__{h}": s.trial_run_id for h, s in selections.items()},
        },
        metrics={f"cv__{ms.metric_key('f1', s.head)}": s.f1_m for s in selections.values()},
    )


# ---------------------------------------------------------------------------
# Character n-gram arm: tf4's pipeline per target with a char_wb vectorizer
# ---------------------------------------------------------------------------

ANALYZER = "char_wb"
ANALYZER_TAG = "analyzer"
CHAR_MODEL_NAME = "tfidf_char"
NGRAM_KEY = "tfidf__ngram_range"
# Pre-registered (plan of 2026-11-13): the two candidate ranges, nothing else is searched on
# the vectorizer.
CHAR_NGRAM_RANGES: Tuple[Tuple[int, int], ...] = ((2, 5), (3, 5))
# the carried vectorizer settings (FoldVectorizer's keys apart from the n-gram range)
CARRIED_KEYS: Tuple[str, ...] = tuple(k for k in VECTORIZER_KEYS if k != NGRAM_KEY)
# Pre-registered trial budget per target: a cell closes when settled at >= CHAR_SETTLED_MIN
# trials or at CHAR_TRIALS_MAX regardless (then reported as not settled, carrying its best
# estimate).
CHAR_SETTLED_MIN = 40
CHAR_TRIALS_MAX = 80


def char_checkpoint_dir(corpus: str, root: Optional[Path] = None) -> Path:
    """{root or CHECKPOINTS_DIR}/{corpus}/tfidf_char: the arm's best_<head>.pkl."""
    return (root if root is not None else CHECKPOINTS_DIR) / corpus / ms.ARCH_TFIDF_CHAR


def char_tags(corpus: str, stage: str, **scope: Optional[str]) -> Dict[str, str]:
    """arm_tags with the character arm's arch and the analyzer tag."""
    return arm_tags(corpus, stage, ms.ARCH_TFIDF_CHAR, {ANALYZER_TAG: ANALYZER}, **scope)


def solver_of(pipeline: Pipeline) -> str:
    """The tfidf_model registry name of a fitted or unfitted tf3/tf4 pipeline's classifier."""
    clf = pipeline.named_steps["clf"]
    inner = getattr(clf, "wrapped", clf)  # tfidf_model.ConvergenceTracking wraps the estimator
    if isinstance(inner, CalibratedClassifierCV):
        return "svm"
    if isinstance(inner, LogisticRegression):
        return f"logreg_{inner.solver}"
    if isinstance(inner, ComplementNB):
        return "cnb"
    raise ValueError(f"unknown TF-IDF classifier {type(inner).__name__}")


def reg_key(solver: str) -> str:
    """The pipeline path of the solver's regularisation parameter (C, or alpha for cnb), read
    from the solver's own search distributions."""
    model_cls = tfidf_model.TFIDFModel._registry[solver]  # pylint: disable=protected-access
    keys = [
        k
        for k in model_cls(model_cls.config_class()).param_distributions  # type: ignore[abstract]
        if k.rsplit("__", 1)[-1] in ("C", "alpha")
    ]
    if len(keys) != 1:
        raise ValueError(f"{solver}: expected one regularisation key, found {keys}")
    return keys[0]


@dataclass(frozen=True)
class Carried:
    """One target's tf4 configuration: the unfitted pipeline (vectorizer still word-level),
    its solver, the regularisation key and value, the carried vectorizer settings and the tf3
    run its checkpoint manifest names."""

    head: str
    solver: str
    reg_key: str
    reg_tf4: float
    vectorizer: Dict[str, Any]
    pipeline: Pipeline
    source_run_id: Optional[str]

    def char_pipeline(self, ngram_range: Tuple[int, int], reg_value: float) -> Pipeline:
        """The tf4 pipeline with the character vectorizer: analyzer char_wb, `ngram_range` and
        the regularisation value set; every other parameter as carried."""
        return clone(self.pipeline).set_params(
            tfidf__analyzer=ANALYZER,
            tfidf__ngram_range=tuple(ngram_range),
            **{self.reg_key: reg_value},
        )

    def vectorizer_params(self, ngram_range: Tuple[int, int]) -> Dict[str, Any]:
        """FoldVectorizer's tfidf__* params for one candidate n-gram range."""
        return {NGRAM_KEY: tuple(ngram_range), **self.vectorizer}


def carried_from_pipeline(head: str, pipeline: Pipeline, source_run_id: Optional[str]) -> Carried:
    """Carried from a tf4 pipeline (fitted or not); the fitted state is dropped."""
    solver = solver_of(pipeline)
    key = reg_key(solver)
    params = pipeline.get_params()
    return Carried(
        head=head,
        solver=solver,
        reg_key=key,
        reg_tf4=float(params[key]),
        vectorizer={k: params[k] for k in CARRIED_KEYS},
        pipeline=clone(pipeline),
        source_run_id=source_run_id,
    )


def load_carried(
    corpus: str, heads: Sequence[str], root: Optional[Path] = None
) -> Dict[str, Carried]:
    """Each target's tf4 checkpoint (checkpoints/<corpus>/tfidf/best_<head>.pkl), verified by
    its manifest as tf4 verifies it; a target without a valid manifest is refused."""
    ckpt_dir = (root if root is not None else CHECKPOINTS_DIR) / corpus / ms.FAMILY_TFIDF
    out: Dict[str, Carried] = {}
    for head in heads:
        path = checkpoint_layout.tfidf_best_checkpoint(ckpt_dir, head)
        manifest = checkpoint_layout.read_checkpoint_manifest(path)
        if manifest is None:
            raise FileNotFoundError(
                f"{path}: no valid verification manifest; tf4 would not score it"
            )
        out[head] = carried_from_pipeline(head, joblib.load(path), str(manifest["run_id"]))
    return out


def reg_hull(
    params: pl.DataFrame, runs: pl.DataFrame, head: str, solver: str, key: str
) -> Tuple[float, float]:
    """(min, max) of `key` over the tf3 trials of (head, solver): `params` has run_id, param,
    value; `runs` run_id, head, model_name (trial_frames' frames)."""
    cell = runs.filter((pl.col("head") == head) & (pl.col("model_name") == solver)).select("run_id")
    values = params.filter(pl.col("param") == key).join(cell, on="run_id")["value"].cast(pl.Float64)
    if values.is_empty():
        raise ValueError(f"no tf3 trial of {head}/{solver} carries {key}")
    return float(values.min()), float(values.max())  # type: ignore[arg-type]


def load_reg_hull(
    corpus: str, head: str, solver: str, key: str, connect: Any = None
) -> Tuple[float, float]:
    """The tf3 range of the regularisation value for (corpus, head, solver), read from the
    TF-IDF experiment (read-only) through the cohort-gated trial loader."""
    frames = load_trial_pair_raw(
        connect or get_pg_connection,
        mlflow_logging.EXPERIMENT_TFIDF,
        {"stage": "tf3", "corpus": corpus},
    )
    return reg_hull(frames.params, frames.runs, head, solver, key)


def char_distributions(key: str, bounds: Tuple[float, float]) -> Dict[str, Any]:
    """The arm's search distributions for one target: the n-gram candidates and the
    regularisation value log-uniform over `bounds`."""
    return {NGRAM_KEY: list(CHAR_NGRAM_RANGES), key: loguniform(*bounds)}


def grouped(
    candidates: Sequence[Mapping[str, Any]], first: Tuple[int, int]
) -> List[Dict[str, Any]]:
    """The sampled candidates in evaluation order: those with the n-gram range `first` before
    the others, each group in sampled order. One count matrix is then built at most once per
    range and pass; `first` is drawn per pass, so a low-memory stop (which keeps the finished
    prefix) does not cut one range more than the other across passes."""
    return sorted((dict(c) for c in candidates), key=lambda c: tuple(c[NGRAM_KEY]) != tuple(first))


def at_edge(value: float, bounds: Tuple[float, float], share: float = 0.1) -> Optional[str]:
    """'low' / 'high' when `value` lies in the outer `share` of `bounds` on a log scale, else
    None: the pre-registered trigger for one extension pass a decade beyond that edge."""
    lo, hi = np.log10(bounds[0]), np.log10(bounds[1])
    pos = (np.log10(value) - lo) / (hi - lo) if hi > lo else 0.5
    return "low" if pos < share else "high" if pos > 1 - share else None


def char_score_candidate(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    vec: FoldVectorizer,
    hd: HeadData,
    y_all: np.ndarray,
    carried: Carried,
    candidate: Mapping[str, Any],
    check_memory: Any = None,
) -> CandidateScores:
    """{head: {scorer: array over folds}} of one candidate; `check_memory` runs before every
    fold (it raises LowMemory to abandon the candidate)."""
    ngram: Tuple[int, int] = tuple(candidate[NGRAM_KEY])  # type: ignore[assignment]
    pipeline = carried.char_pipeline(ngram, float(candidate[carried.reg_key]))
    return {
        hd.head: score_folds(
            vec, hd, y_all, carried.vectorizer_params(ngram), pipeline[1:], check_memory
        )
    }


@dataclass
class CharSearchArgs:
    """One character-arm `search` pass over one target: n_trials, tf3's folds (cv_splits,
    seed), the RAM floor (GB, 0 = off), the counts cache budget (GB), optional regularisation
    bounds that replace the tf3 range (the pre-registered edge extension)."""

    corpus: str
    head: str
    n_trials: int
    cv_splits: int
    seed: int
    min_free_gb: float = 0.0
    counts_cache_gb: Optional[float] = None
    bounds: Optional[Tuple[float, float]] = None


def sample_candidates(
    key: str, bounds: Tuple[float, float], n_trials: int, seed: int
) -> List[Dict[str, Any]]:
    """The pass's sampled candidates in evaluation order (`grouped`, the first range drawn from
    the same seeded stream)."""
    # pylint: disable-next=no-member
    rng = np.random.RandomState(seed % _RANDOM_STATE_BOUND)
    sampled = list(
        ParameterSampler(char_distributions(key, bounds), n_iter=n_trials, random_state=rng)
    )
    return grouped(sampled, first=CHAR_NGRAM_RANGES[rng.randint(len(CHAR_NGRAM_RANGES))])


def run_char_search(
    args: CharSearchArgs, experiment_id: str, client: Any, carried: Carried
) -> Optional[str]:
    """One pass (<= CHUNK_MAX trials) over one target: samples the n-gram range and the
    regularisation value, scores each candidate by CV, logs one parent with every finished
    candidate as a trial__NNN child. Returns the parent run id (None when nothing finished).
    A low-memory stop drops the running candidate (logged as a FAILED trial) and keeps the
    finished ones, the first k of the sampled sequence."""
    _check_chunk(args.n_trials)
    bounds = args.bounds or load_reg_hull(args.corpus, args.head, carried.solver, carried.reg_key)
    ds = TFIDFDataset.load(corpus=args.corpus, split="train")
    hd = head_data(ds, [args.head], args.cv_splits, args.seed)[0]
    candidates = sample_candidates(carried.reg_key, bounds, args.n_trials, args.seed)
    vec = FoldVectorizer(
        ds.texts, max_counts_bytes=gib_bytes(args.counts_cache_gb), analyzer=ANALYZER
    )
    check_memory = memory_floor(int(args.min_free_gb * BYTES_PER_GIB))
    y_all = np.asarray(ds.labels[args.head])
    label = f"{args.corpus} char {args.head}"
    start = time.perf_counter()
    scores, low_memory, cand_start = score_sequence(
        label,
        candidates,
        lambda cand: char_score_candidate(vec, hd, y_all, carried, cand, check_memory),
    )
    constant = {k: str(v) for k, v in carried.vectorizer.items()}
    record = SearchRecord(
        corpus=args.corpus,
        head=args.head,
        model_name=carried.solver,
        seed=args.seed,
        cv_splits=args.cv_splits,
        candidates=candidates,
        scores=scores,
        params={
            "space__ngram_range": ";".join(str(v) for v in CHAR_NGRAM_RANGES),
            f"space__{carried.reg_key}": f"{bounds[0]:.6g}-{bounds[1]:.6g}",
            "fixed__tfidf__analyzer": ANALYZER,
            "carried__tf4_run": carried.source_run_id or "",
            **{f"fixed__{k}": v for k, v in constant.items()},
            **_search_params(args.seed, args.cv_splits, len(scores), len(candidates)),
        },
        tags=char_tags(
            args.corpus, "tf3", model_name=carried.solver, head=args.head, lang=ms.LANG_ALL
        ),
        constant=constant,
        elapsed=time.perf_counter() - start,
        n_rows=len(hd.rows),
        low_memory=low_memory,
        dropped_start=cand_start,
        label=label,
    )
    run_id = log_search_parent(client, experiment_id, record)
    if run_id is None and low_memory is not None:
        raise low_memory
    return run_id


@dataclass(frozen=True)
class CharSelection:
    """The chosen trial of one target: n-gram range, regularisation value, f1 mean/std."""

    corpus: str
    head: str
    trial_run_id: str
    parent_run_id: str
    ngram_range: Tuple[int, int]
    reg_value: float
    f1_m: float
    f1_s: float
    n_trials: int

    @property
    def score(self) -> float:
        """Stability-adjusted macro-F1, mean - STABILITY_K * std over folds."""
        return self.f1_m - tfidf_model.STABILITY_K * self.f1_s


def select_from_table(table: pl.DataFrame, corpus: str, head: str, key: str) -> CharSelection:
    """The trial with the best mean - STABILITY_K * std (ties: the smaller run id). `table`
    has run_id, parent_run_id, f1_m, f1_s, NGRAM_KEY and `key` (stored-form strings)."""
    if table.is_empty():
        raise LookupError(f"no char trials for {corpus}/{head}")
    row = stability_pick(table)
    return CharSelection(
        corpus=corpus,
        head=head,
        trial_run_id=row["run_id"],
        parent_run_id=row["parent_run_id"],
        ngram_range=tuple(ast.literal_eval(row[NGRAM_KEY])),  # type: ignore[arg-type]
        reg_value=float(row[key]),
        f1_m=row["f1_m"],
        f1_s=row["f1_s"],
        n_trials=table.height,
    )


def char_trial_table(
    client: Any, experiment_id: str, corpus: str, head: str, key: str
) -> pl.DataFrame:
    """Every finished trial child of a target's cell: run ids, the two searched params and its
    f1 mean/std."""
    return trial_table(
        client,
        experiment_id,
        f"tags.corpus = '{corpus}' AND tags.stage = 'tf3' AND tags.head = '{head}'",
        head,
        (NGRAM_KEY, key),
    )


def char_cell_status(
    frames: Any, corpus: str, head: str, carried: Carried
) -> Tuple[bool, Dict[str, str]]:
    """(settled, unresolved axes) of one target's cell by the selection engine of Section 5.5
    (resolve_tfidf_overrides), read on the two searched axes. The character n-gram levels are
    not in tf3's declared space, so the engine's off-space filter is switched off for this
    cell; the carried vectorizer settings are constant by design and not read."""
    options = replace(hpo_config_selection.selection_options("tf3"), drop_off_space=False)
    res = hpo_config_selection.resolve_tfidf_overrides(
        frames, "tf3", corpus, head, carried.solver, options=options
    )
    swept = (NGRAM_KEY, carried.reg_key)
    unresolved = {k: v for k, v in res.unresolved_axes.items() if k in swept}
    resolved = NGRAM_KEY in res.discrete_overrides and (
        carried.reg_key in res.continuous_bounds or carried.reg_key in res.fixed_continuous
    )
    return resolved and not unresolved, unresolved


def load_char_frames(corpus: str) -> Any:
    """The character arm's tf3 trial frames for one corpus."""
    return load_trial_pair_raw(
        get_pg_connection, ms.TFIDF_CHAR_EXPERIMENT, {"stage": "tf3", "corpus": corpus}
    )


def char_closed(settled: bool, n_trials: int) -> bool:
    """The pre-registered stopping rule: settled with >= CHAR_SETTLED_MIN trials, or
    CHAR_TRIALS_MAX."""
    return (settled and n_trials >= CHAR_SETTLED_MIN) or n_trials >= CHAR_TRIALS_MAX


def char_refit(
    ds: TFIDFDataset, carried: Mapping[str, Carried], selections: Mapping[str, CharSelection]
) -> Dict[str, Pipeline]:
    """Per target, the selected character pipeline fitted on that target's labelled train rows
    (as tf3's refit fits the winner)."""
    out = {}
    for head, sel in selections.items():
        rows, labels = ds.valid_indices(head)
        pipe = carried[head].char_pipeline(sel.ngram_range, sel.reg_value)
        pipe.fit([ds.texts[i] for i in rows], labels)
        out[head] = pipe
    return out


def run_char_score(corpus: str, heads: Sequence[str], experiment_id: str, client: Any) -> str:
    """Select per target on CV, refit on the whole train split, save, and score once on test
    (score_and_log, tf4-shaped). Returns the eval run id."""
    carried = load_carried(corpus, heads)
    selections = {
        h: select_from_table(
            char_trial_table(client, experiment_id, corpus, h, carried[h].reg_key),
            corpus,
            h,
            carried[h].reg_key,
        )
        for h in heads
    }
    pipelines = char_refit(TFIDFDataset.load(corpus=corpus, split="train"), carried, selections)
    paths = save_checkpoints(
        char_checkpoint_dir(corpus), pipelines, {h: s.parent_run_id for h, s in selections.items()}
    )
    return score_and_log(
        client,
        experiment_id,
        corpus,
        arch=ms.ARCH_TFIDF_CHAR,
        model_name=CHAR_MODEL_NAME,
        tags_for=lambda **scope: char_tags(corpus, "tf4", **scope),
        pipelines=pipelines,
        paths=paths,
        heads=list(heads),
        params={
            **{f"selected__ngram_range__{h}": str(s.ngram_range) for h, s in selections.items()},
            **{
                f"selected__{carried[h].reg_key}__{h}": f"{s.reg_value:.6g}"
                for h, s in selections.items()
            },
            **{f"selected_trial__{h}": s.trial_run_id for h, s in selections.items()},
            **{f"carried__tf4_run__{h}": c.source_run_id or "" for h, c in carried.items()},
        },
        metrics={f"cv__{ms.metric_key('f1', h)}": s.f1_m for h, s in selections.items()},
    )
