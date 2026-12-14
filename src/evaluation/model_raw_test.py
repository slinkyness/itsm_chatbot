"""model_raw_test.py: score a promoted phase-four model on the uncleaned test twin.

A supplementary robustness check, not part of model selection. Cleaning replaces error codes,
addresses, paths, URLs etc. with placeholders (src/etl/transform_cleaning.py), so the
cleaned-test scores say nothing about how much each classifier relies on that cleaning.
scripts/build_eval_data.py raw-test writes data/cleaned/<corpus>/test_raw.parquet (the same rows,
labels and order as test.parquet, with raw text in `full`/`truncated`) and its tokenised caches
under utils.paths.RAW_TEST_PROCESSED_DATA, the layout of data/processed/ under a root of its
own. The phase-four evaluators read them unchanged, pointed at that root; for uh the
specialists' embeddings of the raw text are cached under RAW_TEST_ENSEMBLE_DATA on first use.
Run the builder first. This module scores the
model tf4/sh4/uh4 promoted (the verified tf3/sh3/uh3 checkpoint on disk, exactly the file the
phase-four stage scores) on BOTH files, with the same code path for each:

  test__{base}__{head}__{lang}__{agg}      cleaned test.parquet (should equal the phase-four
                                           run's test__ scores; a mismatch means the checkpoint
                                           or the code changed since)
  test_raw__{base}__{head}__{lang}__{agg}  test_raw.parquet

No training, selection or promotion code reads data/raw_test/ or test_raw.parquet. Nothing is
re-selected, retrained or promoted, and no tf4/sh4/uh4 run is touched.

The scored copies are the promoted model (resolve_promoted) or its finished seed replicates
(resolve_replicates): sh4's (arch shared, each replicate_sh4__<idx>__seed<seed>.pt) or uh4's
(arch independent, each replicate_uh4__<idx>__seed<seed>/ directory with its own specialists
and combiner). compare_cleaned_raw is the paired raw-vs-cleaned comparison over the copies
(McNemar per copy, Holm-corrected; the two-level macro-F1 bootstrap over copies), from
src/evaluation/model_significance.py and src/evaluation/model_bootstrap.py.

The command line, its printing and the MLflow run of each copy are model_raw_test_cli.py.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl

from src.config.etl import GLOBAL_LANG_VOCAB, read_cleaning_meta
from src.config.model import (
    CORPUS_ENSEMBLE_HEADS,
    ensemble_family_key,
    heads_for_corpus,
)
from src.evaluation import scoring as eval_
from src.evaluation.model_bootstrap import bootstrap_macro_f1
from src.evaluation.model_runs import eval_runs
from src.evaluation.model_significance import mcnemar_test
from src.evaluation.stats_utils import holm_correct
from src.schema import checkpoint_layout
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.mlflow_naming import (
    ARCH_TFIDF_CHAR,
    ARCH_TFIDF_SHARED,
    HEAD_GLOBAL,
    RAW_SPLIT,
    REPLICATE_IDX_TAG,
    REPLICATE_OF_TAG,
    MetricKey,
    is_tfidf,
)
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from utils.paths import (
    CHECKPOINTS_DIR,
    CLEANED_DATA,
    CLEANED_TEST_FILE,
    ENSEMBLE_DATA,
    RAW_TEST_ENSEMBLE_DATA,
    RAW_TEST_FILE,
    RAW_TEST_PROCESSED_DATA,
)

log = logging.getLogger(__name__)

# --arch value -> the phase-four stage whose promoted model is scored
SOURCE_STAGE: Dict[str, str] = {
    "tfidf": "tf4",
    "shared": "sh4",
    "independent": "uh4",
    ARCH_TFIDF_SHARED: "tf4",
    ARCH_TFIDF_CHAR: "tf4",
}
ARCHES: Tuple[str, ...] = tuple(SOURCE_STAGE)
# The character n-gram arm's one design, by its tf4 model_name (hpo_stage_tfidf_char.MODEL_NAME):
# --arch tfidf_char takes no --family, its checkpoints sit in checkpoints/<corpus>/tfidf_char/.
TFIDF_CHAR_FAMILY = "tfidf_char"
# --family values of --arch tfidf_shared: the arm's variants by their tf4 model_name
# (hpo_stage_tfidf_shared.variant_model_name). Their runs go to the arm's own experiment, so
# this experiment's readers (results tables/figures) never mix them with tf4's.
TFIDF_SHARED_C, TFIDF_PER_TARGET_C = "tfidf_shared_c", "tfidf_per_target_c"
TFIDF_SHARED_FAMILIES: Tuple[str, ...] = (TFIDF_SHARED_C, TFIDF_PER_TARGET_C)
# The scored measures of the global mean and the printed summary.
SUMMARY_BASES: Tuple[str, ...] = ("f1", "accuracy")


def raw_test_path(corpus: str) -> Path:
    """data/cleaned/<corpus>/test_raw.parquet, the uncleaned twin (scripts/build_eval_data.py raw-test)."""
    return CLEANED_DATA / corpus / RAW_TEST_FILE


def cleaned_test_path(corpus: str) -> Path:
    """data/cleaned/<corpus>/test.parquet, the cleaned test split the models were scored on."""
    return CLEANED_DATA / corpus / CLEANED_TEST_FILE


sha256_file = checkpoint_layout.sha256_file


@dataclass(frozen=True)
class TwinCheck:
    """What verify_twin found: the file's fingerprint and how many rows' text differs."""

    sha256: str
    n_rows: int
    n_text_changed: int


def verify_twin(alt_file: Path, corpus: str) -> TwinCheck:
    """Refuse a file that is not a row-aligned twin of the corpus's test.parquet: same
    columns and row count, and identical label columns (every `*_encoded` column, the
    language column included). Also refuses a corpus whose cleaned splits keep the `<xx>`
    language tag, since the raw twin strips it (scripts/build_eval_data.py raw-test) and the
    comparison would then mix the tag's effect into the cleaning's."""
    cleaned_path = cleaned_test_path(corpus)
    cleaned = pl.read_parquet(cleaned_path)
    alt = pl.read_parquet(alt_file)
    problems: List[str] = []
    if set(alt.columns) != set(cleaned.columns):
        problems.append(
            f"columns differ: missing {sorted(set(cleaned.columns) - set(alt.columns))}, "
            f"extra {sorted(set(alt.columns) - set(cleaned.columns))}"
        )
    if len(alt) != len(cleaned):
        problems.append(f"{len(alt)} rows, {cleaned_path.name} has {len(cleaned)}")
    label_cols = [c for c in cleaned.columns if c.endswith("_encoded")]
    if not problems and not alt.select(label_cols).equals(cleaned.select(label_cols)):
        problems.append(f"label columns {label_cols} differ (rows reordered or relabelled)")
    if problems:
        raise ValueError(
            f"{alt_file} is not a row-aligned twin of {cleaned_path}: " + "; ".join(problems)
        )
    if read_cleaning_meta(cleaned_path.parent)["language_tag"]:
        raise ValueError(
            f"{corpus}'s cleaned splits keep the <xx> language tag, the raw twin does not "
            "(scripts/build_eval_data.py raw-test strips it); rebuild the twin with the tag first"
        )
    return TwinCheck(
        sha256=sha256_file(alt_file),
        n_rows=len(alt),
        n_text_changed=int((alt["full"] != cleaned["full"]).sum()),
    )


@dataclass
class PromotedModel:
    """The phase-four model on disk: the checkpoint(s) the stage scores and their producing
    run(s), read from the verification manifest(s)."""

    arch: str
    corpus: str
    family: str
    # one entry for sh/uh (best_mean.pt); one per head for tf-idf (best_{head}.pkl)
    checkpoints: Dict[str, Path]
    # head (or "model") -> the tf3/sh3/uh3 run named in the manifest; None when unlinked.
    # For an sh4 seed replicate: the sh4 replicate run that trained and scored the file.
    source_run_ids: Dict[str, Optional[str]] = field(default_factory=dict)
    # set only on a seed replicate: the run it replicates (the promoted model's sh3/uh3 run)
    replicate_of: Optional[str] = None
    replicate_idx: Optional[int] = None
    # set only on a uh4 seed replicate: the copy's own directory (its specialists and combiner)
    specialist_dir: Optional[Path] = None
    # set only for a variant arm (--experiment): the experiment that produced the checkpoint
    source_experiment: Optional[str] = None

    @property
    def fingerprint(self) -> str:
        """sha256 over every checkpoint file (sorted by key), the model's identity tag."""
        h = hashlib.sha256()
        for key in sorted(self.checkpoints):
            h.update(key.encode())
            h.update(sha256_file(self.checkpoints[key]).encode())
        return h.hexdigest()


def _manifest_run_id(path: Path, allow_unlinked: bool) -> Optional[str]:
    """The manifest's run id; refuses an unverifiable checkpoint the way sh4/uh4/tf4 do
    unless allow_unlinked (then None)."""
    manifest = checkpoint_layout.read_checkpoint_manifest(path)
    if manifest is not None:
        return str(manifest["run_id"])
    if allow_unlinked:
        log.warning("%s has no valid verification manifest; scoring it unlinked", path)
        return None
    raise FileNotFoundError(
        f"{path} has no valid verification manifest (missing, or its sha256 no longer "
        "matches the file), so it is not traceable to the run that produced it. "
        "Pass --allow-unlinked-checkpoint to score it anyway."
    )


def resolve_promoted(
    arch: str, corpus: str, family: Optional[str], allow_unlinked: bool = False
) -> PromotedModel:
    """Find the checkpoint(s) tf4/sh4/uh4 would score for (arch, corpus, family)."""
    if is_tfidf(arch):
        # checkpoints/<corpus>/<arch>/, plus the variant's directory for the shared arm
        ckpt_dir = CHECKPOINTS_DIR / corpus / arch
        if arch == ARCH_TFIDF_SHARED:
            if family not in TFIDF_SHARED_FAMILIES:
                raise ValueError(f"--arch {arch} needs --family in {TFIDF_SHARED_FAMILIES}")
            ckpt_dir /= family.removeprefix("tfidf_")
        elif arch == ARCH_TFIDF_CHAR:
            family = TFIDF_CHAR_FAMILY
        else:
            family = "tfidf"
        checkpoints = {
            head: path
            for head in heads_for_corpus(corpus)
            if (path := checkpoint_layout.tfidf_best_checkpoint(ckpt_dir, head)).exists()
        }
        if not checkpoints:
            raise FileNotFoundError(f"no best_<head>.pkl under {ckpt_dir}")
        return PromotedModel(
            arch,
            corpus,
            family,
            checkpoints,
            {h: _manifest_run_id(p, allow_unlinked) for h, p in checkpoints.items()},
        )
    if family is None:
        raise ValueError(f"--family is required for --arch {arch}")
    path = (
        checkpoint_layout.shared_checkpoint(CHECKPOINTS_DIR, corpus, family)
        if arch == "shared"
        else checkpoint_layout.combiner_checkpoint(
            CHECKPOINTS_DIR, corpus, ensemble_family_key(corpus, family)
        )
    )
    if not path.exists():
        raise FileNotFoundError(f"no {SOURCE_STAGE[arch]} checkpoint at {path}")
    return PromotedModel(
        arch, corpus, family, {"model": path}, {"model": _manifest_run_id(path, allow_unlinked)}
    )


def _replicate_files(
    arch: str, corpus: str, family: str, idx: int, seed: int
) -> Tuple[Optional[Path], Optional[Path], str]:
    """The file(s) one seed replicate saved: (scored checkpoint, uh4 copy directory, problem).
    sh4: checkpoint_layout.shared_replicate_checkpoint. uh4: the copy's directory
    (checkpoint_layout.replicate_dir) with every specialist of the corpus and exactly one
    combiner pool file (best_mean__*.pt, what uh4 scored); anything else is a problem."""
    stage = SOURCE_STAGE[arch]
    if arch == "shared":
        path = checkpoint_layout.shared_replicate_checkpoint(
            CHECKPOINTS_DIR, corpus, family, stage, idx, seed
        )
        return (path, None, "") if path.exists() else (None, None, str(path))
    copy_dir = checkpoint_layout.replicate_dir(CHECKPOINTS_DIR, corpus, stage, idx, seed)
    combiners = sorted(copy_dir.glob(f"{Path(checkpoint_layout.BEST_MEAN).stem}__*.pt"))
    absent = [
        str(p)
        for h in CORPUS_ENSEMBLE_HEADS[corpus]
        if not (p := copy_dir / checkpoint_layout.specialist_name(h)).exists()
    ]
    if len(combiners) != 1 or absent:
        return None, None, (
            f"{copy_dir}: {len(combiners)} combiner file(s) (need exactly 1), "
            f"missing specialists {absent}"
        )
    return combiners[0], copy_dir, ""


def resolve_replicates(
    corpus: str, family: str, client: Any, arch: str = "shared"
) -> List[PromotedModel]:
    """sh4's (arch shared) or uh4's (arch independent) finished seed replicates of the
    promoted model, one PromotedModel each: the runs of that stage in the family's experiment
    tagged replicate_of = the promoted checkpoint's manifest run, each mapped to what it saved
    from its replicate_idx and trial__seed (_replicate_files). A listed replicate whose files
    are not on disk (e.g. trained on Colab, not copied home) is an error, so a comparison
    never silently runs on fewer copies than the stage logged."""
    stage = SOURCE_STAGE[arch]
    source = resolve_promoted(arch, corpus, family).source_run_ids["model"]
    if source is None:  # resolve_promoted refuses an unlinked checkpoint; kept for the type
        raise LookupError(f"the promoted {family} checkpoint on {corpus} names no source run")
    exp = client.get_experiment_by_name(EXPERIMENT_BY_FAMILY[family])
    if exp is None:
        raise LookupError(f"no MLflow experiment {EXPERIMENT_BY_FAMILY[family]!r}")
    runs = eval_runs(
        client, exp.experiment_id, corpus, stage, replicates=True, tags={REPLICATE_OF_TAG: source}
    )
    models: List[PromotedModel] = []
    missing: List[str] = []
    for run in sorted(runs, key=lambda r: int(r.data.tags[REPLICATE_IDX_TAG])):
        idx = int(run.data.tags[REPLICATE_IDX_TAG])
        path, copy_dir, problem = _replicate_files(
            arch, corpus, family, idx, int(run.data.params["trial__seed"])
        )
        if path is None:
            missing.append(problem)
            continue
        models.append(
            PromotedModel(
                arch,
                corpus,
                family,
                {"model": path},
                {"model": run.info.run_id},
                replicate_of=source,
                replicate_idx=idx,
                specialist_dir=copy_dir,
            )
        )
    if missing:
        raise FileNotFoundError(
            f"{stage} logged {len(runs)} finished replicate(s) of run {source}, but their files "
            f"are not on disk as expected: {missing}"
        )
    if not models:
        raise FileNotFoundError(
            f"no finished {stage} replicate of run {source} ({corpus}/{family})"
        )
    return models


Scored = Tuple[Dict[str, float], Dict[str, dict]]


def score_tfidf(model: PromotedModel, split: str) -> Scored:
    """tf4's scoring of each head's pipeline (same input column, rows with a label, macro/
    weighted F1, accuracy, per-language macro F1 on >=2 rows) on data/cleaned/<corpus>/
    <split>.parquet (CLEANED_SPLIT or RAW_SPLIT), as canonical
    `{base}__{head}__{lang}__{agg}` metrics plus the mean over heads under `global` (the
    aggregation sh/uh use; tf4 itself logs no global)."""
    import joblib  # pylint: disable=import-outside-toplevel

    ds = TFIDFDataset.load(corpus=model.corpus, split=split)
    metrics: Dict[str, float] = {}
    predictions: Dict[str, dict] = {}
    for head, path in model.checkpoints.items():
        pipeline = joblib.load(path)
        idx, y_true = ds.valid_indices(head)
        if len(idx) == 0:
            log.warning("[tfidf] head %s: no labelled rows in %s", head, split)
            continue
        texts = [ds.texts[i] for i in idx]
        y_pred = np.asarray(pipeline.predict(texts))
        # tf4's scores without its baselines; an id outside the vocabulary has no metric name
        metrics.update(
            eval_.head_test_metrics(
                f"tfidf/{head}",
                head,
                y_true,
                y_pred,
                ds.lang_ids[idx],
                GLOBAL_LANG_VOCAB,
                baselines=False,
                skip_unknown_lang=True,
                logger=log,
            )
        )
        predictions[head] = {
            "y_true": y_true,
            "y_pred": y_pred,
            "row_id": np.asarray(idx, dtype=np.int64),
        }
    for base in SUMMARY_BASES:
        per_head = [metrics[str(MetricKey(base, h))] for h in predictions]
        if per_head:
            metrics[str(MetricKey(base, HEAD_GLOBAL))] = float(np.mean(per_head))
    return metrics, predictions


def score_transformer(model: PromotedModel, split: str, device: Any) -> Scored:
    """sh4's/uh4's own evaluation function on the cleaned test split, or for RAW_SPLIT on
    the raw twin's caches under RAW_TEST_PROCESSED_DATA (uh: its specialist embeddings
    under RAW_TEST_ENSEMBLE_DATA/<checkpoint fingerprint>, built on first use)."""
    # model_test_scoring imports torch
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation import model_test_scoring

    raw = split == RAW_SPLIT
    roots: Dict[str, Any] = {"processed_root": RAW_TEST_PROCESSED_DATA if raw else None}
    evaluate_fn: Callable[..., Any]
    if model.arch == "shared":
        evaluate_fn = model_test_scoring.evaluate_checkpoint_on_test
    else:
        evaluate_fn = model_test_scoring.evaluate_ensemble_on_test
        # one embedding cache per scored model: build_embedding_cache never rebuilds an
        # existing file, so a later promotion must not find this model's embeddings
        roots["cache_root"] = RAW_TEST_ENSEMBLE_DATA / model.fingerprint[:16] if raw else None
        if model.specialist_dir is not None:
            # a uh4 seed replicate: its own specialists, and for cleaned test the embedding
            # cache uh4 built for this copy (hpo_stage_transformer._independent_seed_replicates)
            roots["specialist_dir"] = model.specialist_dir
            if not raw:
                roots["cache_root"] = ENSEMBLE_DATA / "replicates" / model.specialist_dir.name
    result = evaluate_fn(
        model.family,
        model.corpus,
        model.checkpoints["model"],
        device,
        return_predictions=True,
        **roots,
    )
    assert isinstance(result, tuple), "return_predictions=True yields (metrics, predictions)"
    metrics, predictions = result
    return model_test_scoring.scored_metrics(metrics), predictions


def score(model: PromotedModel, split: str, device: Any = None) -> Scored:
    """Score one promoted model on `split` (CLEANED_SPLIT "test" | RAW_SPLIT "test_raw"):
    (metrics as MetricKey strings, per-head predictions). `device` (torch device) is used for
    transformer models only."""
    if is_tfidf(model.arch):
        return score_tfidf(model, split)
    return score_transformer(model, split, device)


def compare_cleaned_raw(pairs: Sequence[Tuple[Scored, Scored]]) -> pl.DataFrame:
    """Raw against cleaned on the same rows, per head, over every scored copy (one for a
    promoted model, N for sh4's replicates); `pairs` holds each copy's (cleaned, raw) scores.
    McNemar per copy (model_significance.mcnemar_test), Holm-corrected over every head x copy test
    of this call; the two-level paired bootstrap of macro-F1(raw) - macro-F1(cleaned) over the
    copies (model_bootstrap.bootstrap_macro_f1 with paired=True: each round compares one copy's
    raw scores with the SAME copy's cleaned scores). `flips` = mean count of rows whose prediction
    changed; `p_holm_max` < ALPHA means every copy differs. `p_boot` is the bootstrap's two-sided
    p of the macro-F1 difference, uncorrected (a reader corrects it over its own family)."""
    heads = [h for h in pairs[0][0][1] if all(h in c[1] and h in r[1] for c, r in pairs)]
    rows: List[dict] = []
    p_raw: List[float] = []
    for head in heads:
        cleaned = [c[1][head] for c, _ in pairs]
        raw = [r[1][head] for _, r in pairs]
        y_true = cleaned[0]["y_true"]
        for c, r in zip(cleaned, raw):
            if not (
                np.array_equal(c["y_true"], y_true)
                and np.array_equal(r["y_true"], y_true)
                and np.array_equal(c["row_id"], r["row_id"])
            ):
                raise ValueError(f"{head}: cleaned and raw predictions are not row-aligned")
        tests = [mcnemar_test(y_true, c["y_pred"], r["y_pred"]) for c, r in zip(cleaned, raw)]
        p_raw.extend(t["p_value"] for t in tests)
        boot = bootstrap_macro_f1(
            y_true, [r["y_pred"] for r in raw], [c["y_pred"] for c in cleaned], paired=True
        )
        rows.append(
            {
                "head": head,
                "copies": len(pairs),
                "f1_cleaned": boot["mean_b"],
                "f1_raw": boot["mean_a"],
                "diff": boot["diff"],
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "p_boot": boot["p_two_sided"],
                "flips": float(
                    np.mean([(c["y_pred"] != r["y_pred"]).sum() for c, r in zip(cleaned, raw)])
                ),
                "n_tests": len(tests),
            }
        )
    holm = iter(holm_correct(p_raw))
    for row in rows:
        ps = [next(holm) for _ in range(row.pop("n_tests"))]
        row["p_holm_min"], row["p_holm_max"] = min(ps), max(ps)
    return pl.DataFrame(rows)
