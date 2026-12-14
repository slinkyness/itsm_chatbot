"""model_raw_test_cli.py: the command line of the raw-test robustness check (model_raw_test.py).

Scores the promoted phase-four model, or with --replicates its finished seed replicates, on the
cleaned test split and on the uncleaned twin, prints both score sets and the paired
raw-vs-cleaned comparison (model_raw_test.compare_cleaned_raw), and logs each copy as its own
run in the MLflow experiment RAW_TEST_EXPERIMENT (found again by its identity tags, so
repeating a command updates that run). A replicate run is tagged replicate_of/replicate_idx
like the phase-four replicate runs.

Usage:
  python -m src.evaluation.model_raw_test_cli --corpus multi_lang --arch shared --family xlmr
  python -m src.evaluation.model_raw_test_cli --corpus linux_bugs --arch tfidf
  ... --arch shared --family byt5 --replicates   (every finished sh4 replicate)
  ... --arch independent --family mbert   (uh4's combiner over its specialists)
  ... --arch independent --family xlmr --replicates   (every finished uh4 replicate)
  ... --no-mlflow                         (print the scores only)
  ITSM_CHECKPOINTS_DIR=<root of the arm> ... --arch shared --family byt5 \
      --experiment ticket_cls_byt5_ctx1024   (a variant arm: the slot's checkpoint must come from
                                              that experiment; runs go to its own raw-test
                                              experiment, VARIANT_RAW_EXPERIMENTS)
Prerequisite: python -m scripts.build_eval_data raw-test --corpus <corpus>
  (for the 1,024-byte arm also --family byt5 --seq-len 1024)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import polars as pl

from src.config.model import ALL_CORPORA, SUPPORTED_BACKBONES
from src.evaluation.model_predictions import log_predictions_artifact
from src.evaluation.model_raw_test import (
    ARCHES,
    SOURCE_STAGE,
    SUMMARY_BASES,
    TFIDF_SHARED_FAMILIES,
    PromotedModel,
    Scored,
    TwinCheck,
    compare_cleaned_raw,
    raw_test_path,
    resolve_promoted,
    resolve_replicates,
    score,
    verify_twin,
)
from src.schema.mlflow_naming import (
    AGG_MEAN,
    ARCH_TFIDF_CHAR,
    ARCH_TFIDF_SHARED,
    BYT5_CONTEXT_EXPERIMENT,
    BYT5_CONTEXT_RAW_TEST_EXPERIMENT,
    CLEANED_SPLIT,
    HEAD_GLOBAL,
    LANG_ALL,
    RAW_SPLIT,
    RAW_TEST_EXPERIMENT,
    REPLICATE_IDX_TAG,
    REPLICATE_OF_TAG,
    SOURCE_RUN_ID_TAG,
    TFIDF_CHAR_EXPERIMENT,
    TFIDF_SHARED_EXPERIMENT,
    MetricKey,
    RawTestMetricKey,
    TestMetricKey,
    is_tfidf,
)
from src.tracking import mlflow_db, mlflow_logging
from utils.paths import RAW_TEST_PROCESSED_DATA, ROOT_DIR

# the TF-IDF arms that keep their raw-test runs in their own experiment
_ARM_EXPERIMENTS: Dict[str, str] = {
    ARCH_TFIDF_SHARED: TFIDF_SHARED_EXPERIMENT,
    ARCH_TFIDF_CHAR: TFIDF_CHAR_EXPERIMENT,
}
# --experiment values: a transformer variant arm trained in its own experiment and checkpoint root
# (ITSM_CHECKPOINTS_DIR), with the (arch, family) its slot holds and the experiment its raw-test
# runs go to, so the raw_test_robustness readers never merge it into the canonical cell.
VARIANT_ARMS: Dict[str, Tuple[str, str]] = {BYT5_CONTEXT_EXPERIMENT: ("shared", "byt5")}
VARIANT_RAW_EXPERIMENTS: Dict[str, str] = {
    BYT5_CONTEXT_EXPERIMENT: BYT5_CONTEXT_RAW_TEST_EXPERIMENT
}
SOURCE_EXPERIMENT_TAG = "source_experiment"
_BUILD_HINT = "python -m scripts.build_eval_data raw-test --corpus {corpus}"


def experiment_for(arch: str, source_experiment: Optional[str] = None) -> str:
    """The MLflow experiment a model's raw-test run goes to: a variant arm's own (by its
    --experiment), the shared and character n-gram TF-IDF arms' own experiments, every other
    arch the raw_test_robustness one."""
    if source_experiment is not None:
        return VARIANT_RAW_EXPERIMENTS[source_experiment]
    return _ARM_EXPERIMENTS.get(arch, RAW_TEST_EXPERIMENT)


def check_variant_source(model: PromotedModel, source_experiment: str, client: Any) -> None:
    """Refuse to score a slot whose checkpoint was not produced in `source_experiment`: with
    --experiment the checkpoint root must be the arm's (ITSM_CHECKPOINTS_DIR), and a canonical
    checkpoint found there instead would be logged as the arm's."""
    exp = client.get_experiment_by_name(source_experiment)
    if exp is None:
        raise LookupError(f"no MLflow experiment {source_experiment!r}")
    run_id = model.source_run_ids.get("model")
    if run_id is None:
        raise ValueError(f"--experiment needs a checkpoint with a manifest run: {model.checkpoints}")
    found = client.get_run(run_id).info.experiment_id
    if found != exp.experiment_id:
        raise ValueError(
            f"{model.checkpoints['model']} was produced by run {run_id} in experiment {found}, "
            f"not in {source_experiment!r} ({exp.experiment_id}); set ITSM_CHECKPOINTS_DIR to "
            "the arm's checkpoint root"
        )


def prefixed_metrics(cleaned: Mapping[str, float], raw: Mapping[str, float]) -> Dict[str, float]:
    """Both score sets under their own prefixes: cleaned as test__*, raw as test_raw__*."""
    out: Dict[str, float] = {}
    for prefix, metrics in ((TestMetricKey, cleaned), (RawTestMetricKey, raw)):
        for key, value in metrics.items():
            mk = MetricKey.parse(key)
            if mk is None:
                raise ValueError(f"expected a canonical metric key, got {key!r}")
            out[str(prefix(mk))] = float(value)
    return out


def summary_rows(cleaned: Mapping[str, float], raw: Mapping[str, float]) -> List[dict]:
    """One row per head (global first) with cleaned/raw macro F1 and accuracy and the
    raw-minus-cleaned difference, for the printed table."""
    heads = sorted(
        {mk.head for k in cleaned if (mk := MetricKey.parse(k)) is not None},
        key=lambda h: (h != HEAD_GLOBAL, h),
    )
    rows = []
    for head in heads:
        row: Dict[str, Any] = {"head": head}
        for base in SUMMARY_BASES:
            key = str(MetricKey(base, head, LANG_ALL, AGG_MEAN))
            if key in cleaned and key in raw:
                row[base] = (cleaned[key], raw[key], raw[key] - cleaned[key])
        rows.append(row)
    return rows


def identity_tags(model: PromotedModel, twin: TwinCheck) -> Dict[str, str]:
    """The tags a run is found by: a change of model file or raw file is another run. A
    shared TF-IDF variant (and the character n-gram arm) is model_family tfidf with the variant
    as model_name, as on its tf4 runs."""
    family_tags = (
        {"model_family": "tfidf", "model_name": model.family}
        if model.arch in _ARM_EXPERIMENTS
        else {"model_family": model.family}
    )
    return {
        "corpus": model.corpus,
        "arch": model.arch,
        **family_tags,
        "source_stage": SOURCE_STAGE[model.arch],
        "checkpoint_sha256": model.fingerprint,
        "test_file_sha256": twin.sha256,
    }


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def log_to_mlflow(
    experiment_id: str,
    model: PromotedModel,
    twin: TwinCheck,
    test_file: Path,
    cleaned: Scored,
    raw: Scored,
    device_label: str,
) -> str:
    """Log one robustness run (tracking URI already set) and return its id."""
    import mlflow  # pylint: disable=import-outside-toplevel

    replicate = model.replicate_idx is not None
    run_id, _ = mlflow_db.find_or_create_run(
        mlflow.MlflowClient(),
        experiment_id,
        identity_tags(model, twin),
        run_name=f"raw_test__{model.corpus}__{model.arch}__{model.family}"
        + (f"__replicate{model.replicate_idx}" if replicate else ""),
    )
    with mlflow.start_run(run_id=run_id):
        tags = {
            "eval_split": RAW_SPLIT,
            "test_file": str(
                test_file.resolve().relative_to(ROOT_DIR.resolve())
                if test_file.resolve().is_relative_to(ROOT_DIR.resolve())
                else test_file
            ),
            "device_name": device_label,
            **{
                (SOURCE_RUN_ID_TAG if key == "model" else f"{SOURCE_RUN_ID_TAG}__{key}"): rid
                for key, rid in model.source_run_ids.items()
                if rid
            },
            **(
                {
                    REPLICATE_OF_TAG: str(model.replicate_of),
                    REPLICATE_IDX_TAG: str(model.replicate_idx),
                }
                if replicate
                else {}
            ),
            **(
                {SOURCE_EXPERIMENT_TAG: model.source_experiment}
                if model.source_experiment
                else {}
            ),
        }
        mlflow.set_tags(tags)
        mlflow.log_metrics(
            {
                **prefixed_metrics(cleaned[0], raw[0]),
                "raw_rows": float(twin.n_rows),
                "raw_rows_text_changed": float(twin.n_text_changed),
            }
        )
        for split, (_, predictions) in ((CLEANED_SPLIT, cleaned), (RAW_SPLIT, raw)):
            log_predictions_artifact(
                predictions, corpus=model.corpus, arch=model.arch, family=model.family, split=split
            )
    return run_id


def _device(name: Optional[str]) -> Any:
    import torch  # pylint: disable=import-outside-toplevel

    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_parser() -> argparse.ArgumentParser:
    """CLI: --corpus, --arch, --family, --device, --allow-unlinked-checkpoint, --no-mlflow,
    --replicates and --experiment."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--corpus", required=True, choices=list(ALL_CORPORA))
    p.add_argument("--arch", required=True, choices=list(ARCHES))
    p.add_argument(
        "--family",
        choices=[*SUPPORTED_BACKBONES, *TFIDF_SHARED_FAMILIES],
        help="encoder family (required for --arch shared/independent), or the variant for "
        f"--arch {ARCH_TFIDF_SHARED}",
    )
    p.add_argument("--device", help="torch device (default cuda when available, else cpu)")
    p.add_argument(
        "--allow-unlinked-checkpoint",
        action="store_true",
        help="score a checkpoint without a valid verification manifest",
    )
    p.add_argument("--no-mlflow", action="store_true", help="print the scores, log nothing")
    p.add_argument(
        "--replicates",
        action="store_true",
        help="--arch shared/independent: score every finished sh4/uh4 seed replicate of the "
        "promoted model instead of the promoted model itself (read from MLflow even with "
        "--no-mlflow)",
    )
    p.add_argument(
        "--experiment",
        choices=list(VARIANT_ARMS),
        help="score a variant arm's slot (checkpoint root from ITSM_CHECKPOINTS_DIR): the "
        "checkpoint's run must belong to this experiment (checked in MLflow even with "
        "--no-mlflow); runs go to the arm's own raw-test experiment",
    )
    return p


def _check_variant_args(args: argparse.Namespace) -> None:
    """--experiment scores the promoted slot of a known arm with a linked checkpoint only."""
    if args.experiment is None:
        return
    arch, family = VARIANT_ARMS[args.experiment]
    if (args.arch, args.family) != (arch, family):
        raise ValueError(f"--experiment {args.experiment} needs --arch {arch} --family {family}")
    if args.replicates or args.allow_unlinked_checkpoint:
        raise ValueError(
            "--experiment scores the slot's linked checkpoint only (no --replicates, no "
            "--allow-unlinked-checkpoint); pin each run into the slot in turn"
        )


def _print_scores(label: str, cleaned: Scored, raw: Scored) -> None:
    print(label)
    print(
        f"  {'head':<12} {'F1 clean':>9} {'F1 raw':>9} {'delta':>8}   "
        f"{'acc clean':>9} {'acc raw':>9} {'delta':>8}"
    )
    for row in summary_rows(cleaned[0], raw[0]):
        cells = "   ".join(
            "{:>9.4f} {:>9.4f} {:>+8.4f}".format(*row.get(base, (np.nan,) * 3))
            for base in SUMMARY_BASES
        )
        print(f"  {row['head']:<12} {cells}")


def run(args: argparse.Namespace) -> List[str]:
    """Score cleaned and raw test with the promoted model (or, with --replicates, each sh4/uh4
    replicate), print the paired comparison, log one run per copy unless --no-mlflow; returns
    the logged run ids."""
    if args.replicates and args.arch not in ("shared", "independent"):
        raise ValueError(
            "--replicates needs --arch shared or independent (sh4/uh4 seed replicates)"
        )
    _check_variant_args(args)
    test_file = raw_test_path(args.corpus)
    if not test_file.exists() or (
        not is_tfidf(args.arch) and not (RAW_TEST_PROCESSED_DATA / args.corpus).is_dir()
    ):
        raise FileNotFoundError(
            f"no raw test files for {args.corpus}; run {_BUILD_HINT.format(corpus=args.corpus)}"
        )
    twin = verify_twin(test_file, args.corpus)
    if args.replicates:
        models = resolve_replicates(
            args.corpus, args.family, mlflow_db.get_mlflow_client(), arch=args.arch
        )
    else:
        models = [
            resolve_promoted(args.arch, args.corpus, args.family, args.allow_unlinked_checkpoint)
        ]
    if args.experiment is not None:
        check_variant_source(models[0], args.experiment, mlflow_db.get_mlflow_client())
        models[0].source_experiment = args.experiment
    device = None if is_tfidf(args.arch) else _device(args.device)
    print(
        f"{args.corpus} {args.arch}/{models[0].family} ({SOURCE_STAGE[args.arch]} "
        f"{'replicates' if args.replicates else 'model'}): "
        f"{twin.n_text_changed} of {twin.n_rows} test rows have different raw text"
    )
    pairs: List[Tuple[Scored, Scored]] = []
    for model in models:
        cleaned = score(model, CLEANED_SPLIT, device)
        raw = score(model, RAW_SPLIT, device)
        pairs.append((cleaned, raw))
        if device is not None and device.type == "cuda":
            import torch  # pylint: disable=import-outside-toplevel

            torch.cuda.empty_cache()
        label = (
            f"replicate {model.replicate_idx} ({model.checkpoints['model'].name})"
            if model.replicate_idx is not None
            else f"{SOURCE_STAGE[args.arch]} model"
        )
        _print_scores(label, cleaned, raw)

    print(f"raw vs cleaned over {len(pairs)} cop{'y' if len(pairs) == 1 else 'ies'}:")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=200):
        print(compare_cleaned_raw(pairs))

    if args.no_mlflow:
        return []
    print(mlflow_db.db_target_banner())
    device_label = (
        mlflow_logging.device_name(cuda=False)
        if device is None
        else mlflow_logging.device_name(device=device)
    )
    experiment = experiment_for(args.arch, args.experiment)
    experiment_id = mlflow_db.setup_mlflow(experiment)
    run_ids = [
        log_to_mlflow(experiment_id, model, twin, test_file, cleaned, raw, device_label)
        for model, (cleaned, raw) in zip(models, pairs)
    ]
    print(f"Logged to MLflow experiment {experiment!r}: runs {', '.join(run_ids)}")
    return run_ids


def main() -> None:
    """CLI entry: INFO logging, then run()."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()

