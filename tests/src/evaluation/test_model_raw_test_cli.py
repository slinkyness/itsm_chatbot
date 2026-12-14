"""Tests for src/evaluation/model_raw_test_cli.py and the other-root options the raw test twin's
caches are read through: ProcessedDataset.load(root=), build_embedding_cache(processed_root=,
splits=), the evaluators' processed_root, the test_raw__ metric namespace
(mlflow_naming.RawTestMetricKey), the MLflow layout of a run and the variant arms.

Real tiny parquet files, real sklearn pipelines and a real sqlite MLflow store; only the
encoder checkpoints, tokenizers and the transformer evaluate() loop are stand-ins.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import MagicMock, patch

import mlflow
import numpy as np
import torch

from src.evaluation import model_raw_test as rtr
from src.evaluation import model_raw_test_cli as cli
from src.evaluation import model_test_scoring
from src.schema.checkpoint_layout import write_checkpoint_manifest
from src.model import transformer_worker
from src.schema.mlflow_naming import (
    ARCH_TFIDF_SHARED,
    RAW_TEST_EXPERIMENT,
    RAW_TEST_METRIC_PREFIX,
    REPLICATE_IDX_TAG,
    REPLICATE_OF_TAG,
    TEST_METRIC_PREFIX,
    TFIDF_SHARED_EXPERIMENT,
    MetricCategory,
    MetricKey,
    RawTestMetricKey,
    classify_metric_key,
    is_tfidf,
)
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from tests.conftest import checked
from tests.src.evaluation.test_model_raw_test import CORPUS, HEADS, _write_tfidf_checkpoints
from tests.src.model.conftest import small_processed_dataset
from utils.paths import RAW_TEST_FILE


class _FakeEncoder:
    """Stand-in for a reloaded sh3 checkpoint: .to/.eval and the cfg fields read."""

    def __init__(self):
        self.cfg = argparse.Namespace(
            model_name="xlmr",
            max_seq_length=32,
            input_key="truncated",
            num_classes={h: 2 for h in HEADS},
            resolved_weights=(None, 0.5),
        )

    def to(self, _device):
        return self

    def eval(self):
        return self


def _write_processed(root: Path, corpus: str, n: int = 8) -> None:
    """<root>/<corpus>/xlmr_32_truncated/test.pt, the layout load_model writes."""
    ds = small_processed_dataset(n=n, hierarchical=False, seq_len=6)
    cache_dir = root / corpus / "xlmr_32_truncated"
    cache_dir.mkdir(parents=True)
    torch.save(
        {"input_ids": ds.input_ids, "attention_mask": ds.attention_mask, "labels": ds.labels},
        cache_dir / "test.pt",
    )


def test_processed_root(tmp_path):
    """ProcessedDataset.load(root=) and evaluate_checkpoint_on_test(processed_root=) read the
    raw twin's caches from their own root; without it the default root is read."""
    violations: list[str] = []
    raw_root = tmp_path / "raw_test" / "processed"
    _write_processed(raw_root, CORPUS)

    with checked(violations, "load_reads_given_root"):
        ds = model_test_scoring.ProcessedDataset.load(
            corpus=CORPUS, model_key="xlmr", max_len=32, inp_key="truncated", split="test",
            root=raw_root,
        )
        if len(ds) != 8:
            violations.append(f"load_reads_given_root: expected the 8 cached rows, got {len(ds)}")

    with checked(violations, "load_default_root_unchanged"):
        try:
            model_test_scoring.ProcessedDataset.load(
                corpus="no_such_corpus", model_key="xlmr", max_len=32, inp_key="truncated",
                split="test",
            )
        except FileNotFoundError as exc:
            if str(raw_root) in str(exc):
                violations.append(
                    "load_default_root_unchanged: without root= it must not read the raw root"
                )
        else:
            violations.append("load_default_root_unchanged: a missing cache must raise")

    with checked(violations, "shared_evaluator_scores_root"):
        with (
            patch.object(
                transformer_worker, "load_transformer_checkpoint", return_value=_FakeEncoder()
            ),
            patch.object(
                model_test_scoring, "evaluate", return_value=({"f1__priority__all__m": 0.5}, None)
            ) as ev,
        ):
            model_test_scoring.evaluate_checkpoint_on_test(
                "xlmr", CORPUS, tmp_path / "best_mean.pt", torch.device("cpu"),
                processed_root=raw_root,
            )
        if len(ev.call_args.args[1].dataset) != 8:
            violations.append(
                "shared_evaluator_scores_root: every cached row under processed_root must be scored"
            )

    if violations:
        raise AssertionError(
            f"Validation def processed_root failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_embedding_cache_processed_root(tmp_path):
    """build_embedding_cache(processed_root=, splits=) encodes only the requested split from
    the given root, and evaluate_ensemble_on_test hands both roots through (building only
    the scored split), while the phase-four default still builds train and test."""
    violations: list[str] = []
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    hp = {"model_name": "mbert", "max_seq_length": 64, "input": "full"}
    for h in HEADS:
        torch.save({"state_dict": {}, "metrics": {}, "hp": hp}, ckpt_dir / f"specialist_{h}.pt")
    ds = small_processed_dataset(n=8, hierarchical=False, seq_len=6)
    fake = MagicMock()
    fake.to.return_value = fake
    fake.eval.return_value = fake
    fake.encode.side_effect = lambda ids, _mask, _tt=None: torch.randn(ids.size(0), 4)
    raw_root, out_root = tmp_path / "processed_raw", tmp_path / "ensemble_raw"

    with checked(violations, "only_requested_split_from_root"):
        with (
            patch.object(transformer_worker, "load_transformer_checkpoint", return_value=fake),
            patch.object(transformer_worker.ProcessedDataset, "load", return_value=ds) as load,
        ):
            transformer_worker.build_embedding_cache(
                CORPUS, "mbert", torch.device("cpu"), checkpoint_dir=ckpt_dir,
                out_root=out_root, processed_root=raw_root, splits=("test",),
            )
        written = sorted(p.name for p in (out_root / CORPUS / "mbert").glob("*.pt"))
        if written != ["test.pt"]:
            violations.append(f"only_requested_split_from_root: expected [test.pt], got {written}")
        reads = [(c.kwargs["split"], c.kwargs["root"]) for c in load.call_args_list]
        if reads != [("test", raw_root)]:
            violations.append(
                f"only_requested_split_from_root: expected one test read from {raw_root}, got {reads}"
            )

    with checked(violations, "ensemble_evaluator_passes_roots"):
        stop = RuntimeError("stop after the cache build")
        with patch.object(transformer_worker, "build_embedding_cache", side_effect=stop) as build:
            for kwargs in ({}, {"processed_root": raw_root, "cache_root": out_root}):
                try:
                    model_test_scoring.evaluate_ensemble_on_test(
                        "mbert", CORPUS, tmp_path / "combiner.pt", torch.device("cpu"), **kwargs
                    )
                except RuntimeError as raised:
                    if raised is not stop:
                        violations.append(
                            f"ensemble_evaluator_passes_roots: expected the stub's stop error, "
                            f"got {raised!r}"
                        )
                else:
                    violations.append(
                        "ensemble_evaluator_passes_roots: must stop at the patched cache build, "
                        "returned normally"
                    )
        got = [
            (c.kwargs["processed_root"], c.kwargs["out_root"], c.kwargs["splits"])
            for c in build.call_args_list
        ]
        expected = [(None, None, ("train", "test")), (raw_root, out_root, ("test",))]
        if got != expected:
            violations.append(f"ensemble_evaluator_passes_roots: expected {expected}, got {got}")

    if violations:
        raise AssertionError(
            f"Validation def build_embedding_cache(processed_root=) failed with {len(violations)} "
            "error(s):\n" + "\n".join(violations)
        )


def test_raw_metric_names():
    violations: list[str] = []
    cleaned = {str(MetricKey("f1", "priority")): 0.8, str(MetricKey("f1", "priority", "de")): 0.7}
    raw = {str(MetricKey("f1", "priority")): 0.6}
    out = cli.prefixed_metrics(cleaned, raw)

    with checked(violations, "separate_prefixes"):
        expected = {
            f"{TEST_METRIC_PREFIX}f1__priority__all__m": 0.8,
            f"{TEST_METRIC_PREFIX}f1__priority__de__m": 0.7,
            f"{RAW_TEST_METRIC_PREFIX}f1__priority__all__m": 0.6,
        }
        if out != expected:
            violations.append(f"separate_prefixes: expected {expected}, got {out}")
    with checked(violations, "classified_apart_from_test"):
        cats = {k: classify_metric_key(k) for k in out}
        if cats[f"{RAW_TEST_METRIC_PREFIX}f1__priority__all__m"] is not (
            MetricCategory.RAW_TEST_EVALUATION
        ) or cats[f"{TEST_METRIC_PREFIX}f1__priority__all__m"] is not MetricCategory.TEST_EVALUATION:
            violations.append(f"classified_apart_from_test: got {cats}")
    with checked(violations, "parse_round_trip"):
        key = f"{RAW_TEST_METRIC_PREFIX}f1__global__all__m"
        parsed = RawTestMetricKey.parse(key)
        if parsed is None or str(parsed) != key or RawTestMetricKey.parse("test__f1__a__all__m"):
            violations.append(f"parse_round_trip: got {parsed!r}")
    with checked(violations, "non_canonical_raises"):
        try:
            cli.prefixed_metrics({"elapsed_seconds": 1.0}, {})
        except ValueError:
            pass
        else:
            violations.append("non_canonical_raises: a non-canonical key must raise")

    if violations:
        raise AssertionError(
            f"Validation def prefixed_metrics / RawTestMetricKey failed with {len(violations)} "
            "error(s):\n" + "\n".join(violations)
        )


def test_log_to_mlflow(tmp_path, mlflow_scratch):
    violations: list[str] = []
    ckpt = tmp_path / "best_mean.pt"
    ckpt.write_bytes(b"weights")
    model = rtr.PromotedModel("shared", CORPUS, "xlmr", {"model": ckpt}, {"model": "sh3run"})
    twin = rtr.TwinCheck(sha256="a" * 64, n_rows=8, n_text_changed=3)
    pred = {"priority": {"y_true": np.zeros(8), "y_pred": np.zeros(8), "row_id": np.arange(8)}}
    cleaned = ({str(MetricKey("f1", "priority")): 0.8}, pred)
    raw = ({str(MetricKey("f1", "priority")): 0.6}, pred)
    exp_id = mlflow.create_experiment(RAW_TEST_EXPERIMENT)
    test_file = tmp_path / RAW_TEST_FILE

    run_id = cli.log_to_mlflow(exp_id, model, twin, test_file, cleaned, raw, "cpu")
    client = mlflow.MlflowClient()
    run = client.get_run(run_id)

    with checked(violations, "both_prefixes_and_counts"):
        expected = {
            f"{TEST_METRIC_PREFIX}f1__priority__all__m": 0.8,
            f"{RAW_TEST_METRIC_PREFIX}f1__priority__all__m": 0.6,
            "raw_rows": 8.0,
            "raw_rows_text_changed": 3.0,
        }
        if run.data.metrics != expected:
            violations.append(f"both_prefixes_and_counts: expected {expected}, got {run.data.metrics}")
    with checked(violations, "tagged_as_robustness_check"):
        tags = run.data.tags
        want = {"source_stage": "sh4", "eval_split": "test_raw", "source_run_id": "sh3run",
                "arch": "shared", "checkpoint_sha256": model.fingerprint}
        wrong = {k: tags.get(k) for k, v in want.items() if tags.get(k) != v}
        if wrong or "stage" in tags:
            violations.append(
                f"tagged_as_robustness_check: wrong tags {wrong}; must carry no `stage` tag, "
                f"got stage={tags.get('stage')!r}"
            )
    with checked(violations, "both_prediction_artifacts"):
        paths = {a.path for a in client.list_artifacts(run_id)}
        if not {"predictions", "predictions_test_raw"} <= paths:
            violations.append(f"both_prediction_artifacts: got {paths}")
    with checked(violations, "same_identity_updates_run"):
        again = cli.log_to_mlflow(exp_id, model, twin, test_file, cleaned, raw, "cpu")
        other = cli.log_to_mlflow(
            exp_id, model, rtr.TwinCheck("b" * 64, 8, 3), test_file, cleaned, raw, "cpu"
        )
        if again != run_id or other == run_id:
            violations.append(
                "same_identity_updates_run: a repeated command must update its run and another "
                f"raw file must get its own, got {run_id}/{again}/{other}"
            )
    with checked(violations, "replicate_tagged_and_named"):
        rep_ckpt = tmp_path / "replicate_sh4__1__seed7.pt"
        rep_ckpt.write_bytes(b"replicate weights")
        rep = rtr.PromotedModel(
            "shared",
            CORPUS,
            "xlmr",
            {"model": rep_ckpt},
            {"model": "sh4rep"},
            replicate_of="sh3run",
            replicate_idx=1,
        )
        rep_run = client.get_run(
            cli.log_to_mlflow(exp_id, rep, twin, test_file, cleaned, raw, "cpu")
        )
        tags = rep_run.data.tags
        want = {
            REPLICATE_OF_TAG: "sh3run",
            REPLICATE_IDX_TAG: "1",
            "source_run_id": "sh4rep",
            "mlflow.runName": f"raw_test__{CORPUS}__shared__xlmr__replicate1",
        }
        wrong = {k: tags.get(k) for k, v in want.items() if tags.get(k) != v}
        if wrong or rep_run.info.run_id == run_id:
            violations.append(f"replicate_tagged_and_named: wrong tags {wrong}")
        if REPLICATE_OF_TAG in run.data.tags:
            violations.append(
                "replicate_tagged_and_named: a promoted model's run has no replicate tag"
            )

    if violations:
        raise AssertionError(
            f"Validation def log_to_mlflow failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tfidf_shared_arm(tmp_path, monkeypatch):
    """The shared TF-IDF arm (--arch tfidf_shared --family <variant>): its checkpoints are read
    from checkpoints/<corpus>/tfidf_shared/<variant>/, it is scored by the TF-IDF path, and its
    runs go to the arm's own experiment with model_family tfidf and the variant as model_name,
    so the raw_test_robustness experiment's readers never mix it with tf4."""
    violations: list[str] = []
    monkeypatch.setattr(rtr, "CHECKPOINTS_DIR", tmp_path)
    variant_dir = tmp_path / CORPUS / ARCH_TFIDF_SHARED / "shared_c"

    with checked(violations, "reads_variant_directory"):
        tf4_paths = _write_tfidf_checkpoints(tmp_path)
        variant_dir.mkdir(parents=True)
        for i, (head, path) in enumerate(tf4_paths.items()):
            copy = variant_dir / path.name
            copy.write_bytes(path.read_bytes())
            write_checkpoint_manifest(copy, f"armrun{i}", "tf3")
        model = rtr.resolve_promoted(ARCH_TFIDF_SHARED, CORPUS, "tfidf_shared_c")
        expected = {h: variant_dir / p.name for h, p in tf4_paths.items()}
        if model.checkpoints != expected or model.family != "tfidf_shared_c":
            violations.append(
                f"reads_variant_directory: expected {expected} under family tfidf_shared_c, got {model}"
            )

    with checked(violations, "variant_required"):
        try:
            rtr.resolve_promoted(ARCH_TFIDF_SHARED, CORPUS, None)
        except ValueError:
            pass
        else:
            violations.append("variant_required: --arch tfidf_shared without a variant must be refused")

    with checked(violations, "scored_by_the_tfidf_path"):
        if not (is_tfidf(ARCH_TFIDF_SHARED) and is_tfidf("tfidf") and not is_tfidf("shared")):
            violations.append("scored_by_the_tfidf_path: is_tfidf must hold for tfidf and tfidf_shared only")
        if rtr.SOURCE_STAGE[ARCH_TFIDF_SHARED] != "tf4":
            violations.append("scored_by_the_tfidf_path: the arm's source stage is tf4")

    with checked(violations, "own_experiment"):
        if cli.experiment_for(ARCH_TFIDF_SHARED) != TFIDF_SHARED_EXPERIMENT:
            violations.append("own_experiment: arm runs must go to the arm's experiment")
        for arch in ("tfidf", "shared", "independent"):
            if cli.experiment_for(arch) != RAW_TEST_EXPERIMENT:
                violations.append(f"own_experiment: {arch} runs must stay in {RAW_TEST_EXPERIMENT}")
        if TFIDF_SHARED_EXPERIMENT in EXPERIMENT_BY_FAMILY.values():
            violations.append("own_experiment: the arm's experiment must stay outside EXPERIMENT_BY_FAMILY")

    with checked(violations, "identity_tags"):
        twin = MagicMock(sha256="rawsha")
        arm = rtr.PromotedModel(ARCH_TFIDF_SHARED, CORPUS, "tfidf_per_target_c", {})
        tags = cli.identity_tags(arm, twin)
        if (tags["model_family"], tags.get("model_name"), tags["arch"]) != (
            "tfidf",
            "tfidf_per_target_c",
            ARCH_TFIDF_SHARED,
        ):
            violations.append(f"identity_tags: arm tags wrong, got {tags}")
        tf4 = rtr.PromotedModel("tfidf", CORPUS, "tfidf", {})
        tf4_tags = cli.identity_tags(tf4, twin)
        if "model_name" in tf4_tags or tf4_tags["model_family"] != "tfidf":
            violations.append(f"identity_tags: tf4 tags must be unchanged, got {tf4_tags}")

    if violations:
        raise AssertionError(
            f"Validation def tfidf_shared_arm failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_variant_arm(tmp_path, mlflow_scratch):
    """--experiment ticket_cls_byt5_ctx1024: the slot's checkpoint must come from that
    experiment, the CLI refuses other arch/family/replicate combinations, and the runs go to
    the arm's own raw-test experiment (inside db_migrate's non-HPO scope) with a
    source_experiment tag."""
    # pylint: disable-next=import-outside-toplevel
    from src.schema.mlflow_naming import BYT5_CONTEXT_EXPERIMENT, BYT5_CONTEXT_RAW_TEST_EXPERIMENT
    # pylint: disable-next=import-outside-toplevel
    from src.tracking.db_migrate import _NON_HPO_EXPERIMENTS

    violations: list[str] = []
    client = mlflow.MlflowClient()
    arm_exp = client.create_experiment(BYT5_CONTEXT_EXPERIMENT)
    other_exp = client.create_experiment(EXPERIMENT_BY_FAMILY["byt5"])
    arm_run = client.create_run(arm_exp).info.run_id
    canonical_run = client.create_run(other_exp).info.run_id
    ckpt = tmp_path / "best_mean.pt"
    ckpt.write_bytes(b"weights")

    def _model(run_id):
        return rtr.PromotedModel("shared", CORPUS, "byt5", {"model": ckpt}, {"model": run_id})

    with checked(violations, "accepts_arm_checkpoint"):
        cli.check_variant_source(_model(arm_run), BYT5_CONTEXT_EXPERIMENT, client)
    with checked(violations, "refuses_canonical_checkpoint"):
        try:
            cli.check_variant_source(_model(canonical_run), BYT5_CONTEXT_EXPERIMENT, client)
        except ValueError:
            pass
        else:
            violations.append(
                "refuses_canonical_checkpoint: a slot produced outside the arm must be refused"
            )

    with checked(violations, "cli_combinations"):
        parse = cli.build_parser().parse_args
        base = ["--corpus", CORPUS, "--experiment", BYT5_CONTEXT_EXPERIMENT]
        cli._check_variant_args(parse([*base, "--arch", "shared", "--family", "byt5"]))
        for extra in (
            ["--arch", "shared", "--family", "xlmr"],
            ["--arch", "independent", "--family", "byt5"],
            ["--arch", "shared", "--family", "byt5", "--replicates"],
            ["--arch", "shared", "--family", "byt5", "--allow-unlinked-checkpoint"],
        ):
            try:
                cli._check_variant_args(parse([*base, *extra]))
            except ValueError:
                pass
            else:
                violations.append(f"cli_combinations: {extra} with --experiment must be refused")

    with checked(violations, "own_raw_experiment"):
        if cli.experiment_for("shared", BYT5_CONTEXT_EXPERIMENT) != BYT5_CONTEXT_RAW_TEST_EXPERIMENT:
            violations.append("own_raw_experiment: arm runs must go to the arm's raw-test experiment")
        if cli.experiment_for("shared") != RAW_TEST_EXPERIMENT:
            violations.append("own_raw_experiment: canonical runs must stay where they were")
        if BYT5_CONTEXT_RAW_TEST_EXPERIMENT not in _NON_HPO_EXPERIMENTS:
            violations.append(
                "own_raw_experiment: the arm's raw-test experiment must be in "
                "db_migrate._NON_HPO_EXPERIMENTS"
            )

    with checked(violations, "source_experiment_tag"):
        model = _model(arm_run)
        model.source_experiment = BYT5_CONTEXT_EXPERIMENT
        pred = {"priority": {"y_true": np.zeros(4), "y_pred": np.zeros(4), "row_id": np.arange(4)}}
        scores = ({str(MetricKey("f1", "priority")): 0.5}, pred)
        exp_id = client.create_experiment(BYT5_CONTEXT_RAW_TEST_EXPERIMENT)
        run_id = cli.log_to_mlflow(
            exp_id, model, rtr.TwinCheck("c" * 64, 4, 1), tmp_path / RAW_TEST_FILE,
            scores, scores, "cpu",
        )
        tag = client.get_run(run_id).data.tags.get(cli.SOURCE_EXPERIMENT_TAG)
        if tag != BYT5_CONTEXT_EXPERIMENT:
            violations.append(f"source_experiment_tag: expected {BYT5_CONTEXT_EXPERIMENT}, got {tag}")

    if violations:
        raise AssertionError(
            f"Validation def variant_arm failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_tfidf_char_arm(tmp_path, monkeypatch):
    """The character n-gram TF-IDF arm (--arch tfidf_char, no --family): checkpoints from
    checkpoints/<corpus>/tfidf_char/, scored by the TF-IDF path from tf4's stage, runs in the
    arm's own experiment with model_family tfidf and model_name tfidf_char."""
    # pylint: disable-next=import-outside-toplevel
    from src.schema.mlflow_naming import ARCH_TFIDF_CHAR, TFIDF_CHAR_EXPERIMENT

    violations: list[str] = []
    monkeypatch.setattr(rtr, "CHECKPOINTS_DIR", tmp_path)
    arm_dir = tmp_path / CORPUS / ARCH_TFIDF_CHAR
    with checked(violations, "reads_arm_directory"):
        tf4_paths = _write_tfidf_checkpoints(tmp_path)
        arm_dir.mkdir(parents=True)
        for i, path in enumerate(tf4_paths.values()):
            copy = arm_dir / path.name
            copy.write_bytes(path.read_bytes())
            write_checkpoint_manifest(copy, f"charrun{i}", "tf3")
        model = rtr.resolve_promoted(ARCH_TFIDF_CHAR, CORPUS, None)
        expected = {h: arm_dir / p.name for h, p in tf4_paths.items()}
        if model.checkpoints != expected or model.family != rtr.TFIDF_CHAR_FAMILY:
            violations.append(f"reads_arm_directory: expected {expected} as tfidf_char, got {model}")
    with checked(violations, "stage_and_experiment"):
        if not is_tfidf(ARCH_TFIDF_CHAR) or rtr.SOURCE_STAGE[ARCH_TFIDF_CHAR] != "tf4":
            violations.append("stage_and_experiment: scored by the TF-IDF path from tf4")
        if cli.experiment_for(ARCH_TFIDF_CHAR) != TFIDF_CHAR_EXPERIMENT:
            violations.append("stage_and_experiment: runs must go to the arm's experiment")
        if cli.experiment_for(ARCH_TFIDF_SHARED) != TFIDF_SHARED_EXPERIMENT or cli.experiment_for("tfidf") != RAW_TEST_EXPERIMENT:
            violations.append("stage_and_experiment: the other arches' experiments must be unchanged")
    with checked(violations, "identity_tags"):
        tags = cli.identity_tags(rtr.PromotedModel(ARCH_TFIDF_CHAR, CORPUS, rtr.TFIDF_CHAR_FAMILY, {}),
                                 MagicMock(sha256="rawsha"))
        if (tags["model_family"], tags.get("model_name"), tags["arch"]) != ("tfidf", "tfidf_char", ARCH_TFIDF_CHAR):
            violations.append(f"identity_tags: got {tags}")
    with checked(violations, "cli_accepts_arch"):
        ns = cli.build_parser().parse_args(["--corpus", CORPUS, "--arch", ARCH_TFIDF_CHAR])
        if ns.arch != ARCH_TFIDF_CHAR or ns.family is not None:
            violations.append(f"cli_accepts_arch: parsed {ns}")
    if violations:
        raise AssertionError(
            f"Validation def tfidf_char_arm failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
