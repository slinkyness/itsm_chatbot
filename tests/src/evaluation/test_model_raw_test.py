"""Tests for src/evaluation/model_raw_test.py: the raw test twin, the promoted and replicate
models, their scoring on cleaned and raw text and the paired cleaned-vs-raw comparison. The
command line, the MLflow layout and the other-root cache options are in
test_model_raw_test_cli.py.

Real tiny parquet files and real sklearn pipelines; only the encoder checkpoints, tokenizers
and the transformer evaluate() loop are stand-ins (the same I/O boundary
tests/src/model/test_transformer_worker_specialist.py mocks).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import joblib
import mlflow
import numpy as np
import polars as pl
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config.model import (
    CORPUS_ENSEMBLE_HEADS,
    CORPUS_HEAD_MAP,
    ensemble_family_key,
    heads_for_corpus,
)
from src.evaluation import model_raw_test as rtr
from src.evaluation import model_raw_test_cli as cli
from src.evaluation import model_test_scoring
from src.schema.checkpoint_layout import tfidf_head_name as _safe_head
from src.schema.checkpoint_layout import write_checkpoint_manifest
from src.schema import checkpoint_layout, data_models_tfidf
from src.schema.mlflow_naming import (
    CLEANED_SPLIT,
    HEAD_GLOBAL,
    RAW_SPLIT,
    REPLICATE_IDX_TAG,
    REPLICATE_OF_TAG,
    MetricKey,
)
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from tests.conftest import checked
from utils.paths import CLEANED_TEST_FILE, RAW_TEST_FILE

CORPUS = "multi_lang"
HEADS = heads_for_corpus(CORPUS)
# Two keyword classes; the cleaned text keeps the keyword, the raw text of the second half
# hides it behind noise, so a keyword-trained pipeline is perfect on cleaned and not on raw.
KEYWORDS = ("alpha", "beta")
N_ROWS = 12


def _frame(raw: bool) -> pl.DataFrame:
    labels = [i % 2 for i in range(N_ROWS)]
    texts = [
        (f"zzq{i} qqz{i}" if raw and i >= N_ROWS // 2 else f"ticket {KEYWORDS[y]} text")
        for i, y in enumerate(labels)
    ]
    cols = {"full": texts, "truncated": texts}
    for head in HEADS:
        cols[CORPUS_HEAD_MAP[head]] = labels
    cols["language_encoded"] = [0] * N_ROWS
    return pl.DataFrame(cols)


def _write_corpus(root: Path, raw_frame: pl.DataFrame | None = None, tag: bool = False) -> Path:
    """data/cleaned/<CORPUS>/{test,test_raw}.parquet (+ cleaning_meta.json) under root."""
    corpus_dir = root / CORPUS
    corpus_dir.mkdir(parents=True, exist_ok=True)
    _frame(raw=False).write_parquet(corpus_dir / CLEANED_TEST_FILE)
    (raw_frame if raw_frame is not None else _frame(raw=True)).write_parquet(
        corpus_dir / RAW_TEST_FILE
    )
    (corpus_dir / "cleaning_meta.json").write_text(f'{{"language_tag": {str(tag).lower()}}}')
    return corpus_dir


def _write_tfidf_checkpoints(ckpt_root: Path) -> dict[str, Path]:
    """A keyword pipeline per head as tf3 saves it (best_<head>.pkl + manifest)."""
    ckpt_dir = ckpt_root / CORPUS / "tfidf"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    frame = _frame(raw=False)
    paths = {}
    for i, head in enumerate(HEADS):
        pipe = make_pipeline(TfidfVectorizer(), LogisticRegression())
        pipe.fit(frame["truncated"].to_list(), frame[CORPUS_HEAD_MAP[head]].to_numpy())
        path = ckpt_dir / f"best_{_safe_head(head)}.pkl"
        joblib.dump(pipe, path)
        write_checkpoint_manifest(path, f"tf3run{i}", "tf3")
        paths[head] = path
    return paths


def test_verify_twin(tmp_path, monkeypatch):
    violations: list[str] = []

    with checked(violations, "accepts_aligned_twin"):
        root = tmp_path / "aligned"
        corpus_dir = _write_corpus(root)
        monkeypatch.setattr(rtr, "CLEANED_DATA", root)
        twin = rtr.verify_twin(corpus_dir / RAW_TEST_FILE, CORPUS)
        if (twin.n_rows, twin.n_text_changed) != (N_ROWS, N_ROWS // 2):
            violations.append(
                "accepts_aligned_twin: the twin must report every row and count the rows whose "
                f"text differs, got {twin}"
            )
        if twin.sha256 != rtr.sha256_file(corpus_dir / RAW_TEST_FILE):
            violations.append(f"accepts_aligned_twin: sha256 must fingerprint the file, got {twin}")

    for label, bad in (
        ("rejects_reordered_rows", _frame(raw=True).reverse()),
        ("rejects_row_count", _frame(raw=True).head(N_ROWS - 1)),
        ("rejects_missing_column", _frame(raw=True).drop("truncated")),
    ):
        with checked(violations, label):
            root = tmp_path / label
            corpus_dir = _write_corpus(root, raw_frame=bad)
            monkeypatch.setattr(rtr, "CLEANED_DATA", root)
            try:
                rtr.verify_twin(corpus_dir / RAW_TEST_FILE, CORPUS)
            except ValueError:
                pass
            else:
                violations.append(f"{label}: a file not row-aligned with test.parquet must raise")

    with checked(violations, "rejects_language_tag_corpus"):
        root = tmp_path / "tagged"
        corpus_dir = _write_corpus(root, tag=True)
        monkeypatch.setattr(rtr, "CLEANED_DATA", root)
        try:
            rtr.verify_twin(corpus_dir / RAW_TEST_FILE, CORPUS)
        except ValueError as exc:
            if "language tag" not in str(exc):
                violations.append(f"rejects_language_tag_corpus: wrong reason, got {exc}")
        else:
            violations.append(
                "rejects_language_tag_corpus: a corpus whose cleaned text keeps the <xx> tag "
                "must be refused, the raw twin strips it"
            )

    if violations:
        raise AssertionError(
            f"Validation def verify_twin failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_promoted(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr(rtr, "CHECKPOINTS_DIR", tmp_path)

    with checked(violations, "shared_reads_manifest_run"):
        path = tmp_path / CORPUS / "xlmr" / "best_mean.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"weights")
        write_checkpoint_manifest(path, "sh3run", "sh3")
        model = rtr.resolve_promoted("shared", CORPUS, "xlmr")
        if model.checkpoints != {"model": path} or model.source_run_ids != {"model": "sh3run"}:
            violations.append(
                "shared_reads_manifest_run: sh4's checkpoint and its manifest's run must be "
                f"resolved, got {model}"
            )

    with checked(violations, "unlinked_refused_unless_allowed"):
        path = tmp_path / CORPUS / "mbert" / "best_mean.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"weights")
        try:
            rtr.resolve_promoted("shared", CORPUS, "mbert")
        except FileNotFoundError:
            pass
        else:
            violations.append(
                "unlinked_refused_unless_allowed: a checkpoint without a manifest must be refused"
            )
        allowed = rtr.resolve_promoted("shared", CORPUS, "mbert", allow_unlinked=True)
        if allowed.source_run_ids != {"model": None}:
            violations.append(
                "unlinked_refused_unless_allowed: an allowed unlinked checkpoint has no source "
                f"run, got {allowed.source_run_ids}"
            )

    with checked(violations, "tfidf_one_checkpoint_per_head"):
        paths = _write_tfidf_checkpoints(tmp_path)
        model = rtr.resolve_promoted("tfidf", CORPUS, None)
        if model.checkpoints != paths or set(model.source_run_ids) != set(HEADS):
            violations.append(
                "tfidf_one_checkpoint_per_head: every head's best_<head>.pkl and manifest run "
                f"must be resolved, got {model}"
            )

    with checked(violations, "family_required_for_transformers"):
        try:
            rtr.resolve_promoted("independent", CORPUS, None)
        except ValueError:
            pass
        else:
            violations.append("family_required_for_transformers: --family must be required")

    if violations:
        raise AssertionError(
            f"Validation def resolve_promoted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _replicate_run(
    client, exp_id: str, source: str, idx: int, seed: int, status: str, stage: str = "sh4"
) -> str:
    """An sh4/uh4 seed-replicate run as _SeedReplicates._log_replicate tags it."""
    run = client.create_run(
        exp_id,
        tags={
            "corpus": CORPUS,
            "stage": stage,
            REPLICATE_OF_TAG: source,
            REPLICATE_IDX_TAG: str(idx),
        },
    )
    client.log_param(run.info.run_id, "trial__seed", str(seed))
    client.set_terminated(run.info.run_id, status)
    return run.info.run_id


def test_resolve_replicates(tmp_path, monkeypatch, mlflow_scratch):
    violations: list[str] = []
    monkeypatch.setattr(rtr, "CHECKPOINTS_DIR", tmp_path)
    family_dir = tmp_path / CORPUS / "xlmr"
    family_dir.mkdir(parents=True)
    promoted = family_dir / "best_mean.pt"
    promoted.write_bytes(b"weights")
    write_checkpoint_manifest(promoted, "sh3run", "sh3")
    client = mlflow.MlflowClient()
    exp_id = client.create_experiment(EXPERIMENT_BY_FAMILY["xlmr"])
    # listed out of order; a replicate of another source and a failed one must not count
    run_1 = _replicate_run(client, exp_id, "sh3run", 1, 22, "FINISHED")
    run_0 = _replicate_run(client, exp_id, "sh3run", 0, 11, "FINISHED")
    _replicate_run(client, exp_id, "oldrun", 0, 33, "FINISHED")
    _replicate_run(client, exp_id, "sh3run", 2, 44, "FAILED")
    files = {
        idx: family_dir / f"replicate_sh4__{idx}__seed{seed}.pt" for idx, seed in ((0, 11), (1, 22))
    }
    for path in files.values():
        path.write_bytes(b"replicate")
    (family_dir / "replicate_sh4__0__seed33.pt").write_bytes(b"old replicate")

    with checked(violations, "finished_replicates_of_promoted_source"):
        models = rtr.resolve_replicates(CORPUS, "xlmr", client)
        got = [(m.replicate_idx, m.checkpoints["model"], m.source_run_ids["model"]) for m in models]
        want = [(0, files[0], run_0), (1, files[1], run_1)]
        if got != want or {m.replicate_of for m in models} != {"sh3run"}:
            violations.append(
                "finished_replicates_of_promoted_source: the finished sh4 replicates of the "
                f"promoted model's sh3 run, by replicate_idx, expected {want}, got {got}"
            )

    with checked(violations, "missing_file_raises"):
        files[1].unlink()
        try:
            rtr.resolve_replicates(CORPUS, "xlmr", client)
        except FileNotFoundError as exc:
            if files[1].name not in str(exc):
                violations.append(f"missing_file_raises: the missing file must be named, got {exc}")
        else:
            violations.append(
                "missing_file_raises: a logged replicate whose file is not on disk must raise"
            )

    if violations:
        raise AssertionError(
            f"Validation def resolve_replicates failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _uh4_copy(root: Path, idx: int, seed: int, n_combiners: int = 1) -> Path:
    """A uh4 copy directory as _independent_seed_replicates writes it: one specialist per
    ensemble head and the combiner's pool file(s); returns the (first) combiner."""
    copy_dir = checkpoint_layout.replicate_dir(root, CORPUS, "uh4", idx, seed)
    copy_dir.mkdir(parents=True)
    for head in CORPUS_ENSEMBLE_HEADS[CORPUS]:
        (copy_dir / checkpoint_layout.specialist_name(head)).write_bytes(f"spec {head}".encode())
    combiners = [
        copy_dir / f"best_mean__2026111{k}T000000Z__x__{idx}{k}.pt" for k in range(n_combiners)
    ]
    for path in combiners:
        path.write_bytes(f"combiner {idx}".encode())
    return combiners[0]


def test_resolve_replicates_uh4(tmp_path, monkeypatch, mlflow_scratch):
    violations: list[str] = []
    monkeypatch.setattr(rtr, "CHECKPOINTS_DIR", tmp_path)
    promoted = checkpoint_layout.combiner_checkpoint(
        tmp_path, CORPUS, ensemble_family_key(CORPUS, "xlmr")
    )
    promoted.parent.mkdir(parents=True)
    promoted.write_bytes(b"combiner")
    write_checkpoint_manifest(promoted, "uh3run", "uh3")
    client = mlflow.MlflowClient()
    exp_id = client.create_experiment(EXPERIMENT_BY_FAMILY["xlmr"])
    run_1 = _replicate_run(client, exp_id, "uh3run", 1, 22, "FINISHED", stage="uh4")
    run_0 = _replicate_run(client, exp_id, "uh3run", 0, 11, "FINISHED", stage="uh4")
    # an sh4 replicate of the same source id must not be taken for a uh4 copy
    _replicate_run(client, exp_id, "uh3run", 2, 33, "FINISHED", stage="sh4")
    combiners = {0: _uh4_copy(tmp_path, 0, 11), 1: _uh4_copy(tmp_path, 1, 22)}

    with checked(violations, "uh4_copies_with_their_directory"):
        models = rtr.resolve_replicates(CORPUS, "xlmr", client, arch="independent")
        got = [
            (
                m.replicate_idx,
                m.checkpoints["model"],
                m.specialist_dir,
                m.source_run_ids["model"],
                m.arch,
            )
            for m in models
        ]
        want = [
            (i, combiners[i], combiners[i].parent, rid, "independent")
            for i, rid in ((0, run_0), (1, run_1))
        ]
        if got != want or {m.replicate_of for m in models} != {"uh3run"}:
            violations.append(
                "uh4_copies_with_their_directory: each finished uh4 replicate of the promoted "
                f"combiner's uh3 run, with its copy directory, expected {want}, got {got}"
            )

    with checked(violations, "ambiguous_or_incomplete_copy_raises"):
        extra = combiners[1].parent / "best_mean__20261199T000000Z__x__dup.pt"
        extra.write_bytes(b"second combiner")
        first_head = CORPUS_ENSEMBLE_HEADS[CORPUS][0]
        (combiners[0].parent / checkpoint_layout.specialist_name(first_head)).unlink()
        try:
            rtr.resolve_replicates(CORPUS, "xlmr", client, arch="independent")
        except FileNotFoundError as exc:
            msg = str(exc)
            if combiners[0].parent.name not in msg or combiners[1].parent.name not in msg:
                violations.append(
                    "ambiguous_or_incomplete_copy_raises: both bad copy directories must be "
                    f"named, got {msg}"
                )
        else:
            violations.append(
                "ambiguous_or_incomplete_copy_raises: a copy with a missing specialist or two "
                "combiner files must raise"
            )

    if violations:
        raise AssertionError(
            f"Validation def resolve_replicates (uh4) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_score_uh4_replicate_routing(tmp_path, monkeypatch):
    """A uh4 copy is scored over its own specialists: on cleaned test with the embedding cache
    uh4 built for that copy, on raw test with a cache of its own under RAW_TEST_ENSEMBLE_DATA."""
    violations: list[str] = []
    monkeypatch.setattr(rtr, "ENSEMBLE_DATA", tmp_path / "ensemble")
    monkeypatch.setattr(rtr, "RAW_TEST_ENSEMBLE_DATA", tmp_path / "raw_ensemble")
    combiner = _uh4_copy(tmp_path, 0, 11)
    copy = rtr.PromotedModel(
        "independent", CORPUS, "xlmr", {"model": combiner}, {"model": "uh4rep"},
        replicate_of="uh3run", replicate_idx=0, specialist_dir=combiner.parent,
    )
    promoted = rtr.PromotedModel(
        "independent", CORPUS, "xlmr", {"model": combiner}, {"model": "uh3run"}
    )
    calls: dict[tuple[str, str], dict] = {}
    for label, model in (("copy", copy), ("promoted", promoted)):
        for split in (CLEANED_SPLIT, RAW_SPLIT):
            with (
                patch.object(
                    model_test_scoring, "evaluate_ensemble_on_test", return_value=({}, {})
                ) as ev,
                patch.object(model_test_scoring, "scored_metrics", return_value={}),
            ):
                rtr.score_transformer(model, split, torch.device("cpu"))
            calls[(label, split)] = ev.call_args.kwargs

    expectations = {
        ("copy", CLEANED_SPLIT): {
            "specialist_dir": combiner.parent,
            "cache_root": tmp_path / "ensemble" / "replicates" / combiner.parent.name,
        },
        ("copy", RAW_SPLIT): {
            "specialist_dir": combiner.parent,
            "cache_root": tmp_path / "raw_ensemble" / copy.fingerprint[:16],
        },
        ("promoted", CLEANED_SPLIT): {"specialist_dir": None, "cache_root": None},
        ("promoted", RAW_SPLIT): {
            "specialist_dir": None,
            "cache_root": tmp_path / "raw_ensemble" / promoted.fingerprint[:16],
        },
    }
    for key, want in expectations.items():
        with checked(violations, f"routing_{key[0]}_{key[1]}"):
            got = {k: calls[key].get(k) for k in want}
            if got != want:
                violations.append(f"routing_{key[0]}_{key[1]}: expected {want}, got {got}")

    if violations:
        raise AssertionError(
            f"Validation def score_transformer (uh4 copy) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compare_cleaned_raw():
    violations: list[str] = []
    rng = np.random.default_rng(0)
    n = 200
    y_true = rng.integers(0, 3, n)
    rows = np.arange(n)

    def copy(flip: int) -> tuple:
        """(cleaned, raw) of one copy: 'type' unchanged on raw text, 'queue' wrong on the
        first `flip` rows once the text is raw."""
        cleaned = {
            h: {"y_true": y_true, "y_pred": y_true.copy(), "row_id": rows}
            for h in ("type", "queue")
        }
        queue_raw = y_true.copy()
        queue_raw[:flip] = (queue_raw[:flip] + 1) % 3
        raw = {
            "type": {"y_true": y_true, "y_pred": y_true.copy(), "row_id": rows},
            "queue": {"y_true": y_true, "y_pred": queue_raw, "row_id": rows},
        }
        return ({}, cleaned), ({}, raw)

    out = rtr.compare_cleaned_raw([copy(60), copy(80)]).to_dicts()
    by_head = {r["head"]: r for r in out}

    with checked(violations, "unchanged_head_is_no_difference"):
        r = by_head["type"]
        if r["diff"] != 0.0 or r["flips"] != 0.0 or r["p_holm_min"] != 1.0 or r["copies"] != 2:
            violations.append(f"unchanged_head_is_no_difference: got {r}")
    with checked(violations, "degraded_head_is_significant"):
        r = by_head["queue"]
        if not (
            r["diff"] < 0 and r["ci_high"] < 0 and r["p_holm_max"] < 0.05 and r["flips"] == 70.0
        ):
            violations.append(
                "degraded_head_is_significant: raw F1 lower with an interval below zero, every "
                f"copy significant and flips the mean of 60 and 80, got {r}"
            )
    with checked(violations, "bootstrap_p_follows_the_interval"):
        unchanged, degraded = by_head["type"]["p_boot"], by_head["queue"]["p_boot"]
        if not (unchanged == 1.0 and degraded < 0.05):
            violations.append(
                "bootstrap_p_follows_the_interval: two-sided bootstrap p 1 for the unchanged head "
                f"and below .05 for the degraded one, got {unchanged} and {degraded}"
            )
    with checked(violations, "misaligned_rows_raise"):
        cl, raw = copy(10)
        raw[1]["queue"] = {**raw[1]["queue"], "row_id": rows[::-1]}
        try:
            rtr.compare_cleaned_raw([(cl, raw)])
        except ValueError:
            pass
        else:
            violations.append("misaligned_rows_raise: predictions on other rows must raise")

    if violations:
        raise AssertionError(
            f"Validation def compare_cleaned_raw failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_score_tfidf_cleaned_vs_raw(tmp_path, monkeypatch, capsys):
    violations: list[str] = []
    monkeypatch.setattr(rtr, "CHECKPOINTS_DIR", tmp_path / "ckpt")
    monkeypatch.setattr(rtr, "CLEANED_DATA", tmp_path / "cleaned")
    monkeypatch.setattr(data_models_tfidf, "CLEANED_DATA", tmp_path / "cleaned")
    _write_corpus(tmp_path / "cleaned")
    _write_tfidf_checkpoints(tmp_path / "ckpt")
    model = rtr.resolve_promoted("tfidf", CORPUS, None)
    cleaned, cleaned_pred = rtr.score(model, CLEANED_SPLIT)
    raw, raw_pred = rtr.score(model, RAW_SPLIT)

    with checked(violations, "cleaned_is_perfect_raw_is_not"):
        for head in HEADS:
            key = str(MetricKey("f1", head))
            if cleaned[key] != 1.0 or not raw[key] < 1.0:
                violations.append(
                    f"cleaned_is_perfect_raw_is_not: {head} must score 1.0 on the keyword text "
                    f"and less once raw text hides it, got {cleaned[key]} / {raw[key]}"
                )

    with checked(violations, "global_is_mean_over_heads"):
        key = str(MetricKey("f1", HEAD_GLOBAL))
        expected = np.mean([raw[str(MetricKey("f1", h))] for h in HEADS])
        if not np.isclose(raw[key], expected):
            violations.append(f"global_is_mean_over_heads: expected {expected}, got {raw[key]}")

    with checked(violations, "predictions_row_aligned"):
        for head in HEADS:
            if not np.array_equal(cleaned_pred[head]["row_id"], raw_pred[head]["row_id"]):
                violations.append(
                    f"predictions_row_aligned: {head} must score the same rows in both files"
                )

    with checked(violations, "cli_runs_without_mlflow"):
        args = cli.build_parser().parse_args(["--corpus", CORPUS, "--arch", "tfidf", "--no-mlflow"])
        if cli.run(args) != []:
            violations.append("cli_runs_without_mlflow: --no-mlflow must log no run")
        out = capsys.readouterr().out
        if f"{N_ROWS // 2} of {N_ROWS} test rows" not in out or HEAD_GLOBAL not in out:
            violations.append(
                f"cli_runs_without_mlflow: the summary must name the changed rows and heads, got {out!r}"
            )
        if "raw vs cleaned over 1 copy" not in out or "p_holm_max" not in out:
            violations.append(
                f"cli_runs_without_mlflow: the paired comparison must be printed, got {out!r}"
            )

    with checked(violations, "replicates_need_shared"):
        args = cli.build_parser().parse_args(
            ["--corpus", CORPUS, "--arch", "tfidf", "--replicates", "--no-mlflow"]
        )
        try:
            cli.run(args)
        except ValueError:
            pass
        else:
            violations.append(
                "replicates_need_shared: --replicates without --arch shared must raise"
            )

    if violations:
        raise AssertionError(
            f"Validation def score (tfidf) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
