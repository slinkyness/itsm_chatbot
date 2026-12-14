"""Tests for src/hpo/hpo_stage_tfidf.py::score_and_log, the tf4-shaped test scoring of the TF-IDF arms outside
tf4: per-target test metrics (scores, baselines, per-language macro F1), and one scoring pass
with MLflow stubbed: one eval run with the selection's params, one promote child per target
with the arm's tags, and test and validation predictions logged under the arm's arch."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np

from src.hpo import hpo_stage_tfidf as scoring
from src.model import tfidf_model
from src.schema import mlflow_naming as ms
from src.schema.data_models_tfidf import TFIDFDataset
from src.schema.training import LogRegLBFGSConfig
from tests.conftest import checked


def _dataset(n: int, seed: int) -> TFIDFDataset:
    rng = np.random.default_rng(seed)
    words = np.array("vpn login printer toner disk crash mail outlook".split())
    labels = rng.integers(0, 2, n)
    texts = [" ".join(rng.choice(words[:4] if y else words[4:], size=5)) for y in labels]
    return TFIDFDataset(
        texts=texts,
        labels={"type": labels.astype(np.int64)},
        lang_ids=rng.integers(0, 2, n).astype(np.int64),
    )


def test_head_metrics_keys():
    """Macro/weighted F1, accuracy, both baselines and one macro F1 per language with >= 2 rows."""
    violations: list[str] = []
    y = np.array([0, 1, 1, 0, 1, 0])
    rec = {"y_true": y, "y_pred": np.array([0, 1, 0, 0, 1, 1])}
    langs = np.array([0, 0, 0, 1, 1, 2])
    out = scoring.arm_head_metrics("m", "type", rec, langs)
    with checked(violations, "keys"):
        want = {
            f"test__{ms.metric_key('f1', 'type')}",
            f"test__{ms.metric_key('accuracy', 'type')}",
            f"test__{ms.metric_key('f1', 'type', agg='w')}",
            f"test__{ms.metric_key('accuracy', 'type', agg='bm')}",
            f"test__{ms.metric_key('f1', 'type', agg='br')}",
        }
        missing = want - set(out)
        per_lang = [
            k
            for k in out
            if k.startswith("test__f1__type__") and k.endswith("__m") and "__all__" not in k
        ]
        if missing or len(per_lang) != 2:
            violations.append(f"keys: missing {missing}, per-language keys {per_lang}")
    with checked(violations, "accuracy_value"):
        if abs(out[f"test__{ms.metric_key('accuracy', 'type')}"] - 4 / 6) > 1e-12:
            violations.append("accuracy_value: wrong accuracy")
    if violations:
        raise AssertionError(
            f"Validation def head_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_score_and_log_records_one_tf4_shaped_run(monkeypatch, tmp_path):
    """One eval run with params, one promote__<head> child with the arm's tags, the test and
    validation predictions under the arm's arch and model name."""
    violations: list[str] = []
    train, test = _dataset(80, 0), _dataset(40, 1)
    monkeypatch.setattr(
        scoring.TFIDFDataset,
        "load",
        classmethod(lambda cls, corpus, split: train if split == "train" else test),
    )
    pipe = (
        tfidf_model.LogRegModelLBFGS(LogRegLBFGSConfig())
        .build()
        .set_params(tfidf__min_df=1, tfidf__max_features=None)
    )
    rows, y = train.valid_indices("type")
    pipe.fit([train.texts[i] for i in rows], y)
    ckpt = tmp_path / "best_type.pkl"
    ckpt.write_bytes(b"x")

    import mlflow  # pylint: disable=import-outside-toplevel
    import mlflow.sklearn  # pylint: disable=import-outside-toplevel

    from src.evaluation import model_predictions, scoring_pr_curves  # pylint: disable=import-outside-toplevel
    from src.evaluation import scoring as eval_  # pylint: disable=import-outside-toplevel

    calls: dict[str, list] = {"tags": [], "params": [], "preds": [], "runs": []}
    # a run-like object: the promote__<head> child's run id is read off it
    run = SimpleNamespace(info=SimpleNamespace(run_id="promoted"))
    monkeypatch.setattr(
        mlflow, "start_run", lambda **kw: calls["runs"].append(kw) or contextlib.nullcontext(run)
    )
    monkeypatch.setattr(mlflow, "log_params", lambda p: calls["params"].append(p))
    monkeypatch.setattr(mlflow, "log_metrics", lambda m: None)
    monkeypatch.setattr(mlflow, "set_tags", lambda t: calls["tags"].append(t))
    monkeypatch.setattr(mlflow, "log_artifact", lambda *a, **k: None)
    monkeypatch.setattr(mlflow.sklearn, "log_model", lambda *a, **k: None)
    monkeypatch.setattr(
        model_predictions, "log_predictions_artifact", lambda preds, **kw: calls["preds"].append(kw)
    )
    monkeypatch.setattr(eval_, "validation_row_ids", lambda corpus: np.arange(10))
    monkeypatch.setattr(
        scoring_pr_curves, "plot_pr_curve", lambda *a, **k: {"macro_pr_auc": 0.5, "per_lang_pr_auc": {}}
    )
    monkeypatch.setattr(eval_, "consistency_test_metric", lambda corpus, preds: {})
    monkeypatch.setattr(scoring, "FIG_DIR", tmp_path)
    client = SimpleNamespace(
        create_run=lambda **kw: calls.setdefault("created", []).append(kw)
        or SimpleNamespace(info=SimpleNamespace(run_id="eval1"))
    )
    with checked(violations, "one_pass"):
        run_id = scoring.score_and_log(
            client,
            "exp",
            "multi_lang",
            arch=ms.ARCH_TFIDF_CHAR,
            model_name="tfidf_char",
            tags_for=lambda **scope: {
                "arch": ms.ARCH_TFIDF_CHAR,
                **{k: str(v) for k, v in scope.items()},
            },
            pipelines={"type": pipe},
            paths={"type": ckpt},
            heads=["type"],
            params={"selected": "x"},
        )
        if run_id != "eval1" or calls["params"] != [{"selected": "x"}]:
            violations.append(f"one_pass: run {run_id}, params {calls['params']}")
        if calls["tags"] != [
            {
                "arch": ms.ARCH_TFIDF_CHAR,
                "model_name": "tfidf_char",
                "head": "type",
                "best_for_head": "type",
            }
        ]:
            violations.append(f"one_pass: promote tags {calls['tags']}")
        splits = sorted(kw.get("split", "test") for kw in calls["preds"])
        if splits != ["test", "val"] or any(
            kw["arch"] != ms.ARCH_TFIDF_CHAR or kw["family"] != "tfidf_char"
            for kw in calls["preds"]
        ):
            violations.append(f"one_pass: predictions logged as {calls['preds']}")
        if not calls["created"][0]["run_name"].startswith("hpo__multi_lang__tfidf_char__tf4_"):
            violations.append(f"one_pass: eval run name {calls['created'][0]['run_name']}")
    if violations:
        raise AssertionError(
            f"Validation def score_and_log failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
