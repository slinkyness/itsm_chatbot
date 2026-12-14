"""
Fixture smoke test for the shared (sh) serving path: a randomly-initialized,
tiny ByT5 encoder built and saved to a local directory (tiny_byt5_dir fixture,
tests/model_service/conftest.py), so this exercises the real ByT5Classifier /
src.model.training_loop.load_byt5_checkpoint code path without any network access
or a real trained checkpoint. Logged via mlflow.pytorch.log_model: the exact
call SH4Stage makes (src/hpo/transformer_stage_base.py::_attempt_eval_and_promote), then
driven end to end through POST /predict.
"""

import mlflow
import mlflow.pytorch
from fastapi.testclient import TestClient

from tests.conftest import checked
from tests.model_service.conftest import reload_app_module, write_manifest


def _build_tiny_byt5_classifier(monkeypatch, tiny_byt5_dir):
    import src.model.byt5_model as byt5_model
    import src.model.model_helpers as model_helpers
    from src.schema.training import TransformerEncoderConfig

    # byt5_model.py no longer imports ensure_local_model directly - HF loading
    # is centralized in model_helpers.load_hf_encoder, which calls it from
    # this module's own namespace (see model_helpers.load_hf_encoder).
    monkeypatch.setattr(model_helpers, "ensure_local_model", lambda name: str(tiny_byt5_dir))
    cfg = TransformerEncoderConfig(
        corpus="multi_lang",
        model_name="byt5",
        max_seq_length=128,
    )
    return byt5_model.ByT5Classifier(cfg)


def test_predict_shared(monkeypatch, tmp_path, mlflow_scratch, vocab_dir, tiny_byt5_dir):
    violations: list[str] = []
    import src.config.model as model_config

    model = _build_tiny_byt5_classifier(monkeypatch, tiny_byt5_dir).eval()

    with mlflow.start_run() as run:
        # serialization_format="pickle" - see src/hpo/transformer_stage_base.py for why.
        mlflow.pytorch.log_model(model, name="final_model", serialization_format="pickle")
        run_id = run.info.run_id

    manifest_path = write_manifest(
        tmp_path,
        arch="shared",
        corpus="multi_lang",
        family="byt5",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(vocab_dir),
        shared={"run_id": run_id},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    # app.py's SharedRunner resolves the tokenizer the same way byt5_model.py's
    # encoder does - ensure_local_model(cfg.model_name) - patch it at the shared
    # src.config.model source so both the pickled model's reconstruction (if
    # any lazy re-init occurred) and app.py's own tokenizer load stay offline.
    monkeypatch.setattr(model_config, "ensure_local_model", lambda name: str(tiny_byt5_dir))

    app_module = reload_app_module()
    monkeypatch.setattr(app_module, "ensure_local_model", lambda name: str(tiny_byt5_dir))
    client = TestClient(app_module.app)

    health = client.get("/health").json()
    with checked(violations, "valid_shared_manifest_logged_classifier"):
        if not (health["model_ready"] is True):
            violations.append("valid_shared_manifest_logged_classifier: a valid shared manifest + logged classifier must bring the service up ready")
    with checked(violations, "health_report_manifest_own_arch"):
        if not (health["arch"] == "shared"):
            violations.append("health_report_manifest_own_arch: /health must report the manifest's own arch")
    with checked(violations, "health_list_exactly_multi_lang_heads"):
        if not (set(health["heads"]) == {"type", "priority", "queue"}):
            violations.append("health_list_exactly_multi_lang_heads: /health must list exactly the multi_lang heads")

    resp = client.post("/predict", json={"text": "vpn broken again"})
    with checked(violations, "ready_shared_arch_service_serve_predict"):
        if not (resp.status_code == 200):
            violations.append("ready_shared_arch_service_serve_predict: a ready shared-arch service must serve /predict successfully")
    body = resp.json()

    with checked(violations, "predict_return_prediction_for_every"):
        if not (set(body["predictions"].keys()) == {"type", "priority", "queue"}):
            violations.append("predict_return_prediction_for_every: /predict must return a prediction for every multi_lang head")
    with checked(violations, "predict_echo_manifest_own_arch"):
        if not (body["arch"] == "shared"):
            violations.append("predict_echo_manifest_own_arch: /predict must echo the manifest's own arch")
    with checked(violations, "multi_lang_flat_no_l1_l2_cascade_cascade"):
        if not (body["cascade"] == {}):
            violations.append("multi_lang_flat_no_l1_l2_cascade_cascade: multi_lang is flat — no l1/l2 cascade, so cascade must be empty")

    if violations:
        raise AssertionError(
            f"Validation def predict_shared failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_shared_return_probs_round_trip(monkeypatch, tmp_path, mlflow_scratch, vocab_dir, tiny_byt5_dir):
    """agent/uncertainty.py's distribution-shape check needs the full
    probability vector: this is the opt-in contract (PredictRequest.
    return_probs) it depends on. Two cases of the same /predict endpoint:
    opted in vs. the (unchanged) default."""
    import src.config.model as model_config

    model = _build_tiny_byt5_classifier(monkeypatch, tiny_byt5_dir).eval()

    with mlflow.start_run() as run:
        mlflow.pytorch.log_model(model, name="final_model", serialization_format="pickle")
        run_id = run.info.run_id

    manifest_path = write_manifest(
        tmp_path,
        arch="shared",
        corpus="multi_lang",
        family="byt5",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(vocab_dir),
        shared={"run_id": run_id},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    monkeypatch.setattr(model_config, "ensure_local_model", lambda name: str(tiny_byt5_dir))
    app_module = reload_app_module()
    monkeypatch.setattr(app_module, "ensure_local_model", lambda name: str(tiny_byt5_dir))
    client = TestClient(app_module.app)

    violations: list[str] = []

    with checked(violations, "return_probs_true_populates_probs"):
        resp = client.post("/predict", json={"text": "vpn broken again", "return_probs": True})
        predictions = resp.json()["predictions"]
        for head, pred in predictions.items():
            if pred["probs"] is None:
                violations.append(f"return_probs_true_populates_probs: {head}.probs must not be None")
            elif abs(sum(pred["probs"]) - 1.0) > 1e-3:
                violations.append(f"return_probs_true_populates_probs: {head}.probs must sum to ~1.0, got {sum(pred['probs'])}")

    with checked(violations, "return_probs_default_false_leaves_probs_none"):
        resp = client.post("/predict", json={"text": "vpn broken again"})
        predictions = resp.json()["predictions"]
        for head, pred in predictions.items():
            if pred["probs"] is not None:
                violations.append(f"return_probs_default_false_leaves_probs_none: {head}.probs must stay None, got {pred['probs']}")

    if violations:
        raise AssertionError(
            f"Validation def predict (return_probs) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
