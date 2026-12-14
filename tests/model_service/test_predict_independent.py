"""
Fixture smoke test for the independent (uh) serving path: three tiny frozen
ByT5 specialists (one per multi_lang head) plus a small trainable combiner,
assembled exactly the way src/model/transformer_worker.py::assemble_ensemble_model
does for UH4Stage, logged via mlflow.pytorch.log_model, and driven end to end
through POST /predict. No network access or real trained checkpoints required
(tiny_byt5_dir fixture, tests/model_service/conftest.py).
"""

import mlflow
import mlflow.pytorch
from fastapi.testclient import TestClient

from tests.model_service.conftest import reload_app_module, write_manifest
from tests.conftest import checked


def _build_tiny_ensemble(monkeypatch, tiny_byt5_dir):
    import src.model.byt5_model as byt5_model
    import src.model.model_helpers as model_helpers
    from src.schema.training import EnsembleHeadConfig, TransformerEncoderConfig

    # byt5_model.py no longer imports ensure_local_model directly - HF loading
    # is centralized in model_helpers.load_hf_encoder.
    monkeypatch.setattr(model_helpers, "ensure_local_model", lambda name: str(tiny_byt5_dir))

    heads = ("type", "priority", "queue")
    specialists = {}
    for head in heads:
        cfg = TransformerEncoderConfig(
            corpus="multi_lang",
            model_name="byt5",
            max_seq_length=128,
        )
        specialists[head] = byt5_model.ByT5Classifier(cfg).eval()

    head_cfg = EnsembleHeadConfig(
        corpus="multi_lang", combiner_arch="linear", dropout=0.0, cascade_mode="independent"
    )
    return byt5_model.EnsembleByT5Classifier(specialists, head_cfg)


def test_predict_independent(monkeypatch, tmp_path, mlflow_scratch, vocab_dir, tiny_byt5_dir):
    violations: list[str] = []
    import src.config.model as model_config

    model = _build_tiny_ensemble(monkeypatch, tiny_byt5_dir).eval()

    with mlflow.start_run() as run:
        # serialization_format="pickle" - see src/hpo/transformer_stage_base.py for why.
        mlflow.pytorch.log_model(model, name="final_model", serialization_format="pickle")
        run_id = run.info.run_id

    manifest_path = write_manifest(
        tmp_path,
        arch="independent",
        corpus="multi_lang",
        family="byt5",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(vocab_dir),
        independent={"run_id": run_id},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    # app.py's runner resolves the tokenizer the same way byt5_model.py's
    # encoder does - ensure_local_model(cfg.model_name) - patch it at the
    # shared src.config.model source before reload_app_module() re-imports
    # app.py fresh, so its own model reconstruction stays offline too (see
    # test_predict_shared.py's matching comment).
    monkeypatch.setattr(model_config, "ensure_local_model", lambda name: str(tiny_byt5_dir))

    app_module = reload_app_module()
    monkeypatch.setattr(app_module, "ensure_local_model", lambda name: str(tiny_byt5_dir))
    client = TestClient(app_module.app)

    health = client.get("/health").json()
    with checked(violations, "valid_independent_manifest_logged"):
        if not (health["model_ready"] is True):
            violations.append("valid_independent_manifest_logged: a valid independent manifest + logged ensemble must bring the service up ready")
    with checked(violations, "health_report_manifest_own_arch"):
        if not (health["arch"] == "independent"):
            violations.append("health_report_manifest_own_arch: /health must report the manifest's own arch")
    with checked(violations, "health_list_exactly_multi_lang_heads"):
        if not (set(health["heads"]) == {"type", "priority", "queue"}):
            violations.append("health_list_exactly_multi_lang_heads: /health must list exactly the multi_lang heads")

    resp = client.post("/predict", json={"text": "vpn broken again"})
    with checked(violations, "ready_independent_arch_service_serve"):
        if not (resp.status_code == 200):
            violations.append("ready_independent_arch_service_serve: a ready independent-arch service must serve /predict successfully")
    body = resp.json()

    with checked(violations, "predict_return_prediction_for_every"):
        if not (set(body["predictions"].keys()) == {"type", "priority", "queue"}):
            violations.append("predict_return_prediction_for_every: /predict must return a prediction for every multi_lang head")
    with checked(violations, "predict_echo_manifest_own_arch"):
        if not (body["arch"] == "independent"):
            violations.append("predict_echo_manifest_own_arch: /predict must echo the manifest's own arch")
    with checked(violations, "multi_lang_flat_no_l1_l2_cascade_cascade"):
        if not (body["cascade"] == {}):
            violations.append("multi_lang_flat_no_l1_l2_cascade_cascade: multi_lang is flat — no l1/l2 cascade, so cascade must be empty")

    if violations:
        raise AssertionError(
            f"Validation def predict_independent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_independent_cascade_conditioning(
    monkeypatch, tmp_path, mlflow_scratch, vocab_dir, tiny_byt5_dir
):
    """linux_bugs has a real cascade edge (l2 depends on l1): verify the
    response reports it via `conditioned_on` and the top-level `cascade` dict."""
    violations: list[str] = []
    import src.config.model as model_config
    import src.model.byt5_model as byt5_model
    import src.model.model_helpers as model_helpers
    from src.schema.training import EnsembleHeadConfig, TransformerEncoderConfig

    monkeypatch.setattr(model_helpers, "ensure_local_model", lambda name: str(tiny_byt5_dir))

    heads = ("l1", "l2", "priority", "flattened")
    specialists = {}
    for head in heads:
        cfg = TransformerEncoderConfig(
            corpus="linux_bugs",
            model_name="byt5",
            max_seq_length=128,
        )
        specialists[head] = byt5_model.ByT5Classifier(cfg).eval()

    head_cfg = EnsembleHeadConfig(
        corpus="linux_bugs", combiner_arch="linear", dropout=0.0, cascade_mode="soft"
    )
    model = byt5_model.EnsembleByT5Classifier(specialists, head_cfg).eval()

    with mlflow.start_run() as run:
        # serialization_format="pickle" - see src/hpo/transformer_stage_base.py for why.
        mlflow.pytorch.log_model(model, name="final_model", serialization_format="pickle")
        run_id = run.info.run_id

    lb_vocab_dir = tmp_path / "vocab_lb"
    lb_vocab_dir.mkdir()
    import json

    (lb_vocab_dir / "label_l1_vocab.json").write_text(json.dumps({"0": "kernel", "1": "fs"}))
    (lb_vocab_dir / "label_l2_vocab.json").write_text(
        json.dumps({"0": "kernel-mem", "1": "fs-mount"})
    )
    (lb_vocab_dir / "priority_vocab.json").write_text(json.dumps({"0": "low", "1": "high"}))

    manifest_path = write_manifest(
        tmp_path,
        arch="independent",
        corpus="linux_bugs",
        family="byt5",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(lb_vocab_dir),
        independent={"run_id": run_id},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    monkeypatch.setattr(model_config, "ensure_local_model", lambda name: str(tiny_byt5_dir))

    app_module = reload_app_module()
    monkeypatch.setattr(app_module, "ensure_local_model", lambda name: str(tiny_byt5_dir))
    client = TestClient(app_module.app)

    resp = client.post("/predict", json={"text": "kernel panic on mount"})
    with checked(violations, "ready_independent_arch_service_with_real"):
        if not (resp.status_code == 200):
            violations.append("ready_independent_arch_service_with_real: a ready independent-arch service with a real cascade edge must serve /predict successfully")
    body = resp.json()

    from src.config.etl import CORPUS_SPECS

    with checked(violations, "reported_cascade_dict_match_linux_bugs"):
        if not (body["cascade"] == CORPUS_SPECS["linux_bugs"].cascade):
            violations.append("reported_cascade_dict_match_linux_bugs: the reported cascade dict must match linux_bugs' full declared cascade "
                "(l2 AND flattened both depend on l1)")
    with checked(violations, "l2_conditioned_on_report_l1_class_id_was"):
        if not (body["predictions"]["l2"]["conditioned_on"] == {
                "l1": body["predictions"]["l1"]["class_id"]
            }):
            violations.append("l2_conditioned_on_report_l1_class_id_was: l2's conditioned_on must report the l1 class_id it was conditioned on")
    # linux_bugs has no "type" head - primary_head rule should fall back to l1
    with checked(violations, "with_no_type_head_present_predicted"):
        if not (body["predicted_category"] == body["predictions"]["l1"]["label"]):
            violations.append("with_no_type_head_present_predicted: with no 'type' head present, predicted_category must fall back to the l1 label")
    # no "queue" head either - routing_head rule should fall back to l2
    with checked(violations, "with_no_queue_head_present_predicted"):
        if not (body["predicted_assignment_group"] == body["predictions"]["l2"]["label"]):
            violations.append("with_no_queue_head_present_predicted: with no 'queue' head present, predicted_assignment_group must fall back to the l2 label")

    if violations:
        raise AssertionError(
            f"Validation def predict_independent_cascade_conditioning failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
