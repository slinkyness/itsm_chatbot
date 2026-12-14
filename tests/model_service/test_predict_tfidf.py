"""
Fixture smoke test for the tfidf serving path: no real trained transformer
required. Fits throwaway sklearn pipelines, logs each via
mlflow.sklearn.log_model into a scratch tracking dir (the exact artifact shape
TF4Stage's per-head nested promote runs produce, see
src/hpo/hpo_stage_tfidf.py::TF4Stage), points a manifest at them, and drives
POST /predict end to end.
"""

import mlflow
import mlflow.sklearn
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tests.conftest import checked
from tests.model_service.conftest import reload_app_module, write_manifest

_TEXTS = ["cannot connect", "vpn broken", "email down", "password reset"]


def _fit_pipeline(labels):
    pipe = Pipeline([("vec", CountVectorizer()), ("clf", LogisticRegression())])
    pipe.fit(_TEXTS, labels)
    return pipe


def test_predict_tfidf(monkeypatch, tmp_path, mlflow_scratch, vocab_dir):
    violations: list[str] = []
    run_ids = {}
    for head, labels in {
        "type": [0, 1, 0, 1],
        "priority": [0, 0, 1, 1],
        "queue": [0, 1, 1, 0],
    }.items():
        pipe = _fit_pipeline(labels)
        with mlflow.start_run() as run:
            mlflow.sklearn.log_model(pipe, name="final_model", serialization_format="cloudpickle")
            run_ids[head] = run.info.run_id

    manifest_path = write_manifest(
        tmp_path,
        arch="tfidf",
        corpus="multi_lang",
        family="tfidf",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(vocab_dir),
        tfidf={"run_ids": run_ids},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    health = client.get("/health").json()
    with checked(violations, "valid_tfidf_manifest_logged_per_head"):
        if not (health["model_ready"] is True):
            violations.append("valid_tfidf_manifest_logged_per_head: a valid tfidf manifest + logged per-head pipelines must bring the service up ready")
    with checked(violations, "health_report_manifest_own_arch"):
        if not (health["arch"] == "tfidf"):
            violations.append("health_report_manifest_own_arch: /health must report the manifest's own arch")
    with checked(violations, "health_list_exactly_multi_lang_heads"):
        if not (set(health["heads"]) == {"type", "priority", "queue"}):
            violations.append("health_list_exactly_multi_lang_heads: /health must list exactly the multi_lang heads")

    resp = client.post("/predict", json={"text": "vpn broken again"})
    with checked(violations, "ready_tfidf_arch_service_serve_predict"):
        if not (resp.status_code == 200):
            violations.append("ready_tfidf_arch_service_serve_predict: a ready tfidf-arch service must serve /predict successfully")
    body = resp.json()

    with checked(violations, "predict_return_prediction_for_every"):
        if not (set(body["predictions"].keys()) == {"type", "priority", "queue"}):
            violations.append("predict_return_prediction_for_every: /predict must return a prediction for every multi_lang head")
    with checked(violations, "predict_echo_manifest_own_corpus"):
        if not (body["corpus"] == "multi_lang"):
            violations.append("predict_echo_manifest_own_corpus: /predict must echo the manifest's own corpus")
    with checked(violations, "predict_echo_manifest_own_arch"):
        if not (body["arch"] == "tfidf"):
            violations.append("predict_echo_manifest_own_arch: /predict must echo the manifest's own arch")
    with checked(violations, "tf_heads_always_independent_no_cascade"):
        if not (body["cascade"] == {}):
            violations.append("tf_heads_always_independent_no_cascade: tf heads are always independent — no cascade, so cascade must be empty")
    with checked(violations, "predicted_category_primary_type_head"):
        if not (body["predicted_category"] == body["predictions"]["type"]["label"]):
            violations.append("predicted_category_primary_type_head: predicted_category must be the primary (type) head's label")
    with checked(violations, "predicted_assignment_group_routing_queue"):
        if not (body["predicted_assignment_group"] == body["predictions"]["queue"]["label"]):
            violations.append("predicted_assignment_group_routing_queue: predicted_assignment_group must be the routing (queue) head's label")
    with checked(violations, "top_level_confidence_mirror_primary_type"):
        if not (body["confidence"] == body["predictions"]["type"]["confidence"]):
            violations.append("top_level_confidence_mirror_primary_type: top-level confidence must mirror the primary (type) head's confidence")
    with checked(violations, "latency_ms_reported"):
        if not (isinstance(body["latency_ms"], (int, float)) and body["latency_ms"] >= 0):
            violations.append("latency_ms_reported: /predict must report a "
                f"non-negative latency_ms, got {body.get('latency_ms')!r}")

    if violations:
        raise AssertionError(
            f"Validation def predict_tfidf failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_tfidf_empty_text_rejected(monkeypatch, tmp_path, mlflow_scratch, vocab_dir):
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(_fit_pipeline([0, 1, 0, 1]), name="final_model", serialization_format="cloudpickle")
        run_id = run.info.run_id

    manifest_path = write_manifest(
        tmp_path,
        arch="tfidf",
        corpus="multi_lang",
        family="tfidf",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(vocab_dir),
        tfidf={"run_ids": {"type": run_id}},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 422, "whitespace-only text must be rejected by validation, not reach the model"


def test_predict_tfidf_oversized_text_handled(monkeypatch, tmp_path, mlflow_scratch, vocab_dir):
    """A multi-MB text payload must be handled gracefully (200, or a clean 4xx
    rejection): it must not crash the process or hang the worker."""
    violations: list[str] = []
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(_fit_pipeline([0, 1, 0, 1]), name="final_model", serialization_format="cloudpickle")
        run_id = run.info.run_id

    manifest_path = write_manifest(
        tmp_path,
        arch="tfidf",
        corpus="multi_lang",
        family="tfidf",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(vocab_dir),
        tfidf={"run_ids": {"type": run_id}},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    huge_text = "vpn broken " * 200_000  # ~2.2MB payload
    resp = client.post("/predict", json={"text": huge_text})
    with checked(violations, "oversized_payload_handled_gracefully"):
        if not (resp.status_code in (200, 413, 422)):
            violations.append("oversized_payload_handled_gracefully: an oversized payload must be handled gracefully (served or cleanly rejected), not crash the worker")
    if resp.status_code == 200:
        with checked(violations, "200_response_oversized_payload_still"):
            if not ("type" in resp.json()["predictions"]):
                violations.append("200_response_oversized_payload_still: a 200 response to an oversized payload must still carry a real prediction")

    if violations:
        raise AssertionError(
            f"Validation def predict_tfidf_oversized_text_handled failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_tfidf_wrong_type_text_rejected(monkeypatch, tmp_path, mlflow_scratch, vocab_dir):
    """PredictRequest.text is typed str: an int or list value must be rejected
    by pydantic validation (422), not reach the model and 500."""
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(_fit_pipeline([0, 1, 0, 1]), name="final_model", serialization_format="cloudpickle")
        run_id = run.info.run_id

    manifest_path = write_manifest(
        tmp_path,
        arch="tfidf",
        corpus="multi_lang",
        family="tfidf",
        mlflow_tracking_uri=mlflow_scratch,
        vocab_dir=str(vocab_dir),
        tfidf={"run_ids": {"type": run_id}},
    )
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    violations: list[str] = []

    with checked(violations, "int_text_rejected"):
        resp_int = client.post("/predict", json={"text": 12345})
        if resp_int.status_code != 422:
            violations.append(f"int_text_rejected: an int text value must be rejected with 422, got {resp_int.status_code}")

    with checked(violations, "list_text_rejected"):
        resp_list = client.post("/predict", json={"text": ["vpn", "broken"]})
        if resp_list.status_code != 422:
            violations.append(f"list_text_rejected: a list text value must be rejected with 422, got {resp_list.status_code}")

    if violations:
        raise AssertionError(
            f"Validation def predict (wrong text type) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_service_degraded_when_manifest_malformed(monkeypatch, tmp_path):
    """app.py loads the manifest at import time (see _load_manifest); a
    malformed manifest must not crash startup: the service should come up
    in degraded mode (model_ready=False) and /predict should answer 503,
    not 500."""
    violations: list[str] = []
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{not valid json::")  # malformed JSON
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    health = client.get("/health").json()
    with checked(violations, "malformed_manifest_json_bring_service_up"):
        if not (health["model_ready"] is False):
            violations.append("malformed_manifest_json_bring_service_up: malformed manifest JSON must bring the service up as not ready")
    with checked(violations, "malformed_manifest_json_report_health"):
        if not (health["status"] == "degraded"):
            violations.append("malformed_manifest_json_report_health: malformed manifest JSON must report /health status=degraded, not crash startup")

    resp = client.post("/predict", json={"text": "vpn broken"})
    with checked(violations, "degraded_unready_service_reject_predict"):
        if not (resp.status_code == 503):
            violations.append("degraded_unready_service_reject_predict: a degraded (unready) service must reject /predict with 503, not 500")

    if violations:
        raise AssertionError(
            f"Validation def predict_service_degraded_when_manifest_malformed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_service_degraded_when_manifest_missing_required_field(monkeypatch, tmp_path):
    """A structurally-valid-JSON manifest that fails pydantic validation
    (missing required fields) must also land in degraded mode, not crash
    startup."""
    violations: list[str] = []
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"arch": "tfidf"}')  # missing corpus/family/etc.
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(manifest_path))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    health = client.get("/health").json()
    with checked(violations, "manifest_missing_required_fields_fail"):
        if not (health["model_ready"] is False):
            violations.append("manifest_missing_required_fields_fail: a manifest missing required fields must fail pydantic validation and report not ready, not crash startup")

    resp = client.post("/predict", json={"text": "vpn broken"})
    with checked(violations, "degraded_unready_service_reject_predict"):
        if not (resp.status_code == 503):
            violations.append("degraded_unready_service_reject_predict: a degraded (unready) service must reject /predict with 503, not 500")

    if violations:
        raise AssertionError(
            f"Validation def predict_service_degraded_when_manifest_missing_required_field failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_predict_service_degraded_when_manifest_file_missing(monkeypatch, tmp_path):
    """MODEL_MANIFEST_PATH pointing at a nonexistent file must also degrade
    cleanly rather than crash the module import."""
    violations: list[str] = []
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "does_not_exist.json"))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    health = client.get("/health").json()
    with checked(violations, "manifest_path_pointing_at_nonexistent"):
        if not (health["model_ready"] is False):
            violations.append("manifest_path_pointing_at_nonexistent: a manifest path pointing at a nonexistent file must report not ready, not crash module import")

    resp = client.post("/predict", json={"text": "vpn broken"})
    with checked(violations, "degraded_unready_service_reject_predict"):
        if not (resp.status_code == 503):
            violations.append("degraded_unready_service_reject_predict: a degraded (unready) service must reject /predict with 503, not 500")

    if violations:
        raise AssertionError(
            f"Validation def predict_service_degraded_when_manifest_file_missing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
