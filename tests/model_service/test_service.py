"""Service-level behaviour of docker/model_service/app.py outside the three serving paths:
degraded mode (no or invalid manifest), the rolling latency window, and the language tag that
is prefixed only for a model trained with it. The serving paths are test_predict_*.py.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.conftest import Page, checked
from tests.model_service.conftest import reload_app_module


# ── degraded mode ─────────────────────────────────────────────────────────────────────────────


def test_degraded_when_manifest_missing(monkeypatch, tmp_path):
    violations: list[str] = []
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "does_not_exist.json"))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    health = client.get("/health").json()
    with checked(violations, "missing_manifest_file_report_health"):
        if not (health["status"] == "degraded"):
            violations.append("missing_manifest_file_report_health: a missing manifest file must report /health status=degraded")
    with checked(violations, "missing_manifest_file_report_model_ready"):
        if not (health["model_ready"] is False):
            violations.append("missing_manifest_file_report_model_ready: a missing manifest file must report model_ready=False")

    resp = client.post("/predict", json={"text": "hello"})
    with checked(violations, "degraded_unready_service_reject_predict"):
        if not (resp.status_code == 503):
            violations.append("degraded_unready_service_reject_predict: a degraded (unready) service must reject /predict with 503, not serve a stale/absent model")

    if violations:
        raise AssertionError(
            f"Validation def degraded_when_manifest_missing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_degraded_when_manifest_invalid(monkeypatch, tmp_path):
    violations: list[str] = []
    bad_manifest = tmp_path / "manifest.json"
    bad_manifest.write_text('{"arch": "not_a_real_arch"}')
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(bad_manifest))
    app_module = reload_app_module()
    client = TestClient(app_module.app)

    health = client.get("/health").json()
    with checked(violations, "manifest_with_unrecognized_arch_report"):
        if not (health["status"] == "degraded"):
            violations.append("manifest_with_unrecognized_arch_report: a manifest with an unrecognized arch must report /health status=degraded")

    resp = client.post("/predict", json={"text": "hello"})
    with checked(violations, "degraded_unready_service_reject_predict"):
        if not (resp.status_code == 503):
            violations.append("degraded_unready_service_reject_predict: a degraded (unready) service must reject /predict with 503, not serve a stale/absent model")

    if violations:
        raise AssertionError(
            f"Validation def degraded_when_manifest_invalid failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── rolling latency window ────────────────────────────────────────────────────────────────────
#
# Tests for docker/model_service/app.py's rolling latency tracking
# (cost and deployment metrics) - _record_latency/
# _rolling_percentiles, independent of a real manifest/model.


def test_rolling_percentiles_over_known_distribution(monkeypatch, tmp_path):
    violations: list[str] = []
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "does_not_exist.json"))
    app_module = reload_app_module()

    for v in range(1, 101):  # 1..100 ms, evenly spaced
        app_module._record_latency(float(v))  # pylint: disable=protected-access

    p50, p95 = app_module._rolling_percentiles()  # pylint: disable=protected-access
    with checked(violations, "p50_1_100_near_middle"):
        if not (49 <= p50 <= 51):
            violations.append(f"p50_1_100_near_middle: p50 of 1..100 must be near the middle, got {p50}")
    with checked(violations, "p95_1_100_near_95th_value"):
        if not (94 <= p95 <= 96):
            violations.append(f"p95_1_100_near_95th_value: p95 of 1..100 must be near the 95th value, got {p95}")

    if violations:
        raise AssertionError(
            f"Validation def rolling_percentiles_over_known_distribution failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_rolling_window_is_bounded(monkeypatch, tmp_path):
    """The rolling window must not grow unboundedly under sustained traffic."""
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "does_not_exist.json"))
    app_module = reload_app_module()

    for v in range(500):
        app_module._record_latency(float(v))  # pylint: disable=protected-access

    window = app_module._LATENCY_WINDOW  # pylint: disable=protected-access
    assert len(window) <= 200, f"500 recorded latencies must stay capped at the 200-entry window, got {len(window)}"


# ── final_model location ──────────────────────────────────────────────────────────────────────
#
# Loading `runs:/<id>/final_model` copies the artifact into a fresh temp dir on every start, which
# filled the container's writable layer. A file:// store is read in place; any other store is
# downloaded once per run id.


class _FakeClient:
    """Run artifact dirs and logged models per run id, shaped like MlflowClient's answers."""

    def __init__(self, run_uris, logged_models):
        self.run_uris, self.logged_models = run_uris, logged_models

    def get_run(self, run_id):
        info = SimpleNamespace(artifact_uri=self.run_uris[run_id], experiment_id="1")
        return SimpleNamespace(info=info)

    def search_logged_models(self, experiment_ids, filter_string, page_token=None):
        return Page(
            SimpleNamespace(source_run_id=run_id, artifact_location=uri)
            for run_id, uri in self.logged_models.items()
        )


def _model_dir(path):
    path.mkdir(parents=True)
    (path / "MLmodel").write_text("flavors: {}")
    return path


def test_final_model_path_reads_file_store_in_place_and_downloads_others_once(monkeypatch, tmp_path):
    violations: list[str] = []
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "missing.json"))
    module = reload_app_module()
    monkeypatch.setattr(module, "MODEL_CACHE_DIR", tmp_path / "cache")
    downloads: list[str] = []

    def fake_download(artifact_uri, dst_path):  # mlflow writes the artifact to dst_path/<its name>
        downloads.append(artifact_uri)
        target = Path(dst_path) / "final_model"
        target.mkdir(parents=True)
        (target / "MLmodel").write_text("flavors: {}")
        return str(target)

    run_artifact_model = _model_dir(tmp_path / "store" / "run_a" / "artifacts" / "final_model")
    logged_model = _model_dir(tmp_path / "store" / "models" / "m_c" / "artifacts")
    (tmp_path / "store" / "run_c" / "artifacts").mkdir(parents=True)
    client = _FakeClient(
        run_uris={
            "run_a": run_artifact_model.parent.as_uri(),
            "run_b": "s3://bucket/run_b/artifacts",
            "run_c": (tmp_path / "store" / "run_c" / "artifacts").as_uri(),
        },
        logged_models={"run_c": logged_model.as_uri()},
    )
    monkeypatch.setattr(module.mlflow.tracking, "MlflowClient", lambda *a, **k: client)
    monkeypatch.setattr(module.mlflow.artifacts, "download_artifacts", fake_download)

    cases = [
        ("run_artifact_read_in_place", "run_a", run_artifact_model, "a model in the run's own file:// artifact dir"),
        ("logged_model_read_in_place", "run_c", logged_model, "an mlflow 3 logged model in a file:// store"),
    ]
    for label, run_id, want, what in cases:
        with checked(violations, label):
            got = module._final_model_path(run_id)  # pylint: disable=protected-access
            if got != str(want) or downloads:
                violations.append(
                    f"{label}: {what} must be loaded from its own path without a copy, "
                    f"expected {str(want)!r}, got {got!r} after {len(downloads)} download(s)"
                )
    with checked(violations, "remote_store_downloaded_once"):
        first = module._final_model_path("run_b")  # pylint: disable=protected-access
        second = module._final_model_path("run_b")  # pylint: disable=protected-access
        if first != second or len(downloads) != 1:
            violations.append(
                f"remote_store_downloaded_once: a non-file store must be downloaded once and then reused, "
                f"got {first!r} / {second!r} after {len(downloads)} download(s)"
            )
    with checked(violations, "no_partial_dir_left"):
        leftovers = sorted(p.name for p in (tmp_path / "cache").glob("*.partial"))
        if leftovers:
            violations.append(f"no_partial_dir_left: a finished download must not leave a .partial dir, found {leftovers}")

    if violations:
        raise AssertionError(
            f"Validation def model service final_model location failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── language tag ──────────────────────────────────────────────────────────────────────────────
#
# The model service prefixes the language tag only for a model trained with it.
#
# Training text keeps a leading '<xx> ' tag since 2026-10-18 (src/config/etl.py::read_cleaning_meta); every
# earlier model read text without it. Serving must match what the model was trained on, which
# the manifest's language_tag records (default False).


class _Seen(Exception):
    """Raised by the fake runner to hand the text it received back to the test."""


class _RecordingRunner:
    def predict_logits(self, text):
        raise _Seen(text)


def _served_text(monkeypatch, tmp_path, *, language_tag, language):
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "missing.json"))
    module = reload_app_module()
    manifest = module.ModelManifest(
        arch="shared",
        corpus="multi_lang",
        family="xlmr",
        mlflow_tracking_uri="sqlite://",
        vocab_dir=str(tmp_path),
        shared={"run_id": "r"},
        language_tag=language_tag,
    )
    monkeypatch.setattr(module, "_manifest", manifest)
    monkeypatch.setattr(module, "_runner", _RecordingRunner())
    monkeypatch.setattr(module, "_model_ready", True)
    payload = {"text": "  Drucker defekt  "}
    if language is not None:
        payload["language"] = language
    with pytest.raises(_Seen) as seen:
        TestClient(module.app).post("/predict", json=payload)
    return seen.value.args[0]


def test_manifest_defaults_to_no_tag(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "missing.json"))
    module = reload_app_module()
    fields = dict(arch="shared", corpus="multi_lang", family="xlmr", mlflow_tracking_uri="x", vocab_dir="v", shared={"run_id": "r"})
    assert module.ModelManifest(**fields).language_tag is False, (
        "a manifest written before the language_tag field must load as untagged"
    )


def test_served_text_matches_the_models_training_text(tmp_path, monkeypatch):
    violations: list[str] = []
    cases = [
        ("tagged_model_gets_the_tag", True, "DE", "<de> Drucker defekt", "a tagged model gets the lower-cased tag"),
        ("untagged_model_gets_the_text_unchanged", False, "de", "Drucker defekt", "an untagged model gets no tag"),
        ("no_language_means_no_tag", True, None, "Drucker defekt", "without a language there is no tag to add"),
    ]
    for label, language_tag, language, want, invariant in cases:
        with checked(violations, label):
            got = _served_text(monkeypatch, tmp_path, language_tag=language_tag, language=language)
            if got != want:
                violations.append(f"{label}: {invariant}, expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def model service /predict text preparation failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── offline bundle ────────────────────────────────────────────────────────────────────────────
#
# A demo bundle (scripts/build_demo_model_bundle.py) puts every final_model under
# MODEL_CACHE_DIR/<run_id>/final_model and writes manifests without mlflow_tracking_uri, so the
# service must read the cache before it asks any tracking server, and an untracked miss must
# fail with a pointer to the bundle builder rather than fall through to mlflow's default store.


class _NoTrackingServer:
    def __init__(self, *args, **kwargs):
        raise AssertionError("the tracking server must not be contacted")


def test_final_model_path_reads_cache_first_and_untracked_miss_fails(monkeypatch, tmp_path):
    violations: list[str] = []
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "missing.json"))
    module = reload_app_module()
    monkeypatch.setattr(module, "MODEL_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(module.mlflow.tracking, "MlflowClient", _NoTrackingServer)
    bundled = _model_dir(tmp_path / "cache" / "run_x" / "final_model")

    cases = [("tracked", True), ("untracked", False)]
    for label, tracked in cases:
        with checked(violations, f"cache_hit_{label}"):
            got = module._final_model_path("run_x", tracked)  # pylint: disable=protected-access
            if got != str(bundled):
                violations.append(f"cache_hit_{label}: a bundled run must be read from {str(bundled)!r}, got {got!r}")
    with checked(violations, "untracked_miss_names_builder"):
        try:
            module._final_model_path("run_missing", False)  # pylint: disable=protected-access
            violations.append("untracked_miss_names_builder: an untracked cache miss must raise FileNotFoundError")
        except FileNotFoundError as exc:
            if "build_demo_model_bundle" not in str(exc):
                violations.append(f"untracked_miss_names_builder: the error must point at the bundle builder, got {exc}")

    if violations:
        raise AssertionError(
            f"Validation def model service offline final_model lookup failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── several backends from one process ─────────────────────────────────────────────────────────
#
# MODEL_MANIFEST_DIR mode: a request names its backend; the response says which one answered.
# The runners are fakes, so this checks routing, not model loading (test_predict_*.py do that).


class _FixedRunner:
    """Answers class 1 with a backend-specific confidence, so the test can tell runners apart."""

    def __init__(self, module, confidence):
        self.module, self.confidence = module, confidence

    def predict_logits(self, text):
        probs = [1 - self.confidence, self.confidence]
        return {"type": self.module.HeadLogits(class_id=1, probs=probs)}


def _directory_mode(monkeypatch, tmp_path, vocab_dir, fail=()):
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    confidences = {"tfidf": 0.6, "xlmr": 0.9}
    for name in confidences:
        manifest = dict(arch="shared", corpus="multi_lang", family=name, vocab_dir=str(vocab_dir), shared={"run_id": name})
        (manifests_dir / f"{name}.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("MODEL_MANIFEST_DIR", str(manifests_dir))
    monkeypatch.setenv("PINNED_BACKENDS", "tfidf")
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_path / "empty_cache"))
    module = reload_app_module()  # preload fails: the runs are not in the empty cache

    def loader(name, manifest):
        if name in fail:
            raise RuntimeError(f"{name} does not fit")
        vocab = module.load_all_vocabs(Path(manifest.vocab_dir))
        return module.Served(name, manifest, _FixedRunner(module, confidences[name]), vocab)

    manifests, _ = module.read_manifest_dir(manifests_dir)
    registry = module.BackendRegistry(manifests, loader, max_resident=2, pinned=["tfidf"])
    preload_ready = module._model_ready  # pylint: disable=protected-access
    monkeypatch.setattr(module, "_registry", registry)
    return module, TestClient(module.app), preload_ready


def test_directory_mode_routes_each_request_to_its_backend(monkeypatch, tmp_path, vocab_dir):
    violations: list[str] = []
    _, client, preload_ready = _directory_mode(monkeypatch, tmp_path, vocab_dir, fail=("xlmr",))

    with checked(violations, "unbundled_preload_fails_softly"):
        if preload_ready:
            violations.append("unbundled_preload_fails_softly: a preload whose run is not bundled must leave model_ready False")
    with checked(violations, "default_backend_answers_unnamed_request"):
        body = client.post("/predict", json={"text": "printer broken", "return_probs": True}).json()
        if body.get("backend") != "tfidf" or body["predictions"]["type"]["confidence"] != 0.6:
            violations.append(f"default_backend_answers_unnamed_request: expected backend tfidf at 0.6, got {body}")
    with checked(violations, "named_backend_load_failure_is_503"):
        resp = client.post("/predict", json={"text": "printer broken", "backend": "xlmr"})
        if resp.status_code != 503 or "xlmr" not in resp.text:
            violations.append(f"named_backend_load_failure_is_503: expected 503 naming xlmr, got {resp.status_code} {resp.text}")
    with checked(violations, "unknown_backend_is_422"):
        resp = client.post("/predict", json={"text": "printer broken", "backend": "byt5"})
        if resp.status_code != 422:
            violations.append(f"unknown_backend_is_422: expected 422 for an unlisted backend, got {resp.status_code}")

    if violations:
        raise AssertionError(
            f"Validation def model service directory mode failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_directory_mode_lists_backends_and_serves_named_one(monkeypatch, tmp_path, vocab_dir):
    violations: list[str] = []
    _, client, _ = _directory_mode(monkeypatch, tmp_path, vocab_dir)

    with checked(violations, "named_backend_answers"):
        body = client.post("/predict", json={"text": "printer broken", "backend": "xlmr"}).json()
        label = body["predictions"]["type"]["label"]
        if body.get("backend") != "xlmr" or body.get("model_family") != "xlmr" or label != "Request":
            violations.append(f"named_backend_answers: expected xlmr decoding class 1 as 'Request', got {body}")
    with checked(violations, "backends_listing"):
        listing = client.get("/backends").json()
        rows = {row["name"]: row["loaded"] for row in listing["backends"]}
        if listing["mode"] != "directory" or listing["default"] != "tfidf" or rows != {"tfidf": False, "xlmr": True}:
            violations.append(f"backends_listing: expected directory mode, default tfidf, only xlmr loaded, got {listing}")
    with checked(violations, "health_lists_backends"):
        health = client.get("/health").json()
        if [row["name"] for row in health.get("backends", [])] != ["tfidf", "xlmr"]:
            violations.append(f"health_lists_backends: /health must list both backends, got {health}")

    if violations:
        raise AssertionError(
            f"Validation def model service backend listing failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_single_manifest_mode_refuses_a_named_backend(monkeypatch, tmp_path):
    violations: list[str] = []
    monkeypatch.setenv("MODEL_MANIFEST_PATH", str(tmp_path / "missing.json"))
    module = reload_app_module()
    manifest = module.ModelManifest(
        arch="shared", corpus="multi_lang", family="xlmr", vocab_dir=str(tmp_path), shared={"run_id": "r"}
    )
    monkeypatch.setattr(module, "_manifest", manifest)
    monkeypatch.setattr(module, "_runner", _RecordingRunner())
    monkeypatch.setattr(module, "_model_ready", True)
    client = TestClient(module.app)

    with checked(violations, "named_backend_is_422"):
        resp = client.post("/predict", json={"text": "Drucker defekt", "backend": "xlmr"})
        if resp.status_code != 422:
            violations.append(f"named_backend_is_422: a single-manifest service must refuse a named backend, got {resp.status_code}")
    with checked(violations, "backends_listing_empty"):
        listing = client.get("/backends").json()
        if listing["mode"] != "single" or listing["backends"]:
            violations.append(f"backends_listing_empty: single mode lists no backends, got {listing}")

    if violations:
        raise AssertionError(
            f"Validation def model service single-manifest backend refusal failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
