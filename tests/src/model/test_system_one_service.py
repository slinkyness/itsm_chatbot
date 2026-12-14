"""
tests/src/model/test_system_one_service.py
────────────────────────────────────────────
src/model/system_one_service.py::create_app: the POST /predict contract
answered by a System One classifier. Exercised in-process over ASGI with a
FakeSystemOneClient behind the classifier: no socket, no provider.

The agent-side half of the substitution (agent/tools.py::predict_ticket and
classification_node running against this app) is in
tests/agent/test_system_one.py.
"""

import httpx
import pytest

import src.model.system_one_service as service
from lib.system_one_client import FakeSystemOneClient
from src.model.system_one_classifier import ARCH, TEMPLATE_VERSION, SystemOneClassifier
from src.model.system_one_service import create_app
from src.schema.app import PredictResponse
from tests.conftest import SYSTEM_ONE_VOCAB, checked

_QUEUE_ANSWER = {
    "type": "choice",
    "choice": "c1",
    "probabilities": {"c0": 0.1, "c1": 0.8, "c2": 0.1},
    "confidence": 0.7,
}


def _classifier(client=None) -> SystemOneClassifier:
    client = client or FakeSystemOneClient({"queue": _QUEUE_ANSWER}, model="served-1.0")
    return SystemOneClassifier("multi_lang", client, SYSTEM_ONE_VOCAB)


async def _post(app, body: dict) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        return await client.post("/predict", json=body)


async def test_predict_answers_the_serving_contract():
    violations: list[str] = []

    response = await _post(create_app(_classifier()), {"text": "my laptop will not boot"})

    with checked(violations, "status"):
        if response.status_code != 200:
            violations.append(
                f"status: a valid request must return 200, got {response.status_code}"
            )

    with checked(violations, "contract"):
        body = PredictResponse.model_validate(response.json())
        expected = {"corpus": "multi_lang", "arch": ARCH, "model_family": "served-1.0"}
        for field, value in expected.items():
            if getattr(body, field) != value:
                violations.append(
                    f"contract: {field} must be {value!r}, got {getattr(body, field)!r}"
                )
        if set(body.predictions) != {"type", "priority", "queue"}:
            violations.append(
                f"contract: every head of the corpus must be predicted, got {sorted(body.predictions)!r}"
            )
        if body.latency_ms is None or body.latency_ms < 0:
            violations.append(f"contract: latency must be reported, got {body.latency_ms!r}")

    with checked(violations, "queue"):
        queue = body.predictions["queue"]
        if (queue.label, queue.class_id) != (SYSTEM_ONE_VOCAB["label_encoded"][1], 1):
            violations.append(
                f"queue: the model's choice must be decoded to its label, "
                f"got {(queue.label, queue.class_id)!r}"
            )
        if queue.confidence != pytest.approx(0.8):
            violations.append(
                f"queue: confidence must be the chosen class's probability, got {queue.confidence!r}"
            )
        if queue.probs is not None:
            violations.append(
                "queue: the probability vector is opt-in and must be left out by default, "
                f"got {queue.probs!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def POST /predict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_return_probs_includes_the_full_vector():
    response = await _post(
        create_app(_classifier()), {"text": "my laptop will not boot", "return_probs": True}
    )

    queue = PredictResponse.model_validate(response.json()).predictions["queue"]
    assert queue.probs == pytest.approx(
        [0.1, 0.8, 0.1]
    ), f"with return_probs, one probability per class in class-id order is expected, got {queue.probs!r}"


async def test_language_is_echoed_and_text_is_stripped():
    violations: list[str] = []
    client = FakeSystemOneClient()
    response = await _post(
        create_app(_classifier(client)), {"text": "  drucker druckt nicht  ", "language": "de"}
    )

    body = PredictResponse.model_validate(response.json())
    with checked(violations, "caller_language_code_passed_through"):
        if not (body.detected_language == "de"):
            violations.append("caller_language_code_passed_through: the caller's language code must be passed through")
    with checked(violations, "text_reach_model_without_surrounding"):
        if not (client.calls[0]["state"] == {
                "ticket": "drucker druckt nicht"
            }):
            violations.append(f"text_reach_model_without_surrounding: the text must reach the model without surrounding whitespace, got {client.calls[0]['state']!r}")

    if violations:
        raise AssertionError(
            f"Validation def language_is_echoed_and_text_is_stripped failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_failures_map_to_http_statuses(monkeypatch):
    violations: list[str] = []

    with checked(violations, "empty_text"):
        status = (await _post(create_app(_classifier()), {"text": "   "})).status_code
        if status != 422:
            violations.append(f"empty_text: blank text must be rejected with 422, got {status}")

    with checked(violations, "provider_failure"):
        failing = FakeSystemOneClient(error=httpx.ConnectError("unreachable (test)"))
        response = await _post(create_app(_classifier(failing)), {"text": "printer is offline"})
        if response.status_code != 502:
            violations.append(
                "provider_failure: a provider outage must surface as 502, so the agent treats "
                f"it as a classifier outage, got {response.status_code}"
            )
        elif "ConnectError" not in response.json()["detail"]:
            violations.append(
                f"provider_failure: the failure must be named, got {response.json()['detail']!r}"
            )

    with checked(violations, "nothing_configured"):
        monkeypatch.setattr(service.cfg.system_one, "provider", "")
        degraded = create_app()
        status = (await _post(degraded, {"text": "printer is offline"})).status_code
        if status != 503:
            violations.append(
                f"nothing_configured: without a provider the service must answer 503, got {status}"
            )

    if violations:
        raise AssertionError(
            f"Validation def POST /predict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_classifier_from_config_reads_how_to_ask_from_the_environment(monkeypatch):
    violations: list[str] = []
    built: dict = {}

    def _for_corpus(corpus, client, **kwargs):
        built.update(corpus=corpus, **kwargs)
        return "classifier"

    monkeypatch.setattr(service.SystemOneClassifier, "for_corpus", _for_corpus)
    monkeypatch.setattr(service.cfg.system_one, "provider", "ollama")
    names = (
        "SYSTEM_ONE_CORPUS",
        "SYSTEM_ONE_MAX_OPTIONS",
        "SYSTEM_ONE_BEAM_WIDTH",
        "SYSTEM_ONE_CATCH_ALL",
    )

    with checked(violations, "defaults"):
        for name in names:
            monkeypatch.delenv(name, raising=False)
        service.classifier_from_config()
        expected = {
            "corpus": "multi_lang",
            "max_options": service.default_max_options("ollama"),
            "beam_width": 1,
            "catch_all": False,
        }
        if built != expected:
            violations.append(
                f"defaults: with nothing set, the plain walk on multi_lang is served, got {built!r}"
            )

    with checked(violations, "from_environment"):
        built.clear()
        monkeypatch.setenv("SYSTEM_ONE_CORPUS", "linux_bugs")
        monkeypatch.setenv("SYSTEM_ONE_MAX_OPTIONS", "30")
        monkeypatch.setenv("SYSTEM_ONE_BEAM_WIDTH", "3")
        monkeypatch.setenv("SYSTEM_ONE_CATCH_ALL", "1")
        service.classifier_from_config()
        expected = {"corpus": "linux_bugs", "max_options": 30, "beam_width": 3, "catch_all": True}
        if built != expected:
            violations.append(
                f"from_environment: each variable must reach the classifier, got {built!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def classifier_from_config failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_health_reports_what_is_served(monkeypatch):
    violations: list[str] = []

    async def _health(app) -> dict:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            return (await client.get("/health")).json()

    with checked(violations, "ready"):
        health = await _health(create_app(_classifier()))
        expected = {
            "status": "ok",
            "model_ready": True,
            "arch": ARCH,
            "corpus": "multi_lang",
            "template_version": TEMPLATE_VERSION,
            "beam_width": 1,
            "catch_all": False,
        }
        for field, value in expected.items():
            if health.get(field) != value:
                violations.append(f"ready: {field} must be {value!r}, got {health.get(field)!r}")
        if set(health.get("heads") or []) != {"type", "priority", "queue"}:
            violations.append(
                f"ready: the served heads must be listed, got {health.get('heads')!r}"
            )

    with checked(violations, "degraded"):
        monkeypatch.setattr(service.cfg.system_one, "provider", "")
        health = await _health(create_app())
        if health.get("status") != "degraded" or health.get("model_ready") is not False:
            violations.append(f"degraded: must report that nothing is served, got {health!r}")
        if not health.get("error"):
            violations.append("degraded: the reason must be reported")

    if violations:
        raise AssertionError(
            f"Validation def GET /health failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
