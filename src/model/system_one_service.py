"""
src/model/system_one_service.py
─────────────────────────────────
A model service that answers the same POST /predict contract as
docker/model_service (src/schema/app.py::PredictRequest/PredictResponse) with
a System One model in place of a fine-tuned classifier
(src/model/system_one_classifier.py). Pointing config.yaml's model.base_url
at it makes the agent classify through a System One model with no change to
the agent: agent/tools.py::predict_ticket already calls whatever service that
URL names.

Run:
    SYSTEM_ONE_CORPUS=multi_lang python -m uvicorn \\
        src.model.system_one_service:create_app --factory --port 8008
    # then, in config.yaml:  model: { base_url: http://localhost:8008 }

Configuration
─────────────
The provider, its URL, credentials and model come from config.yaml's
system_one: block (src/schema/app.py::SystemOneConfig): the same block
agent/system_one.py uses. That block's `mode` is not read here: it switches
the agent's own observation on or off, whereas this service is started
deliberately and calls the provider on every request. Environment variables
select what is served:

    SYSTEM_ONE_CORPUS       "multi_lang" (default) | "linux_bugs"
    SYSTEM_ONE_MAX_OPTIONS  widest choice per question; defaults per provider
                            (system_one_classifier.default_max_options)
    SYSTEM_ONE_BEAM_WIDTH   parent classes a narrowed head is asked within
                            (default 1)
    SYSTEM_ONE_CATCH_ALL    "1" offers "None of the above" in a narrowed
                            question (default off)

The last two are to be set to whatever the benchmark's validation-slice runs
settled on, so that the service answers the way the scored classifier did.

Every request sends the text to be classified to the configured provider.
With the "cloudflare" or "typesafe" provider that is an external service.

Differences from docker/model_service's response
────────────────────────────────────────────────
`arch` is "system_one" and `model_family` is the model version the provider
reported for that request. The backward-compatibility top-level fields
(predicted_category, predicted_assignment_group, confidence) are left empty;
the agent reads `predictions`. A provider failure is answered with 502, which
agent/nodes.py::classification_node handles like any other classifier outage.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from fastapi import FastAPI, HTTPException

from lib.system_one_client import SystemOneClient
from src.config.app import cfg
from src.model.system_one_classifier import (
    ARCH,
    TEMPLATE_VERSION,
    SystemOneClassifier,
    default_max_options,
)
from src.schema.app import PredictRequest, PredictResponse

_logger = logging.getLogger("Model")

_DEFAULT_CORPUS = "multi_lang"
_TRUE_VALUES = ("1", "true", "yes")


def classifier_from_config() -> SystemOneClassifier:
    """The classifier this service serves when none is passed to create_app:
    config.yaml's provider; the corpus and how questions are posed from the
    environment."""
    if not cfg.system_one.provider:
        raise RuntimeError("config.yaml's system_one.provider is empty — nothing to call")
    corpus = os.environ.get("SYSTEM_ONE_CORPUS", _DEFAULT_CORPUS)
    max_options = int(
        os.environ.get("SYSTEM_ONE_MAX_OPTIONS", default_max_options(cfg.system_one.provider))
    )
    return SystemOneClassifier.for_corpus(
        corpus,
        SystemOneClient(cfg.system_one),
        max_options=max_options,
        beam_width=int(os.environ.get("SYSTEM_ONE_BEAM_WIDTH", 1)),
        catch_all=os.environ.get("SYSTEM_ONE_CATCH_ALL", "").lower() in _TRUE_VALUES,
    )


def create_app(classifier: Optional[SystemOneClassifier] = None) -> FastAPI:
    """The ASGI app. `classifier` is for tests; a real process leaves it out
    and gets classifier_from_config(). If that fails (no provider configured,
    vocabulary files not found), the app still starts and answers 503: the
    same degraded mode docker/model_service has without a usable manifest."""
    startup_error: Optional[str] = None
    if classifier is None:
        try:
            classifier = classifier_from_config()
        except Exception as exc:  # pylint: disable=broad-except
            startup_error = f"{type(exc).__name__}: {exc}"
            _logger.warning("System One model service starting degraded: %s", startup_error)

    app = FastAPI(title="System One Model Service", version="1.0.0")

    @app.post("/predict", response_model=PredictResponse)
    async def predict(req: PredictRequest) -> PredictResponse:
        if classifier is None:
            raise HTTPException(
                status_code=503, detail=f"No classifier configured. {startup_error or ''}".strip()
            )
        if not req.text or not req.text.strip():
            raise HTTPException(status_code=422, detail="'text' field must not be empty.")

        start = time.perf_counter()
        try:
            result = await classifier.predict(req.text.strip())
        except Exception as exc:  # pylint: disable=broad-except
            raise HTTPException(
                status_code=502, detail=f"System One provider failed: {type(exc).__name__}: {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - start) * 1000

        predictions = result.predictions
        if not req.return_probs:
            predictions = {
                head: prediction.model_copy(update={"probs": None})
                for head, prediction in predictions.items()
            }
        return PredictResponse(
            corpus=classifier.corpus,
            arch=ARCH,
            model_family=result.model,
            cascade=dict(classifier.cascade),
            predictions=predictions,
            detected_language=req.language,
            latency_ms=latency_ms,
        )

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok" if classifier is not None else "degraded",
            "model_ready": classifier is not None,
            "arch": ARCH,
            "corpus": classifier.corpus if classifier else None,
            "heads": list(classifier.heads) if classifier else None,
            "beam_width": classifier.beam_width if classifier else None,
            "catch_all": classifier.catch_all if classifier else None,
            "provider": cfg.system_one.provider or None,
            "model": cfg.system_one.model or None,
            "template_version": TEMPLATE_VERSION,
            "error": startup_error,
        }

    return app
