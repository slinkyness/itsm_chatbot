"""
agent/uncertainty.py
──────────────────────
Temperature scaling of a classification head's probabilities, so that Chow's
cost rule (agent/state.py::confidence_threshold, the agent's only gate) reads
calibrated top probabilities.

Requires src/schema/app.py::HeadPrediction.probs -- the full class-
probability vector, opt-in via PredictRequest.return_probs (see
agent/tools.py::predict_ticket, which always sets it). probs is None
whenever the serving pipeline has no predict_proba (e.g. some tfidf
configurations): such a head keeps its raw confidence.
"""

from __future__ import annotations

import logging

from src.config.app import cfg
from src.schema.app import HeadPrediction, PredictResponse

_logger = logging.getLogger(__name__)

# Temperatures live in config.yaml's agent: block (src/schema/app_config.py::
# AgentBehaviorConfig.calibration_temperatures) and are read per call, so
# src/evaluation/agent_kpi.py's --thresholds sweep can change cfg.agent between runs.


def calibrate_probs(probs: list[float], temperature: float) -> list[float]:
    """Temperature scaling (Guo et al. 2017): softmax(log p / T) over a
    probability vector, which equals dividing the logits by T. The argmax is
    unchanged; T > 1 flattens an over-confident vector, T < 1 sharpens an
    under-confident one, T = 1 returns it normalised. A zero stays zero."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    scaled = [p ** (1.0 / temperature) if p > 0 else 0.0 for p in probs]
    total = sum(scaled)
    return [s / total for s in scaled] if total > 0 else list(probs)


def head_temperature(corpus: str, classifier: str, head: str) -> float:
    """The configured temperature of one classifier's head (agent.calibration_temperatures):
    the entry "<corpus>/<classifier>", else "*", else 1. `classifier` is the backend that
    answered (PredictResponse.backend), or its model family for a single-model service."""
    table = cfg.agent.calibration_temperatures
    for key in (f"{corpus}/{classifier}", "*"):
        if head in table.get(key, {}):
            return table[key][head]
    return 1.0


def _calibrated_head(pred: HeadPrediction, temperature: float) -> HeadPrediction:
    probs = pred.probs or []
    normaliser = sum(p ** (1.0 / temperature) for p in probs if p > 0)
    if normaliser <= 0:
        return pred

    def scaled(p: float) -> float:
        return p ** (1.0 / temperature) / normaliser if p > 0 else 0.0

    return pred.model_copy(update={
        "probs": [scaled(p) for p in probs],
        "confidence": None if pred.confidence is None else scaled(pred.confidence),
        "candidates": None if pred.candidates is None else [
            c.model_copy(update={"prob": scaled(c.prob)}) for c in pred.candidates
        ],
    })


def calibrated_response(response: PredictResponse) -> PredictResponse:
    """The prediction with every head's confidence, probability vector and
    candidates temperature-scaled by its configured temperature, so that the
    gate, the routing pair score and the trace all read calibrated values.
    A head without a probability vector cannot be scaled and is left as it is."""
    heads = {}
    for head, pred in response.predictions.items():
        temperature = head_temperature(response.corpus, response.backend or response.model_family, head)
        if temperature == 1.0:
            heads[head] = pred
        elif not pred.probs:
            _logger.warning("head %s has no probability vector: temperature %.3f not applied", head, temperature)
            heads[head] = pred
        else:
            heads[head] = _calibrated_head(pred, temperature)
    return response.model_copy(update={"predictions": heads})
