"""
lib/model_client.py
───────────────────
ModelClient encapsulates all calls to the docker-deployed prediction model.

The model endpoint is entirely defined by config.yaml (model.base_url).
No model-detection logic lives here: swap the URL in config to point at
any compatible prediction service (mock, or docker/model_service: the
generic tf/sh/uh serving stub).

Expected model contract (the model-serving contract), see
src.schema.app.PredictRequest / PredictResponse for the full shapes:
  POST /predict
  Request:  { "text": "...", "context": { ... } }   (what predict() sends; PredictRequest
            has no `context` field, so the model service ignores it. The agent's own path,
            agent/tools.py::predict_ticket, sends a PredictRequest directly.)
  Response: { "predicted_category": "...",        (backward-compat convenience field)
              "predicted_assignment_group": "...", (backward-compat convenience field)
              "confidence": 0.91,
              "corpus": "multi_lang" | "linux_bugs",
              "arch": "tfidf" | "shared" | "independent",
              "predictions": { "<head>": { "label": ..., "class_id": ..., "confidence": ... }, ... }
            }
"""

from __future__ import annotations

import httpx

from src.schema.app_config import ModelConfig


class ModelClient:
    """Async client of the model service (cfg: ModelConfig; Bearer auth when api_key is
    set); close with aclose()."""

    def __init__(self, cfg: ModelConfig, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        self._http = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers=headers,
            timeout=15.0,  # tighter timeout - prediction should be fast
            transport=transport,
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def aclose(self) -> None:
        """Close the pooled httpx.AsyncClient; app/main.py's lifespan calls it at shutdown."""
        await self._http.aclose()

    # ── Methods ───────────────────────────────────────────────────────────────

    async def predict(
        self,
        text: str,
        context: dict | None = None,
    ) -> dict:
        """
        POST {model.base_url}/predict

        Args:
            text:    Raw user message or short_description
            context: Optional dict passed as-is to the model.
                     Common keys: conversation_history, session_id, user_id.
        """
        payload: dict = {"text": text}
        if context:
            payload["context"] = context

        response = await self._http.post("/predict", json=payload)
        response.raise_for_status()
        return response.json()

    async def predict_with_history(
        self,
        text: str,
        history: list[dict],
    ) -> dict:
        """
        Convenience wrapper: formats conversation history into context
        before calling predict().

        Args:
            text:    Most recent user message
            history: List of {"speaker": "user"|"bot", "message": "...", "timestamp": "..."}
        """
        return await self.predict(
            text=text,
            context={"conversation_history": history},
        )
