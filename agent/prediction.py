"""agent/prediction.py: POST /prediction/predict on the gateway, a thin pass-through to the model
service via lib/model_client.py's ModelClient (the chat flow itself classifies through
agent/tools.py::predict_ticket instead). Upstream HTTP errors are re-raised with their
status; an unreachable model service becomes 503."""

import httpx
from fastapi import APIRouter, Depends, HTTPException

from agent.http_utils import http_error
from app.dependencies import get_model_client
from lib.model_client import ModelClient
from src.schema.app import APIResponse, PredictRequest

router = APIRouter()


@router.post("/predict", response_model=APIResponse, summary="Predict Topic / Routing (Req 3)")
async def predict_topic(
    body: PredictRequest,
    model: ModelClient = Depends(get_model_client),
) -> dict:
    """
    Calls the docker-deployed model at config.model.base_url.
    No model-detection logic: the endpoint is whatever config points at.
    Only `text` reaches the model: history and session id travel in a field the model
    service ignores, and language, return_probs and backend are not forwarded. Returns
    {"result": the PredictResponse JSON}; 503 when the model service is unreachable.
    """
    context: dict = {}
    if body.conversation_history:
        context["conversation_history"] = [t.model_dump() for t in body.conversation_history]
    if body.session_id:
        context["session_id"] = body.session_id

    try:
        return {"result": await model.predict(body.text, context=context or None)}
    except httpx.HTTPStatusError as e:
        raise http_error(e)
    except httpx.ConnectError:
        raise HTTPException(
            503, detail="Model endpoint unreachable. Check config.yaml model.base_url."
        )
