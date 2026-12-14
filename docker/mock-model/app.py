"""
mock-model/app.py
─────────────────
MongoDB-backed mock prediction model.
Reads routing_rules from db_model to classify incoming text.

POST /predict
  Request:  { "text": "...", "context": { ... } }
  Response: { "predicted_category": "...",
              "predicted_assignment_group": "...",
              "confidence": 0.91,
              "matched_keyword": "..." }
"""

import os

from fastapi import FastAPI, Request
from pymongo import MongoClient

MONGO_URL = os.environ["MONGO_URL"]
MONGO_DB = os.environ.get("MONGO_DB", "db_model")

_mongo = MongoClient(MONGO_URL)
db = _mongo[MONGO_DB]

app = FastAPI(title="Mock Prediction Model", version="1.0.0")

# This mock stands in for one fixed deployed model instance - per the real
# serving convention (docker/model_service/model_manifest.py), corpus/arch/
# model_family are constants intrinsic to *this* mock, never chosen per-request.
_CORPUS = "multi_lang"
_ARCH = "tfidf"
_MODEL_FAMILY = "keyword_mock"


def _build_predictions(category: str, assignment_group: str, confidence: float) -> dict:
    """Builds the src/schema/app.py::PredictResponse-required `predictions` dict
    from this mock's legacy 4-field shape (category/assignment_group/confidence)."""
    return {
        "type": {"label": category, "class_id": 0, "confidence": confidence},
        "queue": {"label": assignment_group, "class_id": 0, "confidence": confidence},
    }


@app.post("/predict")
async def predict(req: Request):
    """Keyword routing: the first routing rule whose keyword occurs in the lower-cased `text` gives
    the category, assignment group and confidence; without a match the stored fallback answers.
    Either way the response also carries corpus, arch and model_family (constants of this mock)
    and `predictions` for the type and queue heads. The body's `context` is ignored."""
    body = await req.json()
    text = body.get("text", "").lower()

    # Check each routing rule - return first keyword match
    for rule in db["routing_rules"].find():
        if rule["keyword"] in text:
            return {
                "predicted_category": rule["category"],
                "predicted_assignment_group": rule["assignment_group"],
                "confidence": rule["confidence"],
                "matched_keyword": rule["keyword"],
                "details": {},
                "corpus": _CORPUS,
                "arch": _ARCH,
                "model_family": _MODEL_FAMILY,
                "predictions": _build_predictions(
                    rule["category"], rule["assignment_group"], rule["confidence"]
                ),
            }

    # No match - return fallback from config collection
    fallback = db["config"].find_one({"_id": "fallback"}) or {}
    fallback.pop("_id", None)
    fallback["corpus"], fallback["arch"], fallback["model_family"] = (
        _CORPUS,
        _ARCH,
        _MODEL_FAMILY,
    )
    fallback["predictions"] = _build_predictions(
        fallback.get("predicted_category", "general"),
        fallback.get("predicted_assignment_group", "IT Service Desk"),
        fallback.get("confidence", 0.5),
    )
    return fallback
