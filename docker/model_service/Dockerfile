# ── ITSM Model Service — generic tf/sh/uh inference (see model_manifest.py) ──
# CPU-only image. To use GPU: swap base image to nvidia/cuda:12.1.0-runtime-ubuntu22.04
# and change the torch index URL in requirements.txt to --extra-index-url .../cu121
#
# Build context is the REPO ROOT (not this folder) — the service imports the
# real src/ and utils/ packages so it can resolve tf/sh/uh models
# uniformly from MLflow. Build with:
#   docker build -f docker/model_service/Dockerfile -t itsm-model-service .
# ──────────────────────────────────────────────────────────────────────────────

# Same Python minor as the training env the promoted models are pickled in
# (.venv1, 3.12): mlflow.pytorch.load_model unpickles the model object itself.
FROM python:3.12-slim

WORKDIR /app

# Build deps needed to compile some transformers/scikit-learn C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer-cached unless requirements change)
COPY docker/model_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Service code
COPY docker/model_service/app.py docker/model_service/model_manifest.py docker/model_service/backend_registry.py ./

# Real project packages the service imports — src/hpo/hpo_stage_tfidf.py's and
# src/hpo/hpo_stage_transformer.py's *4 stages are what produced the MLflow
# artifacts this service loads. src/ is the shared reconstruction/contract
# code, not duplicated here: src/model holds the classes a promoted artifact
# is unpickled as, src/schema the /predict contract and the model configs,
# src/config the corpus and head registries. utils/ holds the vocab loader
# and the path constants those import.
COPY src/ ./src/
COPY utils/ ./utils/

# Artifacts (manifest.json + whatever it references) are mounted at runtime via
# docker-compose volumes — not baked into the image, so swapping the deployed
# model never requires a rebuild.

EXPOSE 8003

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8003"]
