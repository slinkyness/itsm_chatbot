"""model_service/app.py: generic tf/sh/uh inference service.

Which architecture, corpus, and MLflow run(s) are served is entirely
determined by the mounted manifest (see model_manifest.py): this file
contains no hardcoded head names, label counts, or single-architecture
assumption. Every architecture is resolved uniformly from MLflow, because
src/hpo/hpo_stage_tfidf.py's TF4Stage and src/hpo/hpo_stage_transformer.py's
SH4Stage/UH4Stage are each the promote-to-servable stage for their
architecture.

Exposes the same POST /predict contract as the mock model (docker/mock-model,
port 8002) plus the generalized src.schema.app.PredictResponse payload, so the
gateway's ModelClient needs zero changes when you swap config.yaml's
model.base_url from the mock to this service.

Populating this stub with "the best model, once chosen": mount a
manifest.json naming the winning MLflow run id(s) for a given
(arch, corpus, family) and restart the container. No rebuild, no code change.

Several backends from one process: set MODEL_MANIFEST_DIR to a directory holding one
`<backend>.json` manifest per backend (backend_registry.py). A request then names its
backend (PredictRequest.backend, default DEFAULT_BACKEND); backends load on first use, at
most MAX_RESIDENT_BACKENDS at a time, PINNED_BACKENDS never evicted. GET /backends lists
them. Without MODEL_MANIFEST_DIR the service serves the single MODEL_MANIFEST_PATH manifest
exactly as before.

Offline: a manifest without mlflow_tracking_uri reads every final_model from
MODEL_CACHE_DIR/<run_id>/final_model (scripts/build_demo_model_bundle.py writes that layout)
and never contacts a tracking server.

Run locally (outside Docker):
  MODEL_MANIFEST_PATH=./artifacts/manifest.json uvicorn app:app --port 8003 --reload
"""

import itertools
import json
import os
import shutil
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Protocol

import mlflow
import mlflow.pytorch
import mlflow.sklearn
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError
from transformers import AutoTokenizer, PreTrainedModel
from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY

from backend_registry import BackendRegistry, read_manifest_dir
from model_manifest import ModelManifest
from src.schema.app import HeadPrediction, LabelCandidate, PredictRequest, PredictResponse
from src.config.etl import CORPUS_SPECS
from src.tracking.final_model_store import FINAL_MODEL, MLMODEL_FILE, final_model_locations, local_model_dir
from utils.logging_setup import load_all_vocabs
from utils.logging_setup import model_logger as log
from src.config.model import CORPUS_ENSEMBLE_HEADS, CORPUS_HEAD_MAP, ensure_local_model

# ── Config ───────────────────────────────────────────────────────────────────

MODEL_MANIFEST_PATH = os.environ.get("MODEL_MANIFEST_PATH", "/artifacts/manifest.json")
# Set: serve every <backend>.json in this directory instead of MODEL_MANIFEST_PATH.
MODEL_MANIFEST_DIR = os.environ.get("MODEL_MANIFEST_DIR")
MAX_RESIDENT_BACKENDS = int(os.environ.get("MAX_RESIDENT_BACKENDS", "2"))
PINNED_BACKENDS = tuple(n for n in os.environ.get("PINNED_BACKENDS", "").split(",") if n.strip())
DEFAULT_BACKEND = os.environ.get("DEFAULT_BACKEND") or None
# Read first for every run id (an offline bundle), and the download target for runs whose
# artifact store is not a local file:// path.
MODEL_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", "/tmp/model_cache"))
DEVICE = torch.device("cpu")

# Rolling latency window for the serving-path latency cost metric:
# a fixed-size deque of the most recent per-request latencies, logged as p50/p95
# every _LATENCY_LOG_EVERY requests rather than on every request, to avoid log
# spam under real traffic.
_LATENCY_WINDOW: "deque[float]" = deque(maxlen=200)
_LATENCY_LOG_EVERY = 50
_LATENCY_REQUEST_COUNT = itertools.count(1)


def _record_latency(latency_ms: float) -> None:
    """Append to the rolling window and log p50/p95 every _LATENCY_LOG_EVERY calls."""
    _LATENCY_WINDOW.append(latency_ms)
    if next(_LATENCY_REQUEST_COUNT) % _LATENCY_LOG_EVERY == 0:
        p50, p95 = _rolling_percentiles()
        log.info(
            "[predict] rolling latency over last %d requests: p50=%.1fms p95=%.1fms",
            len(_LATENCY_WINDOW),
            p50,
            p95,
        )


def _rolling_percentiles() -> tuple[float, float]:
    """p50/p95 of the current rolling window. Never called on an empty window
    (only from _record_latency, which just appended)."""
    p50, p95 = np.percentile(_LATENCY_WINDOW, [50, 95])
    return float(p50), float(p95)

# Backward-compat top-level field rule of the model-serving contract.
# "primary" = the top-of-hierarchy classification if one exists, else priority.
# "routing" = the most specific/leaf classification, used for assignment-group-
# style routing. Serving-layer convenience, not corpus/training-schema knowledge
# - deliberately not added to src/config/model.py.
_PRIMARY_HEAD_CANDIDATES = ("type", "l1", "queue", "priority")
_ROUTING_HEAD_CANDIDATES = ("queue", "l2")
# How many labels HeadPrediction.candidates carries. The agent offers fewer
# (config.yaml's agent.question_options); the surplus costs a few bytes.
_MAX_CANDIDATES = 5


# ── Loaded-model protocol ───────────────────────────────────────────────────


class LoadedModel(Protocol):
    """What every runner provides: one ticket text in, {head: HeadLogits} out."""

    def predict_logits(self, text: str) -> Dict[str, "HeadLogits"]: ...


class HeadLogits:
    """Raw per-head model output before vocab decoding: class_id + optional
    full probability vector + optional parent head this head was conditioned on."""

    __slots__ = ("class_id", "probs", "conditioned_on_head", "conditioned_on_id")

    def __init__(
        self,
        class_id: int,
        probs: Optional[list] = None,
        conditioned_on_head: Optional[str] = None,
        conditioned_on_id: Optional[int] = None,
    ) -> None:
        self.class_id = class_id
        self.probs = probs
        self.conditioned_on_head = conditioned_on_head
        self.conditioned_on_id = conditioned_on_id


# ── Arch-specific loaders ───────────────────────────────────────────────────


def _final_model_path(run_id: str, tracked: bool = True) -> str:
    """Local path of the run's final_model artifact. Loading `runs:/<id>/final_model`
    copies the artifact into a new temp dir on every start and never removes it (the
    container layer held 23 copies, 24.5 GB, by 2026-10-31).

    MODEL_CACHE_DIR/<run_id>/final_model is read first: an offline bundle or an earlier
    download. Otherwise, with a tracking server (`tracked`), a file:// store (the mounted
    docs/artifacts) is read in place and any other store is downloaded once per run id
    into MODEL_CACHE_DIR. Untracked (a manifest without mlflow_tracking_uri), a cache miss
    is an error: there is nowhere else to look."""
    cached = MODEL_CACHE_DIR / run_id / FINAL_MODEL
    if (cached / MLMODEL_FILE).is_file():
        return str(cached)
    if not tracked:
        raise FileNotFoundError(
            f"run {run_id}: no {cached / MLMODEL_FILE} and the manifest names no "
            f"mlflow_tracking_uri; rebuild the bundle with scripts/build_demo_model_bundle.py"
        )
    for location in final_model_locations(mlflow.tracking.MlflowClient(), run_id):
        local = local_model_dir(location)
        if local is not None:
            return str(local)
    partial = MODEL_CACHE_DIR / f"{run_id}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{run_id}/{FINAL_MODEL}", dst_path=str(partial)
    )
    shutil.rmtree(cached.parent, ignore_errors=True)
    partial.rename(cached.parent)
    return str(cached)


def _tracked(manifest: ModelManifest) -> bool:
    """Whether the manifest names a tracking server to resolve runs through."""
    return manifest.mlflow_tracking_uri is not None


def _register_output_recorders(model: torch.nn.Module) -> None:
    """Re-register which outputs each HF backbone inside an unpickled model can
    record. transformers fills this registry in PreTrainedModel.__init__, which
    unpickling never runs, so in a fresh process `output_hidden_states=True` is
    silently ignored and `outputs.hidden_states` comes back None: breaking every
    model whose layer_aggregation is not "last" (model_helpers.encode_pooled)."""
    for module in model.modules():
        if isinstance(module, PreTrainedModel):
            _CAN_RECORD_REGISTRY[str(module.__class__)] = module.can_record_outputs


class TfidfRunner:
    """Serves a tfidf manifest: one promoted sklearn pipeline per head, loaded from each
    head's final_model artifact."""

    def __init__(self, manifest: ModelManifest) -> None:
        assert manifest.tfidf is not None
        self.pipelines = {
            head: mlflow.sklearn.load_model(_final_model_path(run_id, _tracked(manifest)))
            for head, run_id in manifest.tfidf.run_ids.items()
        }

    def predict_logits(self, text: str) -> Dict[str, HeadLogits]:
        """Run every head's independent sklearn pipeline over text, collecting
        class_id (+ probs, when the pipeline supports predict_proba)."""
        out: Dict[str, HeadLogits] = {}
        for head, pipeline in self.pipelines.items():
            class_id = int(pipeline.predict([text])[0])
            probs = None
            if hasattr(pipeline, "predict_proba"):
                probs = [float(p) for p in pipeline.predict_proba([text])[0]]
            out[head] = HeadLogits(class_id=class_id, probs=probs)
        return out


class SharedRunner:
    """Serves a shared manifest: the sh4-promoted joint encoder (one torch model, every head)
    and its tokenizer."""

    def __init__(self, manifest: ModelManifest) -> None:
        assert manifest.shared is not None
        # map_location: sh4 logs the model from the device it was evaluated on, so
        # its storages are tagged cuda and torch.load refuses them on a CPU-only
        # image unless told where to put them.
        self.model = mlflow.pytorch.load_model(
            _final_model_path(manifest.shared.run_id, _tracked(manifest)), map_location=DEVICE
        )
        self.model.to(DEVICE).eval()
        _register_output_recorders(self.model)
        self.cfg = self.model.cfg
        self.tokenizer = AutoTokenizer.from_pretrained(ensure_local_model(self.cfg.model_name))
        self.corpus = manifest.corpus
        self.cascade = (CORPUS_SPECS[manifest.corpus].cascade if manifest.corpus in CORPUS_SPECS else {})

    def predict_logits(self, text: str) -> Dict[str, HeadLogits]:
        """Tokenize text and run the single shared encoder's forward pass, then
        decode every head's logits (cascade-aware, via _logits_to_head_logits)."""
        encoded = self.tokenizer(
            text,
            max_length=self.cfg.max_seq_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        forward_kwargs = {
            "input_ids": encoded["input_ids"].to(DEVICE),
            "attention_mask": encoded["attention_mask"].to(DEVICE),
        }
        if "token_type_ids" in encoded:
            forward_kwargs["token_type_ids"] = encoded["token_type_ids"].to(DEVICE)
        with torch.no_grad():
            # SubwordEncoder/ByT5Classifier.forward() now returns
            # {"logits": ..., "loss": ...} (HF-style contract, loss=None here
            # since no labels are passed) - unwrap "logits" instead of treating
            # the return value as the logits dict directly (the ByT5
            # classification head follows upstream precedent here).
            logits = self.model(**forward_kwargs)["logits"]
        return _logits_to_head_logits(logits, self.cascade)

    def token_counts(self, text: str) -> tuple[int, int]:
        """(tokens in `text` before truncation, the model's token window)."""
        return _token_counts(self.tokenizer, text, self.cfg.max_seq_length)


class IndependentRunner:
    """Serves an independent manifest: the uh4-assembled specialists + combiner module and
    the specialists' tokenizer."""

    def __init__(self, manifest: ModelManifest) -> None:
        assert manifest.independent is not None
        self.model = mlflow.pytorch.load_model(
            _final_model_path(manifest.independent.run_id, _tracked(manifest)), map_location=DEVICE
        )
        self.model.to(DEVICE).eval()
        _register_output_recorders(self.model)
        first_specialist = next(iter(self.model.specialists.values()))
        self.cfg = first_specialist.cfg
        self.tokenizer = AutoTokenizer.from_pretrained(ensure_local_model(self.cfg.model_name))
        self.cascade = (CORPUS_SPECS[manifest.corpus].cascade if manifest.corpus in CORPUS_SPECS else {})

    def predict_logits(self, text: str) -> Dict[str, HeadLogits]:
        """Tokenize text and run the frozen-specialists-plus-combiner ensemble's
        forward pass, then decode every head's logits (cascade-aware)."""
        encoded = self.tokenizer(
            text,
            max_length=self.cfg.max_seq_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        forward_kwargs = {
            "input_ids": encoded["input_ids"].to(DEVICE),
            "attention_mask": encoded["attention_mask"].to(DEVICE),
        }
        if "token_type_ids" in encoded:
            forward_kwargs["token_type_ids"] = encoded["token_type_ids"].to(DEVICE)
        with torch.no_grad():
            logits = self.model(**forward_kwargs)
        return _logits_to_head_logits(logits, self.cascade)

    def token_counts(self, text: str) -> tuple[int, int]:
        """(tokens in `text` before truncation, the model's token window)."""
        return _token_counts(self.tokenizer, text, self.cfg.max_seq_length)


def _token_counts(tokenizer, text: str, max_length: int) -> tuple[int, int]:
    """(tokens `text` has before truncation, the model's window). The second
    tokenisation is cheap next to the forward pass and keeps predict_logits'
    own call, which pads and truncates, unchanged."""
    return len(tokenizer(text, add_special_tokens=True)["input_ids"]), max_length


def _logits_to_head_logits(
    logits: Dict[str, torch.Tensor], cascade: Dict[str, str]
) -> Dict[str, HeadLogits]:
    """{head: logits (1, K)} of one text -> {head: HeadLogits} with softmax probabilities;
    `cascade` (child -> parent head) fills conditioned_on_*. A child's conditioned_on_id is
    only set when its parent comes earlier in `logits` (the model's output order)."""
    out: Dict[str, HeadLogits] = {}
    class_ids: Dict[str, int] = {}
    for head, tensor in logits.items():
        probs_t = torch.softmax(tensor[0], dim=-1)
        class_id = int(probs_t.argmax())
        class_ids[head] = class_id
        parent = cascade.get(head)
        out[head] = HeadLogits(
            class_id=class_id,
            probs=[float(p) for p in probs_t],
            conditioned_on_head=parent,
            conditioned_on_id=class_ids.get(parent) if parent else None,
        )
    return out


_LOADERS = {"tfidf": TfidfRunner, "shared": SharedRunner, "independent": IndependentRunner}


# ── Startup ──────────────────────────────────────────────────────────────────


def _load_manifest() -> ModelManifest:
    """The single-manifest mode's manifest, read and validated from MODEL_MANIFEST_PATH."""
    with open(MODEL_MANIFEST_PATH, encoding="utf-8") as fh:
        return ModelManifest.model_validate(json.load(fh))


@dataclass
class Served:
    """One loaded backend: its manifest, runner and label vocab. `name` is the backend name
    in MODEL_MANIFEST_DIR mode and None for the single MODEL_MANIFEST_PATH manifest."""

    name: Optional[str]
    manifest: ModelManifest
    runner: LoadedModel
    vocab: Dict[str, Dict[int, str]]


def _load_served(name: Optional[str], manifest: ModelManifest) -> Served:
    """Load one backend: point MLflow at the manifest's tracking URI (process-wide) when it
    names one, read its vocab_dir and build the arch's runner (model weights load here)."""
    if manifest.mlflow_tracking_uri is not None:
        mlflow.set_tracking_uri(manifest.mlflow_tracking_uri)
    vocab = load_all_vocabs(Path(manifest.vocab_dir))
    return Served(name, manifest, _LOADERS[manifest.arch](manifest), vocab)


_manifest: Optional[ModelManifest] = None
_runner: Optional[LoadedModel] = None
_vocab: Dict[str, Dict[int, str]] = {}
_model_ready = False
_registry: Optional[BackendRegistry[Served]] = None
_invalid_backends: Dict[str, str] = {}

if MODEL_MANIFEST_DIR:
    try:
        _manifests, _invalid_backends = read_manifest_dir(Path(MODEL_MANIFEST_DIR))
        for _name, _reason in _invalid_backends.items():
            log.warning("[backends] manifest %s not usable: %s", _name, _reason)
        _registry = BackendRegistry(
            _manifests, _load_served, MAX_RESIDENT_BACKENDS, PINNED_BACKENDS, DEFAULT_BACKEND
        )
        _model_ready = True
        for _name in _registry.preload_names():
            try:
                _registry.get(_name)
            except Exception as e:  # pylint: disable=broad-except
                _model_ready = False
                log.warning("[backends] preload of %s failed.\n%s", _name, e, exc_info=True)
    except (OSError, ValueError) as e:
        log.warning("Manifest directory not usable: running in degraded mode.\n%s", e)
else:
    try:
        _manifest = _load_manifest()
        _single = _load_served(None, _manifest)
        _vocab, _runner = _single.vocab, _single.runner
        _model_ready = True
    except (FileNotFoundError, ValidationError, json.JSONDecodeError) as e:
        log.warning("Manifest not usable: running in degraded mode.\n%s", e)
    except Exception as e:  # pylint: disable=broad-except
        log.warning("Model load failed: running in degraded mode.\n%s", e, exc_info=True)

# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(title="ITSM Model Service", version="2.0.0")


def _decode_head(
    head: str,
    logits: HeadLogits,
    vocab: Dict[str, Dict[int, str]],
    return_probs: bool = False,
) -> HeadPrediction:
    vocab_col = CORPUS_HEAD_MAP.get(head, head)
    head_vocab = vocab.get(vocab_col, {})
    label = head_vocab.get(logits.class_id, str(logits.class_id))
    confidence = max(logits.probs) if logits.probs else None
    conditioned_on = (
        {logits.conditioned_on_head: logits.conditioned_on_id}
        if logits.conditioned_on_head is not None and logits.conditioned_on_id is not None
        else None
    )
    return HeadPrediction(
        label=label,
        class_id=logits.class_id,
        confidence=confidence,
        # Only populated when the caller opted in (PredictRequest.return_probs)
        # AND the pipeline actually has a distribution to give (predict_proba),
        # tfidf configurations without it leave this None either way.
        probs=[float(p) for p in logits.probs] if return_probs and logits.probs else None,
        candidates=(
            [
                LabelCandidate(label=head_vocab.get(i, str(i)), prob=float(logits.probs[i]))
                for i in sorted(range(len(logits.probs)), key=lambda i: -logits.probs[i])[
                    :_MAX_CANDIDATES
                ]
            ]
            if return_probs and logits.probs
            else None
        ),
        conditioned_on=conditioned_on,
    )


def _build_response(
    head_logits: Dict[str, HeadLogits],
    served: Served,
    detected_language: Optional[str],
    return_probs: bool = False,
    latency_ms: Optional[float] = None,
    token_counts: Optional[tuple[int, int]] = None,
) -> PredictResponse:
    manifest = served.manifest
    predictions = {
        head: _decode_head(head, hl, served.vocab, return_probs) for head, hl in head_logits.items()
    }

    primary_head = next((h for h in _PRIMARY_HEAD_CANDIDATES if h in predictions), None)
    routing_head = next((h for h in _ROUTING_HEAD_CANDIDATES if h in predictions), None)

    return PredictResponse(
        predicted_category=predictions[primary_head].label if primary_head else None,
        predicted_assignment_group=predictions[routing_head].label if routing_head else None,
        confidence=predictions[primary_head].confidence if primary_head else None,
        matched_keyword=None,
        corpus=manifest.corpus,
        arch=manifest.arch,
        model_family=manifest.family,
        backend=served.name,
        cascade=(CORPUS_SPECS[manifest.corpus].cascade if manifest.corpus in CORPUS_SPECS else {}),
        predictions=predictions,
        detected_language=detected_language,
        latency_ms=latency_ms,
        input_tokens=token_counts[0] if token_counts else None,
        max_input_tokens=token_counts[1] if token_counts else None,
    )


def with_language_tag(text: str, language: Optional[str], enabled: bool) -> str:
    """Prefix '<{language}> ' as the cleaning stage does for training text, but only for a
    model trained with the tag (manifest.language_tag) and when the caller sent a language;
    otherwise the text is served exactly as before 2026-10-18."""
    if enabled and language:
        return f"<{language.strip().lower()}> {text}"
    return text


# ── Endpoints ──────────────────────────────────────────────────────────────────


def _serving(backend: Optional[str]) -> Served:
    """The loaded backend a request is served by. Single-manifest mode serves its one model
    and refuses a named backend (there is nothing to choose between); directory mode loads
    the named backend (or the default) on demand."""
    if _registry is None:
        if not _model_ready or _runner is None or _manifest is None:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Mount a valid manifest at MODEL_MANIFEST_PATH and restart.",
            )
        if backend is not None:
            raise HTTPException(
                status_code=422,
                detail="This service serves one manifest; choosing a backend needs MODEL_MANIFEST_DIR.",
            )
        return Served(None, _manifest, _runner, _vocab)
    name = backend or _registry.default
    if name not in _registry.names:
        raise HTTPException(
            status_code=422, detail=f"Unknown backend {name!r}; available: {_registry.names}."
        )
    try:
        return _registry.get(name)
    except Exception as e:  # pylint: disable=broad-except
        log.warning("[backends] loading %s failed.\n%s", name, e, exc_info=True)
        raise HTTPException(status_code=503, detail=f"Backend {name!r} failed to load: {e}") from e


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Predict every head for req.text via the manifest-selected runner
    (tfidf/shared/independent), returning the unified PredictResponse contract.
    503s if no manifest was loaded successfully at startup."""
    if MODEL_MANIFEST_DIR and _registry is None:
        raise HTTPException(
            status_code=503, detail="No usable manifests in MODEL_MANIFEST_DIR; see the start-up log."
        )
    served = _serving(req.backend)

    if not req.text or not req.text.strip():
        raise HTTPException(status_code=422, detail="'text' field must not be empty.")

    text = with_language_tag(req.text.strip(), req.language, served.manifest.language_tag)
    t0 = time.perf_counter()
    head_logits = served.runner.predict_logits(text)
    latency_ms = (time.perf_counter() - t0) * 1000
    _record_latency(latency_ms)
    # Only the transformer runners have a token window; a tfidf pipeline reads
    # the whole text.
    count = getattr(served.runner, "token_counts", None)
    return _build_response(
        head_logits, served, req.language, req.return_probs, latency_ms, count(text) if count else None
    )


def _heads(manifest: ModelManifest) -> list[str]:
    if manifest.arch == "tfidf" and manifest.tfidf:
        return sorted(manifest.tfidf.run_ids.keys())
    return list(CORPUS_ENSEMBLE_HEADS.get(manifest.corpus, ()))


@app.get("/health")
def health() -> dict:
    """Report whether a model was loaded successfully at startup, and which
    (arch, corpus) it serves. In directory mode the fields describe the default backend,
    `model_ready` says whether every preloaded backend loaded, and `backends` lists all."""
    manifest = _registry.manifest(_registry.default) if _registry is not None else _manifest
    body = {
        "status": "ok" if _model_ready else "degraded",
        "model_ready": _model_ready,
        "arch": manifest.arch if manifest else None,
        "corpus": manifest.corpus if manifest else None,
        "family": manifest.family if manifest else None,
        "heads": _heads(manifest) if manifest else None,
    }
    if _registry is not None:
        body["backends"] = _registry.describe()
    return body


@app.get("/backends")
def backends() -> dict:
    """The backends a request may name. Single-manifest mode lists none (requests must not
    name one); directory mode lists every usable manifest, which are loaded, and the
    manifests that could not be read."""
    if _registry is None:
        return {"mode": "single", "default": None, "backends": [], "invalid": _invalid_backends}
    return {
        "mode": "directory",
        "default": _registry.default,
        "backends": _registry.describe(),
        "invalid": _invalid_backends,
    }
