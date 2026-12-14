"""schema: data contracts and vocabularies shared across layers.

Pydantic models for anything crossing a process boundary (HTTP bodies: app.py, chat.py, kg.py;
JSONL log rows: feedback.py, timing.py, system_one.py, agent_eval.py) and stdlib dataclasses
for in-process records (corpus.py, training.py, trial_request.py, hpo_report.py, hpo_bayes.py)
and the typed sections of config.yaml (app_config.py).
Vocabulary modules: mlflow_naming.py (stage codes, tags, metric keys), hp_registry.py (the
transformer search space), cohort.py (run conditions).

Three modules hold more than contracts: data_models_tfidf.py / data_models_transformers.py
(pydantic in-memory datasets whose load() reads the parquet splits and torch caches),
checkpoint_layout.py (checkpoint paths, file hashing and manifests) and hpo_stage.py (the
HPOStage registry and base class; imports mlflow)."""
