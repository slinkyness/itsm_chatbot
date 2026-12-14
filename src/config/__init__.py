"""config: registries and loaded settings: etl.py (CORPUS_SPECS and ETL constants), model.py
(backbones, head maps, per-family constants), app.py (config.yaml loaded into `cfg`).

etl.py and model.py are import-light; importing app.py reads config.yaml (real credentials)
unless ITSM_CONFIG points elsewhere, so analysis code imports it only where it needs `cfg`."""
