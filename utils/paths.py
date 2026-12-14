"""
utils/paths.py: filesystem path constants, all anchored at the repo root (never the CWD).

The data tree follows the pipeline order:
    data/raw/          downloaded corpora (src/etl/extract_*.py)
    data/normalized/   one CSV per corpus with the shared schema (src/etl/transform_normalize.py)
    data/cleaned/      <corpus>/{train,test}.parquet + vocab JSONs + cleaning_meta.json
                       (src/etl/transform_cleaning.py; the fixed train/test split)
    data/processed/    <corpus>/<family>_<len>_<input>/{train,test}.pt tokenised caches
                       (src/etl/load_model.py)
    data/ensemble/     <corpus>/<family>/{train,test}.pt cached specialist embeddings (uh2+)
    data/raw_test/     the uncleaned test twin's caches (raw-text robustness scoring)
Checkpoints live under CHECKPOINTS_DIR (layout: src/schema/checkpoint_layout.py) and MLflow
artifacts under docs/artifacts/<experiment>/<run_id>. ITSM_LOGS_DIR and ITSM_CHECKPOINTS_DIR
redirect logs and checkpoints (tests and smoke runs). Importing this module creates every
directory below except ROOT_DIR.
"""

import os
from pathlib import Path

ROOT_DIR: Path = Path(__file__).parent.parent
UTILS_DIR: Path = ROOT_DIR / "utils"
DATA_DIR: Path = ROOT_DIR / "data"
FIG_DIR: Path = ROOT_DIR / "fig"
SRC_DIR: Path = ROOT_DIR / "src"
DOCS_DIR: Path = ROOT_DIR / "docs"
# ITSM_LOGS_DIR redirects every log file and log-dir output (logs/model_pipeline.log, which
# db_migrate's log backfills parse, among them) to another tree, so a test run never writes into
# the real logs; tests/conftest.py sets it for the session and its subprocesses.
LOGS_DIR: Path = Path(os.environ.get("ITSM_LOGS_DIR") or ROOT_DIR / "logs")
# Repo-root-anchored, not CWD-dependent. ITSM_CHECKPOINTS_DIR redirects every checkpoint read and write
# (pools, promotions, replicates) to another tree, so a smoke run never touches the real checkpoints.
CHECKPOINTS_DIR: Path = Path(os.environ.get("ITSM_CHECKPOINTS_DIR") or ROOT_DIR / "checkpoints")
VARIANTS_DIR = "variants" # Consider dropping this in the next pass. #TODO
# Checkpoints for not-promotable models should live in one folder. But this shoudl be a constant therefore in paths.

RAW_DATA: Path = DATA_DIR / "raw"
NORMALIZED_DATA: Path = DATA_DIR / "normalized"
CLEANED_DATA: Path = DATA_DIR / "cleaned"
PROCESSED_DATA: Path = DATA_DIR / "processed"
ENSEMBLE_DATA: Path = DATA_DIR / "ensemble"  # cached specialist embeddings (uh2/uh3)
# The uncleaned test twin's caches, same layouts as PROCESSED_DATA/ENSEMBLE_DATA but a root of
# their own: an extra .pt in a processed cache dir would make load_model treat it as incomplete.
# Written by `scripts/build_eval_data.py raw-test`, read by src/evaluation/model_raw_test.py.
# A corpus's cleaned test split and its uncleaned twin, under CLEANED_DATA / <corpus>.
CLEANED_TEST_FILE = "test.parquet"
RAW_TEST_FILE = "test_raw.parquet"
RAW_TEST_PROCESSED_DATA: Path = DATA_DIR / "raw_test" / "processed"
RAW_TEST_ENSEMBLE_DATA: Path = DATA_DIR / "raw_test" / "ensemble"
LOCAL_MODELS: Path = DATA_DIR / "models"

MLFLOW_ARTIFACT_ROOT: Path = DOCS_DIR / "artifacts"

# NOTE: the exclusion tuple below must track the two constants above that are
# *locations*, not output dirs. If it falls out of sync with their names, every
# path in this module - ROOT_DIR itself included - gets mkdir'd on import.
path_vars = {
    k: v for k, v in vars().items() if isinstance(v, Path) and k not in ("ROOT_DIR")
}
for folder in path_vars.values():
    folder.mkdir(parents=True, exist_ok=True)
