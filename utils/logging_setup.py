"""
utils/logging_setup.py: logger factory, the two production loggers, and vocab-file loading.

`pipeline_logger` ("ETL", logs/etl_pipeline.log) serves src/etl; `model_logger` ("Model",
logs/model_pipeline.log) serves training, HPO and evaluation. Both are created at import
(under LOGS_DIR, which ITSM_LOGS_DIR redirects) and also echo to stderr.
"""

import json
import logging
from logging import getLogger
from pathlib import Path

from utils.paths import LOGS_DIR


def setup_logger(
    log_name: str,
    log_file: str,
    log_level: int = logging.DEBUG,
    log_dir: Path = LOGS_DIR,
) -> logging.Logger:
    """
    Sets up a logger that writes log messages to a file and to stderr.

    Args:
    - log_name (str): The name for the logger.
    - log_file (str): The name of the file where the log will be written.
    - log_level (int): The logging level (default is DEBUG).
    - log_dir (Path): Directory of `log_file` (default LOGS_DIR).

    Returns:
    - logger: The configured logger object. Handlers are added only on the first call for
      a name, so repeated imports do not duplicate lines; a later call still resets the
      level, and its `log_file` / `log_dir` are ignored.
    """
    logger = getLogger(log_name)
    logger.setLevel(log_level)

    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s: %(message)s")
        fh = logging.FileHandler(log_dir / log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
        logger.propagate = False

    return logger


pipeline_logger = setup_logger("ETL", "etl_pipeline.log")
model_logger = setup_logger("Model", "model_pipeline.log")


def load_all_vocabs(directory: Path, suffix: str = "json") -> dict[str, dict[int, str]]:
    """
    {"<column>_encoded": {class_id: label}} for every *.suffix file in `directory` (a cleaned
    corpus dir or a model bundle's vocab dir); "<x>_encoded_vocab.json" gives key
    "<x>_encoded". The format is detected by value type: str values are {id: label} (keys
    cast to int), other values the old {label: id}, which is inverted. The glob is unfiltered,
    so cleaning_meta.json also comes back (as "cleaning_meta_encoded"); index the keys you need.
    """
    vocabs: dict[str, dict[int, str]] = {}

    for file in directory.glob(f"*.{suffix}"):
        with open(file, "r", encoding="utf-8") as f:
            stem = file.stem.removesuffix("_vocab")
            key = stem if stem.endswith("_encoded") else stem + "_encoded"
            raw = json.load(f)
            first_val = next(iter(raw.values()), None)
            if first_val is None or isinstance(first_val, str):
                vocabs[key] = {int(k): v for k, v in raw.items()}
            else:
                vocabs[key] = {v: k for k, v in raw.items()}

    return vocabs
