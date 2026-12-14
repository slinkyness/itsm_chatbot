"""
src/etl/extract_kaggle.py
─────────────────────────────
Downloads every Kaggle dataset in src/config/etl.py's DATASETS (today one: the multilingual
customer-support tickets behind the multi_lang corpus) via kagglehub and replaces the files of
the same name in the data directory.

kagglehub already extracts the archive: the returned path is the folder
containing the dataset files.

CLI usage:
    python -m src.etl.extract_kaggle --out-dir data/raw

Produces:
  <out-dir>/<file>: a copy of every file of each dataset (the CSVs among them)

Project dependencies:
  - log : pre-configured ETL pipeline logger, provided by utils.logging_setup.
          Replace with a standard logger if used outside this project.
"""

import argparse
import shutil
from pathlib import Path

import kagglehub  # pylint: disable=import-error

from src.config.etl import DATASETS
from utils.logging_setup import pipeline_logger as log
from utils.paths import RAW_DATA


def main(out_dir: Path) -> None:
    """Download every dataset in DATASETS via kagglehub and copy its files into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for handle in DATASETS:
        src = Path(kagglehub.dataset_download(handle))
        for item in src.iterdir():
            shutil.copy2(item, out_dir / item.name)
        log.info("Copied dataset %s to %s", handle, out_dir)


def build_parser() -> argparse.ArgumentParser:
    """CLI arg parser for this script, see module docstring for usage."""
    parser = argparse.ArgumentParser(
        description="Fetch pre-defined datasets directly from kagglehub API."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RAW_DATA,
        help="Directory to copy output to (default: data/raw)",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    main(out_dir=args.out_dir)
