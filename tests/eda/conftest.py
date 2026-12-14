"""eda/ helper files import each other bare (`import _chart_helpers`), the way marimo loads
them from the notebook directory, so that directory has to be importable for these tests."""

import sys
from pathlib import Path

_EDA_DIR = str(Path(__file__).resolve().parents[2] / "eda")
if _EDA_DIR not in sys.path:
    sys.path.insert(0, _EDA_DIR)
