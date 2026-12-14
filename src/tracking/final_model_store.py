"""
final_model_store.py: where a promoted run's `final_model` artifact lives.

tf4 (one nested promote run per head) and sh4/uh4 (one run) log a loadable `final_model`.
Before mlflow 3 it sat in the run's own artifact dir; mlflow 3 stores it as a logged model
outside that dir. The model service resolves both places, and the demo bundle builder copies
from the same places, so the lookup lives here once.

No mlflow import: the caller passes the client, so this module stays importable in the
torch-free layers and in the model service image (which copies src/).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse
from urllib.request import url2pathname

FINAL_MODEL = "final_model"
# The file every mlflow model directory carries; its presence marks a complete copy.
MLMODEL_FILE = "MLmodel"


def final_model_locations(client: Any, run_id: str) -> list[str]:
    """Where `runs:/<run_id>/final_model` can live, in the order mlflow resolves it: the
    run's own artifact dir (models logged before mlflow 3), then the logged model the run
    produced (mlflow 3 stores those outside the run's artifact dir)."""
    run = client.get_run(run_id)
    locations = [f"{run.info.artifact_uri.rstrip('/')}/{FINAL_MODEL}"]
    page_token = None
    while True:
        page = client.search_logged_models(
            experiment_ids=[run.info.experiment_id],
            filter_string=f"name = '{FINAL_MODEL}'",
            page_token=page_token,
        )
        locations += [m.artifact_location for m in page if m.source_run_id == run_id]
        if not page.token:
            return locations
        page_token = page.token


def local_model_dir(location: str) -> Optional[Path]:
    """The local directory behind a file:// (or bare path) location when it holds a complete
    mlflow model, else None (a remote store, or a run whose artifacts were never synced)."""
    parsed = urlparse(location)
    if parsed.scheme not in ("", "file"):
        return None
    local = Path(url2pathname(parsed.path))
    return local if (local / MLMODEL_FILE).is_file() else None
