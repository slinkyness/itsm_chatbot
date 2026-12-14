"""
src/model/tfidf_worker.py: CLI-facing helpers for TF-IDF HPO.

  parse_fixed_params: CLI helper shared with tfidf_hpo
  parse_clip_ranges: CLI helper shared with tfidf_hpo
  load_proposed_bounds: reads a Reporter.range_resolution()-derived JSON export
  expand_drop_models: validates --drop_models short names

Real per-stage trial-execution logic lives in src.hpo.hpo_stage_tfidf
(TF1Stage/TF2Stage/TF3Stage): this module no longer wraps it; those classes
are called directly (see src/hpo/tfidf_hpo.py's stage registry). The prior-phase
candidates come from the cohort-gated trial frames (src.hpo.tfidf_hpo.prior_phase_candidates).

CLI entry point:  python -m src.hpo.tfidf_hpo --stage tf1 --corpus multi_lang
"""

import json

from src.hpo.hpo_search_space import _coerce_param
from utils.logging_setup import model_logger as log

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

# Canonical short model-family names - TFIDFModel subclasses (tfidf_model.py)
# set .name to exactly one of these; make_models_filtered() filters on that
# short name directly, so --drop_models takes short names only. (Long
# "TF-IDF + ..." spellings are legacy MLflow tag values from old runs, handled
# only by src/tracking/db_migrate.py's migration-time rename, not by live code.)
_VALID_SHORT = ("svm", "logreg_saga", "logreg_lbfgs", "cnb")


def expand_drop_models(short_names: list[str]) -> list[str]:
    """Validate --drop_models short family names against the known set.

    Returns the input unchanged (already the short form TFIDFModel.name uses),
    unknown names are passed through as-is with a warning so typos are visible
    without hard-failing the run.
    """
    for name in short_names:
        if name not in _VALID_SHORT:
            log.warning(
                "--drop_models: %r is not a known short name (valid: %s)",
                name,
                ", ".join(_VALID_SHORT),
            )
    return list(short_names)


# ---------------------------------------------------------------------------
# CLI parse helpers (exported; used by tfidf_hpo.py)
# ---------------------------------------------------------------------------


def parse_fixed_params(raw: list[str]) -> dict[str, object]:
    """Parse ``["key=val", ...]`` (the --fixed_params tokens) into a typed dict;
    bool/int/float/None are coerced by hpo_search_space._coerce_param, the same cascade
    the transformer HPO CLI uses ("none"/"null" -> None). Raises ValueError on a token
    without "="."""
    out: dict[str, object] = {}
    for item in raw:
        if "=" not in item:
            raise ValueError(f"--fixed_params entry must be key=value, got: {item!r}")
        key, val_str = item.split("=", 1)
        out[key.strip()] = _coerce_param(val_str.strip())
    return out


# Not unifiable with src/hpo/hpo_search_space.py's parse_clip_ranges: that version
# takes and validates against an existing base_space dict (producing (kind, lo, hi)
# search-space overrides, silently skipping discrete params); this one is bare
# parsing into {key: (lo, hi)}, consumed differently downstream (TF2Stage clips a
# loguniform distribution manually). Different shapes solving different problems,
# not a duplicate.
def parse_clip_ranges(raw: list[str]) -> dict[str, tuple[float, float]]:
    """Parse ``["key=lo,hi", ...]`` into ``{key: (lo, hi)}``."""
    out: dict[str, tuple[float, float]] = {}
    for item in raw:
        if "=" not in item or "," not in item:
            raise ValueError(f"--clip_ranges entry must be key=lo,hi, got: {item!r}")
        key, rng = item.split("=", 1)
        lo_s, hi_s = rng.split(",", 1)
        out[key.strip()] = (float(lo_s), float(hi_s))
    return out


_BOUNDS_ACTIONABLE = frozenset({"CLIP", "WIDEN"})


def load_proposed_bounds(
    path: str, stage: str, corpus: str
) -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    """Read a proposed-bounds JSON file into
    ``{(head, model_name): {param: (lo, hi)}}``, scoped to one (stage, corpus).

    The file is produced by concatenating `src.evaluation.hpo_report.Reporter.build(...).
    range_resolution()` rows across cells and calling the resulting frame's
    `.write_json(path)`: `RegionRow`'s fields (`stage`, `corpus`, `head`, `model_name`,
    `axis`, `range_action`, `proposed_lo`, `proposed_hi`) already match what this function
    reads, so no bespoke writer is needed.

    Only rows whose ``range_action`` is CLIP or WIDEN are returned. HOLD means the
    evidence did not support changing the range and a freeze means the axis does not
    matter: narrowing on either would be acting on a finding that was not made. Rows
    with a null or non-increasing bound are skipped for the same reason (and because a
    non-increasing range makes _loguniform's scale zero or negative).

    Keyed per (head, model_name) rather than flattened: the four TF-IDF solvers have
    disjoint parameter spaces, so a bound derived from svm's `clf__estimator__C` says
    nothing about cnb's `clf__alpha`.

    This is the consumer side of that export. `src/hpo/hpo_stage_tfidf.py` merges the
    result into the same `clip_ranges` override it already applies after
    `build_distributions`, with an explicit `--clip_ranges` winning over anything here.
    """
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)

    out: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for row in rows:
        if row.get("stage") != stage or row.get("corpus") != corpus:
            continue
        if row.get("range_action") not in _BOUNDS_ACTIONABLE:
            continue
        lo, hi = row.get("proposed_lo"), row.get("proposed_hi")
        param = row.get("param") or row.get("axis")
        if param is None or lo is None or hi is None:
            continue
        lo, hi = float(lo), float(hi)
        if not (0 < lo < hi):
            continue
        key = (row.get("head") or "", row.get("model_name") or "")
        out.setdefault(key, {})[param] = (lo, hi)
    return out


if __name__ == "__main__":
    raise SystemExit(
        "tfidf_worker.py is the trial engine — it is not an entry point.\n"
        "Run HPO via:  python -m src.hpo.tfidf_hpo --stage tf1 --corpus multi_lang"
    )
