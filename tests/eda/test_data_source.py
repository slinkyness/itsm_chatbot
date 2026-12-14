"""Tests for eda/_data_source.py's manifest-driven DB-picker pruning.

scripts/precompute_hpo_cache.py writes eda/public/precomputed/manifest.json at
build time; render_data_source_picker prunes its options against it instead of
probing connectivity live from inside the exported page (a live in-notebook
probe would hit the same "@mo.persistent_cache never survives a fresh WASM
page load" problem the whole precompute-and-read-a-static-file architecture
exists to avoid, see the module's own _read_reachable_targets docstring).

_reachable_targets_from_manifest/_prune_db_labels are the pure halves of that
pipeline, split out specifically so they're testable without a live marimo
runtime context (mo.notebook_location() needs one; mo.ui.radio may not
construct meaningfully outside one either): these tests exercise exactly
those two functions directly.
"""

from _data_source import (
    _DOCKER_TEST,
    _PRODUCTION,
    _prune_db_labels,
    _reachable_targets_from_manifest,
)
from tests.conftest import checked


def test_reachable_targets_from_manifest():
    """A malformed/partial manifest entry must not be silently treated as
    reachable: info.get("reachable") defaults to None/falsy, not True."""
    violations: list[str] = []
    manifest = {
        "production": {"reachable": True, "notebooks": {"hpo_advisor": True}},
        "docker_test": {"reachable": False, "notebooks": {"hpo_advisor": False}},
    }
    manifest_malformed = {"production": {"notebooks": {}}}
    with checked(violations, "empty_manifest_reaches_no_target"):
        if not (_reachable_targets_from_manifest({}) == set()):
            violations.append("empty_manifest_reaches_no_target: an empty manifest reaches no target")
    with checked(violations, "malformed_manifest_reach_no_target_not"):
        if not (_reachable_targets_from_manifest(manifest_malformed) == set()):
            violations.append("malformed_manifest_reach_no_target_not: a malformed manifest must reach no target, not raise")
    with checked(violations, "manifest_naming_production_reach"):
        if not (_reachable_targets_from_manifest(manifest) == {"production"}):
            violations.append("manifest_naming_production_reach: a manifest naming production must reach it")

    if violations:
        raise AssertionError(
            f"Validation def reachable_targets_from_manifest failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_prune_db_labels():
    violations: list[str] = []
    labels = [_PRODUCTION, _DOCKER_TEST]
    with checked(violations, "only_reachable_targets_may_stay"):
        if not (_prune_db_labels(labels, {"production"}) == [_PRODUCTION]):
            violations.append("only_reachable_targets_may_stay: only reachable targets may stay selectable")
    with checked(violations, "only_reachable_targets_may_stay_2"):
        if not (_prune_db_labels(labels, {"docker_test"}) == [_DOCKER_TEST]):
            violations.append("only_reachable_targets_may_stay_2: only reachable targets may stay selectable")
    with checked(violations, "every_reachable_target_stay_label_order"):
        if not (_prune_db_labels(labels, {"production", "docker_test"}) == [_PRODUCTION, _DOCKER_TEST]):
            violations.append("every_reachable_target_stay_label_order: every reachable target must stay, in label order")
    with checked(violations, "nothing_reachable_leaves_no_db_label"):
        if not (_prune_db_labels(labels, set()) == []):
            violations.append("nothing_reachable_leaves_no_db_label: nothing reachable leaves no DB label")
    with checked(violations, "unknown_reachability_keep_every_label"):
        if not (_prune_db_labels(labels, None) == labels):
            violations.append("unknown_reachability_keep_every_label: unknown reachability must keep every label")

    if violations:
        raise AssertionError(
            f"Validation def prune_db_labels failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
