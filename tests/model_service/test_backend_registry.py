"""docker/model_service/backend_registry.py: reading a manifest directory and the size-capped,
least-recently-used cache of loaded backends that lets one process offer every family."""

import json

from tests.conftest import checked
import tests.model_service.conftest  # noqa: F401  (puts docker/model_service on sys.path)
from backend_registry import BackendRegistry, read_manifest_dir  # pylint: disable=wrong-import-order
from model_manifest import ModelManifest  # pylint: disable=wrong-import-order


def _manifest(family: str) -> ModelManifest:
    return ModelManifest(
        arch="shared", corpus="multi_lang", family=family, vocab_dir="v", shared={"run_id": family}
    )


def _registry(names, max_resident, pinned=(), default=None, fail=()):
    loads: list[str] = []

    def loader(name, manifest):
        if name in fail:
            raise RuntimeError(f"cannot load {name}")
        loads.append(name)
        return f"loaded:{manifest.family}"

    registry = BackendRegistry({n: _manifest(n) for n in names}, loader, max_resident, pinned, default)
    return registry, loads


def test_registry_loads_lazily_and_evicts_least_recently_used_unpinned():
    violations: list[str] = []
    registry, loads = _registry(["tfidf", "mbert", "xlmr", "byt5"], max_resident=2, pinned=["tfidf"])

    with checked(violations, "nothing_loaded_before_first_use"):
        loaded = [n for n in registry.names if registry.is_loaded(n)]
        if loaded:
            violations.append(f"nothing_loaded_before_first_use: a backend loads on first use, found {loaded} loaded")
    with checked(violations, "get_returns_loader_value"):
        got = registry.get("xlmr")
        if got != "loaded:xlmr":
            violations.append(f"get_returns_loader_value: expected 'loaded:xlmr', got {got!r}")
    with checked(violations, "second_get_reuses_resident"):
        registry.get("xlmr")
        if loads.count("xlmr") != 1:
            violations.append(f"second_get_reuses_resident: a resident backend must not reload, loaded {loads.count('xlmr')} times")
    with checked(violations, "pinned_survives_eviction"):
        registry.get("tfidf")
        registry.get("byt5")  # cap 2: xlmr is the only unpinned resident, so it goes
        resident = sorted(n for n in registry.names if registry.is_loaded(n))
        if resident != ["byt5", "tfidf"]:
            violations.append(f"pinned_survives_eviction: expected ['byt5', 'tfidf'] resident at cap 2, got {resident}")
    with checked(violations, "evicted_backend_reloads_on_demand"):
        registry.get("xlmr")
        if loads.count("xlmr") != 2 or registry.is_loaded("byt5"):
            violations.append(
                f"evicted_backend_reloads_on_demand: xlmr must load again and push byt5 out, "
                f"loads={loads}, byt5 resident={registry.is_loaded('byt5')}"
            )

    if violations:
        raise AssertionError(
            f"Validation def BackendRegistry LRU failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_registry_default_and_describe():
    violations: list[str] = []
    pinned_first, _ = _registry(["tfidf", "xlmr"], max_resident=2, pinned=["tfidf"])
    explicit, _ = _registry(["tfidf", "xlmr"], max_resident=2, default="xlmr")
    unpinned, _ = _registry(["xlmr", "mbert"], max_resident=1)

    cases = [
        ("default_is_first_pinned", pinned_first.default, "tfidf"),
        ("default_explicit_wins", explicit.default, "xlmr"),
        ("default_falls_back_to_first_name", unpinned.default, "mbert"),
    ]
    for label, got, want in cases:
        with checked(violations, label):
            if got != want:
                violations.append(f"{label}: expected default {want!r}, got {got!r}")
    with checked(violations, "preload_is_pinned_then_default"):
        got = explicit.preload_names()
        if got != ["xlmr"]:
            violations.append(f"preload_is_pinned_then_default: expected ['xlmr'], got {got}")
    with checked(violations, "describe_reports_state"):
        pinned_first.get("tfidf")
        rows = {row["name"]: row for row in pinned_first.describe()}
        want = {"tfidf": (True, True, True), "xlmr": (False, False, False)}
        got = {n: (r["loaded"], r["pinned"], r["default"]) for n, r in rows.items()}
        if got != want:
            violations.append(f"describe_reports_state: expected (loaded, pinned, default) {want}, got {got}")

    if violations:
        raise AssertionError(
            f"Validation def BackendRegistry default/describe failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_registry_rejects_unusable_configuration():
    violations: list[str] = []
    cases = [
        ("no_manifests", dict(names=[], max_resident=2)),
        ("unknown_pinned", dict(names=["xlmr"], max_resident=2, pinned=["tfidf"])),
        ("pins_fill_every_slot", dict(names=["tfidf", "xlmr"], max_resident=1, pinned=["tfidf"])),
        ("zero_slots", dict(names=["xlmr"], max_resident=0)),
        ("unknown_default", dict(names=["xlmr"], max_resident=1, default="byt5")),
    ]
    for label, kwargs in cases:
        with checked(violations, label):
            try:
                _registry(**kwargs)
            except ValueError:
                continue
            violations.append(f"{label}: {kwargs} must be refused with ValueError at construction")

    if violations:
        raise AssertionError(
            f"Validation def BackendRegistry configuration checks failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_registry_failed_load_leaves_nothing_registered():
    violations: list[str] = []
    registry, _ = _registry(["tfidf", "xlmr"], max_resident=2, fail=["xlmr"])

    cases = [
        ("loader_error_propagates", "xlmr", RuntimeError, "a loader error must reach the caller"),
        ("unknown_name_is_key_error", "byt5", KeyError, "an unknown backend must raise KeyError"),
    ]
    for label, name, error, invariant in cases:
        with checked(violations, label):
            try:
                registry.get(name)
            except error:
                continue
            violations.append(f"{label}: {invariant}, get({name!r}) returned normally")
    with checked(violations, "failed_backend_not_resident"):
        if registry.is_loaded("xlmr"):
            violations.append("failed_backend_not_resident: a backend whose load raised must not count as loaded")

    if violations:
        raise AssertionError(
            f"Validation def BackendRegistry load failure failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_read_manifest_dir_splits_valid_from_invalid(tmp_path):
    violations: list[str] = []
    good = _manifest("xlmr").model_dump()
    (tmp_path / "xlmr.json").write_text(json.dumps(good))
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "wrong_arch.json").write_text(json.dumps({**good, "arch": "nope"}))
    (tmp_path / "notes.txt").write_text("ignored")

    manifests, invalid = read_manifest_dir(tmp_path)
    with checked(violations, "valid_manifest_named_by_file_stem"):
        if sorted(manifests) != ["xlmr"] or manifests["xlmr"].family != "xlmr":
            violations.append(f"valid_manifest_named_by_file_stem: expected only 'xlmr', got {sorted(manifests)}")
    with checked(violations, "invalid_manifests_reported_not_raised"):
        if sorted(invalid) != ["broken", "wrong_arch"]:
            violations.append(f"invalid_manifests_reported_not_raised: expected ['broken', 'wrong_arch'], got {sorted(invalid)}")
    with checked(violations, "offline_manifest_has_no_tracking_uri"):
        if manifests["xlmr"].mlflow_tracking_uri is not None:
            violations.append("offline_manifest_has_no_tracking_uri: a manifest without mlflow_tracking_uri must load with None")

    if violations:
        raise AssertionError(
            f"Validation def read_manifest_dir failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
