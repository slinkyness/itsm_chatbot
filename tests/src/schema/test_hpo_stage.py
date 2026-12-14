"""Tests for src/schema/hpo_stage.py's HPOStage: the shared registry/ABC base
class both TfidfHPOStage and TransformerHPOStage subclass.

HPOStage._registry is a single class-level dict shared with every real subclass
imported anywhere in the suite (TF1Stage, SH1Stage, ...) -- tests here register
throwaway subclasses under family/stage values that can never collide with a
real (family, stage) pair, and remove them again afterwards so this file never
leaks state into another test that walks the registry.
"""

from __future__ import annotations

import pytest

from src.schema.hpo_stage import HPOStage
from tests.conftest import checked

_FAMILY = "__unit_test_family__"


@pytest.fixture(autouse=True)
def _clean_registry():
    before = set(HPOStage._registry)
    yield
    for key in set(HPOStage._registry) - before:
        del HPOStage._registry[key]


def test_init_subclass_registers_concrete_stage():
    # Stage classes stay local to each test: defining one is what registers it (_clean_registry removes it).
    class _Stage(HPOStage):
        family = _FAMILY
        stage = "s1"

        def run(self):
            return None

    assert HPOStage.get(_FAMILY, "s1") is _Stage, (
        "defining a subclass with both family and stage set must register it "
        "under (family, stage) via __init_subclass__"
    )


def test_get_raises_key_error_for_unregistered_pair():
    with pytest.raises(KeyError, match=_FAMILY):
        HPOStage.get(_FAMILY, "never_registered")


def test_subclass_missing_family_or_stage_is_not_registered():
    violations: list[str] = []
    class _NoFamily(HPOStage):
        stage = "s2"

        def run(self):
            return None

    class _NoStage(HPOStage):
        family = _FAMILY

        def run(self):
            return None

    with checked(violations, "subclass_missing_family_not_registered"):
        if not ((_FAMILY, "s2") not in HPOStage._registry):
            violations.append("subclass_missing_family_not_registered: a subclass missing `family` must not be registered, even if it declares `stage`")
    with checked(violations, "subclass_missing_stage_not_registered"):
        if not (not any(cls is _NoStage for cls in HPOStage._registry.values())):
            violations.append("subclass_missing_stage_not_registered: a subclass missing `stage` must not be registered, even if it declares `family`")

    if violations:
        raise AssertionError(
            f"Validation def subclass_missing_family_or_stage_is_not_registered failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_init_forwards_kwargs_and_sets_logger():
    violations: list[str] = []
    class _Stage(HPOStage):
        family = _FAMILY
        stage = "s3"

        def run(self):
            return None

    inst = _Stage(corpus="multi_lang", trials=5)
    with checked(violations, "init_store_every_keyword_argument_on"):
        if not (inst.kwargs == {"corpus": "multi_lang", "trials": 5}):
            violations.append("init_store_every_keyword_argument_on: __init__ must store every keyword argument on self.kwargs unchanged")
    with checked(violations, "init_set_self_log_shared_model_logger"):
        if not (inst.log is not None):
            violations.append("init_set_self_log_shared_model_logger: __init__ must set self.log to the shared model logger")

    if violations:
        raise AssertionError(
            f"Validation def init_forwards_kwargs_and_sets_logger failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_mlflow_client_builds_client_from_pg_uri(monkeypatch):
    violations: list[str] = []
    class _Stage(HPOStage):
        family = _FAMILY
        stage = "s4"

        def run(self):
            return None

    monkeypatch.setattr("src.schema.hpo_stage.mlflow_db.build_pg_uri", lambda: "postgresql://unit-test-uri")

    captured = {}

    class _FakeClient:
        def __init__(self, tracking_uri):
            captured["tracking_uri"] = tracking_uri

    monkeypatch.setattr("src.schema.hpo_stage.mlflow.MlflowClient", _FakeClient)

    client = _Stage()._mlflow_client()
    with checked(violations, "mlflow_client_return_mlflow_mlflowclient"):
        if not (isinstance(client, _FakeClient)):
            violations.append("mlflow_client_return_mlflow_mlflowclient: _mlflow_client must return the mlflow.MlflowClient it built")
    with checked(violations, "mlflow_client_build_mlflowclient_with"):
        if not (captured["tracking_uri"] == "postgresql://unit-test-uri"):
            violations.append("mlflow_client_build_mlflowclient_with: _mlflow_client must build the MlflowClient with mlflow_db.build_pg_uri()'s tracking URI")

    if violations:
        raise AssertionError(
            f"Validation def mlflow_client_builds_client_from_pg_uri failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_run_is_abstract_and_cannot_be_instantiated_without_it():
    class _Incomplete(HPOStage):
        family = _FAMILY
        stage = "s5"

    with pytest.raises(TypeError):
        _Incomplete()
