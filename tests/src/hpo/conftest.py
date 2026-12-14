"""tests/src/hpo/conftest.py: shared builders for the transformer HPO stage
tests (test_hpo_stage_transformer_sh.py, _uh1.py, _uh2_uh3.py).

Extracted from three near-identical, copy-pasted local helpers (see git
history) once those three files
were rewritten against the current StageLaunch/HPOStage architecture: none
of them call a `_run_stage` function anymore (removed; the real stage-running
logic lives in src/hpo/hpo_stage_transformer.py's SH1Stage/SH2Stage/SH3Stage/
UH1Stage/UH2Stage/UH3Stage classes now), so every file that constructs one of
those stages directly needs the same launch-args/inherited-config builders.
"""

from __future__ import annotations

import argparse
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest

from src.config.model import FAMILY_KIND
from src.hpo.hpo_config_selection import InheritedStageConfig, PoolingResolution
from src.schema.hpo_stage import HPOStage
from src.schema.training import TrainRuntime


@pytest.fixture(autouse=True)
def _no_real_mlflow_client(monkeypatch):
    """HPOStage._mlflow_client() builds a real MlflowClient from .env's
    MLFLOW_PG_* credentials, and MlflowClient opens its tracking store in
    __init__. Without this, every stage test here would connect to whatever
    database .env names (the production MLflow DB on a dev machine) and fail
    on a clean clone, which has no .env. Every stage gets a fresh MagicMock
    client instead; a test that needs a specific client patches
    _mlflow_client itself (tests/src/hpo/test_hpo_stage_tfidf_tf4.py), which
    overrides this default."""
    monkeypatch.setattr(HPOStage, "_mlflow_client", lambda self: MagicMock(name="MlflowClient"))


def build_stage_block_args(**overrides: Any) -> argparse.Namespace:
    """The `args` Namespace every SH*/UH*Stage reads off `self.launch.args`,
    real CLI runs get this from transformer_hpo.py's `_parse()` +
    `resolve_general_envelope`/`resolve_training_envelope`, fully resolved
    before a stage is ever constructed (see transformer_hpo.py's `main()`).
    Tests build the same shape directly rather than mocking that resolution
    chain.

    `family`/`corpus`/`stage` are read unconditionally by
    hpo_search_space.py's `resolve_effective_space`/`_parse_sweep_params`
    (via `TransformerHPOStage._make_sample_hp` -> `sample_stage_hp`), and
    `kind` mirrors what transformer_hpo.py's `resolve_training_envelope`
    resolves once, right after CLI parsing (`FAMILY_KIND[args.family]`),
    a caller overriding `family` here must also override `kind` (see
    UH1Stage.run()'s own `head_args` construction for why: copying the
    original `kind` across unchanged when `family` differs would silently
    resolve the wrong search space).

    `n_trials`/`n_epochs`/`sample_n`/`seed` default to small, deterministic
    values: every SH*/UH*Stage.run() reads these directly off `args` (there
    is no separate per-call override the way the old, now-removed
    `_run_stage(n_trials=..., ...)` function took as its own kwargs).
    `specialists` is uh1/uh2/uh3-only (`args.specialists`, already resolved
    to a concrete head tuple by transformer_hpo.py's `_resolve_specialists`
    in a real launch): left `None` here since sh1/sh2/sh3 never read it;
    the uh1/uh2/uh3 test files always pass an explicit tuple.
    """
    ns = argparse.Namespace(
        stage="sh1",
        family="mbert",
        corpus="multi_lang",
        n_trials=1,
        n_epochs=1,
        sample_n=100,
        seed=42,
        sweep_params=[],
        fixed_params=[],
        drop_params=[],
        clip_ranges=[],
        specialists=None,
        data_seed=42
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    ns.kind = FAMILY_KIND[ns.family]
    return ns


def build_sweep_args(stage: str, family: str, corpus: str, **overrides: Any) -> argparse.Namespace:
    """Minimal argparse.Namespace covering exactly what sample_stage_hp/
    resolve_effective_space/_parse_fixed_params/log_swept_params read (see
    src/hpo/hpo_search_space.py's resolve_effective_space/_parse_fixed_params/
    _parse_sweep_params/_parse_clip_ranges_for_stage), not the full CLI
    surface transformer_hpo.py's own _parse() produces."""
    ns = argparse.Namespace(
        stage=stage,
        family=family,
        corpus=corpus,
        sweep_params=None,
        fixed_params=None,
        drop_params=None,
        clip_ranges=None,
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    # sample_stage_hp/resolve_effective_space read args.kind (resolved once by
    # transformer_hpo.py's resolve_training_envelope in real CLI runs) rather than
    # re-deriving FAMILY_KIND[args.family] themselves.
    ns.kind = FAMILY_KIND[ns.family]
    return ns


def sample_hp_for(
    stage: str,
    family: str,
    corpus: str,
    base_config: Optional[dict] = None,
    space_overrides: Optional[dict] = None,
    fixed_overrides: Optional[dict] = None,
):
    """The trial loop's own callable: sample_stage_hp bound to one launch's args, for the
    swept-key probe tests (test_hpo_param_contract.py, test_hpo_swept_params_log.py).

    --fixed_params are passed in their CLI string form rather than as a pre-parsed dict,
    so the parsing path is exercised too: that is where a single-point narrowing turns
    into a non-sweep. --sweep_params takes bare KEY NAMES (it reopens an earlier stage's
    space), so a value override cannot travel through it: sample_stage_hp's own
    range_overrides carries one, as resolve_stage_config feeds it in production.
    """
    from src.hpo.hpo_search_space import sample_stage_hp  # pylint: disable=import-outside-toplevel

    args = build_sweep_args(
        stage,
        family,
        corpus,
        fixed_params=[f"{k}={v}" for k, v in (fixed_overrides or {}).items()] or None,
    )
    return lambda rng: sample_stage_hp(
        args,
        rng,
        base_config=dict(base_config or {}),
        range_overrides=dict(space_overrides or {}) or None,
    )


def build_inherited_stage_config(
    base_config: Optional[dict] = None,
    prior_stage: str = "sh1",
    **overrides: Any,
) -> InheritedStageConfig:
    """Minimal stand-in for `hpo_config_selection.resolve_stage_config`'s real
    return value: wraps a plain dict as `.base_config` (same shape
    `sample_stage_hp(base_config=...)` expects) with sensible, inert defaults
    for everything else, so downstream code reading `.settled`/`.tags`/
    `.params`/`.metrics` (`TransformerHPOStage._make_parent_run`'s
    `extra_tags`/`extra_params`/`extra_metrics`) doesn't crash or need
    special-casing here.

    A real CLI launch resolves this UPSTREAM of stage construction,
    transformer_hpo.py's `main()` (`resolve_sweep_config`, non-uh1 stages) or
    `_resolve_uh1_per_head_config` (uh1, one per head), and every SH*/UH*
    Stage just reads the already-resolved value off `self.launch`, so tests
    construct one directly here instead of mocking that resolver.
    """
    fields: dict[str, Any] = dict(
        base_config=base_config or {},
        range_overrides={},
        settled=True,
        pooling=PoolingResolution(),
        tags={"inherited_config_settled": "true"},
        params={
            "inherited_config_prior_stage": prior_stage,
            "inherited_config_reason": "test stub",
            "inherited_config_pooling": "pooled (no interaction flagged)",
        },
        metrics={"inherited_config_n_flagged": 0.0},
    )
    fields.update(overrides)
    return InheritedStageConfig(**fields)


def build_train_runtime(**overrides: Any) -> TrainRuntime:
    """A real `TrainRuntime` at its own dataclass defaults (early_stop/lr_sched
    both off): every SH*/UH*Stage reads `self.launch.runtime` directly
    (`runtime.lr_sched`, `runtime.lr_sched_peak`,
    `runtime.resolve_lr_sched_peak_for_head`, ...), so tests need a real
    instance rather than a bare MagicMock whose attribute values would have
    to be hand-specified one by one anyway."""
    return TrainRuntime(**overrides)
