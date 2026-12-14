"""
Tests for src/hpo/hpo_stage_transformer.py's UH2Stage/UH3Stage -- Option A
combiner architecture sweep (uh2) and combiner optimisation sweep (uh3), both
sharing TransformerHPOStage._run_ensemble_trials the same way SH1Stage/
SH2Stage/SH3Stage share _run_shared_stage.

Rewritten from the pre-restructure version of this file, which imported a
`_run_stage(stage="uh2"/"uh3", ...)` function from src/hpo/transformer_hpo.py.
That function no longer exists anywhere in the repo (confirmed via grep) --
its combiner-sweep loop moved into UH2Stage/UH3Stage(TransformerHPOStage)
here. See test_hpo_stage_transformer_sh.py's module docstring for the shared
architectural notes (the `_STAGE_WORKER_FN` module-import-time capture
gotcha, `TrialRequest`/`TrialOutcome` replacing the old flat hp-dict/tuple
signature, and prior-stage config resolution moving upstream of the Stage
classes -- uh3 reads its inherited uh2-winner config off
`self.launch.inherited_config`/`.base_config` directly, same as sh2/sh3).

run_ensemble_trial (the real training call) is always mocked via
`patch.dict("src.hpo.transformer_stage_base._STAGE_WORKER_FN", {...})` --
these tests exercise UH2Stage/UH3Stage's own per-trial control flow
(cascade-mode sampling, checkpoint-dir gating, fixed-params overrides,
failure handling), not real training. build_embedding_cache is also always
mocked -- it is looked up as a live module attribute
(`transformer_worker.build_embedding_cache(...)`, not captured into
_STAGE_WORKER_FN), so `patch("src.model.transformer_worker.build_embedding_cache")`
works directly, unlike the trial-worker functions.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

from src.config import model as mc
from src.config.model import CORPUS_ENSEMBLE_HEADS
from src.hpo import checkpoint_pool
from src.hpo.hpo_search_space import stage_space
from src.hpo.hpo_stage_transformer import UH2Stage, UH3Stage
from src.schema import checkpoint_layout
from src.schema.hpo_report import skipped_stage_config
from src.schema.mlflow_naming import metric_key as _mkey
from src.schema.trial_request import TrialOutcome
from tests.conftest import checked
from tests.src.hpo.conftest import (
    build_inherited_stage_config,
    build_stage_block_args,
    build_train_runtime,
)
from tests.src.model.conftest import configure_mlflow_run_ctx

_STAGE_CLASSES = {"uh2": UH2Stage, "uh3": UH3Stage}


@pytest.fixture(autouse=True)
def _isolated_checkpoints_dir(tmp_path, monkeypatch):
    """Every test here runs against a tmp checkpoint tree. Without this, the uh1-pool
    promotion at the top of _run_ensemble_trials reads (and may prune or overwrite) the
    real checkpoints/ tree, loading every ~700 MB specialist file it finds there."""
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)


def _outcome(f1_l1: float = 0.5, f1_l2: float = 0.4) -> TrialOutcome:
    return TrialOutcome(metrics={_mkey("f1", "l1"): f1_l1, _mkey("f1", "l2"): f1_l2}, loss_curve=[])


def _ensemble_kwargs(stage: str, **overrides) -> dict:
    family = overrides.pop("family", "mbert")
    corpus = overrides.pop("corpus", "linux_bugs")
    fixed_params = overrides.pop("fixed_params", [])
    n_trials = overrides.pop("n_trials", 1)
    inherited_config = overrides.pop("inherited_config", skipped_stage_config())
    keep_specialists = overrides.pop("keep_specialists", False)
    kwargs = dict(
        family=family,
        corpus=corpus,
        device=torch.device("cpu"),
        experiment_id="exp",
        stop={"now": False},
        args=build_stage_block_args(
            stage=stage, family=family, corpus=corpus, fixed_params=fixed_params, n_trials=n_trials,
            specialists=CORPUS_ENSEMBLE_HEADS[corpus], keep_specialists=keep_specialists,
        ),
        runtime=build_train_runtime(),
        gpu_guard=None,
        base_config=inherited_config.base_config,
        range_overrides=inherited_config.range_overrides or None,
        inherited_config=inherited_config,
    )
    kwargs.update(overrides)
    return kwargs


def _run_ensemble_stage(stage: str, worker, cache_built=None, **overrides):
    with (
        patch("src.hpo.transformer_stage_base.mlflow") as mock_mlflow,
        patch("src.model.transformer_worker.build_embedding_cache", return_value=cache_built) as mock_cache,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="run-1") as mock_create,
        patch.dict("src.hpo.transformer_stage_base._STAGE_WORKER_FN", {stage: worker}),
        patch("src.tracking.mlflow_logging.log_transformer_trial") as mock_log,
        patch("src.tracking.mlflow_logging.log_trial_failure") as mock_fail,
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        _STAGE_CLASSES[stage](**_ensemble_kwargs(stage, **overrides)).run()
    return {
        "mlflow": mock_mlflow,
        "cache": mock_cache,
        "create": mock_create,
        "log": mock_log,
        "fail": mock_fail,
    }


# ── UH2Stage / UH3Stage.run() (via _run_ensemble_trials) ──────────────────


def test_uh2stage_runs_multi_lang_too():
    """multi_lang is a valid corpus -- no longer a no-op."""
    mock_run = MagicMock(return_value=_outcome())
    result = _run_ensemble_stage("uh2", mock_run, corpus="multi_lang")
    result["cache"].assert_called_once()


def test_uh2stage_logs_cache_build_vram_on_parent():
    """The embedding-cache build's device peak and batch size go on the stage parent when the
    launch built a cache, and nothing is logged for a skipped build (caches already on disk)."""
    from src.model.transformer_worker import EMBEDDING_CACHE_BATCH_SIZE
    from src.schema.mlflow_naming import (
        CACHE_BATCH_SIZE_METRIC,
        CACHE_PEAK_VRAM_METRIC,
        CACHE_PEAK_VRAM_RESERVED_METRIC,
    )

    cache_keys = {CACHE_PEAK_VRAM_METRIC, CACHE_PEAK_VRAM_RESERVED_METRIC, CACHE_BATCH_SIZE_METRIC}
    peak = {"peak_vram_mb": 3100.0, "peak_vram_reserved_mb": 3600.0}
    violations: list[str] = []

    def _logged(result) -> dict:
        logged: dict = {}
        for call in result["mlflow"].log_metrics.call_args_list:
            logged.update(call.args[0])
        return logged

    with checked(violations, "built"):
        with patch("src.hpo.hpo_stage_transformer._peak_vram_metrics", return_value=peak):
            result = _run_ensemble_stage(
                "uh2", MagicMock(return_value=_outcome()), cache_built=["train", "test"], corpus="multi_lang"
            )
        logged = _logged(result)
        expected = {
            CACHE_PEAK_VRAM_METRIC: peak["peak_vram_mb"],
            CACHE_PEAK_VRAM_RESERVED_METRIC: peak["peak_vram_reserved_mb"],
            CACHE_BATCH_SIZE_METRIC: float(EMBEDDING_CACHE_BATCH_SIZE),
        }
        got = {k: logged.get(k) for k in expected}
        if got != expected:
            violations.append(f"built: the parent must carry the cache build's peak and batch size, got {got}")

    with checked(violations, "skipped"):
        with patch("src.hpo.hpo_stage_transformer._peak_vram_metrics", return_value=peak):
            result = _run_ensemble_stage("uh2", MagicMock(return_value=_outcome()), cache_built=[], corpus="multi_lang")
        leaked = cache_keys & set(_logged(result))
        if leaked:
            violations.append(f"skipped: a launch that built no cache must log no cache metrics, got {leaked}")

    if violations:
        raise AssertionError(
            f"Validation def test_uh2stage_logs_cache_build_vram_on_parent failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


def test_uh2stage_cascade_mode_sampling():
    """uh2's cascade_mode sampling depends on whether the corpus actually has
    a hierarchy edge: a hierarchical corpus draws from the registry's own
    swept set, a flat one is always forced to 'independent'."""
    violations: list[str] = []

    with checked(violations, "hierarchical_corpus"):
        # Reads the expected set off stage_space instead of a hardcoded
        # literal, per the "no hardcoded expectations" convention (the
        # registry currently excludes "hard" from evaluation -- see
        # src/schema/hp_registry.py's EXCLUDED_FROM_EVALUATION).
        expected = set(stage_space("uh2", "subword")["cascade_mode"])
        mock_run = MagicMock(return_value=_outcome())
        _run_ensemble_stage("uh2", mock_run, corpus="linux_bugs", n_trials=10)
        cascades = {c.args[0].hp.cascade_mode for c in mock_run.call_args_list}
        if not cascades <= expected:
            violations.append(
                f"hierarchical_corpus: uh2 must only ever sample cascade_mode from its "
                f"registry-declared set {expected} for a hierarchical corpus, got {cascades}"
            )

    with checked(violations, "flat_corpus"):
        mock_run = MagicMock(return_value=_outcome())
        _run_ensemble_stage("uh2", mock_run, corpus="multi_lang", n_trials=3)
        cascades = {c.args[0].hp.cascade_mode for c in mock_run.call_args_list}
        if cascades != {"independent"}:
            violations.append(
                f"flat_corpus: a flat (non-hierarchical) corpus has no cascade to sample -- must "
                f"always be forced to 'independent', got {cascades}"
            )

    if violations:
        raise AssertionError(
            f"Validation def test_uh2stage_cascade_mode_sampling failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_uh3stage_inherits_cascade_mode_from_uh2():
    inherited = build_inherited_stage_config(
        {"combiner_arch": "mlp", "combiner_hidden_dim": 128, "cascade_mode": "hard"},
        prior_stage="uh2",
    )
    mock_run = MagicMock(return_value=_outcome())
    _run_ensemble_stage("uh3", mock_run, corpus="linux_bugs", inherited_config=inherited)
    hp = mock_run.call_args.args[0].hp
    assert hp.cascade_mode == "hard", "uh3 must inherit the winning cascade_mode from uh2's best config, not resample it"


def test_uh2stage_applies_fixed_params_override():
    """--fixed_params must override uh2's hp the same way for subword and
    byt5 -- _run_ensemble_trials has no family-kind branching."""
    violations: list[str] = []

    for family in ("mbert", "byt5"):
        with checked(violations, family):
            mock_run = MagicMock(return_value=_outcome())
            _run_ensemble_stage(
                "uh2", mock_run, family=family, corpus="multi_lang", fixed_params=["batch_size=32"]
            )
            hp = mock_run.call_args.args[0].hp
            if hp.batch_size != 32:
                violations.append(
                    f"{family}: --fixed_params batch_size=32 must override uh2's sampled batch_size, "
                    f"got {hp.batch_size!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def test_uh2stage_applies_fixed_params_override failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_uh3stage_applies_fixed_params_override():
    """Same override check for uh3 (SE2), whose batch_size is normally
    sampled from [32, 64, 128] rather than hardcoded -- fixed_params must
    still win, for subword and byt5 alike."""
    violations: list[str] = []

    for family in ("mbert", "byt5"):
        with checked(violations, family):
            inherited = build_inherited_stage_config(
                {"combiner_arch": "mlp", "combiner_hidden_dim": 128}, prior_stage="uh2"
            )
            mock_run = MagicMock(return_value=_outcome())
            _run_ensemble_stage(
                "uh3", mock_run, family=family, corpus="multi_lang",
                fixed_params=["batch_size=32"], inherited_config=inherited,
            )
            hp = mock_run.call_args.args[0].hp
            if hp.batch_size != 32:
                violations.append(
                    f"{family}: --fixed_params batch_size=32 must override uh3's sampled batch_size, "
                    f"got {hp.batch_size!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def test_uh3stage_applies_fixed_params_override failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_uh2_never_checkpoints_uh3_always_does():
    """uh2 is a structural search feeding uh3, not a terminal state uh4
    reads -- only uh3 (the final combiner-optimization stage) should
    checkpoint."""
    violations: list[str] = []

    with checked(violations, "uh2_no_checkpoint"):
        mock_run_uh2 = MagicMock(return_value=_outcome())
        _run_ensemble_stage("uh2", mock_run_uh2, corpus="linux_bugs")
        checkpoint_dir = mock_run_uh2.call_args.args[0].context.checkpoint_dir
        if checkpoint_dir is not None:
            violations.append(
                f"uh2_no_checkpoint: uh2 is a structural search feeding uh3, not a terminal stage -- "
                f"it must not checkpoint, got checkpoint_dir={checkpoint_dir!r}"
            )

    with checked(violations, "uh3_checkpoints"):
        inherited = build_inherited_stage_config({}, prior_stage="uh2")
        mock_run_uh3 = MagicMock(return_value=_outcome())
        _run_ensemble_stage("uh3", mock_run_uh3, corpus="linux_bugs", inherited_config=inherited)
        checkpoint_dir = mock_run_uh3.call_args.args[0].context.checkpoint_dir
        if checkpoint_dir is None:
            violations.append(
                "uh3_checkpoints: uh3 is the final combiner-optimization stage -- it must checkpoint, "
                "got checkpoint_dir=None"
            )

    if violations:
        raise AssertionError(
            f"Validation def test_uh2_never_checkpoints_uh3_always_does failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_uh2_uh3_missing_cache_returns_without_creating_a_run():
    with (
        patch(
            "src.model.transformer_worker.build_embedding_cache",
            side_effect=FileNotFoundError("nope"),
        ),
        patch("src.tracking.mlflow_logging.create_corpus_run") as mock_create,
    ):
        UH2Stage(**_ensemble_kwargs("uh2", corpus="linux_bugs")).run()
    mock_create.assert_not_called()


def test_uh2stage_runs_exactly_n_trials():
    mock_run = MagicMock(return_value=_outcome())
    _run_ensemble_stage("uh2", mock_run, corpus="linux_bugs", n_trials=3)
    assert mock_run.call_count == 3, "n_trials=3 must run exactly 3 ensemble trials, not stop early or repeat"


def test_uh3stage_uses_ensemble_model_family_tag():
    inherited = build_inherited_stage_config({"combiner_arch": "mlp", "combiner_hidden_dim": 128}, prior_stage="uh2")
    mock_run = MagicMock(return_value=_outcome())
    result = _run_ensemble_stage("uh3", mock_run, family="mbert", corpus="linux_bugs", inherited_config=inherited)
    assert result["create"].call_args.kwargs["model_family"] == "mbert-ensemble", (
        "the corpus run must be tagged with the '-ensemble' model_family suffix, not the bare family name"
    )


def test_uh2_uh3_stops_early():
    mock_run = MagicMock()
    _run_ensemble_stage("uh2", mock_run, corpus="linux_bugs", n_trials=3, stop={"now": True})
    mock_run.assert_not_called()


def test_uh2_uh3_trial_failure_logged_and_continues():
    mock_run = MagicMock(side_effect=RuntimeError("boom"))
    result = _run_ensemble_stage("uh2", mock_run, corpus="linux_bugs", n_trials=2)
    assert result["fail"].call_count == 2, "both of the 2 failed trials must be logged as failures, not just the first"


def test_uh3_checkpoint_dir_is_where_uh4_reads_the_combiner(tmp_path, monkeypatch):
    """uh3's combiner directory must be exactly the one uh4 (and the replicates) look in."""
    violations: list[str] = []
    from src.schema import checkpoint_layout as cl  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    inherited = build_inherited_stage_config({}, prior_stage="uh2")
    mock_run = MagicMock(return_value=_outcome())
    _run_ensemble_stage("uh3", mock_run, corpus="linux_bugs", inherited_config=inherited)
    written_dir = mock_run.call_args.args[0].context.checkpoint_dir
    with checked(violations, "uh3_write_combiner_where_uh4_reads"):
        if not (written_dir == cl.ensemble_dir(tmp_path, "linux_bugs", "mbert")):
            violations.append(f"uh3_write_combiner_where_uh4_reads: uh3 must write the combiner where uh4 reads it, got {written_dir}")
    with checked(violations, "uh3_combiner_file_checkpoint_uh4_loads"):
        if not (written_dir / "best_mean.pt" == cl.combiner_checkpoint(tmp_path, "linux_bugs", "mbert")):
            violations.append("uh3_combiner_file_checkpoint_uh4_loads: uh3's combiner file must be the checkpoint uh4 loads")

    if violations:
        raise AssertionError(
            f"Validation def uh3_checkpoint_dir_is_where_uh4_reads_the_combiner failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── --keep-specialists: the combiner uses the pinned uh1 files as they are ──


def _pin_specialists(root, corpus: str, family: str) -> dict:
    """Write one canonical specialist file + verified manifest per head under `root`,
    the state a recipe-promotion step leaves behind. Returns {head: (path, bytes, run_id)}."""
    from src.schema import checkpoint_layout as cl  # pylint: disable=import-outside-toplevel

    head_families = mc.resolve_head_families(corpus, family)
    pinned = {}
    for h in CORPUS_ENSEMBLE_HEADS[corpus]:
        path = cl.specialist_checkpoint(root, corpus, head_families[h], h)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"weights-{h}".encode()
        path.write_bytes(payload)
        checkpoint_layout.write_checkpoint_manifest(path, f"src-{h}", "uh1")
        pinned[h] = (path, payload, f"src-{h}")
    return pinned


@pytest.mark.parametrize("stage", ["uh2", "uh3"])
def test_keep_specialists_skips_promotion_and_leaves_files_untouched(stage, tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    pinned = _pin_specialists(tmp_path, "linux_bugs", "mbert")
    inherited = build_inherited_stage_config({}, prior_stage="uh2") if stage == "uh3" else skipped_stage_config()
    with patch.object(checkpoint_pool, "promote_checkpoint_pool") as mock_promote:
        result = _run_ensemble_stage(
            stage, MagicMock(return_value=_outcome()), corpus="linux_bugs",
            inherited_config=inherited, keep_specialists=True,
        )
    # uh3 still promotes its OWN combiner pool afterwards; no call may touch a specialist pool.
    specialist_calls = [c for c in mock_promote.call_args_list if c.args[4].startswith("specialist_")]
    with checked(violations, "keep_specialists_not_re_promote_any_uh1"):
        if not (specialist_calls == []):
            violations.append("keep_specialists_not_re_promote_any_uh1: --keep-specialists must not re-promote any uh1 specialist pool")
    for h, (path, payload, _) in pinned.items():
        with checked(violations, f"specialist_file_for_head[{(h, (path, payload, _))!r}]"):
            if not (path.read_bytes() == payload):
                violations.append(f"specialist_file_for_head[{(h, (path, payload, _))!r}]: specialist file for head {h!r} was modified")
        with checked(violations, f"kept_specialist_manifest_still_verify[{(h, (path, payload, _))!r}]"):
            if not (checkpoint_layout.read_checkpoint_manifest(path) is not None):
                violations.append(f"kept_specialist_manifest_still_verify[{(h, (path, payload, _))!r}]: a kept specialist's manifest must still verify: {path}")
    result["cache"].assert_called_once()
    logged = {k: v for c in result["mlflow"].log_params.call_args_list for k, v in c.args[0].items()}
    for h, (_, _, run_id) in pinned.items():
        with checked(violations, f"parent_run_record_which_source_trial[{(h, (_, _, run_id))!r}]"):
            if not (logged.get(f"specialist_{h}__source_run_id") == run_id):
                violations.append(f"parent_run_record_which_source_trial[{(h, (_, _, run_id))!r}]: the parent run must record which source trial head {h!r} uses")

    if violations:
        raise AssertionError(
            f"Validation def keep_specialists_skips_promotion_and_leaves_files_untouched failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_keep_specialists_missing_head_raises_naming_it(tmp_path, monkeypatch):
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    pinned = _pin_specialists(tmp_path, "linux_bugs", "mbert")
    missing = CORPUS_ENSEMBLE_HEADS["linux_bugs"][-1]
    pinned[missing][0].unlink()
    violations: list[str] = []
    with (
        patch.object(checkpoint_pool, "promote_checkpoint_pool") as mock_promote,
        patch("src.tracking.mlflow_logging.create_corpus_run") as mock_create,
    ):
        with checked(violations, "raises_naming_missing_head"):
            try:
                UH2Stage(**_ensemble_kwargs("uh2", corpus="linux_bugs", keep_specialists=True)).run()
            except FileNotFoundError as raised:
                if f"specialist_{missing}" not in str(raised):
                    violations.append(
                        f"raises_naming_missing_head: the FileNotFoundError must name "
                        f"specialist_{missing}, got {raised!r}"
                    )
            else:
                violations.append(
                    "raises_naming_missing_head: must raise FileNotFoundError, returned normally"
                )
    with checked(violations, "no_promotion"):
        mock_promote.assert_not_called()
    with checked(violations, "no_parent_run"):
        mock_create.assert_not_called()

    if violations:
        raise AssertionError(
            f"Validation def UH2Stage.run (keep_specialists) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_keep_specialists_unverified_manifest_raises(tmp_path, monkeypatch):
    """A file whose manifest no longer verifies (replaced after promotion) is not a pinned specialist."""
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    pinned = _pin_specialists(tmp_path, "linux_bugs", "mbert")
    head = CORPUS_ENSEMBLE_HEADS["linux_bugs"][0]
    pinned[head][0].write_bytes(b"replaced")
    with (
        patch.object(checkpoint_pool, "promote_checkpoint_pool"),
        pytest.raises(FileNotFoundError, match=f"specialist_{head}"),
    ):
        UH2Stage(**_ensemble_kwargs("uh2", corpus="linux_bugs", keep_specialists=True)).run()


def test_without_keep_specialists_each_head_pool_is_promoted(tmp_path, monkeypatch):
    violations: list[str] = []
    monkeypatch.setattr("src.hpo.hpo_stage_transformer.paths.CHECKPOINTS_DIR", tmp_path)
    with patch.object(checkpoint_pool, "promote_checkpoint_pool") as mock_promote:
        result = _run_ensemble_stage("uh2", MagicMock(return_value=_outcome()), corpus="linux_bugs")
    prefixes = [c.args[4] for c in mock_promote.call_args_list]
    with checked(violations, "without_keep_specialists_each_head_pool"):
        if not (prefixes == [f"specialist_{h}" for h in CORPUS_ENSEMBLE_HEADS["linux_bugs"]]):
            violations.append(f"without_keep_specialists_each_head_pool: without --keep-specialists each head's pool must be promoted, got {prefixes!r}")
    logged = {k for c in result["mlflow"].log_params.call_args_list for k in c.args[0]}
    with checked(violations, "without_keep_specialists_no_source_run"):
        if not (not any(k.endswith("__source_run_id") for k in logged)):
            violations.append("without_keep_specialists_no_source_run: without --keep-specialists no source-run params may be logged")

    if violations:
        raise AssertionError(
            f"Validation def without_keep_specialists_each_head_pool_is_promoted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
