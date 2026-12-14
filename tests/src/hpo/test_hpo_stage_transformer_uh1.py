"""
Tests for src/hpo/hpo_stage_transformer.py's UH1Stage: Option A Stage 0,
training one frozen single-task specialist per ensemble head
(CORPUS_ENSEMBLE_HEADS[corpus]).

Rewritten from the pre-restructure version of this file, which imported a
`_run_stage(stage="uh1", ...)` function from src/hpo/transformer_hpo.py.
That function no longer exists anywhere in the repo (confirmed via grep) --
its per-head specialist-training loop moved into UH1Stage(TransformerHPOStage)
here. See test_hpo_stage_transformer_sh.py's module docstring for the shared
architectural notes (the `_STAGE_WORKER_FN` module-import-time capture gotcha,
`TrialRequest`/`TrialOutcome` replacing the old flat hp-dict/tuple signature,
and prior-stage config resolution moving upstream of the Stage classes).

uh1-specific difference from sh1/sh2/sh3: its per-head config inheritance is
resolved PER HEAD, upstream, by transformer_hpo.py's own
`_resolve_uh1_per_head_config` -- not the single `inherited_config` every
sh*/uh2/uh3 stage gets. UH1Stage reads that dict off
`self.launch.per_head_inherited` directly (one `InheritedStageConfig` per
head), so tests build that dict instead of a single `inherited_config`.

run_specialist_trial (the real training call) is always mocked via
`patch.dict("src.hpo.transformer_stage_base._STAGE_WORKER_FN", {"uh1": ...})`
-- these tests exercise UH1Stage's own per-head control flow (freeze-layer
grid selection, fixed-params overrides, failure handling), not real training.
"""

from unittest.mock import MagicMock, patch

import torch

from src.config.model import CORPUS_ENSEMBLE_HEADS, FAMILY_KIND
from src.hpo.hpo_search_space import stage_space
from src.hpo.hpo_stage_transformer import UH1Stage
from src.schema.hp_registry import PRIOR_STAGE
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


def _outcome(head: str, f1: float = 0.5) -> TrialOutcome:
    return TrialOutcome(metrics={_mkey("f1", head): f1}, loss_curve=[])


def _uh1_kwargs(**overrides) -> dict:
    corpus = overrides.pop("corpus", "linux_bugs")
    family = overrides.pop("family", "mbert")
    heads = overrides.pop("heads", CORPUS_ENSEMBLE_HEADS[corpus])
    fixed_params = overrides.pop("fixed_params", [])
    n_trials = overrides.pop("n_trials", 1)
    per_head_inherited = overrides.pop(
        "per_head_inherited",
        {h: build_inherited_stage_config({}, prior_stage=PRIOR_STAGE["uh1"]) for h in heads},
    )
    kwargs = dict(
        family=family,
        corpus=corpus,
        device=torch.device("cpu"),
        experiment_id="exp",
        stop={"now": False},
        args=build_stage_block_args(
            stage="uh1", family=family, corpus=corpus, specialists=tuple(heads),
            fixed_params=fixed_params, n_trials=n_trials,
        ),
        runtime=build_train_runtime(),
        gpu_guard=None,
        base_config={},
        range_overrides=None,
        inherited_config=skipped_stage_config(settled=True),
        per_head_inherited=per_head_inherited,
    )
    kwargs.update(overrides)
    return kwargs


def _run_uh1(worker, **overrides):
    with (
        patch("src.hpo.transformer_stage_base.mlflow") as mock_mlflow,
        patch("src.tracking.mlflow_logging.create_corpus_run", return_value="run-1") as mock_create,
        patch.dict("src.hpo.transformer_stage_base._STAGE_WORKER_FN", {"uh1": worker}),
        patch("src.tracking.mlflow_logging.log_transformer_trial") as mock_log,
        patch("src.tracking.mlflow_logging.log_trial_failure") as mock_fail,
    ):
        configure_mlflow_run_ctx(mock_mlflow)
        UH1Stage(**_uh1_kwargs(**overrides)).run()
    return {"mlflow": mock_mlflow, "create": mock_create, "log": mock_log, "fail": mock_fail}


# ── UH1Stage.run() - per-head specialist training ─────────────────────────


def test_uh1stage_trains_one_specialist_per_head():
    """UH1Stage.run() must train exactly one specialist per head declared for
    the corpus in CORPUS_ENSEMBLE_HEADS -- checked across a flat corpus
    (multi_lang, 3 heads, no longer a no-op unlike before the UH
    generalization) and a hierarchical one (linux_bugs, 4 heads, also
    checking the n_trials-per-specialist call count)."""
    violations: list[str] = []

    with checked(violations, "multi_lang"):
        mock_run = MagicMock(side_effect=lambda request, pool: _outcome(request.context.target_head))
        result = _run_uh1(mock_run, corpus="multi_lang")
        if result["create"].call_args.args[2] != "multi_lang":
            violations.append(
                f"multi_lang: the parent run must be created for the requested corpus, got "
                f"{result['create'].call_args.args[2]!r}"
            )
        if result["create"].call_args.kwargs["stage"] != "uh1":
            violations.append(
                f"multi_lang: the parent run must be tagged stage='uh1', got "
                f"{result['create'].call_args.kwargs['stage']!r}"
            )
        target_heads = {c.args[0].context.target_head for c in mock_run.call_args_list}
        if target_heads != {"type", "priority", "queue"}:
            violations.append(
                f"multi_lang: uh1 must train one specialist per multi_lang head (type/priority/queue), "
                f"not skip it as a no-op, got {target_heads}"
            )

    with checked(violations, "linux_bugs"):
        mock_run = MagicMock(side_effect=lambda request, pool: _outcome(request.context.target_head))
        _run_uh1(mock_run, corpus="linux_bugs", n_trials=2)
        if mock_run.call_count != 8:
            violations.append(
                f"linux_bugs: 2 trials x 4 linux_bugs specialists (l1, l2, priority, flattened) must "
                f"each get their own run_specialist_trial call, got {mock_run.call_count}"
            )
        target_heads = {c.args[0].context.target_head for c in mock_run.call_args_list}
        if target_heads != {"l1", "l2", "priority", "flattened"}:
            violations.append(
                f"linux_bugs: uh1 must train exactly the l1/l2/priority/flattened specialists, got "
                f"{target_heads}"
            )

    if violations:
        raise AssertionError(
            f"Validation def test_uh1stage_trains_one_specialist_per_head failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_uh1stage_one_parent_run_shared_across_every_head():
    """Every head's trials nest under the SAME parent run -- UH1Stage must not
    create a separate corpus run per head."""
    mock_run = MagicMock(side_effect=lambda request, pool: _outcome(request.context.target_head))
    result = _run_uh1(mock_run, corpus="linux_bugs", n_trials=2)
    assert result["create"].call_count == 1, (
        "UH1Stage must create exactly one parent run for the whole launch, shared by every head's trials"
    )


def test_uh1stage_cuda_unknown_error_aborts_without_next_head():
    """A CUDA "unknown error" means the context is already corrupted (WSL
    host-RAM starvation of the GPU-PV ioctl path) -- retrying in place risks
    an uncatchable C++-level abort during the next del model cleanup, so this
    must abort the whole stage on the first occurrence instead of moving on to
    the next specialist."""
    mock_run = MagicMock(side_effect=RuntimeError("CUDA error: unknown error"))
    _run_uh1(mock_run, corpus="linux_bugs", n_trials=2, device=torch.device("cuda"))
    mock_run.assert_called_once()  # aborted after the first fatal error, no retry and no next head/trial


def test_uh1stage_seeds_hp_from_per_head_base_config_unchanged():
    """cascade_mode='independent' is forced inside run_specialist_trial itself
    (src.model.transformer_worker.py), not by UH1Stage -- uh1 does not open
    cascade_mode as its own sweep axis (see src/schema/hp_registry.py: its
    `space` only lists (uh2, subword)/(uh2, byt5)), so whatever
    resolve_stage_config resolved for a head's base_config must reach the
    trial unchanged."""
    heads = CORPUS_ENSEMBLE_HEADS["linux_bugs"]
    per_head = {
        h: build_inherited_stage_config({"cascade_mode": "soft"}, prior_stage="sh2") for h in heads
    }
    mock_run = MagicMock(side_effect=lambda request, pool: _outcome(request.context.target_head))
    _run_uh1(mock_run, corpus="linux_bugs", n_trials=1, per_head_inherited=per_head)
    for call in mock_run.call_args_list:
        assert call.args[0].hp.cascade_mode == "soft", (
            "UH1Stage must pass resolve_stage_config's cascade_mode through unchanged"
            " -- forcing it to 'independent' is run_specialist_trial's job, not this stage's"
        )


def test_uh1stage_stops_early():
    mock_run = MagicMock()
    _run_uh1(mock_run, corpus="linux_bugs", n_trials=2, stop={"now": True})
    mock_run.assert_not_called()


def test_uh1stage_freeze_layers_grid_is_family_aware():
    """uh1's freeze_layers grid must cover byt5-base's full encoder depth as
    well as subword's -- previously a single hand-copied [0, 3, 6, 9, 12]
    constant silently capped byt5 uh1 trials short of byt5-base's full depth.
    Reads the expected grid off the registry itself (stage_space) rather than
    a hardcoded literal set, per the "no hardcoded expectations" convention --
    this is exactly the kind of test that would otherwise go stale silently if
    the registry's grid ever changed."""
    violations: list[str] = []

    for family in ("mbert", "byt5"):
        with checked(violations, family):
            kind = FAMILY_KIND[family]
            expected = set(stage_space("uh1", kind)["unfrozen_layers"])
            # enough draws (n_trials x 4 linux_bugs heads) that every grid value is
            # seen with overwhelming probability.
            n_trials = max(4 * len(expected), 8)
            mock_run = MagicMock(side_effect=lambda request, pool: _outcome(request.context.target_head))
            _run_uh1(mock_run, corpus="linux_bugs", family=family, n_trials=n_trials)
            seen = {c.args[0].hp.unfrozen_layers for c in mock_run.call_args_list}
            if seen != expected:
                violations.append(
                    f"{family}: uh1 freeze_layers grid must cover exactly {expected} (registry-declared) "
                    f"-- a family-unaware grid would silently cap byt5 short of its full encoder depth, "
                    f"got {seen}"
                )

    if violations:
        raise AssertionError(
            f"Validation def test_uh1stage_freeze_layers_grid_is_family_aware failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_uh1stage_trial_failure_logged_per_specialist():
    mock_run = MagicMock(side_effect=RuntimeError("boom"))
    result = _run_uh1(mock_run, corpus="linux_bugs", n_trials=1)
    assert result["fail"].call_count == 4, (
        "each of the four linux_bugs specialists' single failed trial must be logged as a failure,"
        " not silently swallowed for the others"
    )


def test_uh1stage_applies_fixed_params_override():
    """--fixed_params must force a value the same way for subword and byt5 --
    UH1Stage has no family-kind branching, so batch_size=32 should land in the
    hp handed to run_specialist_trial regardless of family."""
    violations: list[str] = []
    heads = CORPUS_ENSEMBLE_HEADS["multi_lang"]

    for family in ("mbert", "byt5"):
        with checked(violations, family):
            per_head = {
                h: build_inherited_stage_config({"batch_size": 16}, prior_stage="sh2") for h in heads
            }
            mock_run = MagicMock(side_effect=lambda request, pool: _outcome(request.context.target_head))
            _run_uh1(
                mock_run,
                corpus="multi_lang",
                family=family,
                n_trials=1,
                fixed_params=["batch_size=32"],
                per_head_inherited=per_head,
            )
            if not mock_run.call_args_list:
                violations.append(f"{family}: sanity failed -- specialists must actually have run before checking their hp overrides")
            for call in mock_run.call_args_list:
                if call.args[0].hp.batch_size != 32:
                    violations.append(
                        f"{family}: --fixed_params batch_size=32 must override resolve_stage_config's "
                        f"batch_size, got {call.args[0].hp.batch_size!r}"
                    )

    if violations:
        raise AssertionError(
            f"Validation def test_uh1stage_applies_fixed_params_override failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
