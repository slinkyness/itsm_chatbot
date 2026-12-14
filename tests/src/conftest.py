"""Shared fixtures for `tests/src/evaluation/test_hpo_report*.py` and
`tests/src/hpo/test_hpo_config_selection.py`: building the real three-frame `TrialFrames`
shape (`runs`/`metrics`/`params`, long `metric`/`param` columns) that
`src.evaluation.hpo_report.Reporter` reads. Lives at `tests/src/` (not nested under
`evaluation/`) so both subtrees inherit it via pytest's normal conftest lookup.

Nothing in a test body should build a `runs`/`metrics`/`params` frame column-by-column,
`make_trials` is the one place that shape lives.

Search spaces/rename map are read from the production registries
(`src.hpo.hpo_search_space.stage_space`/`stage_corpus_force`, `src.schema.mlflow.
_TRIAL_PARAM_RENAME`) rather than hand-written here, so a registry drift shows up as a
fixture change instead of silently going untested.
"""

from __future__ import annotations

import itertools

import numpy as np
import polars as pl
import pytest

from src.config.model import SUBWORD_KIND
from src.hpo.hpo_search_space import stage_corpus_force, stage_space
from src.schema.hpo_report import TrialFrames
from src.schema.mlflow_naming import (
    _TRIAL_PARAM_RENAME,
    PHASES,
    STAGES_INDEPENDENT,
    STAGES_SHARED,
)

# The transformer stages that sample (sh1-3, uh1-3); the last phase scores test and samples nothing.
TRANSFORMER_SEARCH_STAGES: tuple[str, ...] = tuple(
    s for s in STAGES_SHARED + STAGES_INDEPENDENT if not s.endswith(PHASES[-1])
)


@pytest.fixture(scope="session")
def SPACES() -> dict:
    """The real declared search space for every (stage, kind) these tests touch, keyed
    exactly as `_space_for` expects (`(stage, "subword")`). Built from `stage_space`, never
    hand-written, so a registry change (a new sh1 axis, a widened sh2 lr range) shows up
    here automatically instead of the fixture silently testing a stale space."""
    return {(s, SUBWORD_KIND): stage_space(s, SUBWORD_KIND) for s in TRANSFORMER_SEARCH_STAGES if stage_space(s, SUBWORD_KIND)}


@pytest.fixture(scope="session")
def FORCE() -> dict:
    return {(s, SUBWORD_KIND): stage_corpus_force(s, SUBWORD_KIND) for s in TRANSFORMER_SEARCH_STAGES if stage_corpus_force(s, SUBWORD_KIND)}


@pytest.fixture(scope="session")
def RENAME() -> dict:
    return dict(_TRIAL_PARAM_RENAME)


def _sh1_grid(space: dict) -> tuple[list[str], list[tuple]]:
    """The discrete grid for a (list-valued) stage space, sorted axis order.

    `layer_aggregation`/`n_layers` get the same trim `Reporter`'s `layer_spec` fold
    (`src/evaluation/hpo_report_prepare.py::_fold_layer_spec`) makes meaningful: when
    `layer_aggregation == "last"`, every `n_layers` value folds to the same "last" point_id,
    so sweeping all of them would just triple-replicate that one folded point relative to
    every other. Real trials never sample `n_layers` at all when `layer_aggregation ==
    "last"`: `src.schema.hp_registry.HP_REGISTRY["n_layers"]` falls back to 1 there instead
    of drawing from its declared `[2, 3, 4]` list, so the trimmed grid uses that fallback
    value, not the declared list's first entry, matching what a real trial frame actually
    contains (and reproducing the genuine layer_aggregation/n_layers aliasing
    `combine_layer_spec=False` tests exercise).
    """
    # NOTE: 1 is src.schema.hp_registry.HP_REGISTRY["n_layers"].fallback["subword"], not
    # derivable from stage_space() (which only returns the SAMPLED list) - hardcoded here
    # with this comment as the one accepted exception to "no hardcoded expectations".
    _N_LAYERS_LAST_FALLBACK = 1
    axes = sorted(k for k, v in space.items() if isinstance(v, list))
    grids = [list(space[a]) for a in axes]
    if "layer_aggregation" in axes and "n_layers" in axes:
        agg_i, nl_i = axes.index("layer_aggregation"), axes.index("n_layers")
        combos = []
        for combo in itertools.product(*grids):
            if combo[agg_i] == "last":
                if combo[nl_i] != grids[nl_i][0]:
                    continue
                combo = tuple(
                    (_N_LAYERS_LAST_FALLBACK if i == nl_i else v) for i, v in enumerate(combo)
                )
            combos.append(combo)
        return axes, combos
    return axes, list(itertools.product(*grids))


@pytest.fixture
def make_trials(SPACES, RENAME):
    """Factory: `make_trials(effects={axis: {level: delta}}, sigma=.02, reps=10, seed=0,
    interaction=0.0, points=None, continuous=None, stage="sh1", family="mbert",
    model_name="mbert", corpus="multi_lang", target="f1__global__all__m") -> TrialFrames`.

    Emits the real three-frame loader shape (`runs`/`metrics`/`params`, long
    `metric`/`param` columns, not `key`) so every test exercises `hpo_report_build._prepare`'s
    actual parsing path instead of a frame already cleaned up for it.

    `continuous={"learning_rate": (1e-5, 5e-4)}`-style overrides add a log-uniform draw per
    row for a continuous axis (sh2-shaped cells); `points` overrides the discrete grid with
    an explicit list of (axis-value...) tuples in `SPACES`'s sorted-discrete-axis order (see
    the fixture's own `axes` return, or call it via `make_trials.axes(stage)`).

    `interaction=(axis_a, level_a, axis_b, level_b, delta)` adds `delta` to the mean of
    every row where `axis_a==level_a AND axis_b==level_b`, on top of any `effects`, e.g.
    `("pooling", "mean", "input", "truncated", 0.08)`.

    `response(levels, cont) -> float` adds a row-level term from the row's discrete levels
    ({axis: level}) and its `continuous` draws ({name: value}), for a discrete axis whose effect
    depends on a continuous covariate.
    """

    def _make(
        effects: dict | None = None,
        sigma: float = 0.02,
        reps: int = 10,
        seed: int = 0,
        interaction: tuple[str, str, str, str, float] | None = None,
        points: list | None = None,
        continuous: dict[str, tuple[float, float]] | None = None,
        stage: str = "sh1",
        family: str = "mbert",
        model_name: str | None = None,
        corpus: str = "multi_lang",
        target: str = "f1__global__all__m",
        base: float = 0.30,
        response=None,
    ) -> TrialFrames:
        model_name = model_name or family
        space = SPACES[(stage, SUBWORD_KIND)]
        effects = effects or {}
        rng = np.random.default_rng(seed)
        axes, grid = _sh1_grid(space)
        grid = points or grid

        run_rows, metric_rows, param_rows = [], [], []
        for combo in grid:
            level_by_axis = dict(zip(axes, combo))
            mu = base
            for axis, level in level_by_axis.items():
                mu += effects.get(axis, {}).get(level, 0.0)
            if interaction is not None:
                a0, l0, a1, l1, delta = interaction
                if level_by_axis.get(a0) == l0 and level_by_axis.get(a1) == l1:
                    mu += delta
            for r in range(reps):
                run_id = "-".join(str(v) for v in combo) + f"-{r}"
                cont_vals = {}
                for cname, (lo, hi) in (continuous or {}).items():
                    cont_vals[cname] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                y = mu + (response(level_by_axis, cont_vals) if response else 0.0)
                y += rng.normal(0, sigma)
                run_rows.append(
                    {
                        "run_id": run_id,
                        "parent_run_id": "p0",
                        "status": "FINISHED",
                        "start_time": 1_700_000_000_000 + r,
                        "source_name": "/repo/model/transformer_hpo.py",
                        "corpus": corpus,
                        "model_family": family,
                        "model_name": model_name,
                        "stage": stage,
                    }
                )
                metric_rows.append({"run_id": run_id, "metric": target, "value": float(y)})
                for axis, level in level_by_axis.items():
                    param_rows.append(
                        {"run_id": run_id, "param": RENAME.get(axis, axis), "value": str(level)}
                    )
                for cname, cval in cont_vals.items():
                    param_rows.append(
                        {"run_id": run_id, "param": RENAME.get(cname, cname), "value": str(cval)}
                    )

        run_schema = {
            "run_id": pl.Utf8, "parent_run_id": pl.Utf8, "status": pl.Utf8,
            "start_time": pl.Int64, "source_name": pl.Utf8, "corpus": pl.Utf8,
            "model_family": pl.Utf8, "model_name": pl.Utf8, "stage": pl.Utf8,
        }
        metric_schema = {"run_id": pl.Utf8, "metric": pl.Utf8, "value": pl.Float64}
        param_schema = {"run_id": pl.Utf8, "param": pl.Utf8, "value": pl.Utf8}
        runs = pl.DataFrame(run_rows, schema=run_schema) if run_rows else pl.DataFrame(schema=run_schema)
        metrics = (
            pl.DataFrame(metric_rows, schema=metric_schema) if metric_rows else pl.DataFrame(schema=metric_schema)
        )
        params = pl.DataFrame(param_rows, schema=param_schema) if param_rows else pl.DataFrame(schema=param_schema)
        return TrialFrames(runs=runs, metrics=metrics, params=params)

    # `points=` must be given in this axis order - exposed so a test can build an explicit
    # sparse/single-point grid without guessing the (sorted, aliasing-trimmed) axis order.
    _make.axes = lambda stage="sh1": _sh1_grid(SPACES[(stage, SUBWORD_KIND)])[0]
    return _make
