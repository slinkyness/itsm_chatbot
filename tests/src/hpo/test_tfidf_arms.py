"""Tests for src/hpo/tfidf_arms.py, the two TF-IDF arms.

Shared arm: the tf3 search-space hull, CV-only selection, the shared refit, the low-memory stop
and the tags that keep the arm apart from tf3/tf4 (arch tfidf_shared, a variant tag, its own
experiment). Character n-gram arm: the carried tf4 configuration (solver, regularisation key,
only the vectorizer analyzer, n-gram range and regularisation value changed), the search space
and its pre-registered rules, CV-only selection, one fold-scored candidate, its tags and the
`tfidf_hpo char` CLI."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.hpo import tfidf_arms as arm
from src.hpo import tfidf_hpo
from src.hpo.tfidf_stage_base import SCORERS, FoldVectorizer, HeadData
from src.model import tfidf_model
from src.schema import mlflow_naming as ms
from src.schema.training import LogRegLBFGSConfig, LogRegSAGAConfig, SVMConfig
from src.tracking import mlflow_logging
from src.tracking.db_migrate import _NON_HPO_EXPERIMENTS
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from tests.conftest import checked

_WORDS = "printer network vpn login password laptop email outlook crash slow disk ticket".split()
_CHAR_WORDS = "printer netwrk vpn login passwrd laptop e-mail outlook crash slow disk ERR-0x1F".split()


def _texts(n: int = 60, seed: int = 0, words: list[str] = _WORDS) -> list[str]:
    rng = np.random.default_rng(seed)
    return [
        " ".join(rng.choice(words, size=int(rng.integers(3, 12))).tolist())
        + ("" if i % 7 else " CafÃ© naÃ¯ve")
        for i in range(n)
    ]


def _pipelines() -> dict:
    return {
        "svm": tfidf_model.SVMModel(SVMConfig()).build(),
        "logreg_saga": tfidf_model.LogRegModelSAGA(LogRegSAGAConfig()).build(),
        "logreg_lbfgs": tfidf_model.LogRegModelLBFGS(LogRegLBFGSConfig()).build(),
    }


# ---------------------------------------------------------------------------
# shared arm
# ---------------------------------------------------------------------------

def test_space_from_trials_is_the_tf3_hull():
    """Vectorizer bounds from every solver's tf3 trials; C from the logistic-regression ones."""
    violations: list[str] = []
    rows = [
        ("svm", "tfidf__ngram_range", "(1, 1)"), ("logreg_saga", "tfidf__ngram_range", "(1, 2)"),
        ("svm", "tfidf__max_features", "2000"), ("logreg_lbfgs", "tfidf__max_features", "300000.0"),
        ("svm", "tfidf__min_df", "2"), ("cnb", "tfidf__min_df", "17"),
        ("svm", "tfidf__max_df", "0.31"), ("logreg_lbfgs", "tfidf__max_df", "0.97"),
        ("svm", "tfidf__sublinear_tf", "True"), ("cnb", "tfidf__sublinear_tf", "False"),
        ("svm", "clf__C", "500.0"), ("logreg_lbfgs", "clf__C", "0.01"), ("logreg_saga", "clf__C", "20.0"),
    ]
    space = arm.space_from_trials(pl.DataFrame(rows, schema=["model_name", "key", "value"], orient="row"))
    expected = arm.SearchSpace(
        ngram_range=((1, 1), (1, 2)), sublinear_tf=(False, True), max_features=(2000, 300000),
        min_df=(2, 17), max_df=(0.31, 0.97), C=(0.01, 20.0),
    )
    with checked(violations, "hull"):
        if space != expected:
            violations.append(f"hull: expected {expected}, got {space}")
    with checked(violations, "draws_inside_bounds"):
        from sklearn.model_selection import ParameterSampler

        dists = {**space.vectorizer_distributions(), **space.c_distribution()}
        for cand in ParameterSampler(dists, n_iter=200, random_state=0):
            if not (2000 <= cand["tfidf__max_features"] <= 300000 and 2 <= cand["tfidf__min_df"] <= 17
                    and 0.31 <= cand["tfidf__max_df"] <= 0.97 and 0.01 <= cand["clf__C"] <= 20.0
                    and cand["tfidf__ngram_range"] in ((1, 1), (1, 2))):
                violations.append(f"draws_inside_bounds: {cand}")
                break
    if violations:
        raise AssertionError(
            f"Validation def space_from_trials failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )



def test_shared_arm_identity():
    """arch tfidf_shared (not stage-derived), a variant tag, its own experiment outside
    EXPERIMENT_BY_FAMILY, and checkpoints outside the tf3/tf4 directory."""
    violations: list[str] = []
    with checked(violations, "tags"):
        tags = arm.shared_tags("multi_lang", "tf4", "shared_c", model_name="tfidf_shared_c")
        if (tags["arch"], tags["stage"], tags[arm.VARIANT_TAG], tags["model_family"]) != (
            ms.ARCH_TFIDF_SHARED, "tf4", "shared_c", "tfidf"
        ):
            violations.append(f"tags: got {tags}")
    with checked(violations, "experiment"):
        if ms.TFIDF_SHARED_EXPERIMENT in EXPERIMENT_BY_FAMILY.values():
            violations.append("experiment: must stay outside EXPERIMENT_BY_FAMILY, or tf4 readers see the arm")
    with checked(violations, "checkpoint_dir"):
        path = arm.shared_checkpoint_dir("linux_bugs", "per_target_c")
        if path.parts[-3:] != ("linux_bugs", "tfidf_shared", "per_target_c"):
            violations.append(f"checkpoint_dir: got {path}")
    with checked(violations, "design_keys_differ"):
        names = {arm.variant_model_name(v) for v in arm.VARIANTS}
        if len(names) != 2 or "tfidf" in names:
            violations.append(f"design_keys_differ: got {names}")
    with checked(violations, "cells"):
        if arm.cell_head("shared_c", "type") != ms.HEAD_GLOBAL or arm.cell_head("per_target_c", "type") != "type":
            violations.append("cells: shared_c is one global cell, per_target_c one cell per target")
    if violations:
        raise AssertionError(
            f"Validation def arm identity failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


class _DS:
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def valid_indices(self, head):
        y = self.labels[head]
        idx = np.flatnonzero(y >= 0)
        return idx, y[idx]


def test_shared_refit_shares_one_vectorizer():
    """Every target's pipeline holds the same fitted vectorizer object, fitted on all train
    texts; C comes from each target's selection."""
    violations: list[str] = []
    texts = _texts(40)
    labels = {"a": np.arange(40) % 2, "b": np.arange(40) % 3}
    vparams = {"tfidf__ngram_range": (1, 2), "tfidf__max_features": 50, "tfidf__min_df": 1,
               "tfidf__max_df": 1.0, "tfidf__sublinear_tf": True}
    sels = {
        h: arm.SharedSelection("multi_lang", "per_target_c", h, "t", "p", {**vparams, "clf__C": c}, 0.5, 0.1, 10)
        for h, c in (("a", 0.5), ("b", 3.0))
    }
    pipes = arm.shared_refit(_DS(texts, labels), ["a", "b"], sels)
    with checked(violations, "one_vectorizer"):
        if pipes["a"].named_steps["tfidf"] is not pipes["b"].named_steps["tfidf"]:
            violations.append("one_vectorizer: the targets must share one fitted vectorizer")
        if len(pipes["a"].named_steps["tfidf"].vocabulary_) != 50:
            violations.append("one_vectorizer: max_features must apply")
    with checked(violations, "per_target_c"):
        cs = (pipes["a"].named_steps["clf"].wrapped_.C, pipes["b"].named_steps["clf"].wrapped_.C)
        if cs != (0.5, 3.0):
            violations.append(f"per_target_c: got {cs}")
    with checked(violations, "predicts"):
        if len(pipes["b"].predict(texts[:5])) != 5:
            violations.append("predicts: the assembled pipeline must predict raw texts")
    if violations:
        raise AssertionError(
            f"Validation def refit failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_shared_cell_status_reads_per_target_c_on_c(monkeypatch):
    """shared_c takes the engine's settled flag as it is; per_target_c is read on C alone, since
    its vectorizer axes are one level by design and the engine can never resolve those."""
    from types import SimpleNamespace

    from src.hpo import hpo_config_selection

    violations: list[str] = []
    vec_unresolved = {k: "axis_verdict=INSUFFICIENT" for k in arm.VECTORIZER_KEYS}

    def fake(result):
        monkeypatch.setattr(hpo_config_selection, "resolve_tfidf_overrides", lambda *a, **k: result)

    with checked(violations, "per_target_c_settles_on_c"):
        fake(SimpleNamespace(settled=False, unresolved_axes=vec_unresolved,
                             continuous_bounds={arm.C_KEY: (-2.0, 1.0)}, fixed_continuous={}))
        settled, unresolved = arm.shared_cell_status("multi_lang", "per_target_c", "type", None)
        if not settled or unresolved:
            violations.append(f"per_target_c_settles_on_c: got {settled}, {unresolved}")
    with checked(violations, "per_target_c_open_while_c_unresolved"):
        fake(SimpleNamespace(settled=False, unresolved_axes={**vec_unresolved, arm.C_KEY: "HOLD"},
                             continuous_bounds={arm.C_KEY: (-2.0, 1.0)}, fixed_continuous={}))
        settled, unresolved = arm.shared_cell_status("multi_lang", "per_target_c", "type", None)
        if settled or set(unresolved) != {arm.C_KEY}:
            violations.append(f"per_target_c_open_while_c_unresolved: got {settled}, {unresolved}")
    with checked(violations, "per_target_c_empty_is_open"):
        fake(SimpleNamespace(settled=False, unresolved_axes={}, continuous_bounds={}, fixed_continuous={}))
        if arm.shared_cell_status("multi_lang", "per_target_c", "type", None)[0]:
            violations.append("per_target_c_empty_is_open: a cell without trials is not settled")
    with checked(violations, "shared_c_uses_engine_flag"):
        fake(SimpleNamespace(settled=False, unresolved_axes=vec_unresolved,
                             continuous_bounds={arm.C_KEY: (-2.0, 1.0)}, fixed_continuous={}))
        if arm.shared_cell_status("multi_lang", "shared_c", "global", None)[0]:
            violations.append("shared_c_uses_engine_flag: every axis must be resolved for shared_c")
    if violations:
        raise AssertionError(
            f"Validation def cell_status failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


class _TrainDS(_DS):
    def __len__(self):
        return len(self.texts)

    def is_trainable(self, head):
        return head in self.labels


class _Recorder:
    """Stands in for mlflow, the MLflow client and mlflow_logging's two trial writers."""

    def __init__(self):
        self.params: dict = {}
        self.candidates = None
        self.failures: list[tuple] = []
        self.terminated: list[tuple] = []

    def install(self, monkeypatch):
        import contextlib

        import mlflow

        monkeypatch.setattr(mlflow, "start_run", lambda **k: contextlib.nullcontext())
        monkeypatch.setattr(mlflow, "log_params", self.params.update)
        monkeypatch.setattr(mlflow, "log_metrics", lambda m: None)
        monkeypatch.setattr(mlflow_logging, "device_name", lambda **k: "cpu")
        monkeypatch.setattr(mlflow_logging, "log_candidate_trials",
                            lambda results, **k: setattr(self, "candidates", results))
        monkeypatch.setattr(mlflow_logging, "log_trial_failure",
                            lambda hp, exc, elapsed, parent, idx, *a, **k: self.failures.append((idx, hp, k)))

    def create_run(self, **k):
        from types import SimpleNamespace

        return SimpleNamespace(info=SimpleNamespace(run_id="parent"))

    def set_terminated(self, run_id, status):
        self.terminated.append((run_id, status))


def test_run_shared_search_stops_on_low_memory(monkeypatch):
    """Below the memory floor a pass logs the candidates it finished, logs the dropped one as a
    FAILED trial with the arm's tags, and raises only when nothing finished (parent FAILED)."""
    violations: list[str] = []
    texts = _texts(40)
    ds = _TrainDS(texts, {"a": np.arange(40) % 2})
    monkeypatch.setattr(arm.TFIDFDataset, "load", classmethod(lambda cls, **k: ds))
    space = arm.SearchSpace(ngram_range=((1, 1), (1, 2)), sublinear_tf=(False, True), max_features=(10, 50),
                            min_df=(1, 2), max_df=(0.8, 1.0), C=(0.1, 10.0))

    def floor_after(n_ok):
        calls = {"n": 0}

        def factory(_min_free_bytes):
            def check():
                calls["n"] += 1
                if calls["n"] > n_ok:
                    raise arm.LowMemory("test floor")
            return check
        return factory

    args = arm.SharedSearchArgs("multi_lang", "shared_c", n_trials=4, cv_splits=2, seed=7, heads=["a"], min_free_gb=1.0)
    rec = _Recorder()
    rec.install(monkeypatch)
    monkeypatch.setattr(arm, "memory_floor", floor_after(4))  # 2 folds per candidate: 2 finish, the 3rd drops
    ids = arm.run_shared_search(args, "exp", rec, space)
    with checked(violations, "partial_pass_logged"):
        n_logged = len(rec.candidates["params"]) if rec.candidates else 0
        if ids != ["parent"] or n_logged != 2 or rec.params.get("n_trials") != 2 \
                or rec.params.get("n_trials_requested") != 4:
            violations.append(f"partial_pass_logged: ids={ids}, logged={n_logged}, params={rec.params}")
    with checked(violations, "dropped_candidate_failed_with_arm_tags"):
        if [f[0] for f in rec.failures] != [2]:
            violations.append(f"dropped_candidate_failed_with_arm_tags: failure indices {[f[0] for f in rec.failures]}")
        elif rec.failures[0][2]["extra_tags"].get("arch") != ms.ARCH_TFIDF_SHARED \
                or arm.C_KEY not in rec.failures[0][1]:
            violations.append(f"dropped_candidate_failed_with_arm_tags: got {rec.failures[0]}")
    with checked(violations, "parent_kept_finished"):
        if rec.terminated:
            violations.append(f"parent_kept_finished: a parent with finished trials was terminated {rec.terminated}")

    rec = _Recorder()
    rec.install(monkeypatch)
    monkeypatch.setattr(arm, "memory_floor", floor_after(0))
    with checked(violations, "nothing_finished_raises"):
        raised = False
        try:
            arm.run_shared_search(args, "exp", rec, space)
        except arm.LowMemory:
            raised = True
        if not raised or rec.terminated != [("parent", "FAILED")] or [f[0] for f in rec.failures] != [0]:
            violations.append(
                f"nothing_finished_raises: raised={raised}, terminated={rec.terminated}, "
                f"failures={[f[0] for f in rec.failures]}"
            )
    if violations:
        raise AssertionError(
            f"Validation def run_search low-memory stop failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_run_shared_search_per_target_c_logs_one_parent_per_target(monkeypatch):
    """per_target_c: one parent per target, each logging every C candidate with the shared_c
    vectorizer as constant params and no per-head breakdown (the cell has one target)."""
    from types import SimpleNamespace

    violations: list[str] = []
    ds = _TrainDS(_texts(40), {"a": np.arange(40) % 2, "b": (np.arange(40) // 2) % 2})
    monkeypatch.setattr(arm.TFIDFDataset, "load", classmethod(lambda cls, **k: ds))
    vparams = {"tfidf__ngram_range": (1, 1), "tfidf__sublinear_tf": False, "tfidf__max_features": 50,
               "tfidf__min_df": 1, "tfidf__max_df": 1.0}
    monkeypatch.setattr(arm, "select_shared", lambda *a: SimpleNamespace(vectorizer_params=vparams))
    space = arm.SearchSpace(ngram_range=((1, 1),), sublinear_tf=(False,), max_features=(10, 50),
                            min_df=(1, 2), max_df=(0.8, 1.0), C=(0.1, 10.0))
    args = arm.SharedSearchArgs("multi_lang", "per_target_c", n_trials=3, cv_splits=2, seed=7, heads=["a", "b"])
    rec = _Recorder()
    logged: list[tuple] = []
    rec.install(monkeypatch)
    monkeypatch.setattr(
        mlflow_logging, "log_candidate_trials",
        lambda results, **k: logged.append((results, k["constant_params"], k["head_cv_results"])),
    )
    ids = arm.run_shared_search(args, "exp", rec, space)
    with checked(violations, "one_parent_per_target"):
        if ids != ["parent", "parent"] or len(logged) != 2:
            violations.append(f"one_parent_per_target: ids={ids}, logged cells={len(logged)}")
    with checked(violations, "every_c_candidate_logged"):
        if any(len(results["params"]) != 3 for results, _, _ in logged):
            violations.append(f"every_c_candidate_logged: {[len(r['params']) for r, _, _ in logged]}")
    with checked(violations, "vectorizer_constant"):
        expected = {k: str(v) for k, v in vparams.items()}
        if any(constant != expected for _, constant, _ in logged):
            violations.append(f"vectorizer_constant: got {[c for _, c, _ in logged]}")
    with checked(violations, "no_per_head_breakdown"):
        if any(per_head is not None for _, _, per_head in logged):
            violations.append("no_per_head_breakdown: a one-target cell logs no head_cv_results")
    if violations:
        raise AssertionError(
            f"Validation def run_search per_target_c failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_load_tf3_space_reads_the_gated_trial_frames():
    """The hull comes from the cohort-gated trial loader: a `trial__NNN_FAILED` child and a
    child of a deleted parent never widen it, and C comes from the logistic-regression trials."""
    from src.tracking.trial_frames import TrialTables

    runs = [
        ("P", "hpo__tfidf__tf3", "active"),
        ("P_gone", "hpo__tfidf__tf3_old", "deleted"),
        ("lr", "trial__001", "active"),
        ("svm", "trial__002", "active"),
        ("failed", "trial__003_FAILED", "active"),
        ("orphan", "trial__004", "active"),
    ]
    parent = {"lr": "P", "svm": "P", "failed": "P", "orphan": "P_gone"}
    model = {"lr": "logreg_lbfgs", "svm": "svm", "failed": "logreg_lbfgs", "orphan": "logreg_lbfgs"}
    tags, params = [], []
    for run, p in parent.items():
        tags += [(run, "mlflow.parentRunId", p), (run, "stage", "tf3"), (run, "corpus", "multi_lang"),
                 (run, "model_name", model[run])]
    values = {"lr": ("(1, 2)", 1000, 2, 0.5, 1.0), "svm": ("(1, 3)", 4000, 5, 0.9, 50.0),
              "failed": ("(2, 2)", 99999, 1, 0.1, 999.0), "orphan": ("(2, 3)", 1, 9, 0.99, 1e-6)}
    for run, (ngram, max_features, min_df, max_df, c_value) in values.items():
        params += [(run, "tfidf__ngram_range", ngram), (run, "tfidf__sublinear_tf", "True"),
                   (run, "tfidf__max_features", str(max_features)), (run, "tfidf__min_df", str(min_df)),
                   (run, "tfidf__max_df", str(max_df)), (run, arm.C_KEY, str(c_value))]
    tables = TrialTables(
        experiments=pl.DataFrame({"experiment_id": ["1"], "name": [mlflow_logging.EXPERIMENT_TFIDF]}),
        runs=pl.DataFrame(
            [(r, n, "FINISHED", 1, lc, "1") for r, n, lc in runs],
            schema=["run_uuid", "name", "status", "start_time", "lifecycle_stage", "experiment_id"],
            orient="row",
        ),
        tags=pl.DataFrame(tags, schema=["run_uuid", "key", "value"], orient="row"),
        params=pl.DataFrame(params, schema=["run_uuid", "key", "value"], orient="row"),
        latest_metrics=pl.DataFrame(schema={"run_uuid": pl.Utf8, "key": pl.Utf8, "value": pl.Float64}),
        metrics=pl.DataFrame(
            schema={"run_uuid": pl.Utf8, "key": pl.Utf8, "step": pl.Int64, "value": pl.Float64}
        ),
    )

    space = arm.load_tf3_space("multi_lang", connect=tables)

    expected = arm.SearchSpace(
        ngram_range=((1, 2), (1, 3)),
        sublinear_tf=(True,),
        max_features=(1000, 4000),
        min_df=(2, 5),
        max_df=(0.5, 0.9),
        C=(1.0, 1.0),
    )
    assert space == expected, f"the gated hull must ignore failed and orphaned trials: {space}"


# ---------------------------------------------------------------------------
# character n-gram arm
# ---------------------------------------------------------------------------


def test_carried_config_changes_only_the_char_settings():
    """Each tf4 classifier is recognised with its regularisation key; char_pipeline changes the
    analyzer, the n-gram range and the regularisation value and nothing else."""
    violations: list[str] = []
    want_key = {"svm": "clf__estimator__C", "logreg_saga": "clf__C", "logreg_lbfgs": "clf__C"}
    for solver, pipe in _pipelines().items():
        with checked(violations, solver):
            carried = arm.carried_from_pipeline("type", pipe, "run1")
            if carried.solver != solver or carried.reg_key != want_key[solver]:
                violations.append(f"{solver}: got solver {carried.solver}, key {carried.reg_key}")
            char = carried.char_pipeline((3, 5), 7.5)
            before, after = pipe.get_params(), char.get_params()
            changed = {
                k
                for k in before
                if k in after
                and not k.endswith(("tfidf", "clf", "steps", "wrapped", "estimator"))
                and repr(before[k]) != repr(after[k])
            }
            want = {"tfidf__analyzer", "tfidf__ngram_range", want_key[solver]}
            if changed != want:
                violations.append(f"{solver}: changed {sorted(changed)}, want {sorted(want)}")
            if after["tfidf__analyzer"] != "char_wb" or after[want_key[solver]] != 7.5:
                violations.append(f"{solver}: char settings not applied")
            if set(carried.vectorizer) != set(arm.CARRIED_KEYS):
                violations.append(f"{solver}: carried keys {sorted(carried.vectorizer)}")
    if violations:
        raise AssertionError(
            f"Validation def carried_from_pipeline failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_char_search_space_and_preregistered_rules():
    """The regularisation range is the tf3 hull of (head, solver) only; the candidates are the two
    pre-registered n-gram ranges; grouping keeps the sampled set; the edge and stopping rules."""
    violations: list[str] = []
    runs = pl.DataFrame(
        {
            "run_id": ["a", "b", "c", "d"],
            "head": ["type", "type", "type", "queue"],
            "model_name": ["svm", "svm", "logreg_saga", "svm"],
        }
    )
    params = pl.DataFrame(
        {
            "run_id": ["a", "b", "c", "d"],
            "param": ["clf__estimator__C"] * 4,
            "value": ["0.5", "20", "900", "0.001"],
        }
    )
    with checked(violations, "hull_of_the_cell"):
        if arm.reg_hull(params, runs, "type", "svm", "clf__estimator__C") != (0.5, 20.0):
            violations.append("hull_of_the_cell: other heads/solvers must not widen the range")
    with checked(violations, "ngram_candidates"):
        dists = arm.char_distributions("clf__C", (0.1, 10.0))
        if dists[arm.NGRAM_KEY] != [(2, 5), (3, 5)]:
            violations.append(f"ngram_candidates: {dists[arm.NGRAM_KEY]}")
    with checked(violations, "grouped_keeps_the_sample"):
        cands = [
            {arm.NGRAM_KEY: r, "clf__C": c}
            for r, c in (((2, 5), 1), ((3, 5), 2), ((2, 5), 3), ((3, 5), 4))
        ]
        out = arm.grouped(cands, first=(3, 5))
        if [c["clf__C"] for c in out] != [2, 4, 1, 3]:
            violations.append(f"grouped_keeps_the_sample: order {[c['clf__C'] for c in out]}")
    with checked(violations, "edge_rule"):
        got = (
            arm.at_edge(0.11, (0.1, 100.0)),
            arm.at_edge(3.0, (0.1, 100.0)),
            arm.at_edge(90.0, (0.1, 100.0)),
        )
        if got != ("low", None, "high"):
            violations.append(f"edge_rule: {got}")
    with checked(violations, "stopping_rule"):
        got = (
            arm.char_closed(True, arm.CHAR_SETTLED_MIN - 1),
            arm.char_closed(True, arm.CHAR_SETTLED_MIN),
            arm.char_closed(False, arm.CHAR_TRIALS_MAX - 1),
            arm.char_closed(False, arm.CHAR_TRIALS_MAX),
        )
        if got != (False, True, False, True):
            violations.append(f"stopping_rule: {got}")
    if violations:
        raise AssertionError(
            f"Validation def char search space failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_char_selection_is_stability_adjusted():
    """The trial with the best mean - STABILITY_K * std wins, ties go to the smaller run id."""
    violations: list[str] = []
    table = pl.DataFrame(
        {
            "run_id": ["r3", "r1", "r2"],
            "parent_run_id": ["p", "p", "q"],
            "f1_m": [0.70, 0.66, 0.66],
            "f1_s": [0.08, 0.01, 0.01],
            arm.NGRAM_KEY: ["(2, 5)", "(3, 5)", "(2, 5)"],
            "clf__C": ["1.0", "2.5", "4.0"],
        }
    )
    with checked(violations, "stable_trial_wins"):
        sel = arm.select_from_table(table, "multi_lang", "type", "clf__C")
        if (sel.trial_run_id, sel.ngram_range, sel.reg_value, sel.n_trials) != (
            "r1",
            (3, 5),
            2.5,
            3,
        ):
            violations.append(f"stable_trial_wins: got {sel}")
    with checked(violations, "empty_refused"):
        try:
            arm.select_from_table(table.head(0), "multi_lang", "type", "clf__C")
            violations.append("empty_refused: an empty cell must raise LookupError")
        except LookupError:
            pass
    if violations:
        raise AssertionError(
            f"Validation def select_from_table failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_char_score_candidate_scores_every_fold():
    """One candidate on a toy target: one value per fold for every tf3 scorer, from the carried
    classifier on char features."""
    violations: list[str] = []
    texts = _texts(80, seed=3, words=_CHAR_WORDS)
    labels = np.array([int("vpn" in t or "login" in t) for t in texts])
    rows = np.arange(len(texts))
    folds = [(np.setdiff1d(rows, rows[i::4]), rows[i::4]) for i in range(4)]
    carried = arm.carried_from_pipeline("type", _pipelines()["logreg_lbfgs"], None)
    carried = arm.Carried(
        **{
            **carried.__dict__,
            "vectorizer": {**carried.vectorizer, "tfidf__min_df": 1, "tfidf__max_features": None},
        }
    )
    vec = FoldVectorizer(texts, analyzer="char_wb")
    with checked(violations, "fold_scores"):
        out = arm.char_score_candidate(
            vec,
            HeadData("type", rows, labels, folds),
            labels,
            carried,
            {arm.NGRAM_KEY: (2, 5), "clf__C": 1.0},
        )
        scores = out["type"]
        missing = set(SCORERS) - set(scores)
        if missing or any(len(v) != 4 for v in scores.values()):
            violations.append(
                f"fold_scores: missing {missing}, lengths {[len(v) for v in scores.values()]}"
            )
        elif not 0.5 <= scores["f1_macro"].mean() <= 1.0:
            violations.append(
                f"fold_scores: macro F1 {scores['f1_macro'].mean():.3f} on a separable toy target"
            )
    if violations:
        raise AssertionError(
            f"Validation def score_candidate failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_char_arm_identity():
    """arch tfidf_char (not stage-derived) and an analyzer tag on tf3/tf4 stages; its own
    experiment outside EXPERIMENT_BY_FAMILY and out of db_migrate's scope; its own checkpoint
    directory; the CLI parses a search pass."""
    violations: list[str] = []
    with checked(violations, "tags"):
        tags = arm.char_tags("multi_lang", "tf4", model_name=arm.CHAR_MODEL_NAME, head="type")
        got = (tags[ms.TAG_ARCH], tags["stage"], tags[arm.ANALYZER_TAG], tags["model_family"])
        if got != (ms.ARCH_TFIDF_CHAR, "tf4", "char_wb", "tfidf"):
            violations.append(f"tags: got {got}")
    with checked(violations, "own_experiment"):
        if ms.TFIDF_CHAR_EXPERIMENT in EXPERIMENT_BY_FAMILY.values():
            violations.append(
                "own_experiment: the arm's experiment must stay outside EXPERIMENT_BY_FAMILY"
            )
        if ms.TFIDF_CHAR_EXPERIMENT not in _NON_HPO_EXPERIMENTS:
            violations.append("own_experiment: db_migrate must leave the arm's experiment alone")
        if not ms.is_tfidf(ms.ARCH_TFIDF_CHAR):
            violations.append("own_experiment: the arm is scored by the TF-IDF path")
    with checked(violations, "checkpoint_dir"):
        if arm.char_checkpoint_dir("linux_bugs").parts[-2:] != ("linux_bugs", "tfidf_char"):
            violations.append(f"checkpoint_dir: {arm.char_checkpoint_dir('linux_bugs')}")
    with checked(violations, "cli"):
        ns = tfidf_hpo.build_arm_parser().parse_args(
            [
                "char",
                "search",
                "--corpus",
                "linux_bugs",
                "--head",
                "l1",
                "--n_trials",
                "3",
                "--seed",
                "7",
                "--bounds",
                "0.1",
                "50",
            ]
        )
        if (ns.arm, ns.cmd, ns.head, ns.n_trials, ns.seed, ns.bounds) != (
            "char",
            "search",
            "l1",
            3,
            7,
            [0.1, 50.0],
        ):
            violations.append(f"cli: parsed {ns}")
    if violations:
        raise AssertionError(
            f"Validation def char arm identity failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
