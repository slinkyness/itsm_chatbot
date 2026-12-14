"""
Tests for src/model/tfidf_model.py

Covers:
  - TFIDFModel.make_models() / make_models_filtered(): registry
  - SVMModel.build(), LogRegModel.build(), ComplementNBModel.build(): pipeline structure
  - _log10_neighbours(): range, count, clipping
  - build_distributions(): empty input, normal input, iqr=True/False, fixed/drop params
  - select_best_index(): stability-adjusted (mean - k*std) vs. argmax fallback
  - param_distributions / param_grid_narrow(): key presence, tuple restoration
  - run_phase(): returns PhaseResult on synthetic data
"""

import pytest
from scipy.stats import loguniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.model.tfidf_model import (
    ComplementNBModel,
    LogRegModelLBFGS,
    LogRegModelSAGA,
    SVMModel,
    TFIDFModel,
    _log10_neighbours,
    build_distributions,
    resolve_distributions,
    run_phase,
    select_best_index,
)
from src.schema.training import (
    ComplementNBConfig,
    LogRegLBFGSConfig,
    LogRegSAGAConfig,
    SVMConfig,
    TFIDFModelConfig,
)
from tests.src.model.conftest import _WORDS, build_phase_cfg, build_ticket_texts
from tests.conftest import checked

# ── helpers ───────────────────────────────────────────────────────────────────

# The conftest word list plus one word, so these phrases differ from the conftest default's.
_SYNTHETIC_WORDS = [*_WORDS, "queue"]


def _base_cfg() -> TFIDFModelConfig:
    return TFIDFModelConfig(min_df=1, max_features=1_000)


def _synthetic_data(n: int = 200, n_classes: int = 3):
    """200 short English texts with integer labels 0..n_classes-1."""
    return build_ticket_texts(
        n, n_classes=n_classes, seed=42, phrase_size=8, words=_SYNTHETIC_WORDS
    )


# ── TFIDFModel registry ───────────────────────────────────────────────────────


def test_make_models_returns_expected_pipeline_set():
    violations: list[str] = []
    models = TFIDFModel.make_models(_base_cfg())
    names = [m.name for m in models]
    with checked(violations, "registry_expose_exactly_4_model"):
        if not (len(models) == 4):
            violations.append("registry_expose_exactly_4_model: the registry must expose exactly 4 model pipelines")
    with checked(violations, "registered_model_names_unique_not"):
        if not (len(names) == len(set(names))):
            violations.append("registered_model_names_unique_not: registered model names must be unique, not duplicated")
    with checked(violations, "svm_model_present_registry"):
        if not (any("svm" in n.lower() for n in names)):
            violations.append("svm_model_present_registry: the SVM model must be present in the registry")

    if violations:
        raise AssertionError(
            f"Validation def make_models_returns_expected_pipeline_set failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_make_models_filtered_drops_named_model():
    violations: list[str] = []
    svm_name = SVMModel.name
    models = TFIDFModel.make_models_filtered(_base_cfg(), drop=[svm_name])
    with checked(violations, "dropped_model_name_not_appear_filtered"):
        if not (all(m.name != svm_name for m in models)):
            violations.append("dropped_model_name_not_appear_filtered: a dropped model name must not appear in the filtered registry")
    with checked(violations, "dropping_one_4_registered_models_leave"):
        if not (len(models) == 3):
            violations.append("dropping_one_4_registered_models_leave: dropping one of 4 registered models must leave exactly 3")

    if violations:
        raise AssertionError(
            f"Validation def make_models_filtered_drops_named_model failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_make_models_filtered_noop_drop_returns_all_models():
    violations: list[str] = []
    with checked(violations, "empty_drop_list_leave_all_4_registered"):
        if not (len(TFIDFModel.make_models_filtered(_base_cfg(), drop=[])) == 4):
            violations.append("empty_drop_list_leave_all_4_registered: an empty drop list must leave all 4 registered models untouched")
    with checked(violations, "dropping_name_that_matches_no_registered"):
        if not (len(TFIDFModel.make_models_filtered(_base_cfg(), drop=["DoesNotExist"])) == 4):
            violations.append("dropping_name_that_matches_no_registered: dropping a name that matches no registered model must be a no-op, not silently remove any")

    if violations:
        raise AssertionError(
            f"Validation def make_models_filtered_noop_drop_returns_all_models failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── build() - pipeline structure ─────────────────────────────────────────────


def test_svm_build_returns_calibrated_pipeline():
    violations: list[str] = []
    pipe = SVMModel(SVMConfig()).build()
    with checked(violations, "svmmodel_build_return_sklearn_pipeline"):
        if not (isinstance(pipe, Pipeline)):
            violations.append("svmmodel_build_return_sklearn_pipeline: SVMModel.build() must return a sklearn Pipeline")
    with checked(violations, "pipeline_include_tfidf_step"):
        if not ("tfidf" in dict(pipe.steps)):
            violations.append("pipeline_include_tfidf_step: the pipeline must include a 'tfidf' step")
    with checked(violations, "svm_raw_decision_function_wrapped"):
        if not (isinstance(pipe.named_steps["clf"].wrapped, CalibratedClassifierCV)):
            violations.append("svm_raw_decision_function_wrapped: SVM's raw decision function must be wrapped in CalibratedClassifierCV for probability output, "
                "underneath the ConvergenceTracking wrapper")

    if violations:
        raise AssertionError(
            f"Validation def svm_build_returns_calibrated_pipeline failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_logreg_saga_build_returns_pipeline_with_scaler():
    violations: list[str] = []
    pipe = LogRegModelSAGA(LogRegSAGAConfig()).build()
    with checked(violations, "logregmodelsaga_build_return_sklearn"):
        if not (isinstance(pipe, Pipeline)):
            violations.append("logregmodelsaga_build_return_sklearn: LogRegModelSAGA.build() must return a sklearn Pipeline")
    with checked(violations, "saga_logistic_regression_needs_scaler"):
        if not ("scaler" in dict(pipe.steps)):
            violations.append("saga_logistic_regression_needs_scaler: SAGA logistic regression needs a 'scaler' step for solver convergence")

    if violations:
        raise AssertionError(
            f"Validation def logreg_saga_build_returns_pipeline_with_scaler failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_logreg_lbfgs_build_returns_pipeline():
    assert isinstance(LogRegModelLBFGS(LogRegLBFGSConfig()).build(), Pipeline), (
        "LogRegModelLBFGS.build() must return a sklearn Pipeline"
    )


def test_complement_nb_build_returns_pipeline():
    assert isinstance(ComplementNBModel(ComplementNBConfig()).build(), Pipeline), (
        "ComplementNBModel.build() must return a sklearn Pipeline"
    )


def test_complement_nb_sublinear_tf_locked_false():
    """ComplementNB requires non-log-scaled counts; sublinear_tf must be False."""
    pipe = ComplementNBModel(ComplementNBConfig()).build()
    assert pipe.named_steps["tfidf"].sublinear_tf is False, (
        "ComplementNB's tfidf step must have sublinear_tf locked to False, since ComplementNB requires raw counts"
    )


def test_svm_build_tfidf_respects_config():
    violations: list[str] = []
    cfg = SVMConfig(max_features=5_000, min_df=3)
    pipe = SVMModel(cfg).build()
    with checked(violations, "svmconfig_max_features_propagate_tfidf"):
        if not (pipe.named_steps["tfidf"].max_features == 5_000):
            violations.append("svmconfig_max_features_propagate_tfidf: SVMConfig.max_features must propagate to the tfidf step")
    with checked(violations, "svmconfig_min_df_propagate_tfidf_step"):
        if not (pipe.named_steps["tfidf"].min_df == 3):
            violations.append("svmconfig_min_df_propagate_tfidf_step: SVMConfig.min_df must propagate to the tfidf step")

    if violations:
        raise AssertionError(
            f"Validation def svm_build_tfidf_respects_config failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_svm_pipeline_fit_empty_corpus_raises_value_error():
    """An empty text corpus has no vocabulary -- TfidfVectorizer must raise a
    clear ValueError, not something obscure further down the pipeline."""
    pipe = SVMModel(SVMConfig()).build()
    with pytest.raises(ValueError):
        pipe.fit([], [])


def test_svm_pipeline_fit_wrong_dtype_texts_raises():
    """Non-string "text" input (e.g. ints) must fail fast in the vectorizer
    (AttributeError from calling .lower() on an int) rather than producing a
    silently-wrong fit."""
    pipe = SVMModel(SVMConfig()).build()
    with pytest.raises(AttributeError):
        pipe.fit([1, 2, 3, 4], [0, 1, 0, 1])


# ── _log10_neighbours ─────────────────────────────────────────────────────────


def test_log10_neighbours_in_range_and_sorted():
    violations: list[str] = []
    vals = _log10_neighbours(1.0, lo=0.01, hi=100.0, step=3)
    with checked(violations, "every_neighbour_value_fall_within_lo_hi"):
        if not (all(0.01 <= v <= 100.0 for v in vals)):
            violations.append("every_neighbour_value_fall_within_lo_hi: every neighbour value must fall within [lo, hi]")
    with checked(violations, "neighbour_values_returned_ascending"):
        if not (vals == sorted(vals)):
            violations.append("neighbour_values_returned_ascending: neighbour values must be returned in ascending sorted order")

    if violations:
        raise AssertionError(
            f"Validation def log10_neighbours_in_range_and_sorted failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_log10_neighbours_max_count_not_exceeded():
    """Output has at most 2*step+1 values (set dedup may produce fewer)."""
    step = 4
    vals = _log10_neighbours(1.0, lo=1e-5, hi=1e5, step=step)
    assert len(vals) <= 2 * step + 1, f"expected at most {2 * step + 1} neighbours, got {len(vals)}"


def test_log10_neighbours_clamped_at_lo():
    vals = _log10_neighbours(1e-10, lo=1e-3, hi=1.0, step=2)
    assert all(v >= 1e-3 for v in vals), "a center far below lo must still produce neighbours clamped at lo"


def test_log10_neighbours_clamped_at_hi():
    vals = _log10_neighbours(1e10, lo=1.0, hi=1e3, step=2)
    assert all(v <= 1e3 for v in vals), "a center far above hi must still produce neighbours clamped at hi"


def test_log10_neighbours_lo_equals_hi_returns_full_count():
    """lo == hi clamps all values to the same point; list (not set) preserves the count."""
    step = 3
    vals = _log10_neighbours(1.0, lo=1.0, hi=1.0, step=step)
    assert len(vals) == 2 * step + 1, (
        f"a degenerate lo==hi range must still return the full {2 * step + 1} count (as a list, not deduped as a set)"
    )


# ── build_distributions(iqr=False) - Phase 3 narrowing ─────────────────────


def test_build_distributions_narrow_empty_input_returns_empty():
    dist, _ = build_distributions([], iqr=False)
    assert dist == {}, "no candidates must yield an empty distribution dict, not raise"


def test_build_distributions_narrow_float_param_returns_distribution():
    violations: list[str] = []
    candidates = [{"params": {"clf__C": 1.0}}, {"params": {"clf__C": 10.0}}]
    dist, _ = build_distributions(candidates, iqr=False)
    with checked(violations, "numeric_param_seen_across_candidates_get"):
        if not ("clf__C" in dist):
            violations.append("numeric_param_seen_across_candidates_get: a numeric param seen across candidates must get a distribution entry")
    # scipy frozen rv or similar - must be usable by RandomizedSearchCV
    with checked(violations, "float_param_distribution"):
        if not (hasattr(dist["clf__C"], "rvs") or isinstance(dist["clf__C"], list)):
            violations.append("float_param_distribution: a float param's distribution must be RandomizedSearchCV-compatible (rvs-capable or a list)")

    if violations:
        raise AssertionError(
            f"Validation def build_distributions_narrow_float_param_returns_distribution failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_distributions_narrow_categorical_deduplicated():
    candidates = [
        {"params": {"tfidf__ngram_range": (1, 2)}},
        {"params": {"tfidf__ngram_range": (1, 2)}},
        {"params": {"tfidf__ngram_range": (1, 3)}},
    ]
    dist, _ = build_distributions(candidates, iqr=False)
    assert len(dist["tfidf__ngram_range"]) == 2, "duplicate categorical candidate values must be deduplicated"


def test_build_distributions_narrow_bool_param_deduplicated():
    candidates = [
        {"params": {"tfidf__sublinear_tf": True}},
        {"params": {"tfidf__sublinear_tf": True}},
        {"params": {"tfidf__sublinear_tf": False}},
    ]
    dist, _ = build_distributions(candidates, iqr=False)
    assert set(dist["tfidf__sublinear_tf"]) == {True, False}, (
        "both True and False must survive deduplication as distinct bool candidates"
    )


def test_build_distributions_narrow_missing_params_key():
    """Candidate without 'params' key is used directly as the params dict (fallback behavior).
    No KeyError is raised; the candidate keys become param names in the distribution."""
    candidates = [{"score": 0.9, "C": 1.0}]  # no 'params' key - used as-is
    dist, _ = build_distributions(candidates, iqr=False)
    assert isinstance(dist, dict), "a candidate missing the 'params' key must fall back to using its keys directly, not raise KeyError"


# ── resolve_distributions - the single narrowing/override entry point every ──
# ── tf-idf HPO stage (TF1/TF2/TF3) now calls uniformly ────────────────────────


def _svm_model():
    return SVMModel(SVMConfig(min_df=1, max_features=1_000))


def _dists_equal(a, b):
    """Structural equality for a param_distributions dict. scipy frozen
    distributions (the rvs-capable values) have no value __eq__: two
    separately-constructed loguniform(1e-4, 1e3) objects compare unequal by
    identity even though they describe the same distribution, so compare
    (type, args, kwds) for those, and plain == for every other (list-valued)
    entry."""
    if a.keys() != b.keys():
        return False
    for k, av in a.items():
        bv = b[k]
        if hasattr(av, "rvs") or hasattr(bv, "rvs"):
            if type(av) is not type(bv) or av.args != bv.args or av.kwds != bv.kwds:
                return False
        elif av != bv:
            return False
    return True


def test_resolve_distributions_no_prior_candidates_falls_back_to_wide_distributions():
    """tf1's case: no prior phase exists yet. Must fall back to the model's own
    wide param_distributions, with fixed_params still applied, unlike the
    pre-refactor TF2Stage fallback branch, which used to skip fixed_params
    entirely in this same no-candidates case (a real, small inconsistency this
    unification fixes: tf1's own fallback always applied it)."""
    violations: list[str] = []
    model = _svm_model()
    dist, summary = resolve_distributions(model, prior_candidates=None, top_k=None)
    with checked(violations, "with_no_prior_candidates_resolve"):
        if not (_dists_equal(dist, model.param_distributions)):
            violations.append("with_no_prior_candidates_resolve: with no prior candidates, resolve_distributions must return the model's own "
                "param_distributions unmodified")
    with checked(violations, "no_narrowing_summary_produced_when_there"):
        if not (summary == {}):
            violations.append("no_narrowing_summary_produced_when_there: no narrowing summary is produced when there's nothing to narrow from")

    if violations:
        raise AssertionError(
            f"Validation def resolve_distributions_no_prior_candidates_falls_back_to_wide_distributions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_distributions_no_prior_candidates_applies_fixed_params():
    model = _svm_model()
    dist, _ = resolve_distributions(
        model, prior_candidates=None, top_k=None, fixed_params={"tfidf__sublinear_tf": True}
    )
    assert dist["tfidf__sublinear_tf"] == [True], (
        "fixed_params must still be applied even with no prior candidates to narrow from"
    )


def test_resolve_distributions_empty_prior_candidates_list_also_falls_back():
    model = _svm_model()
    dist, _ = resolve_distributions(model, prior_candidates=[], top_k=None)
    assert _dists_equal(dist, model.param_distributions), (
        "an empty (but not None) prior_candidates list must also trigger the no-prior fallback"
    )


def test_resolve_distributions_iqr_true_narrows_from_candidates():
    """tf2's case: IQR-narrowed distributions from real prior-phase candidates."""
    violations: list[str] = []
    model = _svm_model()
    candidates = [
        {"params": {"clf__C": 1.0}, "score": 0.9},
        {"params": {"clf__C": 2.0}, "score": 0.85},
        {"params": {"clf__C": 3.0}, "score": 0.8},
    ]
    dist, summary = resolve_distributions(model, prior_candidates=candidates, top_k=10, iqr=True)
    with checked(violations, "numeric_param_narrowed_from_candidates"):
        if not (hasattr(dist["clf__C"], "rvs")):
            violations.append("numeric_param_narrowed_from_candidates: a numeric param narrowed from candidates must be an rvs-capable distribution")
    with checked(violations, "narrowed_param_have_human_readable"):
        if not ("clf__C" in summary):
            violations.append("narrowed_param_have_human_readable: a narrowed param must have a human-readable summary entry")

    if violations:
        raise AssertionError(
            f"Validation def resolve_distributions_iqr_true_narrows_from_candidates failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_distributions_iqr_false_widens_from_candidates():
    """tf3's case: wider min/max-span distributions, no percentile step."""
    model = _svm_model()
    candidates = [{"params": {"clf__C": 1.0}}, {"params": {"clf__C": 5.0}}]
    dist, _ = resolve_distributions(model, prior_candidates=candidates, top_k=None, iqr=False)
    assert hasattr(dist["clf__C"], "rvs"), "iqr=False must still produce an rvs-capable distribution"


def test_resolve_distributions_top_k_limits_candidates_considered():
    model = _svm_model()
    # top_k=1 keeps only the first (best-first-sorted) candidate - a single-point
    # "distribution" collapses build_distributions' IQR span to that one value.
    candidates = [{"params": {"clf__C": 1.0}}, {"params": {"clf__C": 1000.0}}]
    dist_top1, _ = resolve_distributions(model, prior_candidates=candidates, top_k=1, iqr=True)
    dist_all, _ = resolve_distributions(model, prior_candidates=candidates, top_k=None, iqr=True)
    assert dist_top1["clf__C"].args != dist_all["clf__C"].args, (
        "top_k must actually restrict which candidates build_distributions sees — "
        "top_k=1 (excludes the 1000.0 outlier) must produce a different range than top_k=None"
    )


def test_resolve_distributions_fixed_params_pinned_via_candidates_path():
    """fixed_params must be honored on the WITH-candidates path too (not only
    the no-candidates fallback), and without needing a separate post-hoc
    apply_fixed_params pass: build_distributions' own fixed_params handling
    covers both iqr=True and iqr=False identically."""
    model = _svm_model()
    candidates = [{"params": {"clf__C": 1.0}}, {"params": {"clf__C": 5.0}}]
    dist, _ = resolve_distributions(
        model,
        prior_candidates=candidates,
        top_k=None,
        iqr=False,
        fixed_params={"clf__C": 42.0},
    )
    assert dist["clf__C"] == [42.0], "fixed_params must pin the param even when prior candidates exist"


def test_resolve_distributions_clip_ranges_overrides_iqr_derived_range():
    violations: list[str] = []
    model = _svm_model()
    candidates = [{"params": {"clf__C": 1.0}, "score": 0.9}, {"params": {"clf__C": 2.0}, "score": 0.8}]
    dist, summary = resolve_distributions(
        model,
        prior_candidates=candidates,
        top_k=None,
        iqr=True,
        clip_ranges={"clf__C": (0.1, 10.0)},
    )
    with checked(violations, "clip_ranges_override_still_rvs_capable"):
        if not (hasattr(dist["clf__C"], "rvs")):
            violations.append("clip_ranges_override_still_rvs_capable: a clip_ranges override must still be an rvs-capable distribution")
    with checked(violations, "clip_ranges_override_labeled_clipped"):
        if not ("clipped" in summary["clf__C"]):
            violations.append("clip_ranges_override_labeled_clipped: a clip_ranges override must be labeled 'clipped' in the summary")

    if violations:
        raise AssertionError(
            f"Validation def resolve_distributions_clip_ranges_overrides_iqr_derived_range failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_distributions_proposed_bounds_then_clip_ranges_wins():
    """An explicit --clip_ranges always wins over a proposed_bounds file for the
    same param: clip_ranges is merged in second, so it's the one that survives
    the {**proposed_bounds, **clip_ranges} merge."""
    violations: list[str] = []
    model = _svm_model()
    candidates = [{"params": {"clf__C": 1.0}, "score": 0.9}]
    dist, summary = resolve_distributions(
        model,
        prior_candidates=candidates,
        top_k=None,
        iqr=True,
        proposed_bounds={"clf__C": (1.0, 2.0)},
        clip_ranges={"clf__C": (0.1, 10.0)},
    )
    with checked(violations, "when_both_proposed_bounds_clip_ranges"):
        if not ("clipped" in summary["clf__C"]):
            violations.append("when_both_proposed_bounds_clip_ranges: when both proposed_bounds and clip_ranges cover the same param, clip_ranges "
                "(the more specific, explicit instruction) must be the one applied")
    with checked(violations, "applied_range_clip_ranges_0_1_10_0_not"):
        if not (dist["clf__C"].args == (0.1, 10.0)):
            violations.append("applied_range_clip_ranges_0_1_10_0_not: the applied range must be clip_ranges' (0.1, 10.0), not proposed_bounds' (1.0, 2.0)")

    if violations:
        raise AssertionError(
            f"Validation def resolve_distributions_proposed_bounds_then_clip_ranges_wins failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_distributions_override_ignored_for_param_not_in_distributions():
    """An override for a param that never appeared in any candidate (so it's
    not in the resolved distributions at all) must be silently ignored, not
    inject a new, unrelated search axis."""
    model = _svm_model()
    candidates = [{"params": {"clf__C": 1.0}}]
    dist, _ = resolve_distributions(
        model,
        prior_candidates=candidates,
        top_k=None,
        iqr=True,
        clip_ranges={"clf__nonexistent_param": (0.1, 10.0)},
    )
    assert "clf__nonexistent_param" not in dist, (
        "an override for a param outside the resolved distributions must be a no-op"
    )


# ── param_distributions ───────────────────────────────────────────────────────


def test_svm_param_distributions_has_expected_keys():
    violations: list[str] = []
    dist = SVMModel(SVMConfig()).param_distributions
    with checked(violations, "svm_param_distributions_include_tfidf"):
        if not ("tfidf__ngram_range" in dist):
            violations.append("svm_param_distributions_include_tfidf: SVM's param_distributions must include tfidf__ngram_range")
    with checked(violations, "svm_param_distributions_include"):
        if not (any("clf__" in k and "C" in k for k in dist)):
            violations.append("svm_param_distributions_include: SVM's param_distributions must include a classifier C parameter")

    if violations:
        raise AssertionError(
            f"Validation def svm_param_distributions_has_expected_keys failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_complement_nb_param_distributions_sublinear_tf_false_only():
    dist = ComplementNBModel(ComplementNBConfig()).param_distributions
    assert dist.get("tfidf__sublinear_tf") == [False], (
        "ComplementNB's param_distributions must restrict sublinear_tf to [False] only"
    )


# ── param_grid_narrow + TUPLE_PARAMS ─────────────────────────────────────────


def test_param_grid_narrow_svm_returns_dict():
    violations: list[str] = []
    best = {
        "tfidf__ngram_range": (1, 2),
        "clf__estimator__C": 1.0,
        "tfidf__max_features": 50_000,
        "tfidf__min_df": 2,
        "tfidf__sublinear_tf": True,
    }
    grid = SVMModel(SVMConfig()).param_grid_narrow(best, step=1)
    with checked(violations, "param_grid_narrow_return_dict"):
        if not (isinstance(grid, dict)):
            violations.append("param_grid_narrow_return_dict: param_grid_narrow must return a dict")
    with checked(violations, "narrowed_grid_still_include_tfidf_ngram"):
        if not ("tfidf__ngram_range" in grid):
            violations.append("narrowed_grid_still_include_tfidf_ngram: the narrowed grid must still include tfidf__ngram_range")

    if violations:
        raise AssertionError(
            f"Validation def param_grid_narrow_svm_returns_dict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── run_phase - integration on synthetic data ────────────────────────────────


def test_run_phase_returns_phase_result():
    """run_phase on 200 samples must return a PhaseResult with a float best_score."""
    violations: list[str] = []
    texts, labels = _synthetic_data(n=200, n_classes=3)
    model = SVMModel(SVMConfig(max_features=500, min_df=1))
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    phase_cfg = build_phase_cfg(
        model,
        cv,
        n_iter=2,
        seed=42,
        tag="test | SVMModel",
        # some param combos produce empty vocab on tiny data; treat as 0
        error_score=0.0,
    )
    result, elapsed = run_phase(texts, labels, phase_cfg)
    with checked(violations, "f1_macro_score_lie_within_0_1"):
        if not (0.0 <= result.best_score <= 1.0):
            violations.append("f1_macro_score_lie_within_0_1: an f1_macro score must lie within [0, 1]")
    with checked(violations, "phaseresult_phase_echo_phaseconfig_phase"):
        if not (result.phase == 1):
            violations.append("phaseresult_phase_echo_phaseconfig_phase: PhaseResult.phase must echo the PhaseConfig.phase passed in")
    with checked(violations, "run_phase_report_positive_elapsed_time"):
        if not (elapsed > 0):
            violations.append("run_phase_report_positive_elapsed_time: run_phase must report a positive elapsed time")

    if violations:
        raise AssertionError(
            f"Validation def run_phase_returns_phase_result failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_run_phase_logreg_completes():
    """LogRegModelSAGA run_phase must not raise on small data."""
    texts, labels = _synthetic_data(n=150, n_classes=3)
    model = LogRegModelSAGA(LogRegSAGAConfig(max_features=300, min_df=1))
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=0)
    phase_cfg = build_phase_cfg(
        model, cv, n_iter=2, seed=0, tag="test | LogReg"
    )
    result, _ = run_phase(texts, labels, phase_cfg)
    assert isinstance(result.best_score, float), "run_phase must complete on LogRegModelSAGA and produce a float best_score"


def test_run_phase_refit_true_uses_best_score_attr():
    """With refit=True (tf3) the search refits via the select_best_index callable;
    sklearn sets best_index_/best_params_ for that but NOT best_score_, so run_phase
    must derive the score from cv_results_ at best_index_ (regression: tf3 crashed
    with AttributeError on best_score_)."""
    violations: list[str] = []
    texts, labels = _synthetic_data(n=150, n_classes=3)
    model = LogRegModelSAGA(LogRegSAGAConfig(max_features=300, min_df=1))
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=0)
    phase_cfg = build_phase_cfg(
        model,
        cv,
        n_iter=2,
        seed=0,
        refit=True,
        tag="test | LogReg refit",
        # some param combos produce empty vocab on tiny data; treat as 0
        error_score=0.0,
    )
    result, _ = run_phase(texts, labels, phase_cfg)
    with checked(violations, "refit_true_still_produce_float_best"):
        if not (isinstance(result.best_score, float)):
            violations.append("refit_true_still_produce_float_best: refit=True must still produce a float best_score, read off cv_results_")
    with checked(violations, "refit_true_still_produce_dict_best"):
        if not (isinstance(result.best_params, dict)):
            violations.append("refit_true_still_produce_dict_best: refit=True must still produce a dict best_params, read off best_params_")

    if violations:
        raise AssertionError(
            f"Validation def run_phase_refit_true_uses_best_score_attr failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── param_grid_narrow - LogReg / ComplementNB ────────────────────────────────


def test_param_grid_narrow_logreg_returns_c_neighbours():
    violations: list[str] = []
    best = {
        "tfidf__ngram_range": (1, 2),
        "tfidf__sublinear_tf": True,
        "tfidf__max_features": 50_000,
        "tfidf__min_df": 2,
        "clf__C": 1.0,
    }
    grid = LogRegModelSAGA(LogRegSAGAConfig()).param_grid_narrow(best, step=1)
    with checked(violations, "narrowed_logreg_grid_include_clf"):
        if not ("clf__C" in grid):
            violations.append("narrowed_logreg_grid_include_clf: the narrowed LogReg grid must include clf__C")
    with checked(violations, "clf_narrowed_grid_entry_list_neighbour"):
        if not (isinstance(grid["clf__C"], list)):
            violations.append("clf_narrowed_grid_entry_list_neighbour: clf__C's narrowed grid entry must be a list of neighbour values")
    with checked(violations, "clf_narrowed_grid_contain_at_least_one"):
        if not (len(grid["clf__C"]) > 0):
            violations.append("clf_narrowed_grid_contain_at_least_one: clf__C's narrowed grid must contain at least one neighbour value")

    if violations:
        raise AssertionError(
            f"Validation def param_grid_narrow_logreg_returns_c_neighbours failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_param_grid_narrow_complement_nb_locks_sublinear_tf_false():
    violations: list[str] = []
    best = {
        "tfidf__ngram_range": (1, 2),
        "tfidf__sublinear_tf": True,  # even if best had True, CNB must force False
        "tfidf__max_features": 50_000,
        "tfidf__min_df": 2,
        "clf__alpha": 0.1,
    }
    grid = ComplementNBModel(ComplementNBConfig()).param_grid_narrow(best, step=1)
    with checked(violations, "complementnb_narrowed_grid_force"):
        if not (grid["tfidf__sublinear_tf"] == [False]):
            violations.append("complementnb_narrowed_grid_force: ComplementNB's narrowed grid must force sublinear_tf to [False] even when 'best' had True")
    with checked(violations, "narrowed_complementnb_grid_include_clf"):
        if not ("clf__alpha" in grid):
            violations.append("narrowed_complementnb_grid_include_clf: the narrowed ComplementNB grid must include clf__alpha")

    if violations:
        raise AssertionError(
            f"Validation def param_grid_narrow_complement_nb_locks_sublinear_tf_false failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── build_distributions(iqr=True) - Phase 2 narrowing ───────────────────────


def test_build_distributions_iqr_bounds_clamped_for_min_df_and_max_df():
    """tfidf__min_df / tfidf__max_df have hard sklearn bounds (0.0-1.0) applied
    on top of the raw IQR range -- exercise both the lower- and upper-bound
    clamps."""
    violations: list[str] = []
    candidates = [
        {"params": {"tfidf__min_df": 0.01, "tfidf__max_df": 0.90}},
        {"params": {"tfidf__min_df": 0.02, "tfidf__max_df": 0.99}},
    ]
    dist, summary = build_distributions(candidates, iqr=True)
    with checked(violations, "tfidf_min_df_get_distribution_entry"):
        if not ("tfidf__min_df" in dist):
            violations.append("tfidf_min_df_get_distribution_entry: tfidf__min_df must get a distribution entry under IQR narrowing")
    with checked(violations, "tfidf_max_df_get_distribution_entry"):
        if not ("tfidf__max_df" in dist):
            violations.append("tfidf_max_df_get_distribution_entry: tfidf__max_df must get a distribution entry under IQR narrowing")
    with checked(violations, "min_df_iqr_clamped_range_summarized_as"):
        if not ("loguniform" in summary["tfidf__min_df"]):
            violations.append("min_df_iqr_clamped_range_summarized_as: min_df's IQR-clamped range must be summarized as loguniform")
    with checked(violations, "max_df_iqr_clamped_range_summarized_as"):
        if not ("loguniform" in summary["tfidf__max_df"]):
            violations.append("max_df_iqr_clamped_range_summarized_as: max_df's IQR-clamped range must be summarized as loguniform")

    if violations:
        raise AssertionError(
            f"Validation def build_distributions_iqr_bounds_clamped_for_min_df_and_max_df failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_distributions_iqr_degenerate_float_iqr_falls_back():
    """Every candidate has the same tiny clf__C value -- the 1e-6 floor clamp
    makes the raw IQR range degenerate (lo >= hi), forcing the min*0.5/max*2.0
    fallback range."""
    violations: list[str] = []
    candidates = [{"params": {"clf__C": 7e-7}} for _ in range(4)]
    dist, summary = build_distributions(candidates, iqr=True)
    with checked(violations, "clf_still_get_distribution_entry_even"):
        if not ("clf__C" in dist):
            violations.append("clf_still_get_distribution_entry_even: clf__C must still get a distribution entry even when the raw IQR range is degenerate")
    with checked(violations, "degenerate_iqr_fall_back_min_0_5_max_2_0"):
        if not ("loguniform" in summary["clf__C"]):
            violations.append("degenerate_iqr_fall_back_min_0_5_max_2_0: a degenerate IQR must fall back to the min*0.5/max*2.0 loguniform range, not raise")

    if violations:
        raise AssertionError(
            f"Validation def build_distributions_iqr_degenerate_float_iqr_falls_back failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_distributions_iqr_fixed_params_pins_value():
    violations: list[str] = []
    candidates = [{"params": {"clf__C": 1.0}}, {"params": {"clf__C": 10.0}}]
    dist, summary = build_distributions(candidates, iqr=True, fixed_params={"clf__C": 5.0})
    with checked(violations, "fixed_params_entry_pin_distribution_that"):
        if not (dist["clf__C"] == [5.0]):
            violations.append("fixed_params_entry_pin_distribution_that: a fixed_params entry must pin the distribution to that single value, ignoring candidates")
    with checked(violations, "pinned_param_labeled_fixed_summary"):
        if not ("fixed" in summary["clf__C"]):
            violations.append("pinned_param_labeled_fixed_summary: a pinned param must be labeled 'fixed' in the summary")

    if violations:
        raise AssertionError(
            f"Validation def build_distributions_iqr_fixed_params_pins_value failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_build_distributions_iqr_drop_params_excluded():
    violations: list[str] = []
    candidates = [{"params": {"clf__C": 1.0, "tfidf__min_df": 2}}]
    dist, summary = build_distributions(candidates, iqr=True, drop_params={"tfidf__min_df"})
    with checked(violations, "dropped_param_excluded_from_distribution"):
        if not ("tfidf__min_df" not in dist):
            violations.append("dropped_param_excluded_from_distribution: a dropped param must be excluded from the distribution dict entirely")
    with checked(violations, "dropped_param_still_labeled_dropped"):
        if not ("dropped" in summary["tfidf__min_df"]):
            violations.append("dropped_param_still_labeled_dropped: a dropped param must still be labeled 'dropped' in the summary")

    if violations:
        raise AssertionError(
            f"Validation def build_distributions_iqr_drop_params_excluded failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize("iqr", [True, False])
def test_build_distributions_excludes_non_pipeline_param_namespaces(iqr):
    """Backfilled bookkeeping rows ('{key}__source' provenance markers, model__pool/
    model__input) and trial__seed all contain '__' but are not Pipeline step params;
    letting them into the search space makes Pipeline.set_params raise inside the
    joblib workers (tf2 cnb / l2-svm crash, 2026-10-01)."""
    violations: list[str] = []
    candidates = [
        {
            "params": {
                "clf__estimator__C": 1.0,
                "tfidf__ngram_range": (1, 2),
                "model__pool": "max",
                "model__input": "full",
                "trial__seed": 7,
                "f1__global__all__m__source": "trial_f1_from_logs",
            }
        },
        {"params": {"clf__estimator__C": 2.0, "tfidf__ngram_range": (1, 1)}},
    ]
    dist, summary = build_distributions(candidates, iqr=iqr)
    with checked(violations, "only_tfidf_clf_keys_may_reach_search"):
        if not (set(dist) == {"clf__estimator__C", "tfidf__ngram_range"}):
            violations.append(f"only_tfidf_clf_keys_may_reach_search: only tfidf__*/clf__* keys may reach the search space, got {sorted(dist)!r}")
    with checked(violations, "log_summary_not_describe_non_pipeline"):
        if not (set(summary) == set(dist)):
            violations.append("log_summary_not_describe_non_pipeline: the log summary must not describe non-pipeline keys either")

    if violations:
        raise AssertionError(
            f"Validation def build_distributions_excludes_non_pipeline_param_namespaces failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── select_best_index ────────────────────────────────────────────────────────


def test_select_best_index_prefers_low_std_over_slightly_higher_mean():
    cv_results = {
        "mean_test_score": [0.85, 0.83],
        "std_test_score": [0.20, 0.02],
    }
    # 0.85-1*0.20=0.65 vs 0.83-1*0.02=0.81 -- index 1 wins on stability
    assert select_best_index(cv_results) == 1, (
        "a lower-mean but much lower-std candidate must win on the stability-adjusted (mean - std) score"
    )


def test_select_best_index_falls_back_to_argmax_when_no_std():
    cv_results = {"mean_test_score": [0.5, 0.9, 0.7]}
    assert select_best_index(cv_results) == 1, (
        "without std_test_score present, selection must fall back to plain argmax of mean_test_score"
    )
