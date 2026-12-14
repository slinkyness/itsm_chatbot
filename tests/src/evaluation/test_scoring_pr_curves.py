import logging
import re
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluation import scoring_pr_curves
from src.evaluation.scoring_pr_curves import compute_macro_pr, plot_pr_curve
from src.schema.mlflow_naming import TestMetricKey as _Key
from tests.conftest import checked


def _scores(y, k, rng, sharp=3.0):
    logits = rng.normal(size=(len(y), k))
    logits[np.arange(len(y)), y] += sharp
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def test_perfect_scores_give_unit_auc():
    violations: list[str] = []
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[y]
    res = scoring_pr_curves.compute_head_pr("type", y, proba)
    with checked(violations, "perfect_scores_give_pr_auc_1"):
        if not (res.macro_pr_auc == pytest.approx(1.0, abs=1e-3)):
            violations.append(f"perfect_scores_give_pr_auc_1: perfect scores must give PR-AUC 1, got {res.macro_pr_auc}")
    with checked(violations, "every_present_class_get_pr_auc"):
        if not (set(res.per_class_pr_auc) == {0, 1, 2}):
            violations.append(f"every_present_class_get_pr_auc: every present class must get a PR-AUC, got {sorted(res.per_class_pr_auc)}")

    if violations:
        raise AssertionError(
            f"Validation def perfect_scores_give_unit_auc failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_macro_auc_tracks_sklearn_average_precision():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=400)
    proba = _scores(y, 4, rng, sharp=1.5)
    res = scoring_pr_curves.compute_head_pr("queue", y, proba)
    ap = np.mean([average_precision_score(y == c, proba[:, c]) for c in range(4)])
    assert res.macro_pr_auc == pytest.approx(ap, abs=0.03), (
        f"macro PR-AUC must track sklearn's average precision, got {res.macro_pr_auc} vs {ap}"
    )


def test_absent_class_and_noncontiguous_ids_use_the_right_columns():
    # class 1 never occurs; ids {0, 2, 3} must read proba columns 0, 2, 3 (not 0, 1, 2)
    violations: list[str] = []
    rng = np.random.default_rng(1)
    y = rng.choice([0, 2, 3], size=300)
    proba = _scores(y, 4, rng)
    res = scoring_pr_curves.compute_head_pr("l2", y, proba)
    with checked(violations, "absent_class_skipped_non_contiguous_ids"):
        if not (set(res.per_class_pr_auc) == {0, 2, 3}):
            violations.append("absent_class_skipped_non_contiguous_ids: an absent class must be skipped and non-contiguous ids kept, got "
                f"{sorted(res.per_class_pr_auc)}")
    with checked(violations, "right_score_columns_used_giving_high_auc"):
        if not (res.macro_pr_auc > 0.8):
            violations.append(f"right_score_columns_used_giving_high_auc: the right score columns must be used, giving a high AUC, got {res.macro_pr_auc}")

    if violations:
        raise AssertionError(
            f"Validation def absent_class_and_noncontiguous_ids_use_the_right_columns failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_two_class_head_does_not_crash():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=100)
    res = scoring_pr_curves.compute_head_pr("priority", y, _scores(y, 2, rng))
    assert 0.5 < res.macro_pr_auc <= 1.0, (
        f"a two-class head must give a valid AUC, got {res.macro_pr_auc}"
    )


def test_language_slices_are_gated_and_labelled():
    violations: list[str] = []
    rng = np.random.default_rng(3)
    y = np.tile(np.arange(3), 40)
    proba = _scores(y, 3, rng)
    langs = np.where(np.arange(len(y)) % 2 == 0, 0, 1)
    langs[:2] = 9  # a 2-row slice with fewer rows than classes: skipped
    res = scoring_pr_curves.compute_head_pr("type", y, proba, langs, {0: "en", 1: "de", 9: "xx"})
    with checked(violations, "only_languages_above_size_gate_may_get"):
        if not (set(res.lang_pr_aucs) == {"en", "de"}):
            violations.append(f"only_languages_above_size_gate_may_get: only languages above the size gate may get a slice, got {sorted(res.lang_pr_aucs)}")
    with checked(violations, "every_language_slice_valid_auc"):
        if not (all(0.0 < v <= 1.0 for v in res.lang_pr_aucs.values())):
            violations.append(f"every_language_slice_valid_auc: every language slice must be a valid AUC, got {res.lang_pr_aucs!r}")

    if violations:
        raise AssertionError(
            f"Validation def language_slices_are_gated_and_labelled failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_single_class_and_shape_mismatch_raise():
    violations: list[str] = []
    with checked(violations, "raises_valueerror"):
        try:
            scoring_pr_curves.compute_head_pr("h", np.zeros(5, dtype=int), np.ones((5, 2)))
        except ValueError as raised:
            if not re.search('two classes', str(raised)):
                violations.append(f"raises_valueerror: raised ValueError, but the message must match {'two classes'!r}, got {raised!r}")
        else:
            violations.append("raises_valueerror: must raise ValueError, returned normally")
    with checked(violations, "raises_valueerror_2"):
        try:
            scoring_pr_curves.compute_head_pr("h", np.array([0, 1]), np.ones((3, 2)))
        except ValueError as raised:
            if not re.search('does not match', str(raised)):
                violations.append(f"raises_valueerror_2: raised ValueError, but the message must match {'does not match'!r}, got {raised!r}")
        else:
            violations.append("raises_valueerror_2: must raise ValueError, returned normally")

    if violations:
        raise AssertionError(
            f"Validation def single_class_and_shape_mismatch_raise failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_metric_names_follow_the_schema():
    violations: list[str] = []
    rng = np.random.default_rng(4)
    y = np.tile(np.arange(3), 30)
    res = scoring_pr_curves.compute_head_pr(
        "queue", y, _scores(y, 3, rng), np.arange(len(y)) % 2, {0: "en", 1: "de"}
    )
    metrics = scoring_pr_curves.pr_metrics(res)
    with checked(violations, "pr_auc_metrics_follow_naming_schema"):
        if not (set(metrics) == {
                "test__pr_auc__queue__all__m",
                "test__pr_auc__queue__en__m",
                "test__pr_auc__queue__de__m",
            }):
            violations.append(f"pr_auc_metrics_follow_naming_schema: the PR-AUC metrics must follow the naming schema, got {sorted(metrics)}")
    with checked(violations, "every_metric_name_parse_as_metrickey"):
        if not (all(_Key.parse(k) is not None for k in metrics)):
            violations.append("every_metric_name_parse_as_metrickey: every metric name must parse as a MetricKey")

    if violations:
        raise AssertionError(
            f"Validation def metric_names_follow_the_schema failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_content_hash_is_stable_and_sensitive(tmp_path):
    violations: list[str] = []
    y = np.array([0, 1, 2, 1])
    p = np.eye(3)[y].astype(np.float32)
    h = scoring_pr_curves.content_hash(y, p)
    with checked(violations, "content_hash_stable_10_characters"):
        if not (h == scoring_pr_curves.content_hash(y, p.copy()) and len(h) == 10):
            violations.append(f"content_hash_stable_10_characters: the content hash must be stable and 10 characters, got {h!r}")
    with checked(violations, "content_hash_change_with_scores"):
        if not (h != scoring_pr_curves.content_hash(y, p[::-1].copy())):
            violations.append("content_hash_change_with_scores: the content hash must change with the scores")
    path = scoring_pr_curves.figure_path("multi_lang", "type", "xlmr", h, tmp_path)
    with checked(violations, "figure_name_carry_corpus_head_family"):
        if not (path.name == f"multi_lang_type_xlmr_pr_curve_{h}.png"):
            violations.append(f"figure_name_carry_corpus_head_family: the figure name must carry corpus, head, family and hash, got {path.name!r}")

    if violations:
        raise AssertionError(
            f"Validation def content_hash_is_stable_and_sensitive failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_write_figure_creates_png(tmp_path):
    rng = np.random.default_rng(5)
    y = np.tile(np.arange(3), 30)
    res = scoring_pr_curves.compute_head_pr(
        "type", y, _scores(y, 3, rng), np.arange(len(y)) % 2, {0: "en", 1: "de"}
    )
    out = scoring_pr_curves.write_figure(res, "t", tmp_path / "sub" / "a.png")
    assert out.exists() and out.stat().st_size > 0, "write_figure must create a non-empty PNG"


def test_head_results_skips_heads_without_proba():
    y = np.array([0, 1, 0, 1])
    preds = {
        "type": {"y_true": y, "y_pred": y},
        "queue": {"y_true": y, "y_pred": y, "proba": np.eye(2)[y]},
    }
    out = scoring_pr_curves.head_results(preds, "multi_lang", lang_labels={})
    # no row_id: overall curve only
    assert set(out) == {"queue"}, f"heads without probabilities must be skipped, got {sorted(out)}"


# ── compute_macro_pr() ────────────────────────────────────────────────────────


def test_compute_macro_pr_two_class():
    rng = np.random.default_rng(0)
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_score = rng.random((6, 2))
    classes = np.array([0, 1])

    compute_macro_pr(y_true, y_score, classes)


def test_compute_macro_pr_three_class():
    violations: list[str] = []
    rng = np.random.default_rng(1)
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_score = rng.random((9, 3))
    classes = np.array([0, 1, 2])

    _, _, macro_pr_auc, per_class_auc = compute_macro_pr(y_true, y_score, classes)
    with checked(violations, "per_class_auc_have_one_entry_per_class"):
        if not (len(per_class_auc) == 3):
            violations.append("per_class_auc_have_one_entry_per_class: per_class_auc must have one entry per class")
    with checked(violations, "macro_pr_auc_valid_non_negative_area"):
        if not (macro_pr_auc >= 0.0):
            violations.append("macro_pr_auc_valid_non_negative_area: macro_pr_auc must be a valid non-negative area-under-curve value")

    if violations:
        raise AssertionError(
            f"Validation def compute_macro_pr_three_class failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compute_macro_pr_n_points_boundary_two():
    # sklearn's auc() needs >= 2 points on the recall grid -- n_points=2 is the
    # true practical minimum (see the documented n_points=1 gap below).
    violations: list[str] = []
    y_true = np.array([0, 1, 2, 0])
    y_score = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.1, 0.7], [0.6, 0.3, 0.1]])
    classes = np.array([0, 1, 2])

    recall_grid, mean_precision, macro_pr_auc, _ = compute_macro_pr(
        y_true, y_score, classes, n_points=2
    )
    with checked(violations, "points_2_produce_recall_grid_exactly_2"):
        if not (recall_grid.shape == (2,)):
            violations.append("points_2_produce_recall_grid_exactly_2: n_points=2 must produce a recall grid of exactly 2 points")
    with checked(violations, "points_2_produce_mean_precision"):
        if not (mean_precision.shape == (2,)):
            violations.append("points_2_produce_mean_precision: n_points=2 must produce mean precision interpolated at 2 points")

    if violations:
        raise AssertionError(
            f"Validation def compute_macro_pr_n_points_boundary_two failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.xfail(
    strict=True,
    reason="Gap: n_points=1 crashes compute_macro_pr — "
    "sklearn.metrics.auc requires at least 2 points on the recall grid",
)
def test_compute_macro_pr_n_points_one_known_gap():
    y_true = np.array([0, 1, 2, 0])
    y_score = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.1, 0.7], [0.6, 0.3, 0.1]])
    classes = np.array([0, 1, 2])

    compute_macro_pr(y_true, y_score, classes, n_points=1)


def test_compute_macro_pr_class_with_zero_positive_samples_does_not_crash():
    # class 2 never appears in y_true -- the interpolation must not NaN/crash.
    violations: list[str] = []
    y_true = np.array([0, 1, 0, 1])
    y_score = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1]])
    classes = np.array([0, 1, 2])

    _, mean_precision, macro_pr_auc, per_class_auc = compute_macro_pr(y_true, y_score, classes)
    with checked(violations, "class_with_zero_positive_samples_not"):
        if not (not np.isnan(mean_precision).any()):
            violations.append("class_with_zero_positive_samples_not: a class with zero positive samples must not poison mean_precision with NaN")
    with checked(violations, "class_with_zero_positive_samples_still"):
        if not (2 in per_class_auc):
            violations.append("class_with_zero_positive_samples_still: a class with zero positive samples must still get a per_class_auc entry")

    if violations:
        raise AssertionError(
            f"Validation def compute_macro_pr_class_with_zero_positive_samples_does_not_crash failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── plot_pr_curve() ───────────────────────────────────────────────────────────


def _make_pr_curve_inputs():
    # lang 0 ("en"): 3 samples, all 3 classes present -> PR curve computed
    # lang 1 ("de"): 1 sample only -> skipped (insufficient samples)
    # lang 2 ("fr"): 4 samples, single class -> skipped (single-class slice)
    y_true = np.array([0, 1, 2, 1, 0, 0, 0, 0])
    lang_ids = np.array([0, 0, 0, 1, 2, 2, 2, 2])
    lang_labels = {0: "en", 1: "de", 2: "fr"}
    rng = np.random.default_rng(2)
    y_score = rng.random((8, 3))

    model = MagicMock()
    model.predict_proba.return_value = y_score
    return model, y_true, lang_ids, lang_labels


def test_plot_pr_curve_happy_path_with_skip_branches(tmp_path):
    violations: list[str] = []
    model, y_true, lang_ids, lang_labels = _make_pr_curve_inputs()
    out_path = tmp_path / "pr_curve.png"
    log = MagicMock(spec=logging.Logger)

    with patch("src.evaluation.scoring_pr_curves.log", log):
        result = plot_pr_curve(
            model,
            "my-model",
            X_test=[f"t{i}" for i in range(8)],
            y_true=y_true,
            lang_ids=lang_ids,
            lang_labels=lang_labels,
            out_path=out_path,
        )

    with checked(violations, "plot_pr_curve_always_return_these_three"):
        if not (set(result.keys()) == {"macro_pr_auc", "per_class_pr_auc", "per_lang_pr_auc"}):
            violations.append("plot_pr_curve_always_return_these_three: plot_pr_curve must always return these three top-level keys")
    # only "en" (lang 0) has enough samples and >1 class -- "de"/"fr" are skipped
    with checked(violations, "languages_with_too_few_samples_or_single"):
        if not (set(result["per_lang_pr_auc"].keys()) == {"en"}):
            violations.append("languages_with_too_few_samples_or_single: languages with too few samples or a single class must be skipped from per_lang_pr_auc")
    with checked(violations, "pr_module_logs_nothing_itself"):
        # The caller logs schema-named metrics; the module imports mlflow only inside
        # log_run_pr_curves, so plot_pr_curve holds no MLflow reference to call.
        if hasattr(scoring_pr_curves, "mlflow"):
            violations.append("pr_module_logs_nothing_itself: src.evaluation.scoring_pr_curves must not import mlflow at module level")
    with checked(violations, "plot_pr_curve_write_pr_curve_image_out"):
        if not (out_path.exists()):
            violations.append("plot_pr_curve_write_pr_curve_image_out: plot_pr_curve must write the PR curve image to out_path")
    log.warning.assert_any_call("Language %s: only %d test samples — skipping PR curve", "de", 1)
    log.warning.assert_any_call("Language %s: only 1 class in test slice — skipping", "fr")

    if violations:
        raise AssertionError(
            f"Validation def plot_pr_curve_happy_path_with_skip_branches failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_plot_pr_curve_zero_languages_present_guard(tmp_path):
    # Overall y_true has 3 classes only so that some per-language slices exist for the
    # per-language loop this test targets (two classes are covered by
    # test_compute_macro_pr_two_class). Every per-language
    # slice individually fails either the min-sample-count or the
    # min-class-count check -- lang_curves ends up empty and the
    # max(n_langs, 1) guard in the colour-map call must prevent a crash.
    violations: list[str] = []
    model = MagicMock()
    y_true = np.array([0, 1, 2, 0, 0, 0, 0, 0])
    lang_ids = np.array([0, 1, 2, 3, 3, 3, 3, 3])
    # lang 0/1/2: 1 sample each (insufficient, < 3 classes);
    # lang 3: 5 samples, all class 0 (single-class)
    rng = np.random.default_rng(3)
    model.predict_proba.return_value = rng.random((8, 3))
    out_path = tmp_path / "pr_curve_empty.png"

    result = plot_pr_curve(
        model,
        "my-model",
        X_test=[f"t{i}" for i in range(8)],
        y_true=y_true,
        lang_ids=lang_ids,
        lang_labels={0: "en", 1: "de", 2: "fr", 3: "es"},
        out_path=out_path,
    )

    with checked(violations, "when_every_language_fails_sample_class"):
        if not (result["per_lang_pr_auc"] == {}):
            violations.append("when_every_language_fails_sample_class: when every language fails the sample/class-count guard, per_lang_pr_auc must be empty, not crash")
    with checked(violations, "plot_pr_curve_still_write_image_even"):
        if not (out_path.exists()):
            violations.append("plot_pr_curve_still_write_image_even: plot_pr_curve must still write an image even with zero per-language curves")

    if violations:
        raise AssertionError(
            f"Validation def plot_pr_curve_zero_languages_present_guard failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
