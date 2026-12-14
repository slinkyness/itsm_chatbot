import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.evaluation.scoring import base_scores, compute_uninformed_baseline, evaluate
from tests.conftest import checked

# ── base_scores() ─────────────────────────────────────────────────────────────


def test_base_scores_is_the_macro_scorer_set_with_zero_division_zero():
    """Keys are the METRIC_BASES; a class never predicted scores 0 (not a warning or NaN), and
    a predicted class absent from y_true counts, as sklearn's default labels do."""
    from sklearn.metrics import accuracy_score, f1_score, recall_score

    from src.schema.mlflow_naming import METRIC_BASES

    violations: list[str] = []
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 0, 1, 3, 1])  # class 2 never predicted; 3 is not in y_true
    scores = base_scores(y_true, y_pred)
    expected = {
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    with checked(violations, "keys_are_metric_bases"):
        if tuple(scores) != METRIC_BASES:
            violations.append(f"keys_are_metric_bases: expected {METRIC_BASES}, got {tuple(scores)}")
    for base, value in expected.items():
        with checked(violations, f"{base}_matches_sklearn"):
            if scores[base] != pytest.approx(value) or not isinstance(scores[base], float):
                violations.append(f"{base}_matches_sklearn: expected float {value}, got {scores[base]!r}")
    if violations:
        raise AssertionError(
            f"Validation def base_scores failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── evaluate() ────────────────────────────────────────────────────────────────


def test_evaluate_happy_path_returns_expected_keys():
    violations: list[str] = []
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 1])
    result = evaluate("my-model", y_true, y_pred, log=MagicMock(spec=logging.Logger))

    with checked(violations, "evaluate_echo_back_model_name_was_given"):
        if not (result["model"] == "my-model"):
            violations.append("evaluate_echo_back_model_name_was_given: evaluate() must echo back the model name it was given")
    with checked(violations, "accuracy_valid_probability_scale_metric"):
        if not (0.0 <= result["accuracy"] <= 1.0):
            violations.append("accuracy_valid_probability_scale_metric: accuracy must be a valid probability-scale metric")
    with checked(violations, "macro_f1_valid_probability_scale_metric"):
        if not (0.0 <= result["macro_f1"] <= 1.0):
            violations.append("macro_f1_valid_probability_scale_metric: macro_f1 must be a valid probability-scale metric")
    with checked(violations, "weighted_f1_valid_probability_scale"):
        if not (0.0 <= result["weighted_f1"] <= 1.0):
            violations.append("weighted_f1_valid_probability_scale: weighted_f1 must be a valid probability-scale metric")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_happy_path_returns_expected_keys failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_with_label_vocab_does_not_raise():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    result = evaluate(
        "m",
        y_true,
        y_pred,
        label_vocab={0: "billing", 1: "technical"},
        log=MagicMock(spec=logging.Logger),
    )
    assert result["model"] == "m", "evaluate() must not raise when a label_vocab is supplied for a subset of classes"


def test_evaluate_without_label_vocab_uses_none_target_names():
    y_true = np.array([0, 1])
    y_pred = np.array([0, 1])
    log = MagicMock(spec=logging.Logger)
    result = evaluate("m", y_true, y_pred, label_vocab=None, log=log)

    violations: list[str] = []
    with checked(violations, "perfect_prediction_accuracy"):
        if result["accuracy"] != 1.0:
            violations.append(
                f"perfect_prediction_accuracy: a perfect prediction must score accuracy 1.0, "
                f"got {result['accuracy']!r}"
            )
    with checked(violations, "report_is_logged"):
        log.info.assert_called()

    if violations:
        raise AssertionError(
            f"Validation def evaluate failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_single_class_does_not_raise():
    # zero_division=0 guard must prevent sklearn's UndefinedMetricWarning from
    # becoming a crash when only one class is present.
    violations: list[str] = []
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 0, 0])
    result = evaluate("m", y_true, y_pred, log=MagicMock(spec=logging.Logger))
    with checked(violations, "single_class_perfect_prediction_score"):
        if not (result["accuracy"] == 1.0):
            violations.append("single_class_perfect_prediction_score: a single-class perfect prediction must score accuracy 1.0")
    with checked(violations, "single_class_perfect_prediction_not"):
        if not (result["macro_f1"] == 1.0):
            violations.append("single_class_perfect_prediction_not: a single-class perfect prediction must not crash on undefined-metric zero_division and must score macro_f1 1.0")

    if violations:
        raise AssertionError(
            f"Validation def evaluate_single_class_does_not_raise failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_evaluate_empty_arrays_raises_value_error():
    # Documents current fragility: evaluate() does not guard against empty
    # input -- sklearn's metric functions raise directly.
    with pytest.raises(ValueError):
        evaluate("m", np.array([]), np.array([]), log=MagicMock(spec=logging.Logger))


# ── compute_uninformed_baseline() ───────────────────────────────────────────────


def test_compute_uninformed_baseline_known_counts():
    violations: list[str] = []
    y_true = np.array([0] * 70 + [1] * 20 + [2] * 10)
    result = compute_uninformed_baseline(y_true)
    with checked(violations, "majority_accuracy_max_counts_sum_counts"):
        if not (result["majority_accuracy"] == pytest.approx(0.7)):
            violations.append("majority_accuracy_max_counts_sum_counts: majority_accuracy must be max(counts)/sum(counts)")
    with checked(violations, "random_macro_f1_1_for_distinct_classes"):
        if not (result["random_macro_f1"] == pytest.approx(1.0 / 3)):
            violations.append("random_macro_f1_1_for_distinct_classes: random_macro_f1 must be 1/K for K distinct classes")

    if violations:
        raise AssertionError(
            f"Validation def compute_uninformed_baseline_known_counts failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compute_uninformed_baseline_single_class():
    violations: list[str] = []
    y_true = np.array([0, 0, 0, 0])
    result = compute_uninformed_baseline(y_true)
    with checked(violations, "single_class_split_trivially_100"):
        if not (result["majority_accuracy"] == 1.0):
            violations.append("single_class_split_trivially_100: a single-class split is trivially 100% majority-accuracy")
    with checked(violations, "single_class_split_has_1_random_macro_f1"):
        if not (result["random_macro_f1"] == 1.0):
            violations.append("single_class_split_has_1_random_macro_f1: a single-class split has K=1, so random_macro_f1 = 1/1")

    if violations:
        raise AssertionError(
            f"Validation def compute_uninformed_baseline_single_class failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compute_uninformed_baseline_random_macro_f1_ignores_imbalance():
    # The closed-form result (mean of class proportions = 1/K) is independent
    # of how skewed the distribution is -- only the number of distinct classes
    # matters. A near-degenerate 3-class split should still give 1/3, same as
    # a balanced 3-class split.
    violations: list[str] = []
    balanced = np.array([0, 1, 2] * 10)
    skewed = np.array([0] * 97 + [1] * 2 + [2] * 1)
    with checked(violations, "random_guesser_macro_f1_over_3_classes_1"):
        if not (compute_uninformed_baseline(balanced)["random_macro_f1"] == pytest.approx(1.0 / 3)):
            violations.append("random_guesser_macro_f1_over_3_classes_1: a random guesser's macro-F1 over 3 classes is 1/3")
    with checked(violations, "random_baseline_macro_f1_ignore_class"):
        if not (compute_uninformed_baseline(skewed)["random_macro_f1"] == pytest.approx(1.0 / 3)):
            violations.append("random_baseline_macro_f1_ignore_class: the random baseline's macro-F1 must ignore class imbalance")
    # But majority_accuracy does track the skew, unlike random_macro_f1.
    with checked(violations, "majority_baseline_profit_from_imbalance"):
        if not (compute_uninformed_baseline(skewed)["majority_accuracy"] > compute_uninformed_baseline(balanced)["majority_accuracy"]):
            violations.append("majority_baseline_profit_from_imbalance: the majority baseline must profit from imbalance")

    if violations:
        raise AssertionError(
            f"Validation def compute_uninformed_baseline_random_macro_f1_ignores_imbalance failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── head_test_metrics() ───────────────────────────────────────────────────────


def _tf4_reference_metrics(pipeline, head, texts, y_true, langs, lang_labels):
    """tf4's per-head test metrics as TF4Stage.run computed them before head_test_metrics:
    each language subset predicted again, unknown ids named lang_<id>."""
    # pylint: disable=import-outside-toplevel
    from sklearn.metrics import f1_score

    from src.schema.mlflow_naming import metric_key

    y_pred = pipeline.predict(texts)
    scores = evaluate(name=f"tfidf/{head}", y_true=y_true, y_pred=y_pred)
    baseline = compute_uninformed_baseline(y_true)
    out = {
        metric_key("f1", head): float(scores["macro_f1"]),
        metric_key("f1", head, agg="w"): float(scores["weighted_f1"]),
        metric_key("accuracy", head): float(scores["accuracy"]),
        metric_key("accuracy", head, agg="bm"): baseline["majority_accuracy"],
        metric_key("f1", head, agg="br"): baseline["random_macro_f1"],
    }
    for lang_id in np.unique(langs):
        mask = langs == lang_id
        if mask.sum() < 2:
            continue
        lang = lang_labels.get(int(lang_id), f"lang_{lang_id}")
        out[metric_key("f1", head, lang)] = float(
            f1_score(
                y_true[mask],
                pipeline.predict([t for t, m in zip(texts, mask) if m]),
                average="macro",
                zero_division=0,
            )
        )
        lang_baseline = compute_uninformed_baseline(y_true[mask])
        out[metric_key("accuracy", head, lang, "bm")] = lang_baseline["majority_accuracy"]
        out[metric_key("f1", head, lang, "br")] = lang_baseline["random_macro_f1"]
    return out, y_pred


def test_head_test_metrics_matches_tf4_per_subset_path():
    # pylint: disable=import-outside-toplevel
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from src.config.etl import GLOBAL_LANG_VOCAB
    from src.evaluation.scoring import head_test_metrics

    violations: list[str] = []
    rng = np.random.default_rng(0)
    words = ["disk", "network", "login", "printer", "error", "slow", "crash", "mail"]
    n = 60
    y = rng.integers(0, 3, size=n)
    texts = [" ".join(rng.choice(words, size=5)) + f" class{c}" * int(rng.random() < 0.7) for c in y]
    # en, de, es, and a language with one row (below the 2-row floor)
    langs = np.array([0] * 25 + [1] * 25 + [2] * 9 + [3], dtype=np.int64)
    # the same rows with one language outside the vocabulary
    unknown = max(GLOBAL_LANG_VOCAB) + 7
    langs_unknown = np.where(langs == 2, unknown, langs)
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=200))])
    pipeline.fit(texts[:40], y[:40])
    head = "priority"
    expected, y_pred = _tf4_reference_metrics(pipeline, head, texts, y, langs, GLOBAL_LANG_VOCAB)
    got = head_test_metrics(f"tfidf/{head}", head, y, y_pred, langs, GLOBAL_LANG_VOCAB)

    with checked(violations, "tf4_keys_unchanged"):
        if set(got) != set(expected):
            violations.append(
                "tf4_keys_unchanged: slicing must log the per-subset path's metric names, "
                f"missing {sorted(set(expected) - set(got))}, extra {sorted(set(got) - set(expected))}"
            )
    with checked(violations, "tf4_values_unchanged"):
        diff = {k: (got[k], v) for k, v in expected.items() if k in got and got[k] != pytest.approx(v)}
        if diff:
            violations.append(f"tf4_values_unchanged: slicing y_pred must give the per-subset values, got {diff}")
    with checked(violations, "unknown_language_raises_as_before"):
        # MetricKey has no name for lang_<id>, so the per-subset path raised on it too
        outcomes = []
        for compute in (
            lambda: _tf4_reference_metrics(pipeline, head, texts, y, langs_unknown, GLOBAL_LANG_VOCAB),
            lambda: head_test_metrics(f"tfidf/{head}", head, y, y_pred, langs_unknown, GLOBAL_LANG_VOCAB),
        ):
            try:
                compute()
                outcomes.append(None)
            except ValueError:
                outcomes.append(ValueError)
        if outcomes[0] is not outcomes[1]:
            violations.append(
                f"unknown_language_raises_as_before: per-subset path gave {outcomes[0]}, "
                f"head_test_metrics {outcomes[1]}"
            )
    with checked(violations, "raw_test_mode_drops_baselines_and_unknown_languages"):
        raw = head_test_metrics(
            f"tfidf/{head}", head, y, y_pred, langs_unknown, GLOBAL_LANG_VOCAB,
            baselines=False, skip_unknown_lang=True,
        )
        es = GLOBAL_LANG_VOCAB[2]
        wanted = {
            k: v
            for k, v in expected.items()
            if not k.endswith(("__bm", "__br")) and f"__{es}__" not in k
        }
        if set(raw) != set(wanted) or raw != pytest.approx(wanted):
            violations.append(
                "raw_test_mode_drops_baselines_and_unknown_languages: expected the tf4 scores "
                f"without baselines or the unknown language, got keys {sorted(raw)}"
            )

    if violations:
        raise AssertionError(
            f"Validation def head_test_metrics_matches_tf4_per_subset_path failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
