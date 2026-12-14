"""Tests for src/evaluation/model_test_scoring.py's _eval_metric_names.

B1/B2 regression: uh4's evaluate_ensemble_on_test merges accumulate_lang_metrics'
per-language f1/accuracy/recall keys into the same metrics dict it hands to
_eval_metric_names: these are real shapes that function must accept (previously it
raised on any non-"all"-lang key), not a mocked evaluator's stand-in.
"""

from src.evaluation.model_test_scoring import _eval_metric_names
from src.schema.mlflow_naming import MetricKey
from src.schema.mlflow_naming import TestMetricKey as MlflowTestMetricKey


def test_eval_metric_names_accepts_language_unscoped_aggregate():
    """The pre-existing happy path: a plain f1__<head>__all__m key must still scope
    cleanly to test__f1__<head>__all__m."""
    metrics = {"f1__priority__all__m": 0.72}
    out = _eval_metric_names(metrics)
    assert out == {"test__f1__priority__all__m": 0.72}, (
        f"a language-unscoped aggregate must become a test__ metric for language all, got {out!r}"
    )


def test_eval_metric_names_accepts_real_ensemble_output_shape():
    """B1: evaluate_ensemble_on_test's real output shape: an "all"-scoped aggregate
    plus per-language keys from accumulate_lang_metrics: must not raise. Previously
    _eval_metric_names rejected any key whose lang slot wasn't "all", which crashed
    uh4 immediately after scoring (uncaught, outside any try/except)."""
    metrics = {
        str(MetricKey("f1", "priority", "all", "m")): 0.70,
        str(MetricKey("f1", "priority", "de", "m")): 0.65,
        str(MetricKey("f1", "priority", "en", "m")): 0.75,
    }
    out = _eval_metric_names(metrics)
    assert out == {
        str(MlflowTestMetricKey(MetricKey("f1", "priority", "all", "m"))): 0.70,
        str(MlflowTestMetricKey(MetricKey("f1", "priority", "de", "m"))): 0.65,
        str(MlflowTestMetricKey(MetricKey("f1", "priority", "en", "m"))): 0.75,
    }, f"every per-language key must become a test__ metric, got {out!r}"


def test_eval_metric_names_accepts_accuracy_and_recall_bases():
    """B2: sh4/uh4 must also be able to log per-language accuracy/recall, not just
    f1: _eval_metric_names must accept all three canonical metric bases."""
    metrics = {
        str(MetricKey("f1", "priority", "de", "m")): 0.65,
        str(MetricKey("accuracy", "priority", "de", "m")): 0.80,
        str(MetricKey("recall", "priority", "de", "m")): 0.60,
    }
    out = _eval_metric_names(metrics)
    assert set(out) == {
        str(MlflowTestMetricKey(MetricKey("f1", "priority", "de", "m"))),
        str(MlflowTestMetricKey(MetricKey("accuracy", "priority", "de", "m"))),
        str(MlflowTestMetricKey(MetricKey("recall", "priority", "de", "m"))),
    }, f"f1, accuracy and recall bases must all be accepted, got {sorted(out)}"


def test_eval_metric_names_rejects_unparseable_key():
    """A key outside the canonical {base}__{head}__{lang}__{agg} contract (e.g. a
    dist__ diagnostic key that slipped through) must still raise, not be coerced."""
    try:
        _eval_metric_names({"dist__label_priority_0": 12.0})
    except ValueError:
        pass
    else:
        raise AssertionError("an unparseable/non-metric-base key must raise ValueError")
