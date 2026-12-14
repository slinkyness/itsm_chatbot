"""Tests for src/tracking/model_footprint.py -- the param-count/artefact-size
helpers the cost and deployment metrics and
eda/cost_report.py share.
"""

from unittest.mock import MagicMock

import numpy as np
import torch

from src.tracking import model_footprint


def test_torch_param_count_sums_every_parameter():
    model = torch.nn.Linear(4, 2, bias=True)  # 4*2 weight + 2 bias = 10
    assert model_footprint.torch_param_count(model) == 10, (
        "a Linear(4, 2) has 4*2 weights + 2 biases = 10 params"
    )


def test_sklearn_param_count_sums_coef_and_intercept_across_steps():
    step = MagicMock(spec=["coef_", "intercept_"])
    step.coef_ = np.zeros((3, 5))  # 15
    step.intercept_ = np.zeros(3)  # 3
    pipeline = MagicMock()
    pipeline.named_steps = {"clf": step}
    assert model_footprint.sklearn_param_count(pipeline) == 18, (
        "coef_ (3x5) and intercept_ (3) must be summed: 18 params"
    )


def test_sklearn_param_count_unwraps_calibrated_classifiers():
    base = MagicMock(spec=["coef_", "intercept_"])
    base.coef_ = np.zeros((2, 4))  # 8
    base.intercept_ = np.zeros(2)  # 2
    calibrated = MagicMock(spec=["estimator"])
    calibrated.estimator = base
    step = MagicMock(spec=["calibrated_classifiers_"])
    step.calibrated_classifiers_ = [calibrated]
    pipeline = MagicMock()
    pipeline.named_steps = {"clf": step}
    assert model_footprint.sklearn_param_count(pipeline) == 10, (
        "a calibrated classifier must be unwrapped to its estimator's 8 + 2 params"
    )


def test_sklearn_param_count_unwraps_convergence_tracking():
    base = MagicMock(spec=["coef_", "intercept_"])
    base.coef_ = np.zeros((3, 4))  # 12
    base.intercept_ = np.zeros(3)  # 3
    step = MagicMock(spec=["wrapped_"])  # tfidf_model.ConvergenceTracking: no coef_ of its own
    step.wrapped_ = base
    pipeline = MagicMock()
    pipeline.named_steps = {"clf": step}
    assert model_footprint.sklearn_param_count(pipeline) == 15, (
        "a ConvergenceTracking step must be unwrapped to its fitted estimator's 12 + 3 params"
    )


def test_sklearn_param_count_returns_zero_for_unintrospectable_estimator():
    step = MagicMock(spec=[])  # no coef_/intercept_/etc attributes at all
    pipeline = MagicMock()
    pipeline.named_steps = {"clf": step}
    assert model_footprint.sklearn_param_count(pipeline) == 0, (
        "an estimator with nothing to introspect must count 0, not raise"
    )


def test_artefact_bytes_returns_file_size(tmp_path):
    p = tmp_path / "model.pkl"
    p.write_bytes(b"x" * 42)
    assert model_footprint.artefact_bytes(p) == 42, "artefact_bytes must be the file's size on disk"


def test_artefact_bytes_raises_oserror_for_missing_file(tmp_path):
    import pytest

    with pytest.raises(OSError):
        model_footprint.artefact_bytes(tmp_path / "missing.pkl")
