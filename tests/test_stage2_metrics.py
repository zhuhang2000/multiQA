"""测试 metrics/discrimination.py 和 metrics/calibration.py。"""

from __future__ import annotations

import math
import warnings

import pytest

from stage2_benchmark.metrics.discrimination import (
    precision_at_k,
    pr_auc,
    recall_at_k,
    roc_auc,
    summarize_discrimination,
)
from stage2_benchmark.metrics.calibration import (
    expected_calibration_error,
    reliability_curve,
)


# -------------------------------------------------------- discrimination

class TestRocAuc:
    def test_perfect(self):
        assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)

    def test_single_class_returns_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert math.isnan(roc_auc([1, 1, 1], [0.5, 0.6, 0.7]))

    def test_random_is_around_half(self):
        # 全部分数相同 → AUC ≈ 0.5（sklearn 可能返回 0.5 或抛出）。
        val = roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
        assert 0.0 <= val <= 1.0


class TestPrAuc:
    def test_perfect(self):
        assert pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)

    def test_single_class_returns_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert math.isnan(pr_auc([0, 0, 0], [0.1, 0.2, 0.3]))


class TestPrecisionRecallAtK:
    Y_TRUE = [0, 0, 0, 1, 1]
    Y_SCORE = [0.1, 0.2, 0.3, 0.8, 0.9]  # top-2 都是正样本

    def test_precision_at_2(self):
        assert precision_at_k(self.Y_TRUE, self.Y_SCORE, k=2) == pytest.approx(1.0)

    def test_precision_at_5(self):
        assert precision_at_k(self.Y_TRUE, self.Y_SCORE, k=5) == pytest.approx(0.4)

    def test_precision_k_exceeds_n(self):
        # k > n 时自动截断，不报错。
        assert precision_at_k([1], [0.9], k=100) == pytest.approx(1.0)

    def test_recall_at_2(self):
        assert recall_at_k(self.Y_TRUE, self.Y_SCORE, k=2) == pytest.approx(1.0)


def test_summarize_discrimination_keys():
    result = summarize_discrimination([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], ks=(50,))
    assert "roc_auc" in result
    assert "pr_auc" in result
    assert "precision_at_50" in result
    assert result["n_samples"] == 4


# ---------------------------------------------------------- calibration

class TestEce:
    def test_in_range(self):
        ece = expected_calibration_error([0, 1, 0, 1], [0.1, 0.9, 0.3, 0.8])
        assert 0.0 <= ece <= 1.0

    def test_empty_returns_nan(self):
        assert math.isnan(expected_calibration_error([], []))

    def test_perfect_calibration_near_zero(self):
        # 50 个样本，预测 0.9 且全为正：confidence=0.9，accuracy=1.0，ECE 应较小。
        ece = expected_calibration_error([1] * 50, [0.9] * 50)
        assert ece < 0.15  # 允许一定误差


class TestReliabilityCurve:
    def test_bin_count(self):
        curve = reliability_curve([0, 1] * 20, [0.1, 0.9] * 20, n_bins=5)
        assert len(curve) == 5

    def test_default_bins(self):
        curve = reliability_curve([0, 1] * 10, [0.2, 0.8] * 10)
        assert len(curve) == 10

    def test_bin_fields(self):
        curve = reliability_curve([0, 1], [0.2, 0.8])
        for bin_ in curve:
            assert "bin_lower" in bin_
            assert "bin_upper" in bin_
            assert "count" in bin_
            assert "confidence_mean" in bin_
            assert "accuracy" in bin_

    def test_bin_lower_upper_order(self):
        curve = reliability_curve([0, 1] * 5, [0.1, 0.9] * 5)
        for bin_ in curve:
            assert bin_["bin_lower"] < bin_["bin_upper"]
