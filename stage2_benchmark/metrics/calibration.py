"""Calibration metrics：ECE 与 reliability curve。

纯函数，无 sklearn 依赖，只用标准库。

注意：ECE 和 reliability curve 只对经过概率校准的 scorer 有解释意义。
非概率 baseline（如 token F1 score）也可以计算，但结果仅供参考。
"""

from __future__ import annotations

import math


def expected_calibration_error(
    y_true: list[int],
    y_prob: list[float],
    n_bins: int = 10,
) -> float:
    """期望校准误差（ECE），使用等宽分箱。

    ECE = Σ_b (|b| / n) × |confidence_mean_b - accuracy_b|

    Args:
        y_true: 真值标签，0 或 1。
        y_prob: 预测为正类的概率，[0, 1]。
        n_bins: 分箱数量。

    Returns:
        ECE，范围 [0, 1]。样本为空时返回 NaN。
    """
    n = len(y_true)
    if n == 0:
        return math.nan

    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for label, prob in zip(y_true, y_prob):
        idx = min(int(prob * n_bins), n_bins - 1)
        bins[idx].append((prob, label))

    ece = 0.0
    for b in bins:
        if not b:
            continue
        conf = sum(p for p, _ in b) / len(b)
        acc = sum(lbl for _, lbl in b) / len(b)
        ece += len(b) / n * abs(conf - acc)
    return ece


def reliability_curve(
    y_true: list[int],
    y_prob: list[float],
    n_bins: int = 10,
) -> list[dict]:
    """计算校准曲线（reliability diagram）数据。

    Args:
        y_true: 真值标签。
        y_prob: 预测概率。
        n_bins: 分箱数量。

    Returns:
        每个 bin 的统计字典列表，字段：
        bin_lower / bin_upper / count / confidence_mean / accuracy。
        空 bin 的 confidence_mean 和 accuracy 为 NaN。
    """
    bin_width = 1.0 / n_bins
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for label, prob in zip(y_true, y_prob):
        idx = min(int(prob * n_bins), n_bins - 1)
        bins[idx].append((prob, label))

    result: list[dict] = []
    for i, b in enumerate(bins):
        result.append({
            "bin_lower": round(i * bin_width, 6),
            "bin_upper": round((i + 1) * bin_width, 6),
            "count": len(b),
            "confidence_mean": (
                sum(p for p, _ in b) / len(b) if b else math.nan
            ),
            "accuracy": (
                sum(lbl for _, lbl in b) / len(b) if b else math.nan
            ),
        })
    return result
