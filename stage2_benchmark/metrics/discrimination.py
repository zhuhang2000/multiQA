"""Discrimination metrics：ROC-AUC / PR-AUC / Precision@K / Recall@K。

全部为无状态纯函数，方便测试和复用。
依赖 scikit-learn；缺失时给出清晰错误。
"""

from __future__ import annotations

import math
import warnings


def _require_sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "metrics/discrimination.py 需要 scikit-learn。"
            "请运行：pip install scikit-learn"
        ) from exc


def roc_auc(y_true: list[int], y_score: list[float]) -> float:
    """ROC-AUC。y_true 只有单一类别时返回 NaN 并发 warning，不崩溃。"""
    _require_sklearn()
    from sklearn.metrics import roc_auc_score

    if len(set(y_true)) < 2:
        warnings.warn("roc_auc: y_true 只有单一类别，返回 NaN。", stacklevel=2)
        return math.nan
    return float(roc_auc_score(y_true, y_score))


def pr_auc(y_true: list[int], y_score: list[float]) -> float:
    """PR-AUC（average_precision_score）。单类别时返回 NaN。"""
    _require_sklearn()
    from sklearn.metrics import average_precision_score

    if len(set(y_true)) < 2:
        warnings.warn("pr_auc: y_true 只有单一类别，返回 NaN。", stacklevel=2)
        return math.nan
    return float(average_precision_score(y_true, y_score))


def precision_at_k(y_true: list[int], y_score: list[float], k: int) -> float:
    """Top-K 样本中正样本的比例。

    k 超过样本总数时自动截断到总数。
    """
    n = len(y_true)
    if n == 0:
        return 0.0
    k = min(k, n)
    ranked = sorted(zip(y_score, y_true), key=lambda x: x[0], reverse=True)
    return sum(lbl for _, lbl in ranked[:k]) / k


def recall_at_k(y_true: list[int], y_score: list[float], k: int) -> float:
    """Top-K 样本中正样本对全量正样本的召回率。"""
    total_pos = sum(y_true)
    if total_pos == 0:
        return 0.0
    k = min(k, len(y_true))
    ranked = sorted(zip(y_score, y_true), key=lambda x: x[0], reverse=True)
    return sum(lbl for _, lbl in ranked[:k]) / total_pos


def summarize_discrimination(
    y_true: list[int],
    y_score: list[float],
    ks: tuple[int, ...] = (50, 100, 200),
) -> dict:
    """汇总所有 discrimination 指标，返回字典。

    主表字段来源于此函数的返回值。NaN 用于单类别或空集情况。
    """
    pos_scores = [s for s, l in zip(y_score, y_true) if l == 1]
    neg_scores = [s for s, l in zip(y_score, y_true) if l == 0]

    result: dict = {
        "n_samples": len(y_true),
        "n_positive": len(pos_scores),
        "n_negative": len(neg_scores),
        "roc_auc": roc_auc(y_true, y_score),
        "pr_auc": pr_auc(y_true, y_score),
        "mean_score_positive": (
            sum(pos_scores) / len(pos_scores) if pos_scores else math.nan
        ),
        "mean_score_negative": (
            sum(neg_scores) / len(neg_scores) if neg_scores else math.nan
        ),
    }
    for k in ks:
        result[f"precision_at_{k}"] = precision_at_k(y_true, y_score, k)
        result[f"recall_at_{k}"] = recall_at_k(y_true, y_score, k)
    return result
