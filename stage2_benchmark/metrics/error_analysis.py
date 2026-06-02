"""Error analysis：按 group 分组的 FPR / FNR 分析。

用于对抗子集分析：不同 scorer 在 hard cases 上的假阳性率、假阴性率。
"""

from __future__ import annotations

import math

from ..eval_set import EvalItem
from ..scorers.base import ScoreResult


def _group_keys(item: EvalItem, group_by: str) -> list[str]:
    """按 group_by 字段返回分组 key 列表（一条样本可属于多个 tag 组）。"""
    if group_by == "failure_type":
        return [item.failure_type or "unknown"]
    if group_by == "qtype":
        return [item.qtype or "unknown"]
    if group_by == "tags":
        return item.tags or ["no_tag"]
    return ["all"]


def false_positive_rate_by_group(
    items: list[EvalItem],
    score_results: list[ScoreResult],
    threshold: float = 0.5,
    group_by: str = "failure_type",
) -> dict[str, dict]:
    """按 group 计算假阳性率（FPR = FP / (FP + TN)）。

    只统计 label=0（负样本）的情况。

    Returns:
        {group_key: {"fpr": float, "n_negative": int}}
    """
    id_to_score = {r.item_id: r.score for r in score_results}
    groups: dict[str, dict[str, int]] = {}

    for item in items:
        if item.label != 0:
            continue
        score = id_to_score.get(item.id)
        if score is None:
            continue
        pred_pos = score >= threshold
        for key in _group_keys(item, group_by):
            g = groups.setdefault(key, {"fp": 0, "tn": 0})
            if pred_pos:
                g["fp"] += 1
            else:
                g["tn"] += 1

    return {
        key: {
            "fpr": (
                counts["fp"] / (counts["fp"] + counts["tn"])
                if (counts["fp"] + counts["tn"]) > 0
                else math.nan
            ),
            "n_negative": counts["fp"] + counts["tn"],
        }
        for key, counts in groups.items()
    }


def false_negative_rate_by_group(
    items: list[EvalItem],
    score_results: list[ScoreResult],
    threshold: float = 0.5,
    group_by: str = "failure_type",
) -> dict[str, dict]:
    """按 group 计算假阴性率（FNR = FN / (FN + TP)）。

    只统计 label=1（正样本）的情况。

    Returns:
        {group_key: {"fnr": float, "n_positive": int}}
    """
    id_to_score = {r.item_id: r.score for r in score_results}
    groups: dict[str, dict[str, int]] = {}

    for item in items:
        if item.label != 1:
            continue
        score = id_to_score.get(item.id)
        if score is None:
            continue
        pred_pos = score >= threshold
        for key in _group_keys(item, group_by):
            g = groups.setdefault(key, {"fn": 0, "tp": 0})
            if not pred_pos:
                g["fn"] += 1
            else:
                g["tp"] += 1

    return {
        key: {
            "fnr": (
                counts["fn"] / (counts["fn"] + counts["tp"])
                if (counts["fn"] + counts["tp"]) > 0
                else math.nan
            ),
            "n_positive": counts["fn"] + counts["tp"],
        }
        for key, counts in groups.items()
    }


def summarize_adversarial_performance(
    items: list[EvalItem],
    score_results: list[ScoreResult],
    threshold: float = 0.5,
    group_by: str = "failure_type",
) -> dict[str, dict]:
    """合并 FPR 与 FNR，输出 {group: {"fpr": ..., "fnr": ...}} 字典。

    供 plotting.plot_adversarial_bars 和 CSV 输出使用。
    """
    fpr_map = false_positive_rate_by_group(items, score_results, threshold, group_by)
    fnr_map = false_negative_rate_by_group(items, score_results, threshold, group_by)

    all_keys = set(fpr_map) | set(fnr_map)
    return {
        key: {
            "fpr": fpr_map.get(key, {}).get("fpr", math.nan),
            "fnr": fnr_map.get(key, {}).get("fnr", math.nan),
        }
        for key in sorted(all_keys)
    }
