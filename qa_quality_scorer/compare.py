"""文本比较工具。

提供答案/问题之间的相似度与距离度量。第一版只用 exact match 与
token F1，不接入任何 embedding 模型，保证零重依赖、可测试。

约定：
    - *_score 函数返回相似度，越大越相似，范围 [0, 1]。
    - *_distance 函数返回距离，越大越不同，范围 [0, 1]。
"""

from __future__ import annotations

import re
from typing import Optional

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(x: str) -> str:
    """文本归一化：小写、去标点、折叠空白。

    Args:
        x: 原始文本。

    Returns:
        归一化后的文本（以单空格连接的 token 串）。
    """
    if x is None:
        return ""
    tokens = _WORD_RE.findall(x.lower())
    return " ".join(tokens)


def _tokens(x: str) -> list[str]:
    """返回归一化后的 token 列表。"""
    norm = normalize_text(x)
    return norm.split() if norm else []


def exact_match_score(a: str, b: str) -> float:
    """精确匹配相似度。

    归一化后完全相同返回 1.0，否则 0.0。
    """
    return 1.0 if normalize_text(a) == normalize_text(b) else 0.0


def token_f1_score(a: str, b: str) -> float:
    """基于 token 的 F1 相似度，范围 [0, 1]。

    采用 multiset（计数）交集，处理重复 token。两个空串视为完全相同
    （返回 1.0）；一空一非空返回 0.0。
    """
    ta = _tokens(a)
    tb = _tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0

    # multiset 交集大小。
    from collections import Counter

    ca, cb = Counter(ta), Counter(tb)
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(ta)
    recall = overlap / len(tb)
    return 2 * precision * recall / (precision + recall)


def _similarity(a: str, b: str, mode: str) -> float:
    """按 mode 计算相似度，范围 [0, 1]。"""
    if mode == "exact":
        return exact_match_score(a, b)
    if mode == "token_f1":
        return token_f1_score(a, b)
    raise ValueError(f"未知的比较模式: {mode!r}（可选 'exact' / 'token_f1'）")


def answer_distance(ans_a: str, ans_b: str, mode: str = "token_f1") -> float:
    """答案距离，范围 [0, 1]，越大表示越不同。

    Args:
        ans_a: 答案 A。
        ans_b: 答案 B。
        mode: 相似度模式，"token_f1" 或 "exact"。

    Returns:
        1 - 相似度。
    """
    return 1.0 - _similarity(ans_a, ans_b, mode)


def question_distance(q_a: str, q_b: str, mode: str = "token_f1") -> float:
    """问题距离，范围 [0, 1]，越大表示越不同。

    Args:
        q_a: 问题 A。
        q_b: 问题 B。
        mode: 相似度模式，"token_f1" 或 "exact"。

    Returns:
        1 - 相似度。
    """
    return 1.0 - _similarity(q_a, q_b, mode)


def confidence_drop(
    logprob_full: Optional[float], logprob_ablated: Optional[float]
) -> float:
    """消融导致的置信度下降程度，范围 [0, 1]。

    衡量「遮掉某个模态后模型变得多不自信」。完整输入比消融输入更自信
    （logprob_full > logprob_ablated）时返回正值，下降越多越接近 1；
    消融后未变差时返回 0.0。任一 logprob 缺失时返回 0.0（无法判断）。

    Args:
        logprob_full: 完整输入下回答的对数概率。
        logprob_ablated: 消融输入下回答的对数概率。

    Returns:
        归一化后的置信度下降值，[0, 1]。
    """
    if logprob_full is None or logprob_ablated is None:
        return 0.0
    # logprob 越大（越接近 0）越自信。完整输入更自信、消融后变差则 drop > 0。
    drop = logprob_full - logprob_ablated
    if drop <= 0:
        return 0.0
    # 用 logistic 形式把无界正值压到 [0, 1)。
    import math

    return 1.0 - math.exp(-drop)
