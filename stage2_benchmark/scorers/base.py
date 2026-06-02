"""Scorer 抽象接口与共享数据结构。

所有 scorer 都继承 Scorer，输出 ScoreResult。
Scorer 层不感知 metrics 怎么算，metrics 层不感知 scorer 内部实现。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..eval_set import EvalItem


@dataclass
class ScoreResult:
    """单条样本的打分结果。

    Attributes:
        item_id: 对应 EvalItem.id。
        scorer_name: 打分器名称。
        score: 分数，自动 clamp 到 [0, 1]。越高表示越可能"正确且 grounded"。
        raw: 中间信息（分量、reconstructed question 等），方便 error analysis。
    """

    item_id: str
    scorer_name: str
    score: float
    raw: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        # 先拒绝 NaN / inf：否则 max/min clamp 会把 NaN 静默变成 1.0，
        # 让异常样本被记成最高置信度，污染 benchmark。
        score = float(self.score)
        if not math.isfinite(score):
            raise ValueError(
                f"ScoreResult.score 必须是有限数值，得到 {self.score!r}"
                f"（item_id={self.item_id!r}, scorer={self.scorer_name!r}）。"
                "请检查 scorer 实现是否产生了 NaN/inf。"
            )
        # 再 clamp 到有效范围，容忍轻微浮点越界。
        self.score = max(0.0, min(1.0, score))


class Scorer(ABC):
    """所有 scorer 的统一接口。

    name 必须在子类层级定义为类变量，用于缓存 key、日志和输出文件名。
    """

    name: str = "base"

    @abstractmethod
    def score(self, item: EvalItem) -> ScoreResult:
        """对单条 QA 样本打分。分数越高表示越可能正确且 grounded。"""
        ...


class MockScorer(Scorer):
    """确定性 mock scorer，用于测试与 smoke test。

    不调用任何推理后端，返回固定分数。
    """

    name = "mock"

    def __init__(self, fixed_score: float = 0.7) -> None:
        self.fixed_score = max(0.0, min(1.0, fixed_score))

    def score(self, item: EvalItem) -> ScoreResult:
        return ScoreResult(
            item_id=item.id,
            scorer_name=self.name,
            score=self.fixed_score,
            raw={"mode": "mock", "fixed_score": self.fixed_score},
        )
