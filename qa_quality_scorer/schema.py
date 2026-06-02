"""共享数据结构。

这是整个项目的底座之一：所有上层模块都依赖这里定义的数据类，但这里
不依赖任何上层模块，保持稳定、最小、无副作用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QAItem:
    """一条候选 QA 数据。

    Attributes:
        id: 唯一标识。
        image_path: 图片路径，可能为 None（纯文本样本）。
        text: 上下文文本，可能为 None（纯图片样本）。
        question: 问题文本。
        answer: 候选（标准）答案文本。主要用于问题重建，不直接参与
            base answer 的距离比较。
        qtype: 问题类型，例如 "open" / "yesno" / "count"，可选。
        meta: 附加元信息，自由扩展。
    """

    id: str
    image_path: Optional[str]
    text: Optional[str]
    question: str
    answer: str
    qtype: Optional[str] = None
    meta: dict = field(default_factory=dict)


@dataclass
class ModelAnswer:
    """模型的一次回答输出。

    Attributes:
        answer: 模型给出的答案文本。
        logprob: 该回答的（平均/总）对数概率，可用于置信度，可选。
        raw: 后端返回的原始结构，便于调试，可选。
    """

    answer: str
    logprob: Optional[float] = None
    raw: Optional[dict] = None


@dataclass
class ScoreVector:
    """四维质量分数，全部归一化到 [0, 1]。

    Attributes:
        s_vis: 视觉依赖度。
        s_txt: 文本依赖度。
        s_stab: 语义稳定性。
        s_recon: 问题可重建性。
    """

    s_vis: float
    s_txt: float
    s_stab: float
    s_recon: float

    def to_list(self) -> list[float]:
        """按固定顺序返回四维分数列表。

        顺序固定为 [s_vis, s_txt, s_stab, s_recon]，供校准器等下游
        模块作为特征向量使用。
        """
        return [self.s_vis, self.s_txt, self.s_stab, self.s_recon]

    def to_dict(self) -> dict[str, float]:
        """以字段名为 key 返回分数字典，便于写入 JSONL。"""
        return {
            "s_vis": self.s_vis,
            "s_txt": self.s_txt,
            "s_stab": self.s_stab,
            "s_recon": self.s_recon,
        }
