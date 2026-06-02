"""eval_set 子包：EvalItem 数据结构与 eval set 构建工具。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EvalItem:
    """第二阶段 eval set 的一条样本。

    在第一阶段 QAItem 基础上增加了真值评估所需的字段。

    Attributes:
        id: 唯一标识。
        image_path: 图片路径，可为 None。
        text: 上下文文本，可为 None。
        question: 问题文本。
        answer: 候选答案。
        reference_answer: 参考答案，用于规则判定，可为 None。
        qtype: 题型（choice / numeric / blank / open）。
        label: 真值标签，1=正确且 grounded，0=错误/不支持/幻觉等，None=待标注。
        source: 真值来源，"rule" 或 "human"。
        split: 数据集分割，默认 "eval"。
        tags: 标签列表，可包含 normal / adversarial / text_only_leak 等。
        failure_type: label=0 时的失败类型，便于 error analysis。
        meta: 附加元信息，自由扩展。
    """

    id: str
    image_path: Optional[str]
    text: Optional[str]
    question: str
    answer: str
    reference_answer: Optional[str]
    qtype: Optional[str]
    label: Optional[int]
    source: Optional[str]
    split: str = "eval"
    tags: list[str] = field(default_factory=list)
    failure_type: Optional[str] = None
    meta: dict = field(default_factory=dict)
