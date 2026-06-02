"""qa_quality_scorer: 多模态 QA 质量打分项目（第一阶段骨架）。

对候选的 (图片 + 文本 + 问题 + 答案) 数据进行四维质量打分，用于筛选
高价值、正确且 grounded 的 QA 对。

四个维度：
    s_vis   视觉依赖度 —— 遮掉图片后回答的变化程度。
    s_txt   文本依赖度 —— 遮掉文本后回答的变化程度。
    s_stab  语义稳定性 —— 在语义保持扰动下回答的一致程度。
    s_recon 问题可重建性 —— 由 (输入 + 答案) 反推问题与原问题的相似度。

设计原则：底座（schema / model / compare / perturb）稳定，上层实验逻辑
只依赖底座，不反向污染底座。`model.py` 隐藏具体推理后端。
"""

from .schema import QAItem, ModelAnswer, ScoreVector
from .model import BaseVLMScorer, MockVLMScorer, QwenVLScorer
from .scorer import FourComponentScorer

__all__ = [
    "QAItem",
    "ModelAnswer",
    "ScoreVector",
    "BaseVLMScorer",
    "MockVLMScorer",
    "QwenVLScorer",
    "FourComponentScorer",
]

__version__ = "0.1.0"
