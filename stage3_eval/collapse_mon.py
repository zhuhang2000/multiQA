"""视觉依赖监控：直接复用第一阶段的 S_vis。

这是最省事的模块——机制第一阶段已经写好。对每组训完的模型，在一个固定小
探针集上测「给图 vs 遮图」的答案差异均值，这正是 S_vis 的定义。

用法：
    基线模型（没微调的原始 Qwen-VL）测一个值当参照，三组微调后各测一个值。
    若「ours 组」训完后这个值保持或上升，而某些组下降，说明 ours 的数据更好地
    保住了视觉依赖——论文里一个有力的辅助证据（越高=越依赖图=健康）。

复用第一阶段：
    - 答案差异度量直接用 qa_quality_scorer.compare.answer_distance（S_vis 的算子）。
    - 探针集复用 QAItem 结构；三组用【同一个】固定探针集。
"""

from __future__ import annotations

import json
from typing import Optional, Protocol

from qa_quality_scorer.compare import answer_distance
from qa_quality_scorer.schema import QAItem


class ProbeModel(Protocol):
    """探针所需的最小模型接口：给图/遮图各回答一次，返回答案文本。"""

    def answer(self, image: Optional[str], text: Optional[str], question: str) -> str:
        ...


def read_probe_set(path: str) -> list[QAItem]:
    """读固定探针集（QA JSONL，复用第一阶段 io_utils 的字段约定）。"""
    from qa_quality_scorer.io_utils import read_qa_jsonl

    return read_qa_jsonl(path)


def measure_visual_dependence(
    model: ProbeModel,
    probe_set: list[QAItem],
    compare_mode: str = "token_f1",
) -> dict:
    """复用第一阶段 S_vis 逻辑，测模型整体视觉依赖度。

    对每条探针：full = 给图回答，noimg = 遮图回答，
    s_vis = answer_distance(full, noimg)。返回探针集上的均值与逐条明细。

    Args:
        model: 实现 ProbeModel.answer 的模型（基线或挂了 adapter 的模型）。
        probe_set: 固定探针集，三组共用同一份。
        compare_mode: 答案比较模式，与第一阶段一致（token_f1 / exact）。

    Returns:
        {"s_vis_mean": float, "n": int, "per_item": [{id, s_vis}, ...]}。
        s_vis_mean 越高 = 越依赖图 = 健康。
    """
    per_item: list[dict] = []
    for item in probe_set:
        full = model.answer(item.image_path, item.text, item.question)
        noimg = model.answer(None, item.text, item.question)
        s_vis = answer_distance(full, noimg, mode=compare_mode)
        per_item.append({"id": item.id, "s_vis": s_vis})

    n = len(per_item)
    mean = sum(d["s_vis"] for d in per_item) / n if n else 0.0
    return {"s_vis_mean": mean, "n": n, "per_item": per_item}


def write_collapse_report(report: dict, path: str) -> None:
    """把视觉依赖监控结果写出为 JSON。"""
    import os

    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# 模型适配                                                                       #
# --------------------------------------------------------------------------- #

class MockProbeModel:
    """冒烟用的确定性探针模型：遮图会改变答案，从而产出非零 S_vis。

    与第一阶段 MockVLMScorer 思路一致：答案由可用模态拼成，遮图即丢掉 'img'，
    使 full 与 noimg 不同，s_vis > 0。
    """

    def answer(self, image: Optional[str], text: Optional[str], question: str) -> str:
        parts: list[str] = []
        if image is not None:
            parts.append("img")
        if text:
            parts.append("txt:" + " ".join(text.split()[:3]))
        parts.append("q:" + " ".join(question.split()[:3]))
        return " ".join(parts)


def load_with_adapter(base_model: str, adapter_path: Optional[str], **kwargs: object) -> ProbeModel:
    """加载基座(+可选 adapter)用于探针推理（占位，待接入真实后端）。

    adapter_path 为 None 时即基线模型（未微调的原始 Qwen-VL），作参照值。

    TODO:
        - transformers / vLLM 加载 Qwen-VL，PEFT 挂载 adapter_path。
        - 实现 answer(image, text, question) -> str。
        本环境无 GPU，冒烟请改用 MockProbeModel。
    """
    raise NotImplementedError(
        "load_with_adapter 尚未接入真实后端；冒烟请使用 MockProbeModel。"
    )
