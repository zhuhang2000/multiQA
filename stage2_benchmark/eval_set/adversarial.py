"""对抗子集构造与筛选（第一版：规则化筛选与标签打标）。

第一版不生成新样本，只从已有样本中识别/筛选 hard cases。
对抗标签来自 item.meta["adversarial_tags"] 或已有 item.tags。
"""

from __future__ import annotations

from dataclasses import replace

from . import EvalItem

ADVERSARIAL_TAGS: set[str] = {
    "text_only_leak",      # 文本直接透漏答案，图像不必要或冲突
    "image_text_conflict", # 图像与文本信息冲突
    "ocr_error",           # OCR / 文本中存在可能误导的识别错误
    "table_numeric",       # 需要表格/图表/数值计算
    "multi_hop",           # 需要跨图文或多步推理
}


def tag_adversarial_items(items: list[EvalItem]) -> list[EvalItem]:
    """将 meta["adversarial_tags"] 中的标签合并到 item.tags。

    第一版策略：外部打标工具把对抗类型写入 meta，本函数做合并。
    未来可在此加入自动识别逻辑（如 OCR 质量检测），但不调用 LLM。
    """
    result: list[EvalItem] = []
    for item in items:
        extra = item.meta.get("adversarial_tags", [])
        if extra:
            merged = list(set(item.tags) | set(extra))
            item = replace(item, tags=merged)
        result.append(item)
    return result


def filter_adversarial_subset(
    items: list[EvalItem],
    tags: list[str],
) -> list[EvalItem]:
    """筛选至少包含一个指定对抗标签的样本。

    Args:
        items: 全量 eval set。
        tags: 目标对抗标签列表，例如 ["text_only_leak", "ocr_error"]。

    Returns:
        匹配样本的子集（顺序与输入一致）。
    """
    tag_set = set(tags)
    return [it for it in items if set(it.tags) & tag_set]
