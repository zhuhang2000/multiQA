"""扰动与消融工具。

提供两类操作：
    - 消融（ablation）：返回遮掉某个模态后的输入（图 / 文）。
    - 语义保持扰动（semantic preserving）：在不改变语义的前提下对输入做
      轻微变化，用于评估回答的稳定性。

第一版实现尽量简单：消融返回 None，语义保持扰动只做轻量文本变换。
"""

from __future__ import annotations

from typing import Optional

from .schema import QAItem


def ablate_image(item: QAItem) -> None:
    """返回遮图后的图片输入（即 None）。

    Args:
        item: 原始 QA 样本。

    Returns:
        None，表示“无图片”模态。
    """
    return None


def ablate_text(item: QAItem) -> None:
    """返回遮文后的文本输入（即 None）。

    Args:
        item: 原始 QA 样本。

    Returns:
        None，表示“无文本”模态。
    """
    return None


def semantic_preserving(
    item: QAItem, k: int = 3
) -> list[tuple[Optional[str], Optional[str]]]:
    """生成 k 个语义保持的 (image, text) 输入变体。

    第一版策略（保持语义、仅做无害变换）：
        - 图像路径始终保持不变。
        - 文本做轻微扰动：原样、去除多余空格、添加无害前缀等。
        - 文本为 None 时保持 None。

    Args:
        item: 原始 QA 样本。
        k: 需要返回的变体数量（>= 1）。

    Returns:
        长度为 k 的 (image, text) 元组列表。
    """
    k = max(1, k)
    image = item.image_path
    text = item.text

    # 准备一组无害的文本变换函数（语义保持）。
    def identity(s: str) -> str:
        return s

    def strip_spaces(s: str) -> str:
        # 折叠多余空白，不改变语义。
        return " ".join(s.split())

    def harmless_prefix(s: str) -> str:
        # 添加一个无害的语气前缀。
        return f"Note: {s}"

    transforms = [identity, strip_spaces, harmless_prefix]

    variants: list[tuple[Optional[str], Optional[str]]] = []
    for i in range(k):
        if text is None:
            variants.append((image, None))
            continue
        fn = transforms[i % len(transforms)]
        variants.append((image, fn(text)))
    return variants
