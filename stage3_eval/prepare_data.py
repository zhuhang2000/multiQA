"""格式转换：筛出的 QAItem 列表 -> 训练后端要求的格式。

这步纯粹是数据搬运，但要处理好图像路径的引用方式（多模态训练框架对图像
字段格式有要求）。每组输出一个独立的 train_{method}.json。

默认输出 LLaMA-Factory 的 sharegpt/mllm 格式：
    {
        "messages": [
            {"role": "user", "content": "<image>{文本上下文}\n{问题}"},
            {"role": "assistant", "content": "{答案}"}
        ],
        "images": ["{图片路径}"]
    }
关键点：
    - 有图才放 <image> 占位符与 images 字段，且占位符数量必须与 images 数量一致，
      否则 LLaMA-Factory 会在训练时报 token/图像数不匹配。
    - 纯文本样本：不放 <image>、不写 images。
    - image_root 用于把相对路径补成训练框架能读到的路径。

也提供 ms-swift 格式（query/response/images）作为备选。
"""

from __future__ import annotations

import json
import os
from typing import Optional

from qa_quality_scorer.schema import QAItem

IMAGE_TOKEN = "<image>"


def _resolve_image(image_path: Optional[str], image_root: Optional[str]) -> Optional[str]:
    """把图像路径解析成训练框架能读到的引用方式。

    - None 直接透传（纯文本样本）。
    - 绝对路径或未给 image_root 时原样返回。
    - 给了 image_root 且为相对路径时拼接。
    路径分隔符统一成正斜杠，避免 Windows 反斜杠写进 json 给 Linux 训练机读出错。
    """
    if image_path is None:
        return None
    if image_root and not os.path.isabs(image_path):
        image_path = os.path.join(image_root, image_path)
    return image_path.replace("\\", "/")


def _build_user_content(item: QAItem, has_image: bool) -> str:
    """拼 user 轮文本：可选 <image> 占位符 + 可选上下文 + 问题。"""
    parts: list[str] = []
    if has_image:
        parts.append(IMAGE_TOKEN)
    if item.text:
        parts.append(item.text)
    parts.append(item.question)
    return "\n".join(parts)


def to_sharegpt(item: QAItem, image_root: Optional[str] = None) -> dict:
    """单条 QAItem -> LLaMA-Factory sharegpt/mllm 一条样本。"""
    img = _resolve_image(item.image_path, image_root)
    has_image = img is not None
    record: dict = {
        "messages": [
            {"role": "user", "content": _build_user_content(item, has_image)},
            {"role": "assistant", "content": item.answer},
        ]
    }
    if has_image:
        record["images"] = [img]
    return record


def to_swift(item: QAItem, image_root: Optional[str] = None) -> dict:
    """单条 QAItem -> ms-swift 格式一条样本（query/response/images）。"""
    img = _resolve_image(item.image_path, image_root)
    # swift 在 query 里用 <image> 标记图片位置。
    query = _build_user_content(item, img is not None)
    record: dict = {"query": query, "response": item.answer}
    if img is not None:
        record["images"] = [img]
    return record


_CONVERTERS = {
    "sharegpt": to_sharegpt,
    "llamafactory": to_sharegpt,
    "swift": to_swift,
}


def prepare_dataset(
    items: list[QAItem],
    out_path: str,
    fmt: str = "sharegpt",
    image_root: Optional[str] = None,
) -> dict:
    """把一组筛出的样本转换并写出为训练数据文件（JSON 数组）。

    Args:
        items: 该组筛出的 QAItem 列表。
        out_path: 输出文件，例如 results/train_ours.json。
        fmt: 'sharegpt'/'llamafactory'（默认）或 'swift'。
        image_root: 图像路径前缀，用于把相对路径补全。

    Returns:
        统计字典（条数、含图条数、纯文本条数），便于日志与校验。
    """
    if fmt not in _CONVERTERS:
        raise ValueError(
            f"未知格式 {fmt!r}，可选 {sorted(_CONVERTERS)}。"
        )
    convert = _CONVERTERS[fmt]

    records = [convert(it, image_root=image_root) for it in items]
    n_image = sum(1 for it in items if it.image_path is not None)

    d = os.path.dirname(os.path.abspath(out_path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    return {
        "path": out_path,
        "format": fmt,
        "n_total": len(records),
        "n_image": n_image,
        "n_text_only": len(records) - n_image,
    }
