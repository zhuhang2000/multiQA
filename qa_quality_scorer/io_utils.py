"""JSONL 读写工具。

输入：每行一条 QA 样本的 JSON。
输出：每行包含原始字段 + 四维分数。
"""

from __future__ import annotations

import json

from .schema import QAItem, ScoreVector


def read_qa_jsonl(path: str) -> list[QAItem]:
    """读取 QA JSONL 文件为 QAItem 列表。

    每行 JSON 至少包含 id / question / answer；image_path / text /
    qtype 可选；其余未知字段收进 meta。空行被忽略。

    Args:
        path: 输入 JSONL 路径。

    Returns:
        QAItem 列表。

    Raises:
        KeyError: 缺少必需字段。
    """
    items: list[QAItem] = []
    known = {"id", "image_path", "text", "question", "answer", "qtype", "meta"}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            try:
                meta = dict(obj.get("meta", {}))
                # 把未知字段并入 meta，避免信息丢失。
                for k, v in obj.items():
                    if k not in known:
                        meta[k] = v
                item = QAItem(
                    id=str(obj["id"]),
                    image_path=obj.get("image_path"),
                    text=obj.get("text"),
                    question=obj["question"],
                    answer=obj["answer"],
                    qtype=obj.get("qtype"),
                    meta=meta,
                )
            except KeyError as exc:
                raise KeyError(
                    f"第 {line_no} 行缺少必需字段 {exc}（需要 id/question/answer）。"
                ) from exc
            items.append(item)
    return items


def write_scores_jsonl(
    path: str, items: list[QAItem], scores: list[ScoreVector]
) -> None:
    """把样本及其四维分数写出为 JSONL。

    每行包含原始字段与 s_vis / s_txt / s_stab / s_recon。

    Args:
        path: 输出 JSONL 路径。
        items: QA 样本列表。
        scores: 与 items 一一对应的分数列表。

    Raises:
        ValueError: items 与 scores 长度不一致。
    """
    if len(items) != len(scores):
        raise ValueError("items 与 scores 长度必须一致。")

    with open(path, "w", encoding="utf-8") as f:
        for item, score in zip(items, scores):
            row = {
                "id": item.id,
                "image_path": item.image_path,
                "text": item.text,
                "question": item.question,
                "answer": item.answer,
                "qtype": item.qtype,
            }
            if item.meta:
                row["meta"] = item.meta
            row.update(score.to_dict())
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
