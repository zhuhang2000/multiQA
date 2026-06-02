"""第二阶段 JSONL / CSV 读写工具。"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Any

from ..eval_set import EvalItem
from ..scorers.base import ScoreResult

_EVAL_KNOWN_FIELDS = {
    "id", "image_path", "text", "question", "answer", "reference_answer",
    "qtype", "label", "source", "split", "tags", "failure_type", "meta",
}


def read_eval_jsonl(path: str) -> list[EvalItem]:
    """读取 eval set JSONL 文件。

    未知字段自动并入 meta，兼容第一阶段 QAItem 格式（缺少 reference_answer
    等字段时设为 None）。
    """
    items: list[EvalItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            meta = dict(obj.get("meta", {}))
            for k, v in obj.items():
                if k not in _EVAL_KNOWN_FIELDS:
                    meta[k] = v
            try:
                item = EvalItem(
                    id=str(obj["id"]),
                    image_path=obj.get("image_path"),
                    text=obj.get("text"),
                    question=obj["question"],
                    answer=obj["answer"],
                    reference_answer=obj.get("reference_answer"),
                    qtype=obj.get("qtype"),
                    label=obj.get("label"),
                    source=obj.get("source"),
                    split=obj.get("split", "eval"),
                    tags=list(obj.get("tags") or []),
                    failure_type=obj.get("failure_type"),
                    meta=meta,
                )
            except KeyError as exc:
                raise KeyError(
                    f"第 {line_no} 行缺少必需字段 {exc}（需要 id/question/answer）。"
                ) from exc
            items.append(item)
    return items


def write_eval_jsonl(items: list[EvalItem], path: str) -> None:
    """写出 eval set JSONL 文件，字段顺序固定。"""
    _ensure_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            row: dict[str, Any] = {
                "id": item.id,
                "image_path": item.image_path,
                "text": item.text,
                "question": item.question,
                "answer": item.answer,
                "reference_answer": item.reference_answer,
                "qtype": item.qtype,
                "label": item.label,
                "source": item.source,
                "split": item.split,
                "tags": item.tags,
                "failure_type": item.failure_type,
            }
            if item.meta:
                row["meta"] = item.meta
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_score_results(results: list[ScoreResult], path: str) -> None:
    """写出打分结果 JSONL。"""
    _ensure_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            row = {
                "item_id": r.item_id,
                "scorer_name": r.scorer_name,
                "score": r.score,
                "raw": r.raw,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_score_results(path: str) -> list[ScoreResult]:
    """读取打分结果 JSONL。"""
    results: list[ScoreResult] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            results.append(
                ScoreResult(
                    item_id=obj["item_id"],
                    scorer_name=obj["scorer_name"],
                    score=float(obj["score"]),
                    raw=obj.get("raw", {}),
                )
            )
    return results


def write_metrics_table(table: list[dict], path: str) -> None:
    """写出主对比表 CSV。NaN 值写为空字符串。"""
    if not table:
        return
    _ensure_dir(path)
    fieldnames = list(table[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in table:
            safe_row = {
                k: ("" if isinstance(v, float) and math.isnan(v) else v)
                for k, v in row.items()
            }
            writer.writerow(safe_row)


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
