"""真值判定接口与实现。

绝对红线：本文件不得 import 任何模型相关模块（openai / anthropic /
transformers / vllm / google 等），也不得 import 第一阶段的 model wrapper。
真值只能来自客观规则判定或人工标注读回。
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import replace
from typing import Optional

from . import EvalItem


class GroundTruthProvider(ABC):
    """真值判定接口。

    所有 provider 都实现此接口，确保上层逻辑可替换。
    """

    @abstractmethod
    def get_label(self, item: EvalItem) -> Optional[int]:
        """返回 1/0（可判定）或 None（无法判定）。"""
        ...


class ExistingLabelProvider(GroundTruthProvider):
    """直接返回样本上已有的 label 字段。

    适合 label 已由外部写入 JSONL 的情形。
    """

    def get_label(self, item: EvalItem) -> Optional[int]:
        return item.label


class RuleBasedProvider(GroundTruthProvider):
    """纯规则判定，只比较 answer 与 reference_answer，不调用任何模型。

    支持题型：
        choice  — 字母/文本选项归一化匹配。
        numeric — 绝对误差 + 相对误差双重容忍。
        blank   — 归一化精确匹配或 token F1 阈值。
    """

    def __init__(
        self,
        abs_tol: float = 1e-3,
        rel_tol: float = 0.05,
        blank_f1_threshold: float = 0.5,
    ) -> None:
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.blank_f1_threshold = blank_f1_threshold

    def get_label(self, item: EvalItem) -> Optional[int]:
        if item.reference_answer is None:
            return None
        qtype = (item.qtype or "").strip().lower()
        if qtype == "choice":
            return self._judge_choice(item.answer, item.reference_answer)
        if qtype == "numeric":
            return self._judge_numeric(item.answer, item.reference_answer)
        if qtype == "blank":
            return self._judge_blank(item.answer, item.reference_answer)
        return None

    # ------------------------------------------------------------------ choice

    @staticmethod
    def _normalize_choice(s: str) -> str:
        """归一化选项：小写、去尾部标点、保留单字母或完整文本。"""
        s = s.strip().lower().rstrip(".").strip()
        return s

    def _judge_choice(self, answer: str, ref: str) -> int:
        return 1 if self._normalize_choice(answer) == self._normalize_choice(ref) else 0

    # ----------------------------------------------------------------- numeric

    @staticmethod
    def _extract_number(s: str) -> Optional[float]:
        """从字符串中提取第一个数值。"""
        s = s.strip().replace(",", "")
        m = re.search(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?", s)
        if m:
            try:
                return float(m.group())
            except ValueError:
                return None
        return None

    def _judge_numeric(self, answer: str, ref: str) -> Optional[int]:
        a = self._extract_number(answer)
        b = self._extract_number(ref)
        if a is None or b is None:
            return None
        if abs(a - b) <= self.abs_tol:
            return 1
        if b != 0 and abs(a - b) / abs(b) <= self.rel_tol:
            return 1
        return 0

    # ------------------------------------------------------------------- blank

    @staticmethod
    def _normalize_text(s: str) -> str:
        tokens = re.findall(r"\w+", s.lower())
        return " ".join(tokens)

    def _token_f1(self, a: str, b: str) -> float:
        ta = self._normalize_text(a).split()
        tb = self._normalize_text(b).split()
        if not ta and not tb:
            return 1.0
        if not ta or not tb:
            return 0.0
        ca, cb = Counter(ta), Counter(tb)
        overlap = sum((ca & cb).values())
        if overlap == 0:
            return 0.0
        p = overlap / len(ta)
        r = overlap / len(tb)
        return 2 * p * r / (p + r)

    def _judge_blank(self, answer: str, ref: str) -> int:
        if self._normalize_text(answer) == self._normalize_text(ref):
            return 1
        return 1 if self._token_f1(answer, ref) >= self.blank_f1_threshold else 0


class HumanAnnotationProvider(GroundTruthProvider):
    """从人工标注文件（JSONL 或 CSV）读回标签。

    标注文件格式（JSONL 每行）：
        {"id": "sample_001", "label": 1, "failure_type": null, "notes": "..."}

    CSV 格式需包含 id / label 两列，failure_type 和 notes 可选。
    """

    def __init__(self, annotation_path: str) -> None:
        self._labels: dict[str, dict] = {}
        self._load(annotation_path)

    def _load(self, path: str) -> None:
        if path.lower().endswith(".csv"):
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    raw_label = row.get("label", "")
                    label = int(raw_label) if raw_label not in ("", None) else None
                    self._labels[row["id"]] = {
                        "label": label,
                        "failure_type": row.get("failure_type") or None,
                        "notes": row.get("notes") or None,
                    }
        else:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    raw_label = obj.get("label")
                    label = int(raw_label) if raw_label is not None else None
                    self._labels[obj["id"]] = {
                        "label": label,
                        "failure_type": obj.get("failure_type"),
                        "notes": obj.get("notes"),
                    }

    def get_label(self, item: EvalItem) -> Optional[int]:
        ann = self._labels.get(item.id)
        if ann is None:
            return None
        return ann.get("label")


class CompositeGroundTruthProvider(GroundTruthProvider):
    """按优先级依次尝试多个 provider，第一个能判定的胜出。

    默认顺序：ExistingLabelProvider → RuleBasedProvider。
    可通过构造参数自定义，例如在末尾加 HumanAnnotationProvider。
    """

    def __init__(
        self,
        providers: Optional[list[GroundTruthProvider]] = None,
    ) -> None:
        if providers is None:
            providers = [ExistingLabelProvider(), RuleBasedProvider()]
        self.providers = providers

    def get_label(self, item: EvalItem) -> Optional[int]:
        for provider in self.providers:
            label = provider.get_label(item)
            if label is not None:
                return label
        return None


# --------------------------------------------------------------------------- #
# 辅助函数                                                                      #
# --------------------------------------------------------------------------- #

def export_for_human_annotation(items: list[EvalItem], path: str) -> None:
    """把无法自动判定 label 的样本导出为待人工标注 JSONL。

    导出格式包含 label=null 占位，方便标注者填写。
    """
    _ensure_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            row = {
                "id": item.id,
                "question": item.question,
                "answer": item.answer,
                "reference_answer": item.reference_answer,
                "qtype": item.qtype,
                "image_path": item.image_path,
                "label": None,
                "failure_type": None,
                "notes": "",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def apply_ground_truth(
    items: list[EvalItem],
    provider: GroundTruthProvider,
) -> list[EvalItem]:
    """对每条样本调用 provider 判定标签，返回更新后的列表。

    判定成功的样本 label 字段被更新；无法判定的保持原值（可能为 None）。
    """
    result: list[EvalItem] = []
    for item in items:
        label = provider.get_label(item)
        if label is not None:
            item = replace(item, label=label)
        result.append(item)
    return result


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
