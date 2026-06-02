"""Scorer 输出缓存，避免重复推理。

每个 scorer 独占一个 JSONL 文件。
缓存 key：(scorer_name, item_id)。
缓存目录在首次写入时自动创建。
"""

from __future__ import annotations

import json
import os
from typing import Optional

from ..scorers.base import ScoreResult


class ScoreCache:
    """基于目录 + per-scorer JSONL 文件的打分缓存。

    内存中维护 {scorer_name: {item_id: ScoreResult}} 的两级映射，
    懒加载：首次访问某 scorer 时才读文件。
    写入为追加模式，不会重写整个文件。
    """

    def __init__(self, cache_dir: str) -> None:
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._mem: dict[str, dict[str, ScoreResult]] = {}

    def _cache_path(self, scorer_name: str) -> str:
        return os.path.join(self.cache_dir, f"{scorer_name}.jsonl")

    def _ensure_loaded(self, scorer_name: str) -> None:
        """懒加载：若该 scorer 的缓存尚未读入内存，则从文件加载。"""
        if scorer_name in self._mem:
            return
        self._mem[scorer_name] = {}
        path = self._cache_path(scorer_name)
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                r = ScoreResult(
                    item_id=obj["item_id"],
                    scorer_name=obj["scorer_name"],
                    score=float(obj["score"]),
                    raw=obj.get("raw", {}),
                )
                # 以 item_id 为 key，后写入的覆盖先写入的（支持重跑覆盖）。
                self._mem[scorer_name][r.item_id] = r

    def get(self, scorer_name: str, item_id: str) -> Optional[ScoreResult]:
        """查询缓存。未命中返回 None。"""
        self._ensure_loaded(scorer_name)
        return self._mem[scorer_name].get(item_id)

    def set(self, result: ScoreResult) -> None:
        """写入缓存（内存 + 追加到 JSONL 文件）。"""
        sn = result.scorer_name
        self._ensure_loaded(sn)
        self._mem[sn][result.item_id] = result
        path = self._cache_path(sn)
        row = {
            "item_id": result.item_id,
            "scorer_name": result.scorer_name,
            "score": result.score,
            "raw": result.raw,
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def load_all(self, scorer_name: str) -> list[ScoreResult]:
        """返回某 scorer 的全部缓存结果（无序）。"""
        self._ensure_loaded(scorer_name)
        return list(self._mem[scorer_name].values())

    def invalidate(self, scorer_name: str) -> None:
        """清除内存中某 scorer 的缓存（不删除文件）。"""
        self._mem.pop(scorer_name, None)
