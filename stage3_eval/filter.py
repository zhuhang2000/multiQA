"""用秤筛数据，但要按多种方法各筛一份【等量】数据。

三种方法（对应实验里的下界 / 主角 / 上界）：
    random      下界：固定 seed 随机取，不看任何质量分。
    ours        主角：用第一阶段校准分 calibrated_score 排序，取 topN。
    strong_api  上界：强模型逐条判质量，取 topN。这是第三阶段唯一允许碰 API 的地方。

铁律：
    n_target 三组必须相同（同量对照）——本模块对每种方法都返回恰好 n_target 条。
    strong_api 一份要做结果缓存（按 QA 的 hash 存盘），因为 API 慢且花钱，
    跑崩了不能从头再调。

复用第一阶段：候选样本就是 qa_quality_scorer.schema.QAItem；calibrated_score
约定写在 item.meta["calibrated_score"]（由第一阶段打分+校准后落盘）。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from typing import Callable, Optional

from qa_quality_scorer.schema import QAItem

# strong_api 质量函数的类型：给一条 QAItem，返回 [0,1] 质量分。
QualityFn = Callable[[QAItem], float]


def qa_hash(item: QAItem) -> str:
    """对一条 QA 的内容算稳定 hash，用作 strong_api 缓存的 key。

    只取参与质量判断的字段（图像路径 / 文本 / 问题 / 答案），与 id 无关，
    这样即使重新分配 id，命中过的样本仍能复用缓存。
    """
    payload = "\x1f".join(
        [
            item.image_path or "",
            item.text or "",
            item.question or "",
            item.answer or "",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class StrongApiCache:
    """strong_api 质量分的磁盘缓存（按 qa_hash 存 JSONL）。

    设计与第二阶段 utils.cache.ScoreCache 一致：内存映射 + 追加写文件，
    懒加载，重复 key 后写覆盖先写。API 慢且花钱，命中即省一次调用。
    """

    def __init__(self, cache_path: str) -> None:
        self.cache_path = cache_path
        self._mem: Optional[dict[str, float]] = None

    def _ensure_loaded(self) -> None:
        if self._mem is not None:
            return
        self._mem = {}
        if not os.path.exists(self.cache_path):
            return
        with open(self.cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                self._mem[obj["hash"]] = float(obj["score"])

    def get(self, h: str) -> Optional[float]:
        self._ensure_loaded()
        assert self._mem is not None
        return self._mem.get(h)

    def set(self, h: str, score: float, meta: Optional[dict] = None) -> None:
        self._ensure_loaded()
        assert self._mem is not None
        self._mem[h] = score
        d = os.path.dirname(os.path.abspath(self.cache_path))
        if d:
            os.makedirs(d, exist_ok=True)
        row = {"hash": h, "score": score}
        if meta:
            row["meta"] = meta
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _validate_quality(score: object, item_id: str, source: str) -> float:
    """校验质量分必须是 [0,1] 的有限数，否则带样本 id 抛错。

    NaN / inf / 负数 / >1 这类坏分若静默进入排序与缓存，会改变选样结果且
    不一定抛异常，污染整个对照——必须早失败。
    """
    try:
        s = float(score)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{source} 返回无法转为浮点的质量分 {score!r}（样本 {item_id}）。"
        ) from exc
    if not math.isfinite(s) or not (0.0 <= s <= 1.0):
        raise ValueError(
            f"{source} 返回非法质量分 {score!r}（样本 {item_id}）："
            "必须是 [0, 1] 区间内的有限数。"
        )
    return s


def _calibrated_score(item: QAItem) -> float:
    """读取第一阶段写入的校准分。缺失或非法时报错，避免静默用错数据。"""
    if "calibrated_score" not in item.meta:
        raise KeyError(
            f"样本 {item.id} 缺少 meta['calibrated_score']；"
            "'ours' 方法需要第一阶段先打分+校准并落盘。"
        )
    return _validate_quality(item.meta["calibrated_score"], item.id, "calibrated_score")


def _strong_api_quality(
    item: QAItem,
    quality_fn: QualityFn,
    cache: Optional[StrongApiCache],
) -> float:
    """取一条样本的强模型质量分，优先命中缓存。"""
    h = qa_hash(item)
    if cache is not None:
        hit = cache.get(h)
        if hit is not None:
            # 缓存也校验：防止旧版本写入的坏分被复用。
            return _validate_quality(hit, item.id, "strong_api 缓存")
    score = _validate_quality(quality_fn(item), item.id, "quality_fn")
    if cache is not None:
        cache.set(h, score, meta={"id": item.id})
    return score


def filter_by_method(
    candidates: list[QAItem],
    method: str,
    n_target: int,
    seed: int,
    *,
    quality_fn: Optional[QualityFn] = None,
    cache: Optional[StrongApiCache] = None,
) -> list[QAItem]:
    """从候选池筛出恰好 n_target 条。

    所有方法返回【同样数量】，保证同量对照（这是对照成立的前提）。

    Args:
        candidates: 候选 QAItem 列表。
        method: 'random' / 'ours' / 'strong_api'。
        n_target: 目标条数，三组必须相同。
        seed: 随机种子（random 组用；也作为整体可复现锚点）。
        quality_fn: strong_api 的质量判定函数（注入，本模块不 import 任何 API SDK）。
        cache: strong_api 的结果缓存。

    Returns:
        长度恰为 n_target 的 QAItem 列表。

    Raises:
        ValueError: 候选不足 n_target，或 method 未知，或 strong_api 缺 quality_fn。
    """
    if n_target <= 0:
        raise ValueError(f"n_target 必须为正，得到 {n_target}。")
    if n_target > len(candidates):
        raise ValueError(
            f"候选池只有 {len(candidates)} 条，不足以筛出 {n_target} 条。"
        )

    if method == "random":
        # 下界：固定 seed 随机取，不看任何质量分。
        return random.Random(seed).sample(candidates, n_target)

    if method == "ours":
        # 主角：用第一阶段校准分排序，取 topN。id 作二级键保证确定性。
        scored = [(c, _calibrated_score(c)) for c in candidates]
        scored.sort(key=lambda x: (-x[1], x[0].id))
        return [c for c, _ in scored[:n_target]]

    if method == "strong_api":
        # 上界：强模型逐条判质量，取 topN。唯一允许碰 API 的地方，且必须走缓存。
        if quality_fn is None:
            raise ValueError(
                "method='strong_api' 需要注入 quality_fn（强模型质量判定函数）。"
            )
        scored = [
            (c, _strong_api_quality(c, quality_fn, cache)) for c in candidates
        ]
        scored.sort(key=lambda x: (-x[1], x[0].id))
        return [c for c, _ in scored[:n_target]]

    raise ValueError(
        f"未知 method: {method!r}（可选 'random' / 'ours' / 'strong_api'）。"
    )
