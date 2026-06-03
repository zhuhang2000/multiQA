"""filter.py 测试：同量对照、ours 按校准分排序、strong_api 缓存。"""

from __future__ import annotations

import pytest

from qa_quality_scorer.schema import QAItem
from stage3_eval.filter import StrongApiCache, filter_by_method, qa_hash


def _pool(n=10):
    items = []
    for i in range(n):
        items.append(
            QAItem(
                id=f"c{i:03d}",
                image_path=f"img/{i}.png",
                text=f"context {i}",
                question=f"question {i}?",
                answer=f"answer {i}",
                qtype="open",
                meta={"calibrated_score": i / n},  # 单调，便于断言排序
            )
        )
    return items


def test_all_methods_return_same_quantity():
    pool = _pool(10)
    n = 4
    r = filter_by_method(pool, "random", n, seed=42)
    o = filter_by_method(pool, "ours", n, seed=42)
    s = filter_by_method(
        pool, "strong_api", n, seed=42, quality_fn=lambda it: float(it.meta["calibrated_score"])
    )
    assert len(r) == len(o) == len(s) == n


def test_ours_takes_top_calibrated_scores():
    pool = _pool(10)
    sel = filter_by_method(pool, "ours", 3, seed=0)
    # calibrated_score 最高的三条是 c009/c008/c007。
    assert [it.id for it in sel] == ["c009", "c008", "c007"]


def test_ours_missing_calibrated_score_raises():
    pool = _pool(4)
    pool[0].meta.pop("calibrated_score")
    with pytest.raises(KeyError, match="calibrated_score"):
        filter_by_method(pool, "ours", 2, seed=0)


def test_random_is_deterministic_with_seed():
    pool = _pool(10)
    a = filter_by_method(pool, "random", 5, seed=7)
    b = filter_by_method(pool, "random", 5, seed=7)
    assert [x.id for x in a] == [x.id for x in b]


def test_insufficient_candidates_raises():
    pool = _pool(3)
    with pytest.raises(ValueError, match="不足"):
        filter_by_method(pool, "random", 5, seed=0)


def test_strong_api_requires_quality_fn():
    pool = _pool(4)
    with pytest.raises(ValueError, match="quality_fn"):
        filter_by_method(pool, "strong_api", 2, seed=0)


def test_strong_api_cache_avoids_recompute(tmp_path):
    pool = _pool(6)
    cache = StrongApiCache(str(tmp_path / "api_cache.jsonl"))
    calls = {"n": 0}

    def qfn(item):
        calls["n"] += 1
        return float(item.meta["calibrated_score"])

    filter_by_method(pool, "strong_api", 3, seed=0, quality_fn=qfn, cache=cache)
    first = calls["n"]
    assert first == 6  # 每条都调一次

    # 第二次：全部命中缓存，不再调用 qfn。
    cache2 = StrongApiCache(str(tmp_path / "api_cache.jsonl"))
    filter_by_method(pool, "strong_api", 3, seed=0, quality_fn=qfn, cache=cache2)
    assert calls["n"] == first  # 没有新增调用


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_ours_rejects_nonfinite_or_out_of_range_score(bad):
    pool = _pool(4)
    pool[0].meta["calibrated_score"] = bad
    with pytest.raises(ValueError, match="非法质量分"):
        filter_by_method(pool, "ours", 2, seed=0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -5.0, 2.0])
def test_strong_api_rejects_bad_quality(bad):
    pool = _pool(4)
    with pytest.raises(ValueError, match="非法质量分"):
        filter_by_method(pool, "strong_api", 2, seed=0, quality_fn=lambda it: bad)


def test_strong_api_cache_rejects_corrupted_value(tmp_path):
    """缓存里若存在历史坏分，读出时也要拦截。"""
    cache_path = tmp_path / "api_cache.jsonl"
    pool = _pool(2)
    # 手动写入一条 inf 坏缓存。
    import json as _j
    from stage3_eval.filter import qa_hash
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(_j.dumps({"hash": qa_hash(pool[0]), "score": float("inf")}) + "\n")
    from stage3_eval.filter import StrongApiCache
    cache = StrongApiCache(str(cache_path))
    with pytest.raises(ValueError, match="非法质量分"):
        filter_by_method(pool, "strong_api", 2, seed=0, quality_fn=lambda it: 0.5, cache=cache)


def test_qa_hash_ignores_id():
    a = QAItem(id="x", image_path="i.png", text="t", question="q", answer="a")
    b = QAItem(id="y", image_path="i.png", text="t", question="q", answer="a")
    assert qa_hash(a) == qa_hash(b)
