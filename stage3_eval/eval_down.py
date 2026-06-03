"""下游评估：benchmark 跑分（题型分层）+ 训练/测试集污染检查。

跑分不是只出总分。对每组的 LoRA adapter，在选定 benchmark 上跑分，关键是
输出要【分层】（overall + by_qtype），排除题型偏置，让结论站得住。

单卡现实：benchmark 选 2~3 个就够，推理建议用 vLLM 加载 adapter（比训练框架
自带 eval 快很多）。本模块把「推理」抽象成可注入的 runner，真实 vLLM runner
在有 GPU 时接入；冒烟用 MockInferenceRunner。

复用第一阶段：答案对错判定复用 qa_quality_scorer.compare 的归一化与匹配，
不引入新的字符串比较逻辑。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

from qa_quality_scorer.compare import exact_match_score, token_f1_score
from qa_quality_scorer.schema import QAItem


@dataclass
class BenchItem:
    """benchmark 的一条测试样本。"""

    id: str
    image_path: Optional[str]
    text: Optional[str]
    question: str
    gt: str                       # ground truth 答案
    qtype: Optional[str] = None
    meta: dict = field(default_factory=dict)


@dataclass
class Benchmark:
    """一个 benchmark：名字 + 测试样本。"""

    name: str
    items: list[BenchItem]


# 推理 runner 协议：给 (adapter_path, benchmark)，返回 {item_id: 预测答案}。
InferenceRunner = Callable[[str, Benchmark], dict]


def read_benchmark_jsonl(name: str, path: str) -> Benchmark:
    """从 JSONL 读一个 benchmark。每行至少含 id/question/gt。"""
    items: list[BenchItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            try:
                items.append(
                    BenchItem(
                        id=str(obj["id"]),
                        image_path=obj.get("image_path"),
                        text=obj.get("text"),
                        question=obj["question"],
                        gt=str(obj["gt"]),
                        qtype=obj.get("qtype"),
                        meta=dict(obj.get("meta", {})),
                    )
                )
            except KeyError as exc:
                raise KeyError(
                    f"{path} 第 {line_no} 行缺少必需字段 {exc}（需要 id/question/gt）。"
                ) from exc
    return Benchmark(name=name, items=items)


def _is_correct(pred: str, gt: str, qtype: Optional[str]) -> bool:
    """单题判对。选择/判断类用精确匹配，开放类放宽到 token-F1 阈值。"""
    if exact_match_score(pred, gt) == 1.0:
        return True
    if qtype in {"choice", "yesno", "numeric", "blank"}:
        return False
    # 开放题：token-F1 达阈值即算对，避免措辞差异误杀。
    return token_f1_score(pred, gt) >= 0.6


def accuracy(preds: dict, bench: Benchmark) -> float:
    """整体准确率。preds 缺失的题记为错。"""
    if not bench.items:
        return 0.0
    correct = sum(
        1
        for it in bench.items
        if _is_correct(preds.get(it.id, ""), it.gt, it.qtype)
    )
    return correct / len(bench.items)


def accuracy_by_qtype(preds: dict, bench: Benchmark) -> dict[str, dict]:
    """按题型分层的准确率。返回 {qtype: {acc, n, correct}}。"""
    buckets: dict[str, list[BenchItem]] = {}
    for it in bench.items:
        buckets.setdefault(it.qtype or "unknown", []).append(it)

    out: dict[str, dict] = {}
    for qtype, group in buckets.items():
        correct = sum(
            1 for it in group if _is_correct(preds.get(it.id, ""), it.gt, it.qtype)
        )
        out[qtype] = {
            "acc": correct / len(group) if group else 0.0,
            "n": len(group),
            "correct": correct,
        }
    return out


def evaluate(
    adapter_path: str,
    benchmarks: list[Benchmark],
    runner: InferenceRunner,
) -> dict:
    """对一个 adapter 在多个 benchmark 上跑分，输出分层结果。

    Returns:
        {bench_name: {"overall": acc, "by_qtype": {...}, "n": int}}
    """
    results: dict = {}
    for bench in benchmarks:
        preds = runner(adapter_path, bench)
        results[bench.name] = {
            "overall": accuracy(preds, bench),
            "by_qtype": accuracy_by_qtype(preds, bench),
            "n": len(bench.items),
        }
    return results


# --------------------------------------------------------------------------- #
# 污染检查                                                                       #
# --------------------------------------------------------------------------- #

def _image_fingerprint(image_path: Optional[str]) -> Optional[str]:
    """图像指纹：优先按文件内容算 sha256；文件不存在则退回路径串 hash。"""
    if not image_path:
        return None
    if os.path.exists(image_path):
        h = hashlib.sha256()
        with open(image_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return "content:" + h.hexdigest()
    return "path:" + hashlib.sha256(image_path.encode("utf-8")).hexdigest()


def check_contamination(
    train_items: list[QAItem],
    bench_items: list[BenchItem],
    text_threshold: float = 0.9,
) -> dict:
    """训练集 vs benchmark 测试集污染检查（图像哈希 + 文本相似度）。

    一条 benchmark 样本若满足下列任一，即记为「疑似污染」：
        - 图像指纹与某训练样本完全相同；
        - 问题文本与某训练样本的 token-F1 相似度 >= text_threshold。

    输出 overlap_rate（重叠率）应接近零——这个数要写进论文。

    Args:
        train_items: 训练集（某一组筛出的数据）。
        bench_items: benchmark 测试集。
        text_threshold: 文本判重的 token-F1 阈值。

    Returns:
        {overlap_rate, n_bench, n_contaminated, image_overlap, text_overlap, ids}
    """
    train_img_fps = {
        fp for it in train_items if (fp := _image_fingerprint(it.image_path))
    }
    train_questions = [it.question for it in train_items if it.question]

    contaminated_ids: list[str] = []
    image_overlap = 0
    text_overlap = 0
    for b in bench_items:
        hit_img = False
        fp = _image_fingerprint(b.image_path)
        if fp is not None and fp in train_img_fps:
            hit_img = True

        hit_txt = False
        for tq in train_questions:
            if token_f1_score(b.question, tq) >= text_threshold:
                hit_txt = True
                break

        if hit_img:
            image_overlap += 1
        if hit_txt:
            text_overlap += 1
        if hit_img or hit_txt:
            contaminated_ids.append(b.id)

    n = len(bench_items)
    return {
        "overlap_rate": (len(contaminated_ids) / n) if n else 0.0,
        "n_bench": n,
        "n_contaminated": len(contaminated_ids),
        "image_overlap": image_overlap,
        "text_overlap": text_overlap,
        "contaminated_ids": contaminated_ids,
    }


# --------------------------------------------------------------------------- #
# 推理 runner                                                                   #
# --------------------------------------------------------------------------- #

class MockInferenceRunner:
    """冒烟用的确定性推理：不加载任何模型。

    规则：直接返回每题的 gt（模拟「训得不错」的模型），让分层跑分链路可验证。
    需要制造可控错误时，传 wrong_ids 让这些题答错。
    """

    def __init__(self, wrong_ids: Optional[set[str]] = None) -> None:
        self.wrong_ids = wrong_ids or set()

    def __call__(self, adapter_path: str, bench: Benchmark) -> dict:
        preds: dict = {}
        for it in bench.items:
            preds[it.id] = "___wrong___" if it.id in self.wrong_ids else it.gt
        return preds


class VLLMInferenceRunner:
    """真实推理：用 vLLM 加载基座 + LoRA adapter 批量推理（占位，待接入）。

    单卡建议用 vLLM 而非训练框架自带 eval，速度快很多。
    TODO:
        - 用 vllm.LLM(model=base, enable_lora=True) 加载基座。
        - 通过 LoRARequest 挂载 adapter_path。
        - 构造多模态 prompt（图像 + 文本 + 问题）批量 generate。
        本环境无 GPU，故此处仅保留接口。
    """

    def __init__(self, base_model: str, **kwargs: object) -> None:
        self.base_model = base_model
        self.kwargs = dict(kwargs)

    def __call__(self, adapter_path: str, bench: Benchmark) -> dict:
        raise NotImplementedError(
            "VLLMInferenceRunner 尚未接入真实 vLLM；冒烟请用 MockInferenceRunner。"
        )
