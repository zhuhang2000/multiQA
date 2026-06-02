"""命令行入口：对 JSONL 数据批量四维打分。

用法示例：
    python -m qa_quality_scorer.cli_score \\
        --input data/sample.jsonl \\
        --output outputs/scores.jsonl \\
        --model-backend mock
"""

from __future__ import annotations

import argparse
import os

from .io_utils import read_qa_jsonl, write_scores_jsonl
from .model import BaseVLMScorer, MockVLMScorer, QwenVLScorer
from .scorer import FourComponentScorer


def build_model(backend: str, model_path: str | None) -> BaseVLMScorer:
    """按后端名构造模型实例。

    Args:
        backend: "mock" 或 "qwen"。
        model_path: qwen 后端所需的模型路径。

    Returns:
        BaseVLMScorer 实例。

    Raises:
        ValueError: 未知后端，或 qwen 缺少 model_path。
    """
    if backend == "mock":
        return MockVLMScorer()
    if backend == "qwen":
        if not model_path:
            raise ValueError("--model-backend qwen 需要同时提供 --model-path。")
        return QwenVLScorer(model_path=model_path)
    raise ValueError(f"未知的 --model-backend: {backend!r}（可选 'mock' / 'qwen'）")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        prog="qa_quality_scorer.cli_score",
        description="对多模态 QA 数据进行四维质量打分。",
    )
    parser.add_argument("--input", required=True, help="输入 JSONL 路径。")
    parser.add_argument("--output", required=True, help="输出 JSONL 路径。")
    parser.add_argument(
        "--model-backend",
        default="mock",
        help="模型后端：mock（默认）或 qwen。",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="模型权重路径或 repo id（qwen 后端必需）。",
    )
    parser.add_argument(
        "--perturb-k",
        type=int,
        default=3,
        help="语义保持扰动数量，默认 3。",
    )
    parser.add_argument(
        "--compare-mode",
        default="token_f1",
        help="文本比较模式：token_f1（默认）或 exact。",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI 主流程：读取 -> 打分 -> 写出。"""
    args = parse_args(argv)

    model = build_model(args.model_backend, args.model_path)
    scorer = FourComponentScorer(
        vlm=model,
        perturb_k=args.perturb_k,
        compare_mode=args.compare_mode,
    )

    items = read_qa_jsonl(args.input)
    scores = [scorer.score(item) for item in items]

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    write_scores_jsonl(args.output, items, scores)

    print(f"已打分 {len(items)} 条样本 -> {args.output}")


if __name__ == "__main__":
    main()
