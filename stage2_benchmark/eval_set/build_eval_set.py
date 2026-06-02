"""命令行工具：从原始 QA JSONL 构建第二阶段验秤集。

用法：
    python -m stage2_benchmark.eval_set.build_eval_set \\
        --input data/candidate_qa.jsonl \\
        --output data/eval_set.jsonl \\
        --max-samples 1000 \\
        --prefer-qtypes choice,numeric,blank \\
        --seed 42
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import replace
from typing import Optional

from . import EvalItem


def build_eval_set(
    input_path: str,
    output_path: str,
    max_samples: Optional[int] = None,
    prefer_qtypes: Optional[list[str]] = None,
    seed: int = 42,
    split: str = "eval",
) -> list[EvalItem]:
    """构建 eval set 并写出 JSONL。

    Args:
        input_path: 原始 QA JSONL（兼容第一阶段格式，也兼容 EvalItem 格式）。
        output_path: 输出 JSONL 路径。
        max_samples: 最大样本数；None 表示不限制。
        prefer_qtypes: 优先选取的题型，先取这些再补其余。
        seed: 随机抽样种子。
        split: 写入 split 字段的值，默认 "eval"。

    Returns:
        构建完成的 EvalItem 列表。
    """
    # 延迟导入避免循环依赖风险。
    from ..utils.io import read_eval_jsonl, write_eval_jsonl

    items = read_eval_jsonl(input_path)

    # 优先选 prefer_qtypes 的题型。
    if prefer_qtypes:
        preferred = [it for it in items if it.qtype in prefer_qtypes]
        rest = [it for it in items if it.qtype not in prefer_qtypes]
        items = preferred + rest

    # 随机打乱并截断。
    rng = random.Random(seed)
    rng.shuffle(items)
    if max_samples is not None:
        items = items[:max_samples]

    # 标记 split。
    items = [replace(it, split=split) for it in items]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    write_eval_jsonl(items, output_path)
    return items


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建第二阶段验秤集。")
    parser.add_argument("--input", required=True, help="原始 QA JSONL 路径。")
    parser.add_argument("--output", required=True, help="输出 eval set JSONL 路径。")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--prefer-qtypes", default="", help="逗号分隔的优先题型。")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="eval")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    prefer_qtypes = (
        [q.strip() for q in args.prefer_qtypes.split(",") if q.strip()]
        or None
    )
    items = build_eval_set(
        input_path=args.input,
        output_path=args.output,
        max_samples=args.max_samples,
        prefer_qtypes=prefer_qtypes,
        seed=args.seed,
        split=args.split,
    )
    print(f"构建完成：{len(items)} 条 -> {args.output}")


if __name__ == "__main__":
    main()
