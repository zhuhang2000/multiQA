"""校验 eval set：字段完整、label 合法、正负都有、配比与分层可用。

在跑 run_benchmark / 算「命门 AUC」之前先过一遍，避免拿一份算不出 AUC
（单类别）或带脏 label 的数据白跑。

用法：
    python -m stage2_benchmark.validate_eval_set --eval-set data/eval_set_labeled.jsonl

退出码：发现硬错误（空文件 / 无已标注样本 / 单类别 / 非法 label / 重复 id）
非零退出；只有软提醒（建议项）时仍 0 退出。
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from typing import Optional

from .eval_set import EvalItem
from .utils.io import read_eval_jsonl

# EvalItem 约定的题型；其余值仅告警，不算硬错误。
_KNOWN_QTYPES = {"choice", "numeric", "blank", "open"}
_KNOWN_SOURCES = {"rule", "human"}


def validate_items(
    items: list[EvalItem],
    min_per_class: int = 1,
) -> tuple[list[str], list[str], dict]:
    """校验 EvalItem 列表，返回 (errors, warnings, stats)。

    errors  会导致非零退出（数据根本不能用）。
    warnings 是建议项（能跑但质量可更好）。
    """
    errors: list[str] = []
    warnings: list[str] = []

    n = len(items)
    if n == 0:
        errors.append("eval set 为空（没有任何样本）。")
        return errors, warnings, {"n_total": 0}

    # --- 重复 id ---
    id_counts = Counter(it.id for it in items)
    dups = [i for i, c in id_counts.items() if c > 1]
    if dups:
        errors.append(f"存在重复 id（{len(dups)} 个），例如 {dups[:5]}。")

    # --- label 合法性与正负统计 ---
    n_pos = n_neg = n_unlabeled = n_illegal = 0
    illegal_examples: list[str] = []
    for it in items:
        if it.label is None:
            n_unlabeled += 1
        elif it.label in (0, 1):
            if it.label == 1:
                n_pos += 1
            else:
                n_neg += 1
        else:
            n_illegal += 1
            if len(illegal_examples) < 5:
                illegal_examples.append(f"{it.id}={it.label!r}")

    if n_illegal:
        errors.append(
            f"label 非法（必须是 0/1/null）共 {n_illegal} 条，例如 {illegal_examples}。"
        )

    n_labeled = n_pos + n_neg
    if n_labeled == 0:
        errors.append("没有任何已标注样本（label 全为 null），无法计算指标。")
    else:
        if n_pos < min_per_class or n_neg < min_per_class:
            errors.append(
                f"正负类样本不足：正例 {n_pos}、负例 {n_neg}（每类至少需 {min_per_class}）。"
                "ROC-AUC 需要正负两类都存在，单类别算不出来。"
            )
        # 配比提醒（不致命）。
        if n_pos and n_neg:
            ratio = max(n_pos, n_neg) / min(n_pos, n_neg)
            if ratio > 4.0:
                warnings.append(
                    f"正负配比偏斜（{n_pos}:{n_neg} ≈ {ratio:.1f}:1），"
                    "建议更均衡（理想 4:6 ~ 6:4），否则 AUC/PR 解释力下降。"
                )

    if n_unlabeled:
        warnings.append(
            f"有 {n_unlabeled} 条未标注（label=null），run_benchmark 会跳过它们。"
        )

    # --- 题型 / 来源 / 失败类型 / 图片 等软检查 ---
    bad_qtype = sorted({it.qtype for it in items if it.qtype not in _KNOWN_QTYPES and it.qtype is not None})
    if bad_qtype:
        warnings.append(f"出现非常规 qtype：{bad_qtype}（建议用 {sorted(_KNOWN_QTYPES)}）。")
    n_no_qtype = sum(1 for it in items if it.qtype is None)
    if n_no_qtype:
        warnings.append(f"有 {n_no_qtype} 条缺 qtype，将无法做题型分层分析。")

    bad_source = sorted({it.source for it in items if it.source and it.source not in _KNOWN_SOURCES})
    if bad_source:
        warnings.append(f"出现非常规 source：{bad_source}（建议 rule/human）。")

    # label=0 建议带 failure_type，便于 error analysis。
    n_neg_no_ft = sum(1 for it in items if it.label == 0 and not it.failure_type)
    if n_neg_no_ft:
        warnings.append(
            f"有 {n_neg_no_ft} 条负例缺 failure_type，建议补上（如 wrong_answer/not_grounded）。"
        )

    # 图片路径存在性（缺失只告警，可能图在别的机器上）。
    missing_imgs = [it.id for it in items if it.image_path and not os.path.exists(it.image_path)]
    if missing_imgs:
        warnings.append(
            f"有 {len(missing_imgs)} 条 image_path 指向的文件不存在，例如 {missing_imgs[:5]}。"
        )

    # 对抗子集占比（信息性）。
    n_adv = sum(1 for it in items if any(t != "normal" for t in it.tags))

    stats = {
        "n_total": n,
        "n_labeled": n_labeled,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_unlabeled": n_unlabeled,
        "n_illegal_label": n_illegal,
        "n_adversarial": n_adv,
        "qtype_dist": dict(Counter(it.qtype or "unknown" for it in items)),
    }
    return errors, warnings, stats


def _print_report(stats: dict, errors: list[str], warnings: list[str]) -> None:
    print("=" * 60)
    print("eval set 校验报告")
    print("=" * 60)
    print(f"总样本        : {stats.get('n_total', 0)}")
    print(f"已标注        : {stats.get('n_labeled', 0)}"
          f"（正例 {stats.get('n_pos', 0)} / 负例 {stats.get('n_neg', 0)}）")
    print(f"未标注(跳过)  : {stats.get('n_unlabeled', 0)}")
    print(f"对抗样本      : {stats.get('n_adversarial', 0)}")
    print(f"题型分布      : {stats.get('qtype_dist', {})}")
    print("-" * 60)
    if warnings:
        print(f"[WARN] 建议项（{len(warnings)}）：")
        for w in warnings:
            print(f"   - {w}")
    if errors:
        print(f"[ERROR] 硬错误（{len(errors)}），数据暂不可用：")
        for e in errors:
            print(f"   - {e}")
    if not errors and not warnings:
        print("[OK] 全部通过，可以直接跑 run_benchmark。")
    elif not errors:
        print("[OK] 无硬错误，可以跑 run_benchmark（建议项可按需优化）。")
    print("=" * 60)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="stage2_benchmark.validate_eval_set",
        description="校验 eval set：字段完整、label 合法、正负都有。",
    )
    parser.add_argument("--eval-set", required=True, help="待校验的 eval set JSONL。")
    parser.add_argument(
        "--min-per-class", type=int, default=1,
        help="每个类别（正/负）的最少样本数，低于此值视为硬错误。",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    items = read_eval_jsonl(args.eval_set)
    errors, warnings, stats = validate_items(items, min_per_class=args.min_per_class)
    _print_report(stats, errors, warnings)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
