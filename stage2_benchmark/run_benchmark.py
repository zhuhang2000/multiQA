"""主编排脚本：对 eval set 批量打分并输出对比表。

用法（Milestone 1 smoke test）：
    python -m stage2_benchmark.run_benchmark \\
        --eval-set tests/fixtures/tiny_eval_set.jsonl \\
        --scorers mock \\
        --output-dir outputs/stage2_smoke \\
        --cache-dir outputs/stage2_cache

用法（Milestone 2，接入第一阶段 ours）：
    python -m stage2_benchmark.run_benchmark \\
        --eval-set data/eval_set_labeled.jsonl \\
        --scorers ours,rc2,majority \\
        --output-dir outputs/stage2_benchmark \\
        --cache-dir outputs/stage2_cache
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from typing import Optional

from .eval_set import EvalItem
from .scorers.base import Scorer, ScoreResult, MockScorer
from .metrics.discrimination import summarize_discrimination
from .metrics.calibration import expected_calibration_error, reliability_curve
from .utils.io import read_eval_jsonl, write_score_results, write_metrics_table
from .utils.cache import ScoreCache


# --------------------------------------------------------------------------- #
# Scorer factory                                                                #
# --------------------------------------------------------------------------- #

def _make_mock_vlm():
    from qa_quality_scorer.model import MockVLMScorer
    return MockVLMScorer()


def _make_dummy_calibrator():
    """在合成数据上训练一个占位校准器，方便跑通流程。

    正式使用时请通过 --calibrator-path 加载真正训练好的校准器。
    """
    from qa_quality_scorer.calibrate import LogisticCalibrator
    from qa_quality_scorer.schema import ScoreVector

    c = LogisticCalibrator()
    c.fit(
        [
            ScoreVector(0.1, 0.1, 0.9, 0.1),
            ScoreVector(0.2, 0.15, 0.85, 0.2),
            ScoreVector(0.8, 0.70, 0.90, 0.8),
            ScoreVector(0.75, 0.65, 0.95, 0.75),
        ],
        [0, 0, 1, 1],
    )
    return c


def build_scorer(name: str, args: argparse.Namespace) -> Scorer:
    """按名称实例化 scorer。

    mock / ours / rc2 / majority / vloop 均在此处 factory，
    各自的依赖在 factory 内部延迟 import，不影响其他 scorer 的加载。
    """
    if name == "mock":
        return MockScorer()

    if name == "ours":
        from qa_quality_scorer.scorer import FourComponentScorer
        from .scorers.ours import OursCalibratedScorer

        vlm = _make_mock_vlm()
        four_scorer = FourComponentScorer(vlm=vlm)
        calibrator_path = getattr(args, "calibrator_path", None)
        if calibrator_path:
            from qa_quality_scorer.calibrate import LogisticCalibrator
            calibrator = LogisticCalibrator.load(calibrator_path)
        else:
            warnings.warn(
                "ours scorer：未提供 --calibrator-path，使用合成数据训练的占位校准器。"
                "结果仅供流程验证，请勿用于正式评测。",
                stacklevel=3,
            )
            calibrator = _make_dummy_calibrator()
        return OursCalibratedScorer(four_scorer, calibrator)

    if name == "rc2":
        from .scorers.rc2 import RC2CycleScorer
        return RC2CycleScorer(vlm=_make_mock_vlm())

    if name == "majority":
        from .scorers.majority import MajorityVoteScorer
        return MajorityVoteScorer(vlm=_make_mock_vlm())

    if name == "vloop":
        from .scorers.vloop import VLoopScorer
        return VLoopScorer(vlm=_make_mock_vlm())

    raise ValueError(
        f"未知 scorer: {name!r}。"
        "可选：mock / ours / rc2 / majority / vloop"
    )


# --------------------------------------------------------------------------- #
# Benchmark 核心流程                                                            #
# --------------------------------------------------------------------------- #

def run_one_scorer(
    scorer: Scorer,
    items: list[EvalItem],
    cache: ScoreCache,
) -> list[ScoreResult]:
    """对全部 items 打分，优先读缓存，缺失才调用 scorer。

    scorer.name 已在 build_scorer 中被设为 CLI alias（稳定外部 ID），
    缓存 key、scores 文件名、主表 scorer_name 因此全部一致。
    内部算法名记录在 result.raw["scorer_impl"]，便于溯源。
    """
    impl_name = getattr(scorer, "_impl_name", scorer.name)
    results: list[ScoreResult] = []
    for item in items:
        cached = cache.get(scorer.name, item.id)
        if cached is not None:
            results.append(cached)
        else:
            r = scorer.score(item)
            r.raw.setdefault("scorer_impl", impl_name)
            cache.set(r)
            results.append(r)
    return results


def _nan_safe(v: float) -> Optional[float]:
    """把 NaN 转为 None，CSV/JSON 输出更干净。"""
    return None if (isinstance(v, float) and math.isnan(v)) else v


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="stage2_benchmark.run_benchmark",
        description="第二阶段 Benchmark：对 eval set 批量打分并输出对比表。",
    )
    parser.add_argument("--eval-set", required=True, help="标注好的 eval set JSONL。")
    parser.add_argument(
        "--scorers", default="mock",
        help="逗号分隔的 scorer 名称列表，例如 mock,ours,rc2。"
    )
    parser.add_argument(
        "--output-dir", default="outputs/stage2_benchmark",
        help="输出根目录。"
    )
    parser.add_argument(
        "--cache-dir", default="outputs/stage2_cache",
        help="scorer 输出缓存目录。"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="二分类阈值，用于 error analysis。"
    )
    parser.add_argument(
        "--calibrator-path", default=None,
        help="ours scorer 的预训练校准器路径（JSON）。"
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    """Benchmark 主流程：加载 → 打分 → 计算指标 → 写出结果。"""
    args = parse_args(argv)
    out_dir = args.output_dir
    cache = ScoreCache(args.cache_dir)

    # --- 加载 eval set ---
    items = read_eval_jsonl(args.eval_set)

    # 过滤无 label 样本，并记录跳过数量。
    labeled: list[EvalItem] = []
    skipped_ids: list[str] = []
    for it in items:
        if it.label is None:
            skipped_ids.append(it.id)
        else:
            labeled.append(it)

    if skipped_ids:
        warnings.warn(
            f"跳过 {len(skipped_ids)} 条无 label 样本：{skipped_ids[:5]}{'...' if len(skipped_ids) > 5 else ''}。",
            stacklevel=2,
        )

    if not labeled:
        print("没有已标注样本，退出。", file=sys.stderr)
        return

    print(f"eval set：{len(labeled)} 条已标注样本（跳过 {len(skipped_ids)} 条）。")

    scorer_names = [s.strip() for s in args.scorers.split(",") if s.strip()]
    main_rows: list[dict] = []
    failed: list[str] = []  # 显式请求但初始化/运行失败的 scorer

    for name in scorer_names:
        print(f"\n[{name}] 初始化 scorer...")
        try:
            scorer = build_scorer(name, args)
            # 把 CLI alias 作为稳定外部 ID，统一缓存 / 文件名 / 主表命名。
            scorer._impl_name = type(scorer).name
            scorer.name = name
        except Exception as exc:
            print(f"[{name}] 初始化失败：{exc}", file=sys.stderr)
            failed.append(name)
            continue

        print(f"[{name}] 打分 {len(labeled)} 条...")
        try:
            results = run_one_scorer(scorer, labeled, cache)
        except Exception as exc:
            print(f"[{name}] 打分运行失败：{exc}", file=sys.stderr)
            failed.append(name)
            continue

        # 写出原始打分结果。
        scores_path = os.path.join(out_dir, "scores", f"{name}.jsonl")
        write_score_results(results, scores_path)
        print(f"[{name}] 分数 -> {scores_path}")

        # 对齐 y_true / y_score（以 id 为 key，防止顺序偏移）。
        id_to_score = {r.item_id: r.score for r in results}
        aligned = [(it.label, id_to_score[it.id]) for it in labeled if it.id in id_to_score]
        if not aligned:
            print(f"[{name}] 没有可对齐的结果，跳过指标计算。", file=sys.stderr)
            continue
        y_true, y_score = zip(*aligned)
        y_true, y_score = list(y_true), list(y_score)

        # --- Discrimination metrics ---
        disc = summarize_discrimination(y_true, y_score)

        # --- Calibration metrics (M2) ---
        ece = expected_calibration_error(y_true, y_score)
        curve = reliability_curve(y_true, y_score)

        calib_path = os.path.join(out_dir, "metrics", f"calibration_{name}.json")
        _ensure_dir(calib_path)
        with open(calib_path, "w", encoding="utf-8") as f:
            safe_curve = [
                {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in bin_.items()}
                for bin_ in curve
            ]
            json.dump(
                {"scorer_name": name, "ece": _nan_safe(ece), "reliability_curve": safe_curve},
                f, ensure_ascii=False, indent=2,
            )

        # 尝试绘制 reliability curve（matplotlib 可选）。
        try:
            from .utils.plotting import plot_reliability_curve
            fig_path = os.path.join(out_dir, "figures", f"reliability_{name}.png")
            plot_reliability_curve(curve, fig_path)
            print(f"[{name}] reliability curve -> {fig_path}")
        except ImportError:
            pass
        except Exception as exc:
            warnings.warn(f"[{name}] 绘制 reliability curve 失败：{exc}")

        # --- 构造主表行 ---
        row: dict = {
            "scorer_name": name,
            "n_samples": disc["n_samples"],
            "roc_auc": _nan_safe(disc["roc_auc"]),
            "pr_auc": _nan_safe(disc["pr_auc"]),
            "precision_at_50": _nan_safe(disc.get("precision_at_50")),
            "precision_at_100": _nan_safe(disc.get("precision_at_100")),
            "precision_at_200": _nan_safe(disc.get("precision_at_200")),
            "ece": _nan_safe(ece),
            "mean_score_positive": _nan_safe(disc["mean_score_positive"]),
            "mean_score_negative": _nan_safe(disc["mean_score_negative"]),
        }
        main_rows.append(row)
        print(
            f"[{name}] ROC-AUC={row['roc_auc']:.4f}  "
            f"PR-AUC={row['pr_auc']:.4f}  "
            f"ECE={row['ece']}"
            if row["roc_auc"] is not None else f"[{name}] 指标计算受限（单类别 / 小样本）"
        )

    # --- 写出主对比表 ---
    if main_rows:
        table_path = os.path.join(out_dir, "metrics", "main_table.csv")
        write_metrics_table(main_rows, table_path)
        print(f"\n主对比表 -> {table_path}")
    else:
        print("没有生成任何指标行。", file=sys.stderr)

    # --- 失败的 scorer 必须导致非零退出，避免 CI 把失败评测当成功 ---
    if failed:
        raise SystemExit(
            f"以下 scorer 初始化/运行失败：{failed}（共 {len(failed)}/{len(scorer_names)}）。"
        )


if __name__ == "__main__":
    main()
