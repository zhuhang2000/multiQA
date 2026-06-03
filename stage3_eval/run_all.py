"""串行编排：把全链路串起来，单卡一次跑完一整轮。

    filter（三份）-> prepare（三份）-> train（串行三组）-> eval（三组）
    -> collapse_mon（三组）-> 汇总成对比表。

单卡全流程可能跑一两天，因此：
    - 全程打日志（stdout + results/run_all.log）。
    - 每个环节都可断点续跑：filter/prepare 产物存在则跳过，train 用 .done 标记跳过，
      eval/collapse 结果存在则跳过；中途挂了重启不必全重来。

铁律落地：起训前调用 config.assert_groups_identical，把「三组除数据外超参完全
一致」断言成事实。先用几百条小数据把整条链路跑通（train_backend: mock，无 GPU），
确认不 OOM、确认能出分，再上正式的 1~3 万条 + 真实后端。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
from typing import Callable, Optional

from qa_quality_scorer.io_utils import read_qa_jsonl
from qa_quality_scorer.schema import QAItem

from .config import ExperimentConfig, GroupConfig, assert_groups_identical, load_experiment
from .filter import StrongApiCache, filter_by_method
from .prepare_data import prepare_dataset
from .train_lora import get_trainer, train_group
from .eval_down import (
    Benchmark,
    MockInferenceRunner,
    check_contamination,
    evaluate,
    read_benchmark_jsonl,
)
from .collapse_mon import MockProbeModel, measure_visual_dependence, read_probe_set


# --------------------------------------------------------------------------- #
# 日志                                                                          #
# --------------------------------------------------------------------------- #

def _setup_logger(log_path: str) -> logging.Logger:
    d = os.path.dirname(os.path.abspath(log_path))
    if d:
        os.makedirs(d, exist_ok=True)
    logger = logging.getLogger("stage3_eval.run_all")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# --------------------------------------------------------------------------- #
# mock providers（冒烟用，无 GPU / 无 API）                                       #
# --------------------------------------------------------------------------- #

def mock_strong_api_quality(item: QAItem) -> float:
    """冒烟用的确定性「强模型质量分」：由内容 hash 映射到 [0,1]，不调用任何 API。"""
    h = hashlib.sha256((item.question + "|" + item.answer).encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


# --------------------------------------------------------------------------- #
# 各环节                                                                        #
# --------------------------------------------------------------------------- #

def _write_qa_jsonl(items: list[QAItem], path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            row = {
                "id": it.id,
                "image_path": it.image_path,
                "text": it.text,
                "question": it.question,
                "answer": it.answer,
                "qtype": it.qtype,
            }
            if it.meta:
                row["meta"] = it.meta
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def step_filter_and_prepare(
    exp: ExperimentConfig,
    candidates: list[QAItem],
    logger: logging.Logger,
    quality_fn: Optional[Callable[[QAItem], float]],
    force: bool = False,
) -> dict[str, str]:
    """对每组各筛一份【等量】数据并转成训练格式。返回 {method: train_json_path}。"""
    train_paths: dict[str, str] = {}
    cache = StrongApiCache(os.path.join(exp.output_root, "strong_api_cache.jsonl"))

    for g in exp.groups:
        out_dir = exp.group_output_dir(g.method)
        filtered_path = os.path.join(out_dir, f"filtered_{g.method}.jsonl")
        train_path = g.dataset or os.path.join(out_dir, f"train_{g.method}.json")
        train_paths[g.method] = train_path

        if not force and os.path.exists(train_path) and os.path.exists(filtered_path):
            logger.info("[filter/%s] 已存在，跳过（断点续跑）：%s", g.method, train_path)
            continue

        logger.info("[filter/%s] 筛 %d 条（同量对照）...", g.method, exp.n_target)
        selected = filter_by_method(
            candidates,
            method=g.method,
            n_target=exp.n_target,
            seed=exp.filter_seed,
            quality_fn=quality_fn if g.method == "strong_api" else None,
            cache=cache if g.method == "strong_api" else None,
        )
        assert len(selected) == exp.n_target, "筛出数量必须等于 n_target（铁律）。"
        _write_qa_jsonl(selected, filtered_path)

        stats = prepare_dataset(selected, train_path, fmt="sharegpt")
        logger.info(
            "[prepare/%s] -> %s（共 %d，含图 %d，纯文本 %d）",
            g.method, train_path, stats["n_total"], stats["n_image"], stats["n_text_only"],
        )
    return train_paths


def step_train(
    exp: ExperimentConfig,
    train_paths: dict[str, str],
    logger: logging.Logger,
) -> dict[str, str]:
    """串行训练三组。返回 {method: adapter_path}。"""
    # 铁律核验：三组除数据外超参完全一致，否则起训前就断言失败。
    assert_groups_identical(exp.groups)
    logger.info("已核验三组训练超参一致（唯一变量=数据来源）。")

    trainer = get_trainer(exp.train_backend)
    adapters: dict[str, str] = {}
    for g in exp.groups:
        out_dir = exp.group_output_dir(g.method)
        logger.info("[train/%s] 后端=%s -> %s", g.method, exp.train_backend, out_dir)
        adapter = train_group(trainer, g, train_paths[g.method], out_dir, resume=True)
        adapters[g.method] = adapter
        logger.info("[train/%s] 完成，adapter=%s", g.method, adapter)
    return adapters


def step_eval(
    exp: ExperimentConfig,
    adapters: dict[str, str],
    benchmarks: list[Benchmark],
    train_items_by_method: dict[str, list[QAItem]],
    runner,
    logger: logging.Logger,
    force: bool = False,
) -> dict[str, dict]:
    """对每组 adapter 跑分（分层）+ 污染检查。返回 {method: eval_result}。"""
    results: dict[str, dict] = {}
    for g in exp.groups:
        out_dir = exp.group_output_dir(g.method)
        eval_path = os.path.join(out_dir, "eval.json")
        if not force and os.path.exists(eval_path):
            with open(eval_path, encoding="utf-8") as f:
                results[g.method] = json.load(f)
            logger.info("[eval/%s] 已存在，跳过：%s", g.method, eval_path)
            continue

        logger.info("[eval/%s] 在 %d 个 benchmark 上跑分...", g.method, len(benchmarks))
        scores = evaluate(adapters[g.method], benchmarks, runner)

        # 污染检查：该组训练集 vs 各 benchmark 测试集。
        contamination: dict[str, dict] = {}
        for bench in benchmarks:
            contamination[bench.name] = check_contamination(
                train_items_by_method[g.method], bench.items
            )

        result = {"method": g.method, "scores": scores, "contamination": contamination}
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        results[g.method] = result
        for bname, s in scores.items():
            logger.info(
                "[eval/%s] %s overall=%.4f  污染率=%.4f",
                g.method, bname, s["overall"], contamination[bname]["overlap_rate"],
            )
    return results


def step_collapse(
    exp: ExperimentConfig,
    adapters: dict[str, str],
    probe_set: list[QAItem],
    probe_model_factory: Callable[[Optional[str]], object],
    logger: logging.Logger,
    force: bool = False,
) -> dict[str, float]:
    """基线 + 三组的视觉依赖 S_vis 均值。返回 {method/'baseline': s_vis_mean}。"""
    s_vis: dict[str, float] = {}
    if not probe_set:
        logger.warning("探针集为空，跳过 collapse 监控。")
        return s_vis

    # 基线：未微调的原始模型（adapter=None）作参照。
    baseline_model = probe_model_factory(None)
    s_vis["baseline"] = measure_visual_dependence(baseline_model, probe_set)["s_vis_mean"]
    logger.info("[collapse/baseline] S_vis_mean=%.4f", s_vis["baseline"])

    for g in exp.groups:
        out_dir = exp.group_output_dir(g.method)
        report_path = os.path.join(out_dir, "collapse.json")
        if not force and os.path.exists(report_path):
            with open(report_path, encoding="utf-8") as f:
                s_vis[g.method] = json.load(f)["s_vis_mean"]
            logger.info("[collapse/%s] 已存在，跳过：%s", g.method, report_path)
            continue

        model = probe_model_factory(adapters[g.method])
        report = measure_visual_dependence(model, probe_set)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        s_vis[g.method] = report["s_vis_mean"]
        delta = report["s_vis_mean"] - s_vis["baseline"]
        logger.info(
            "[collapse/%s] S_vis_mean=%.4f（相对基线 %+.4f，越高越保住视觉依赖）",
            g.method, report["s_vis_mean"], delta,
        )
    return s_vis


def step_summarize(
    exp: ExperimentConfig,
    eval_results: dict[str, dict],
    s_vis: dict[str, float],
    logger: logging.Logger,
) -> str:
    """汇总成对比表（每组一行：各 benchmark overall + 污染率 + S_vis）。"""
    bench_names = exp.benchmarks
    rows: list[dict] = []
    for g in exp.groups:
        res = eval_results.get(g.method, {})
        scores = res.get("scores", {})
        contam = res.get("contamination", {})
        row: dict = {"method": g.method, "note": g.note}
        for bname in bench_names:
            # 未执行的评测写明确的 "NA"，绝不默认成 0.0——否则会把「没跑」
            # 伪装成「跑了但得 0 分」，污染实验结论。
            sc = scores.get(bname)
            cn = contam.get(bname)
            row[f"{bname}_acc"] = round(sc["overall"], 4) if sc else "NA"
            row[f"{bname}_contam"] = round(cn["overlap_rate"], 4) if cn else "NA"
        row["s_vis"] = round(s_vis[g.method], 4) if g.method in s_vis else "NA"
        row["s_vis_vs_baseline"] = (
            round(s_vis[g.method] - s_vis["baseline"], 4)
            if g.method in s_vis and "baseline" in s_vis
            else "NA"
        )
        rows.append(row)

    table_path = os.path.join(exp.output_root, "summary.csv")
    os.makedirs(exp.output_root, exist_ok=True)
    if rows:
        with open(table_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    with open(os.path.join(exp.output_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"baseline_s_vis": s_vis.get("baseline"), "rows": rows}, f, ensure_ascii=False, indent=2)

    logger.info("汇总对比表 -> %s", table_path)
    return table_path


# --------------------------------------------------------------------------- #
# 编排主流程                                                                     #
# --------------------------------------------------------------------------- #

def _resolve_path(base_dir: str, path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(base_dir, path)


def _benchmarks_dir(root: str, benchmarks_dir: Optional[str]) -> str:
    """benchmark 目录：显式优先，否则 <root>/data/benchmarks。"""
    return benchmarks_dir or _resolve_path(root, "data/benchmarks")


def _nonempty_jsonl(path: str) -> bool:
    """文件存在且至少有一行非空内容。"""
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        return any(line.strip() for line in f)


def validate_inputs(
    exp: ExperimentConfig,
    root: str,
    benchmarks_dir: Optional[str] = None,
) -> None:
    """preflight：在 filter/train 之前统一校验所有输入文件存在且非空。

    把「缺数据」挡在跑训练（单卡一两天）之前，并杜绝缺失 benchmark 被静默跳过、
    summary 反而写成 0.0 的情况——缺文件直接 ValueError，绝不带病前进。

    校验对象：候选池、probe（若声明）、exp.benchmarks 里每个 benchmark 文件。
    """
    bdir = _benchmarks_dir(root, benchmarks_dir)
    problems: list[str] = []

    pool = _resolve_path(root, exp.candidate_pool)
    if not _nonempty_jsonl(pool):
        problems.append(f"候选池缺失或为空：{pool}")

    if exp.probe_set:
        ppath = _resolve_path(root, exp.probe_set)
        if not _nonempty_jsonl(ppath):
            problems.append(f"探针集声明了但缺失或为空：{ppath}")

    if not exp.benchmarks:
        problems.append("experiment.yaml 未声明任何 benchmark。")
    for name in exp.benchmarks:
        bpath = os.path.join(bdir, f"{name}.jsonl")
        if not _nonempty_jsonl(bpath):
            problems.append(f"benchmark '{name}' 缺失或为空：{bpath}")

    if problems:
        raise ValueError(
            "输入校验失败（请补齐后再跑，避免白训一两天）：\n  - "
            + "\n  - ".join(problems)
        )


def run_experiment(
    exp: ExperimentConfig,
    root: str,
    *,
    runner=None,
    probe_model_factory: Optional[Callable[[Optional[str]], object]] = None,
    quality_fn: Optional[Callable[[QAItem], float]] = None,
    benchmarks_dir: Optional[str] = None,
    force: bool = False,
) -> str:
    """跑完一整轮实验，返回汇总表路径。

    路径解析规则（明确、可预期）：experiment.yaml 内的相对路径
    （candidate_pool / probe_set / output_root）一律相对 `root` 解析；benchmark
    默认在 `<root>/data/benchmarks`，可用 benchmarks_dir 覆盖。

    providers（runner / probe_model_factory / quality_fn）未注入时按 train_backend
    选默认值：mock 后端用 mock providers，真实后端则要求显式注入（本环境无 GPU）。
    """
    # 统一路径解析：output_root 也相对 root（与 candidate_pool/probe_set 一致），
    # 否则会出现「输入相对 root、输出却落到当前工作目录」的不一致。原地解析后
    # 幂等（绝对路径再 resolve 不变），下游 group_output_dir / summary / log 全部跟随。
    exp.output_root = _resolve_path(root, exp.output_root)

    # preflight 必须先于任何输出/日志创建：缺数据立刻失败，连 output_root（及
    # run_all.log）都不应被创建，避免「没跑成功却留下一堆空目录」。
    validate_inputs(exp, root, benchmarks_dir)

    logger = _setup_logger(os.path.join(exp.output_root, "run_all.log"))
    logger.info("=== stage3_eval 开始：backend=%s, n_target=%d, groups=%s ===",
                exp.train_backend, exp.n_target, [g.method for g in exp.groups])
    logger.info("输出根目录：%s", exp.output_root)

    is_mock = exp.train_backend == "mock"
    if runner is None:
        runner = MockInferenceRunner() if is_mock else None
    if probe_model_factory is None:
        probe_model_factory = (lambda _adapter: MockProbeModel()) if is_mock else None
    if quality_fn is None:
        quality_fn = mock_strong_api_quality if is_mock else None
    if runner is None or probe_model_factory is None:
        raise ValueError(
            "非 mock 后端需显式注入 runner 与 probe_model_factory（真实 vLLM/adapter 推理）。"
        )

    # --- 候选池 ---
    pool_path = _resolve_path(root, exp.candidate_pool)
    candidates = read_qa_jsonl(pool_path)
    logger.info("候选池 %d 条：%s", len(candidates), pool_path)

    # --- filter + prepare ---
    train_paths = step_filter_and_prepare(exp, candidates, logger, quality_fn, force=force)
    train_items_by_method = {
        g.method: read_qa_jsonl(
            os.path.join(exp.group_output_dir(g.method), f"filtered_{g.method}.jsonl")
        )
        for g in exp.groups
    }

    # --- train（串行）---
    adapters = step_train(exp, train_paths, logger)

    # --- benchmarks（已由 validate_inputs 保证存在且非空，直接加载，缺失即真错误）---
    bdir = _benchmarks_dir(root, benchmarks_dir)
    benchmarks: list[Benchmark] = [
        read_benchmark_jsonl(name, os.path.join(bdir, f"{name}.jsonl"))
        for name in exp.benchmarks
    ]

    # --- eval ---
    eval_results = step_eval(
        exp, adapters, benchmarks, train_items_by_method, runner, logger, force=force
    )

    # --- collapse_mon ---
    probe_set: list[QAItem] = []
    if exp.probe_set:
        # 已由 validate_inputs 保证存在且非空。
        probe_set = read_probe_set(_resolve_path(root, exp.probe_set))
    s_vis = step_collapse(exp, adapters, probe_set, probe_model_factory, logger, force=force)

    # --- summary ---
    table_path = step_summarize(exp, eval_results, s_vis, logger)
    logger.info("=== stage3_eval 结束 ===")
    return table_path


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="stage3_eval.run_all",
        description="第三阶段下游对照实验：filter->prepare->train->eval->monitor->汇总。",
    )
    parser.add_argument(
        "--config", default="stage3_eval/configs/experiment.yaml",
        help="experiment.yaml 路径。",
    )
    parser.add_argument(
        "--root", default=None,
        help="相对路径解析根目录：experiment.yaml 内 candidate_pool / probe_set 等"
             "相对路径相对此目录解析。默认=当前工作目录。",
    )
    parser.add_argument(
        "--benchmarks-dir", default=None,
        help="benchmark JSONL 目录（默认 <root>/data/benchmarks）。",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="忽略断点续跑，强制重算所有环节。",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    exp = load_experiment(args.config)
    # 路径解析规则明确：相对路径相对 --root（默认当前工作目录），不再反推目录层级。
    root = os.path.abspath(args.root) if args.root else os.getcwd()
    run_experiment(exp, root, benchmarks_dir=args.benchmarks_dir, force=args.force)


if __name__ == "__main__":
    main()
