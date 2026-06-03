"""端到端冒烟：mock 后端把 filter->prepare->train->eval->collapse->汇总 跑通一遍。

对应规范的核心叮嘱：先用小数据把整条链路在单卡上跑通（这里用 mock 无 GPU），
确认能出分、能出汇总表，再上正式数据 + 真实后端。
"""

from __future__ import annotations

import csv
import json
import os

import yaml

import pytest

from stage3_eval.config import load_experiment
from stage3_eval.run_all import run_experiment, validate_inputs


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_workspace(tmp_path):
    base = str(tmp_path)

    # 候选池：10 条，带 calibrated_score（供 ours）。
    pool = []
    for i in range(10):
        pool.append({
            "id": f"c{i:03d}",
            "image_path": f"imgs/{i}.png",
            "text": f"context number {i}",
            "question": f"candidate question {i}?",
            "answer": f"answer {i}",
            "qtype": "open",
            "calibrated_score": i / 10.0,
        })
    _write_jsonl(os.path.join(base, "candidates.jsonl"), pool)

    # 探针集。
    probe = [
        {"id": "p1", "image_path": "p1.png", "text": "probe ctx one", "question": "what is shown?", "answer": "a"},
        {"id": "p2", "image_path": "p2.png", "text": "probe ctx two", "question": "describe the image", "answer": "b"},
    ]
    _write_jsonl(os.path.join(base, "probe.jsonl"), probe)

    # 两个 benchmark，问题与候选池不同 -> 污染率应为 0。
    _write_jsonl(os.path.join(base, "benchmarks", "demoA.jsonl"), [
        {"id": "a1", "question": "what is 2+2", "gt": "4", "qtype": "numeric"},
        {"id": "a2", "question": "pick the cat", "gt": "A", "qtype": "choice"},
    ])
    _write_jsonl(os.path.join(base, "benchmarks", "demoB.jsonl"), [
        {"id": "b1", "question": "color of clear sky", "gt": "blue", "qtype": "open"},
    ])

    # base_train.yaml
    base_train = {
        "model": "Qwen2-VL-7B-Instruct", "finetuning_type": "lora", "lora_rank": 16,
        "lora_target": "all", "per_device_batch_size": 2, "gradient_accumulation_steps": 8,
        "learning_rate": 1.0e-4, "num_train_epochs": 2, "cutoff_len": 2048,
        "seed": 42, "bf16": True,
    }
    (tmp_path / "base_train.yaml").write_text(yaml.safe_dump(base_train), encoding="utf-8")

    exp = {
        "base": "base_train.yaml",
        "candidate_pool": "candidates.jsonl",
        "n_target": 4,
        "filter_seed": 42,
        "train_backend": "mock",
        "output_root": os.path.join(base, "results"),
        "benchmarks": ["demoA", "demoB"],
        "probe_set": "probe.jsonl",
        "groups": [{"method": "random"}, {"method": "ours"}, {"method": "strong_api"}],
    }
    exp_path = tmp_path / "experiment.yaml"
    exp_path.write_text(yaml.safe_dump(exp), encoding="utf-8")
    return str(exp_path), base


def test_end_to_end_mock(tmp_path):
    exp_path, base = _build_workspace(tmp_path)
    exp = load_experiment(exp_path)
    table_path = run_experiment(
        exp, base, benchmarks_dir=os.path.join(base, "benchmarks")
    )

    # 汇总表存在且三组各一行。
    assert os.path.exists(table_path)
    with open(table_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["method"] for r in rows} == {"random", "ours", "strong_api"}

    # 关键列齐全。
    cols = set(rows[0].keys())
    assert {"demoA_acc", "demoA_contam", "demoB_acc", "s_vis", "s_vis_vs_baseline"} <= cols

    # mock 推理返回 gt -> 全对；污染率应为 0。
    for r in rows:
        assert float(r["demoA_acc"]) == 1.0
        assert float(r["demoA_contam"]) == 0.0
        assert float(r["s_vis"]) > 0.0

    # 每组产物齐全：adapter / .done / eval.json / collapse.json / 训练数据。
    for method in ("random", "ours", "strong_api"):
        gdir = os.path.join(base, "results", method)
        assert os.path.exists(os.path.join(gdir, ".done"))
        assert os.path.exists(os.path.join(gdir, "adapter_config.json"))
        assert os.path.exists(os.path.join(gdir, "eval.json"))
        assert os.path.exists(os.path.join(gdir, "collapse.json"))
        assert os.path.exists(os.path.join(gdir, f"train_{method}.json"))

    # 同量对照：三组筛出的训练集条数相同。
    sizes = []
    for method in ("random", "ours", "strong_api"):
        data = json.loads(open(os.path.join(base, "results", method, f"train_{method}.json"), encoding="utf-8").read())
        sizes.append(len(data))
    assert sizes == [4, 4, 4]


def test_missing_benchmark_raises_before_training(tmp_path):
    """[P1] 缺失 benchmark 必须直接报错，不能静默跳过、summary 写成 0.0。"""
    exp_path, base = _build_workspace(tmp_path)
    exp = load_experiment(exp_path)
    exp.benchmarks.append("doesNotExist")  # 声明一个不存在的 benchmark
    with pytest.raises(ValueError, match="doesNotExist"):
        run_experiment(exp, base, benchmarks_dir=os.path.join(base, "benchmarks"))
    # 训练不应启动：results 目录里不应出现 .done。
    assert not os.path.exists(os.path.join(base, "results", "ours", ".done"))


def test_empty_candidate_pool_raises(tmp_path):
    exp_path, base = _build_workspace(tmp_path)
    open(os.path.join(base, "candidates.jsonl"), "w").close()  # 清空
    exp = load_experiment(exp_path)
    with pytest.raises(ValueError, match="候选池"):
        validate_inputs(exp, base, benchmarks_dir=os.path.join(base, "benchmarks"))


def test_missing_probe_raises_when_declared(tmp_path):
    exp_path, base = _build_workspace(tmp_path)
    os.remove(os.path.join(base, "probe.jsonl"))
    exp = load_experiment(exp_path)
    with pytest.raises(ValueError, match="探针集"):
        validate_inputs(exp, base, benchmarks_dir=os.path.join(base, "benchmarks"))


def test_root_resolution_is_explicit(tmp_path):
    """[P2] 相对路径相对显式 root 解析；错误 root 会被 preflight 拦下。"""
    exp_path, base = _build_workspace(tmp_path)
    exp = load_experiment(exp_path)
    # 正确 root：通过。
    validate_inputs(exp, base, benchmarks_dir=os.path.join(base, "benchmarks"))
    # 错误 root：候选池/探针都解析不到 -> 报错（而非悄悄指向别处）。
    wrong_root = str(tmp_path / "nonexistent_root")
    with pytest.raises(ValueError):
        validate_inputs(exp, wrong_root, benchmarks_dir=os.path.join(base, "benchmarks"))


def test_output_root_relative_is_resolved_against_root(tmp_path):
    """[P2] output_root 相对路径应相对 --root 解析，而非当前工作目录。"""
    exp_path, base = _build_workspace(tmp_path)
    exp = load_experiment(exp_path)
    exp.output_root = "results_rel"  # 相对路径
    run_experiment(exp, base, benchmarks_dir=os.path.join(base, "benchmarks"))
    # 解析后 output_root 落在 root 下，summary 也在那里。
    assert exp.output_root == os.path.join(base, "results_rel")
    assert os.path.exists(os.path.join(base, "results_rel", "summary.csv"))


def test_preflight_failure_creates_no_output_root(tmp_path):
    """[P2] preflight 先于日志/输出：缺数据时连 output_root 都不应被创建。"""
    exp_path, base = _build_workspace(tmp_path)
    exp = load_experiment(exp_path)
    exp.output_root = os.path.join(base, "results_should_not_exist")
    exp.benchmarks.append("ghostBench")  # 触发 preflight 失败
    with pytest.raises(ValueError, match="ghostBench"):
        run_experiment(exp, base, benchmarks_dir=os.path.join(base, "benchmarks"))
    assert not os.path.exists(exp.output_root)


def test_resume_second_run_is_idempotent(tmp_path):
    exp_path, base = _build_workspace(tmp_path)
    exp = load_experiment(exp_path)
    bdir = os.path.join(base, "benchmarks")
    t1 = run_experiment(exp, base, benchmarks_dir=bdir)
    # 第二次：全部断点命中，不报错，仍产出同一张表。
    t2 = run_experiment(exp, base, benchmarks_dir=bdir)
    assert t1 == t2
    assert os.path.exists(t2)
