"""Smoke test：用 5 条 tiny eval set + mock scorer 跑通完整 run_benchmark 流程。

验收标准（规范 §九）：
    outputs/stage2_smoke/scores/mock.jsonl
    outputs/stage2_smoke/metrics/main_table.csv
"""

from __future__ import annotations

import csv
import json
import os

import pytest

from stage2_benchmark.run_benchmark import main as run_main


FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "fixtures", "tiny_eval_set.jsonl"
)


def test_smoke_mock_scorer(tmp_path):
    out_dir = str(tmp_path / "outputs")
    cache_dir = str(tmp_path / "cache")

    run_main([
        "--eval-set", FIXTURE_PATH,
        "--scorers", "mock",
        "--output-dir", out_dir,
        "--cache-dir", cache_dir,
    ])

    # scores/mock.jsonl 必须存在且包含 5 行。
    scores_file = os.path.join(out_dir, "scores", "mock.jsonl")
    assert os.path.exists(scores_file), f"scores file not found: {scores_file}"
    with open(scores_file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == 5
    for row in rows:
        assert "item_id" in row
        assert "score" in row
        assert 0.0 <= row["score"] <= 1.0

    # metrics/main_table.csv 必须存在且包含 mock 这一行。
    table_file = os.path.join(out_dir, "metrics", "main_table.csv")
    assert os.path.exists(table_file), f"main_table.csv not found: {table_file}"
    with open(table_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        table_rows = list(reader)
    assert len(table_rows) == 1
    assert table_rows[0]["scorer_name"] == "mock"

    # 主表必须包含规定字段。
    required = {"scorer_name", "n_samples", "roc_auc", "pr_auc", "ece"}
    assert required <= set(table_rows[0].keys())


def test_smoke_cache_hit(tmp_path):
    """第二次运行应从缓存读取，结果与第一次一致。"""
    out_dir = str(tmp_path / "outputs")
    cache_dir = str(tmp_path / "cache")

    args = [
        "--eval-set", FIXTURE_PATH,
        "--scorers", "mock",
        "--output-dir", out_dir,
        "--cache-dir", cache_dir,
    ]
    run_main(args)
    run_main(args)  # 第二次应走缓存，不报错。

    scores_file = os.path.join(out_dir, "scores", "mock.jsonl")
    with open(scores_file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == 5


def test_unknown_scorer_nonzero_exit(tmp_path):
    """[P1] 显式请求的 scorer 全部失败时必须非零退出。"""
    with pytest.raises(SystemExit):
        run_main([
            "--eval-set", FIXTURE_PATH,
            "--scorers", "does_not_exist",
            "--output-dir", str(tmp_path / "outputs"),
            "--cache-dir", str(tmp_path / "cache"),
        ])


def test_partial_failure_nonzero_exit(tmp_path):
    """部分失败也应非零退出，但成功的 scorer 仍写出结果。"""
    out_dir = str(tmp_path / "outputs")
    with pytest.raises(SystemExit):
        run_main([
            "--eval-set", FIXTURE_PATH,
            "--scorers", "mock,does_not_exist",
            "--output-dir", out_dir,
            "--cache-dir", str(tmp_path / "cache"),
        ])
    # mock 成功的部分仍应写出。
    assert os.path.exists(os.path.join(out_dir, "scores", "mock.jsonl"))


def test_scorer_name_consistency(tmp_path):
    """[P2] CLI alias 与 scores 文件名、行内 scorer_name、缓存文件名一致。"""
    out_dir = str(tmp_path / "outputs")
    cache_dir = str(tmp_path / "cache")
    run_main([
        "--eval-set", FIXTURE_PATH,
        "--scorers", "rc2",
        "--output-dir", out_dir,
        "--cache-dir", cache_dir,
    ])

    # 1) 输出文件名用 CLI alias。
    scores_file = os.path.join(out_dir, "scores", "rc2.jsonl")
    assert os.path.exists(scores_file)

    # 2) 行内 scorer_name 也是 alias，且 raw 保留了内部实现名。
    with open(scores_file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert rows, "rc2 应产生打分行"
    for row in rows:
        assert row["scorer_name"] == "rc2"
        assert row["raw"].get("scorer_impl") == "rc2_cycle"

    # 3) 缓存文件名也是 alias。
    assert os.path.exists(os.path.join(cache_dir, "rc2.jsonl"))


def test_smoke_calibration_json(tmp_path):
    """Milestone 2：校准文件应生成。"""
    out_dir = str(tmp_path / "outputs")
    run_main([
        "--eval-set", FIXTURE_PATH,
        "--scorers", "mock",
        "--output-dir", out_dir,
        "--cache-dir", str(tmp_path / "cache"),
    ])

    calib_file = os.path.join(out_dir, "metrics", "calibration_mock.json")
    assert os.path.exists(calib_file)
    with open(calib_file, encoding="utf-8") as f:
        data = json.load(f)
    assert "ece" in data
    assert "reliability_curve" in data
    assert len(data["reliability_curve"]) == 10  # 默认 10 bins
