"""train_lora.py 测试：命令拼装来自 base 超参、mock 训练、断点续跑。"""

from __future__ import annotations

import json
import os

from stage3_eval.config import GroupConfig
from stage3_eval.train_lora import (
    MockTrainer,
    build_llamafactory_command,
    build_swift_command,
    is_done,
    train_group,
)


def _group(method="ours", dataset="train_ours.json"):
    base = {
        "model": "Qwen2-VL-7B-Instruct",
        "finetuning_type": "lora",
        "lora_rank": 16,
        "lora_target": "all",
        "per_device_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 1.0e-4,
        "num_train_epochs": 2,
        "cutoff_len": 2048,
        "seed": 42,
        "bf16": True,
    }
    cfg = dict(base)
    cfg["dataset"] = dataset
    return GroupConfig(method=method, dataset=dataset, train_config=cfg)


def test_llamafactory_command_carries_base_hyperparams():
    cmd = build_llamafactory_command(_group(), "train_ours.json", "out/ours")
    s = " ".join(cmd)
    assert "llamafactory-cli train" in s
    assert "--lora_rank 16" in s
    assert "--learning_rate 0.0001" in s
    assert "--num_train_epochs 2" in s
    assert "--seed 42" in s
    assert "--output_dir out/ours" in s


def test_swift_command_builds():
    cmd = build_swift_command(_group(), "train_ours.json", "out/ours")
    s = " ".join(cmd)
    assert "swift sft" in s
    assert "--lora_rank 16" in s
    assert "--seed 42" in s


def test_mock_train_writes_adapter_and_done(tmp_path):
    out = str(tmp_path / "ours")
    adapter = train_group(MockTrainer(), _group(), "train_ours.json", out)
    assert adapter == out
    assert os.path.exists(os.path.join(out, "adapter_config.json"))
    assert is_done(out)
    info = json.loads(open(os.path.join(out, ".done"), encoding="utf-8").read())
    assert info["method"] == "ours"


def test_resume_skips_completed_group(tmp_path):
    out = str(tmp_path / "ours")
    train_group(MockTrainer(), _group(), "train_ours.json", out)
    # 删掉 adapter 文件但保留 .done：resume 应跳过，不重建 adapter。
    os.remove(os.path.join(out, "adapter_config.json"))
    train_group(MockTrainer(), _group(), "train_ours.json", out, resume=True)
    assert not os.path.exists(os.path.join(out, "adapter_config.json"))
