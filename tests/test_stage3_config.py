"""配置护城河测试：唯一变量是数据来源，训练超参单点强制一致。"""

from __future__ import annotations

import pytest
import yaml

from stage3_eval.config import (
    assert_groups_identical,
    load_experiment,
)


BASE = {
    "model": "Qwen2-VL-7B-Instruct",
    "finetuning_type": "lora",
    "lora_rank": 16,
    "learning_rate": 1.0e-4,
    "num_train_epochs": 2,
    "seed": 42,
}


def _write_configs(tmp_path, groups):
    base_path = tmp_path / "base_train.yaml"
    base_path.write_text(yaml.safe_dump(BASE), encoding="utf-8")
    exp = {
        "base": "base_train.yaml",
        "candidate_pool": "pool.jsonl",
        "n_target": 4,
        "filter_seed": 42,
        "groups": groups,
    }
    exp_path = tmp_path / "experiment.yaml"
    exp_path.write_text(yaml.safe_dump(exp), encoding="utf-8")
    return str(exp_path)


def test_groups_inherit_base_and_are_identical(tmp_path):
    exp_path = _write_configs(
        tmp_path,
        [{"method": "random"}, {"method": "ours"}, {"method": "strong_api"}],
    )
    exp = load_experiment(exp_path)
    assert [g.method for g in exp.groups] == ["random", "ours", "strong_api"]
    # 每组都继承了 base 的全部超参。
    for g in exp.groups:
        assert g.train_config["learning_rate"] == 1.0e-4
        assert g.train_config["seed"] == 42
    # 三组除 dataset 外完全一致。
    assert_groups_identical(exp.groups)


def test_group_with_training_hyperparam_is_rejected(tmp_path):
    """组内偷偷塞训练超参 -> 破坏唯一变量铁律，必须报错。"""
    exp_path = _write_configs(
        tmp_path,
        [{"method": "ours", "learning_rate": 2.0e-4}, {"method": "random"}],
    )
    with pytest.raises(ValueError, match="训练超参"):
        load_experiment(exp_path)


def test_group_with_unknown_key_is_rejected(tmp_path):
    exp_path = _write_configs(
        tmp_path, [{"method": "ours", "foobar": 1}, {"method": "random"}]
    )
    with pytest.raises(ValueError, match="未知键"):
        load_experiment(exp_path)


def test_duplicate_method_rejected(tmp_path):
    exp_path = _write_configs(tmp_path, [{"method": "ours"}, {"method": "ours"}])
    with pytest.raises(ValueError, match="重复"):
        load_experiment(exp_path)


def test_dataset_override_allowed_but_keeps_hyperparams_identical(tmp_path):
    exp_path = _write_configs(
        tmp_path,
        [
            {"method": "ours", "dataset": "train_ours.json"},
            {"method": "random", "dataset": "train_random.json"},
        ],
    )
    exp = load_experiment(exp_path)
    # dataset 各异是允许的，但超参仍一致。
    assert exp.groups[0].train_config["dataset"] == "train_ours.json"
    assert_groups_identical(exp.groups)


def test_assert_groups_identical_detects_tampering(tmp_path):
    exp_path = _write_configs(tmp_path, [{"method": "ours"}, {"method": "random"}])
    exp = load_experiment(exp_path)
    # 模拟某处被改动了某组超参。
    exp.groups[1].train_config["learning_rate"] = 9.9e-4
    with pytest.raises(AssertionError, match="铁律"):
        assert_groups_identical(exp.groups)
