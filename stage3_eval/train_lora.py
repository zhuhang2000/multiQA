"""串行跑三组 LoRA 训练——调成熟后端，不自己写训练循环。

职责：
    读各组配置 -> 拼出训练命令 -> 串行执行 -> 把 LoRA adapter 存到 results/{method}/。

单卡注意（写进实现里，不靠人记得）：
    - 串行，不并行。每组训完调 torch.cuda.empty_cache() 并尽量确认显存释放，
      否则第二组 OOM。
    - 断点续跑：某组训完打 .done 标记文件，重启时跳过已完成的组
      （单卡跑一两天，中途挂了不能全重来）。
    - 三组除数据外超参完全一致，由 config.assert_groups_identical 在起训前断言。

后端：
    mock          冒烟用，不需要 GPU，只写一个占位 adapter 目录 + .done。
    llamafactory  调 llamafactory-cli train，超参由 base_train.yaml 注入。
    swift         调 swift sft。
真实后端在本环境无 GPU，故 build_*_command 可单测，实际 run 时才 subprocess。
"""

from __future__ import annotations

import json
import os
import subprocess
from abc import ABC, abstractmethod
from typing import Optional

from .config import GroupConfig

DONE_MARKER = ".done"


def _empty_cuda_cache() -> bool:
    """尽量释放显存。无 torch / 无 GPU 时静默返回 False。"""
    try:
        import torch
    except ImportError:
        return False
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            return True
    except Exception:
        return False
    return False


def is_done(output_dir: str) -> bool:
    """该组是否已训完（存在 .done 标记）。"""
    return os.path.exists(os.path.join(output_dir, DONE_MARKER))


def _mark_done(output_dir: str, info: dict) -> None:
    with open(os.path.join(output_dir, DONE_MARKER), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


class Trainer(ABC):
    """训练后端统一接口。所有后端都把 adapter 存到 output_dir 并打 .done。"""

    name: str = "base"

    @abstractmethod
    def train(self, group: GroupConfig, dataset_path: str, output_dir: str) -> str:
        """训练一组，返回 adapter 路径。"""
        ...


class MockTrainer(Trainer):
    """冒烟用的假训练：不动 GPU，只产出占位 adapter，让全链路能跑通。"""

    name = "mock"

    def train(self, group: GroupConfig, dataset_path: str, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        # 写一个占位 adapter_config.json，模拟 LoRA adapter 目录结构。
        adapter_cfg = {
            "peft_type": "LORA",
            "r": group.train_config.get("lora_rank"),
            "target_modules": group.train_config.get("lora_target"),
            "base_model_name_or_path": group.train_config.get("model"),
            "_mock": True,
            "_method": group.method,
            "_dataset": dataset_path,
        }
        with open(os.path.join(output_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(adapter_cfg, f, ensure_ascii=False, indent=2)
        return output_dir


def build_llamafactory_command(
    group: GroupConfig, dataset_path: str, output_dir: str
) -> list[str]:
    """拼 LLaMA-Factory 训练命令（超参全部来自 base_train.yaml，单点控制）。

    分离成纯函数便于单测：可在无 GPU 环境断言命令里超参与 base 完全一致。
    """
    c = group.train_config
    return [
        "llamafactory-cli", "train",
        "--stage", "sft",
        "--do_train", "true",
        "--model_name_or_path", str(c["model"]),
        "--finetuning_type", str(c["finetuning_type"]),
        "--lora_rank", str(c["lora_rank"]),
        "--lora_target", str(c["lora_target"]),
        "--dataset", dataset_path,
        "--cutoff_len", str(c["cutoff_len"]),
        "--per_device_train_batch_size", str(c["per_device_batch_size"]),
        "--gradient_accumulation_steps", str(c["gradient_accumulation_steps"]),
        "--learning_rate", str(c["learning_rate"]),
        "--num_train_epochs", str(c["num_train_epochs"]),
        "--seed", str(c["seed"]),
        "--bf16", str(bool(c.get("bf16", True))).lower(),
        "--output_dir", output_dir,
        "--overwrite_output_dir", "true",
    ]


def build_swift_command(
    group: GroupConfig, dataset_path: str, output_dir: str
) -> list[str]:
    """拼 ms-swift 训练命令（超参同样来自 base_train.yaml）。"""
    c = group.train_config
    return [
        "swift", "sft",
        "--model", str(c["model"]),
        "--train_type", "lora",
        "--lora_rank", str(c["lora_rank"]),
        "--target_modules", str(c["lora_target"]),
        "--dataset", dataset_path,
        "--max_length", str(c["cutoff_len"]),
        "--per_device_train_batch_size", str(c["per_device_batch_size"]),
        "--gradient_accumulation_steps", str(c["gradient_accumulation_steps"]),
        "--learning_rate", str(c["learning_rate"]),
        "--num_train_epochs", str(c["num_train_epochs"]),
        "--seed", str(c["seed"]),
        "--bf16", "true",
        "--output_dir", output_dir,
    ]


class _SubprocessTrainer(Trainer):
    """通过 subprocess 调外部 CLI 后端的基类。"""

    def _build_command(self, group, dataset_path, output_dir) -> list[str]:
        raise NotImplementedError

    def train(self, group: GroupConfig, dataset_path: str, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        cmd = self._build_command(group, dataset_path, output_dir)
        log_path = os.path.join(output_dir, "train.log")
        with open(log_path, "w", encoding="utf-8") as logf:
            logf.write("CMD: " + " ".join(cmd) + "\n\n")
            logf.flush()
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(
                f"[{self.name}] 训练失败 (returncode={proc.returncode})，详见 {log_path}。"
            )
        return output_dir


class LlamaFactoryTrainer(_SubprocessTrainer):
    name = "llamafactory"

    def _build_command(self, group, dataset_path, output_dir):
        return build_llamafactory_command(group, dataset_path, output_dir)


class SwiftTrainer(_SubprocessTrainer):
    name = "swift"

    def _build_command(self, group, dataset_path, output_dir):
        return build_swift_command(group, dataset_path, output_dir)


_TRAINERS = {
    "mock": MockTrainer,
    "llamafactory": LlamaFactoryTrainer,
    "swift": SwiftTrainer,
}


def get_trainer(backend: str) -> Trainer:
    """按名称取训练后端实例。"""
    if backend not in _TRAINERS:
        raise ValueError(
            f"未知训练后端 {backend!r}，可选 {sorted(_TRAINERS)}。"
        )
    return _TRAINERS[backend]()


def train_group(
    trainer: Trainer,
    group: GroupConfig,
    dataset_path: str,
    output_dir: str,
    *,
    resume: bool = True,
) -> str:
    """训练一组，带断点续跑与训完释放显存。

    Args:
        trainer: 训练后端。
        group: 该组配置。
        dataset_path: 该组训练数据文件。
        output_dir: 该组输出目录 results/{method}/。
        resume: True 时若已存在 .done 则跳过。

    Returns:
        adapter 路径。
    """
    os.makedirs(output_dir, exist_ok=True)
    if resume and is_done(output_dir):
        return output_dir

    adapter_path = trainer.train(group, dataset_path, output_dir)

    # 单卡：训完立即释放显存，确认后再进入下一组，避免第二组 OOM。
    freed = _empty_cuda_cache()
    _mark_done(
        output_dir,
        {
            "method": group.method,
            "dataset": dataset_path,
            "adapter_path": adapter_path,
            "backend": trainer.name,
            "cuda_cache_emptied": freed,
        },
    )
    return adapter_path
